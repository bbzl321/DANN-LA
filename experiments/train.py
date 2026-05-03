"""
DANN-LA: 统一训练脚本

支持所有模型和所有混沌系统的训练。
"""

import os
import sys
import json
import argparse
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import create_dataloaders, ChaoticSystemDataset
from models.baseline_lstm import BaselineLSTM, count_params as cp_lstm
from models.baseline_transformer import BaselineTransformer
from models.dann_la import DANN_LA, DANN_LA_Add, DANN_LA_NoDeriv, count_params as cp_dann
from experiments.config import (
    SYSTEM_CONFIGS, MODEL_CONFIGS, TRAINING_CONFIG, LOSS_CONFIG, EVAL_CONFIG
)


def set_seed(seed):
    """设置所有随机种子"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_loss_weights(epoch, warmup=50, alpha_max=0.3, beta_max=0.1):
    """损失权重预热调度"""
    ramp = min(epoch / warmup, 1.0)
    alpha = alpha_max * ramp
    beta = beta_max * ramp
    return alpha, beta


def dann_la_loss(y_pred, y_true, deriv_pred, deriv_true, x_input, 
                 dt=0.02, alpha=0.3, beta=0.1):
    """DANN-LA 三组分损失函数
    
    Args:
        y_pred: (B, H, dim) 预测的未来状态
        y_true: (B, H, dim) 真实未来状态
        deriv_pred: (B, W, dim) 预测的导数
        deriv_true: (B, W, dim) 真实导数标签
        x_input: (B, W, dim) 输入序列
        dt: 采样间隔
    Returns:
        loss: 总损失
        loss_components: dict 各组分损失
    """
    # L1: 值预测损失
    L_value = F.mse_loss(y_pred, y_true)
    
    # L2: 导数预测损失
    L_deriv = F.mse_loss(deriv_pred, deriv_true)
    
    # L3: 自洽性损失（不需要额外标签）
    # 利用导数预测: x_next ≈ x_current + dx/dt * dt
    x_next_estimated = x_input[:, :-1, :] + deriv_pred[:, :-1, :] * dt
    x_next_actual = x_input[:, 1:, :]
    L_consist = F.mse_loss(x_next_estimated, x_next_actual)
    
    loss = L_value + alpha * L_deriv + beta * L_consist
    
    return loss, {'L_value': L_value.item(), 'L_deriv': L_deriv.item(), 
                   'L_consist': L_consist.item()}


def create_model(model_type, input_dim, horizon):
    """根据类型创建模型"""
    mc = MODEL_CONFIGS[model_type]
    
    if model_type == 'baseline_lstm':
        model = BaselineLSTM(input_dim, hidden=mc['hidden'],
                            num_layers=mc['num_layers'],
                            horizon=horizon, dropout=mc['dropout'])
    elif model_type == 'baseline_transformer':
        model = BaselineTransformer(input_dim, d_model=mc['d_model'],
                                   nhead=mc['nhead'],
                                   num_layers=mc['num_layers'],
                                   dim_feedforward=mc['dim_feedforward'],
                                   horizon=horizon, dropout=mc['dropout'])
    elif model_type == 'dann_la':
        model = DANN_LA(input_dim, d_main=mc['d_main'], d_deriv=mc['d_deriv'],
                       main_layers=mc['main_layers'], nhead=mc['nhead'],
                       horizon=horizon, dropout=mc['dropout'])
    elif model_type == 'dann_la_add':
        model = DANN_LA_Add(input_dim, d_main=mc['d_main'], d_deriv=mc['d_deriv'],
                           main_layers=mc['main_layers'],
                           horizon=horizon, dropout=mc['dropout'])
    elif model_type == 'dann_la_noderiv':
        model = DANN_LA_NoDeriv(input_dim, d_main=mc['d_main'],
                               main_layers=mc['main_layers'],
                               horizon=horizon, dropout=mc['dropout'])
    else:
        raise ValueError(f"未知模型类型: {model_type}")
    
    return model


def train_one_epoch(model, loader, optimizer, epoch, model_type, dt, device):
    """训练一个 epoch"""
    model.train()
    total_loss = 0
    total_value_loss = 0
    n_batches = 0
    
    alpha, beta = get_loss_weights(
        epoch, LOSS_CONFIG['warmup_epochs'],
        LOSS_CONFIG['alpha_max'], LOSS_CONFIG['beta_max']
    )
    
    for x, y_true, d_true in loader:
        x, y_true, d_true = x.to(device), y_true.to(device), d_true.to(device)
        optimizer.zero_grad()
        
        if model_type in ['baseline_lstm', 'baseline_transformer']:
            y_pred = model(x)
            loss = F.mse_loss(y_pred, y_true)
            loss_val = loss.item()
        else:
            y_pred, deriv_pred, _ = model(x)
            if deriv_pred is not None:
                loss, components = dann_la_loss(
                    y_pred, y_true, deriv_pred, d_true, x,
                    dt=dt, alpha=alpha, beta=beta
                )
                loss_val = components['L_value']
            else:
                loss = F.mse_loss(y_pred, y_true)
                loss_val = loss.item()
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 
                                        TRAINING_CONFIG['grad_clip'])
        optimizer.step()
        
        total_loss += loss.item()
        total_value_loss += loss_val
        n_batches += 1
    
    return total_loss / n_batches, total_value_loss / n_batches


@torch.no_grad()
def evaluate(model, loader, model_type, dt, device):
    """评估模型（验证/测试）"""
    model.eval()
    total_value_loss = 0
    n_batches = 0
    
    for x, y_true, d_true in loader:
        x, y_true, d_true = x.to(device), y_true.to(device), d_true.to(device)
        
        if model_type in ['baseline_lstm', 'baseline_transformer']:
            y_pred = model(x)
            loss = F.mse_loss(y_pred, y_true)
        else:
            y_pred, deriv_pred, _ = model(x)
            loss = F.mse_loss(y_pred, y_true)
        
        total_value_loss += loss.item()
        n_batches += 1
    
    return total_value_loss / n_batches


def train_model(model, model_type, train_loader, val_loader, 
                dt, device, max_epochs, patience, seed, 
                save_dir, verbose=True):
    """完整训练循环"""
    set_seed(seed)
    
    optimizer = AdamW(model.parameters(), 
                     lr=TRAINING_CONFIG['lr'],
                     weight_decay=TRAINING_CONFIG['weight_decay'])
    scheduler = CosineAnnealingLR(
        optimizer, T_max=max_epochs, 
        eta_min=TRAINING_CONFIG['eta_min']
    )
    
    best_val_loss = float('inf')
    wait = 0
    history = {'train_loss': [], 'val_loss': [], 'train_value_loss': []}
    
    model = model.to(device)
    
    for epoch in range(max_epochs):
        train_loss, train_value_loss = train_one_epoch(
            model, train_loader, optimizer, epoch, model_type, dt, device
        )
        val_loss = evaluate(model, val_loader, model_type, dt, device)
        scheduler.step()
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_value_loss'].append(train_value_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs(save_dir, exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch,
                'val_loss': val_loss,
            }, os.path.join(save_dir, f'best_model_s{seed}.pt'))
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                if verbose:
                    print(f"  早停于 epoch {epoch}, best_val_loss={best_val_loss:.6f}")
                break
        
        if verbose and (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1}/{max_epochs}: "
                  f"train_loss={train_loss:.6f}, "
                  f"val_loss={val_loss:.6f}, "
                  f"lr={scheduler.get_last_lr()[0]:.2e}")
    
    # 保存训练历史
    np.save(os.path.join(save_dir, f'training_history_s{seed}.npy'), history)
    
    return best_val_loss, history


def train_system(system_name, model_type, seeds=None, data_dir='data/', 
                 results_dir='results/', verbose=True):
    """在指定系统上训练指定模型（多个种子）"""
    if seeds is None:
        seeds = TRAINING_CONFIG['seeds']
    
    sys_cfg = SYSTEM_CONFIGS[system_name]
    input_dim = sys_cfg['input_dim']
    window = sys_cfg['window']
    horizon = sys_cfg['horizon']
    dt = 0.02  # 统一采样间隔
    
    # 加载数据
    from data.generate_data import load_system_data
    data_splits, metadata = load_system_data(system_name, data_dir)
    
    (states_train, derivs_train), (states_val, derivs_val), (states_test, derivs_test) = \
        data_splits['train'], data_splits['val'], data_splits['test']
    
    # 创建 DataLoader
    train_loader, val_loader, test_loader = create_dataloaders(
        states_train, derivs_train,
        states_val, derivs_val,
        states_test, derivs_test,
        window=window, horizon=horizon,
        batch_size=TRAINING_CONFIG['batch_size']
    )
    
    device = torch.device(TRAINING_CONFIG['device'] if torch.cuda.is_available() else 'cpu')
    
    results = {}
    
    for seed in seeds:
        if verbose:
            print(f"\n--- 训练 {model_type} on {system_name}, seed={seed} ---")
        
        model = create_model(model_type, input_dim, horizon)
        total_params, trainable_params = count_params(model)
        
        if verbose:
            print(f"  参数量: total={total_params:,}, trainable={trainable_params:,}")
        
        save_dir = os.path.join(results_dir, system_name, model_type, f'seed_{seed}')
        os.makedirs(save_dir, exist_ok=True)
        
        t_start = time.time()
        best_val_loss, history = train_model(
            model, model_type, train_loader, val_loader,
            dt, device,
            max_epochs=TRAINING_CONFIG['max_epochs'],
            patience=TRAINING_CONFIG['patience'],
            seed=seed, save_dir=save_dir, verbose=verbose
        )
        t_elapsed = time.time() - t_start
        
        # 加载最佳模型，在测试集上评估
        checkpoint = torch.load(
            os.path.join(save_dir, f'best_model_s{seed}.pt'),
            map_location=device
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        test_loss = evaluate(model, test_loader, model_type, dt, device)
        
        results[seed] = {
            'best_val_loss': best_val_loss,
            'test_loss': test_loss,
            'epochs_trained': len(history['val_loss']),
            'time': t_elapsed,
            'params': {'total': total_params, 'trainable': trainable_params},
            'history': history,
        }
        
        if verbose:
            print(f"  ✅ seed={seed}: val_loss={best_val_loss:.6f}, "
                  f"test_loss={test_loss:.6f}, "
                  f"epochs={len(history['val_loss'])}, time={t_elapsed:.1f}s")
    
    # 汇总
    val_losses = [r['best_val_loss'] for r in results.values()]
    test_losses = [r['test_loss'] for r in results.values()]
    
    summary = {
        'system': system_name,
        'model': model_type,
        'seeds': seeds,
        'mean_val_loss': float(np.mean(val_losses)),
        'std_val_loss': float(np.std(val_losses)),
        'mean_test_loss': float(np.mean(test_losses)),
        'std_test_loss': float(np.std(test_losses)),
        'mean_epochs': float(np.mean([r['epochs_trained'] for r in results.values()])),
        'results': results,
        'config': {
            'system': sys_cfg,
            'model': MODEL_CONFIGS[model_type],
            'training': TRAINING_CONFIG,
            'loss': LOSS_CONFIG,
        }
    }
    
    # 保存汇总
    summary_path = os.path.join(results_dir, system_name, model_type, 'summary.json')
    # 移除历史（太大），只保留汇总
    summary_for_json = {k: v for k, v in summary.items() if k != 'results'}
    summary_for_json['seed_results'] = {
        str(s): {kk: vv for kk, vv in r.items() if kk != 'history'}
        for s, r in results.items()
    }
    
    with open(summary_path, 'w') as f:
        json.dump(summary_for_json, f, indent=2)
    
    return summary


# ============================================================
# 辅助函数
# ============================================================
def count_params(model):
    """统计模型参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# ============================================================
# 主入口
# ============================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='DANN-LA 训练脚本')
    parser.add_argument('--system', type=str, default='lorenz',
                       choices=list(SYSTEM_CONFIGS.keys()),
                       help='混沌系统')
    parser.add_argument('--model', type=str, default='baseline_lstm',
                       choices=list(MODEL_CONFIGS.keys()),
                       help='模型类型')
    parser.add_argument('--seed', type=int, default=None,
                       help='随机种子（不设置则使用全部种子）')
    parser.add_argument('--data_dir', type=str, default='data/')
    parser.add_argument('--results_dir', type=str, default='results/')
    parser.add_argument('--device', type=str, default='cuda')
    
    args = parser.parse_args()
    
    seeds = [args.seed] if args.seed else TRAINING_CONFIG['seeds']
    
    if args.device == 'cuda' and not torch.cuda.is_available():
        args.device = 'cpu'
    TRAINING_CONFIG['device'] = args.device
    
    summary = train_system(
        args.system, args.model, seeds=seeds,
        data_dir=args.data_dir, results_dir=args.results_dir
    )
    
    print(f"\n{'='*60}")
    print(f"训练完成!")
    print(f"  系统: {args.system}")
    print(f"  模型: {args.model}")
    print(f"  种子数: {len(seeds)}")
    print(f"  平均验证损失: {summary['mean_val_loss']:.6f} ± {summary['std_val_loss']:.6f}")
    print(f"  平均测试损失: {summary['mean_test_loss']:.6f} ± {summary['std_test_loss']:.6f}")
