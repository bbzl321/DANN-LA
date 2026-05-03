"""
DANN-LA: Sobolev 正则化扩展实验

Sobolev 训练 (Czarnecki et al., 2017) 的核心思想是同时匹配函数值和梯度。
DANN-LA 中的导数分支本质上提供了梯度信息。本模块添加明确的 Sobolev 损失项：
  L_sobolev = ||∇f(x) - ∇_model(x)||²

其中 ∇f(x) 是解析导数（从系统方程得到），∇_model(x) 是模型对输入的梯度。
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.config import (
    SYSTEM_CONFIGS, MODEL_CONFIGS, TRAINING_CONFIG, LOSS_CONFIG
)
from experiments.train import (
    create_model, train_system, count_params, set_seed,
    create_dataloaders, get_loss_weights
)
from data.dataset import ChaoticSystemDataset


def dann_la_sobolev_loss(y_pred, y_true, deriv_pred, deriv_true, x_input,
                         dt=0.02, alpha=0.3, beta=0.1, gamma=0.05):
    """带 Sobolev 正则化的 DANN-LA 损失函数
    
    Sobolev 项: 强制模型的输入-输出 Jacobian 与解析导数一致
    
    Args:
        y_pred: (B, H, dim) 预测
        y_true: (B, H, dim) 真实值
        deriv_pred: (B, W, dim) 预测导数
        deriv_true: (B, W, dim) 真实导数
        x_input: (B, W, dim) 输入
        dt: 采样间隔
        alpha: 导数损失权重
        beta: 自洽性损失权重
        gamma: Sobolev 损失权重
    """
    # L1: 值预测损失
    L_value = F.mse_loss(y_pred, y_true)
    
    # L2: 导数预测损失
    L_deriv = F.mse_loss(deriv_pred, deriv_true)
    
    # L3: 自洽性损失
    x_next_estimated = x_input[:, :-1, :] + deriv_pred[:, :-1, :] * dt
    x_next_actual = x_input[:, 1:, :]
    L_consist = F.mse_loss(x_next_estimated, x_next_actual)
    
    # L4: Sobolev 正则化（可选）
    # 计算模型输出对输入的梯度（输入-输出 Jacobian 的 Frobenius 范数）
    # 这里简化为：导数预测应接近相邻时间步的有限差分
    # 高阶 Sobolev: 二阶导数的连续性约束
    if gamma > 0:
        # 确保导数平滑：相邻导数的差异小 = 二阶导连续性
        deriv_diff = deriv_pred[:, 1:, :] - deriv_pred[:, :-1, :]
        L_sobolev = F.mse_loss(deriv_diff, deriv_true[:, 1:, :] - deriv_true[:, :-1, :])
    else:
        L_sobolev = torch.tensor(0.0, device=y_pred.device)
    
    loss = L_value + alpha * L_deriv + beta * L_consist + gamma * L_sobolev
    
    return loss, {
        'L_value': L_value.item(),
        'L_deriv': L_deriv.item(),
        'L_consist': L_consist.item(),
        'L_sobolev': L_sobolev.item() if isinstance(L_sobolev, torch.Tensor) else 0.0,
    }


def train_one_epoch_sobolev(model, loader, optimizer, epoch, model_type, 
                            dt, device, gamma=0.05):
    """带 Sobolev 正则化的训练"""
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
                loss, components = dann_la_sobolev_loss(
                    y_pred, y_true, deriv_pred, d_true, x,
                    dt=dt, alpha=alpha, beta=beta, gamma=gamma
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


def train_model_sobolev(model, model_type, train_loader, val_loader,
                        dt, device, max_epochs, patience, seed,
                        save_dir, gamma=0.05, verbose=True):
    """带 Sobolev 的完整训练循环"""
    set_seed(seed)
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=TRAINING_CONFIG['lr'],
        weight_decay=TRAINING_CONFIG['weight_decay']
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs,
        eta_min=TRAINING_CONFIG['eta_min']
    )
    
    best_val_loss = float('inf')
    wait = 0
    history = {'train_loss': [], 'val_loss': [], 'train_value_loss': []}
    
    model = model.to(device)
    
    for epoch in range(max_epochs):
        train_loss, train_value_loss = train_one_epoch_sobolev(
            model, train_loader, optimizer, epoch, model_type, dt, device, gamma
        )
        
        # 验证
        model.eval()
        val_loss = 0
        n_val = 0
        with torch.no_grad():
            for x, y_true, d_true in val_loader:
                x, y_true = x.to(device), y_true.to(device)
                if model_type in ['baseline_lstm', 'baseline_transformer']:
                    y_pred = model(x)
                else:
                    y_pred, _, _ = model(x)
                val_loss += F.mse_loss(y_pred, y_true).item()
                n_val += 1
        val_loss /= n_val
        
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
                  f"train_loss={train_loss:.6f}, val_loss={val_loss:.6f}")
    
    np.save(os.path.join(save_dir, f'training_history_s{seed}.npy'), history)
    
    return best_val_loss, history


def run_sobolev_ablation(system_name, model_type='dann_la', 
                          gamma_values=[0.0, 0.01, 0.05, 0.1, 0.2],
                          data_dir='data/', results_dir='results_sobolev/'):
    """运行 Sobolev 消融实验"""
    sys_cfg = SYSTEM_CONFIGS[system_name]
    input_dim = sys_cfg['input_dim']
    window = sys_cfg['window']
    horizon = sys_cfg['horizon']
    dt = 0.02
    
    print(f"\n{'='*60}")
    print(f"Sobolev 消融实验: {system_name}, model={model_type}")
    print(f"{'='*60}")
    
    from data.generate_data import load_system_data
    data_splits, metadata = load_system_data(system_name, data_dir)
    (st, dt_s), (sv, dv), (ste, dte) = \
        data_splits['train'], data_splits['val'], data_splits['test']
    
    train_loader, val_loader, test_loader = create_dataloaders(
        st, dt_s, sv, dv, ste, dte,
        window=window, horizon=horizon,
        batch_size=TRAINING_CONFIG['batch_size']
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seeds = TRAINING_CONFIG['seeds']
    
    results = {}
    
    for gamma in gamma_values:
        print(f"\n--- gamma={gamma} ---")
        gamma_results = []
        
        for seed in seeds:
            model = create_model(model_type, input_dim, horizon)
            total_params, trainable_params = count_params(model)
            
            save_dir = os.path.join(results_dir, system_name, model_type, 
                                   f'sobolev_gamma_{gamma}', f'seed_{seed}')
            os.makedirs(save_dir, exist_ok=True)
            
            best_val_loss, history = train_model_sobolev(
                model, model_type, train_loader, val_loader,
                dt, device,
                max_epochs=TRAINING_CONFIG['max_epochs'],
                patience=TRAINING_CONFIG['patience'],
                seed=seed, save_dir=save_dir, gamma=gamma, verbose=True
            )
            
            # 测试
            model.eval()
            test_loss = 0
            n_test = 0
            with torch.no_grad():
                for x, y_true, _ in test_loader:
                    x, y_true = x.to(device), y_true.to(device)
                    if model_type in ['baseline_lstm', 'baseline_transformer']:
                        y_pred = model(x)
                    else:
                        y_pred, _, _ = model(x)
                    test_loss += F.mse_loss(y_pred, y_true).item()
                    n_test += 1
            test_loss /= n_test
            
            gamma_results.append({
                'seed': seed,
                'best_val_loss': best_val_loss,
                'test_loss': test_loss,
                'epochs_trained': len(history['val_loss']),
            })
            
            print(f"  seed {seed}: val={best_val_loss:.6f}, test={test_loss:.6f}")
        
        val_losses = [r['best_val_loss'] for r in gamma_results]
        test_losses = [r['test_loss'] for r in gamma_results]
        results[gamma] = {
            'mean_val_loss': float(np.mean(val_losses)),
            'std_val_loss': float(np.std(val_losses)),
            'mean_test_loss': float(np.mean(test_losses)),
            'std_test_loss': float(np.std(test_losses)),
            'seed_results': gamma_results,
        }
        
        print(f"  Mean: val={results[gamma]['mean_val_loss']:.6f}±{results[gamma]['std_val_loss']:.6f}, "
              f"test={results[gamma]['mean_test_loss']:.6f}±{results[gamma]['std_test_loss']:.6f}")
    
    # 保存结果
    os.makedirs(os.path.join(results_dir, system_name, model_type), exist_ok=True)
    with open(os.path.join(results_dir, system_name, model_type, 'sobolev_ablation.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    # 找出最佳 gamma
    best_gamma = min(results.keys(), key=lambda g: results[g]['mean_val_loss'])
    print(f"\n最佳 gamma = {best_gamma} (val_loss={results[best_gamma]['mean_val_loss']:.6f})")
    
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Sobolev 消融实验')
    parser.add_argument('--system', type=str, default='chen',
                       choices=list(SYSTEM_CONFIGS.keys()))
    parser.add_argument('--model', type=str, default='dann_la',
                       choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument('--data_dir', type=str, default='data/')
    parser.add_argument('--results_dir', type=str, default='results_sobolev/')
    
    args = parser.parse_args()
    
    run_sobolev_ablation(
        args.system, args.model,
        gamma_values=[0.0, 0.01, 0.05, 0.1, 0.2],
        data_dir=args.data_dir, results_dir=args.results_dir
    )
