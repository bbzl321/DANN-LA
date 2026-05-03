"""
DANN-LA: ECG 真实数据 + N-BEATS benchmark 运行器

运行所有模型在 ECG 数据上的训练和对比实验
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import create_dataloaders, ChaoticSystemDataset
from models.baseline_lstm import BaselineLSTM
from models.baseline_transformer import BaselineTransformer
from models.dann_la import DANN_LA, DANN_LA_Add, DANN_LA_NoDeriv
from models.nbeats import NBeats
from experiments.config import TRAINING_CONFIG
from experiments.train import train_system as train_system_original, count_params
from experiments.gtf_train import get_gtf_alpha


# ============================================================
# ECG 数据加载
# ============================================================

def load_ecg_data_for_training(record='synthetic', data_dir='data/ecg'):
    """加载 ECG 数据"""
    path = os.path.join(data_dir, record)
    
    states = np.load(os.path.join(path, 'states.npy'))
    derivs = np.load(os.path.join(path, 'derivs.npy'))
    mean = np.load(os.path.join(path, 'mean.npy'))
    std = np.load(os.path.join(path, 'std.npy'))
    
    splits = np.load(os.path.join(path, 'split_indices.npy'), allow_pickle=True).item()
    
    train_end = splits['train_end']
    val_end = splits['val_end']
    
    data_splits = {
        'train': (states[:train_end], derivs[:train_end]),
        'val': (states[train_end:val_end], derivs[train_end:val_end]),
        'test': (states[val_end:], derivs[val_end:]),
    }
    
    metadata = {
        'system': f'ECG_{record}',
        'dim': states.shape[1],
        'n_samples': len(states),
        'samples': {'train': train_end, 'val': val_end - train_end, 'test': len(states) - val_end}
    }
    
    return data_splits, metadata


# ============================================================
# ECG 系统配置
# ============================================================

ECG_CONFIG = {
    'input_dim': 5,
    'window': 50,
    'horizon': 25,
    'lyapunov_time': 1.0,
    'dt': 0.02,
    'description': 'ECG synthetic (5D time-delay embedding)',
}

ECG_MODEL_CONFIGS = {
    'baseline_lstm': {'hidden': 128, 'num_layers': 2, 'dropout': 0.1},
    'baseline_transformer': {'d_model': 96, 'nhead': 4, 'num_layers': 2, 'dim_feedforward': 192, 'dropout': 0.1},
    'dann_la': {'d_main': 96, 'd_deriv': 48, 'main_layers': 2, 'nhead': 4, 'dropout': 0.1},
    'dann_la_add': {'d_main': 96, 'd_deriv': 48, 'main_layers': 2, 'dropout': 0.1},
    'dann_la_noderiv': {'d_main': 96, 'main_layers': 2, 'dropout': 0.1},
    'nbeats': {'hidden_dim': 80, 'num_blocks': 3, 'theta_dim': 40},
}


def create_ecg_model(model_type, input_dim, horizon):
    """创建 ECG 实验的模型"""
    mc = ECG_MODEL_CONFIGS[model_type]
    
    if model_type == 'baseline_lstm':
        return BaselineLSTM(input_dim, hidden=mc['hidden'],
                           num_layers=mc['num_layers'],
                           horizon=horizon, dropout=mc['dropout'])
    elif model_type == 'baseline_transformer':
        return BaselineTransformer(input_dim, d_model=mc['d_model'],
                                  nhead=mc['nhead'],
                                  num_layers=mc['num_layers'],
                                  dim_feedforward=mc['dim_feedforward'],
                                  horizon=horizon, dropout=mc['dropout'])
    elif model_type == 'dann_la':
        return DANN_LA(input_dim, d_main=mc['d_main'], d_deriv=mc['d_deriv'],
                      main_layers=mc['main_layers'], nhead=mc['nhead'],
                      horizon=horizon, dropout=mc['dropout'])
    elif model_type == 'dann_la_add':
        return DANN_LA_Add(input_dim, d_main=mc['d_main'], d_deriv=mc['d_deriv'],
                          main_layers=mc['main_layers'],
                          horizon=horizon, dropout=mc['dropout'])
    elif model_type == 'dann_la_noderiv':
        return DANN_LA_NoDeriv(input_dim, d_main=mc['d_main'],
                              main_layers=mc['main_layers'],
                              horizon=horizon, dropout=mc['dropout'])
    elif model_type == 'nbeats':
        return NBeats(input_dim=input_dim,
                     hidden_dim=mc['hidden_dim'],
                     num_blocks=mc['num_blocks'],
                     theta_dim=mc['theta_dim'],
                     forecast_len=horizon,
                     backcast_len=50)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


# ============================================================
# 训练函数（适配 ECG 数据）
# ============================================================

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_loss_weights(epoch, warmup=50, alpha_max=0.3, beta_max=0.1):
    ramp = min(epoch / warmup, 1.0)
    alpha = alpha_max * ramp
    beta = beta_max * ramp
    return alpha, beta


def dann_la_loss(y_pred, y_true, deriv_pred, deriv_true, x_input, 
                 dt=0.02, alpha=0.3, beta=0.1):
    L_value = F.mse_loss(y_pred, y_true)
    L_deriv = F.mse_loss(deriv_pred, deriv_true)
    x_next_estimated = x_input[:, :-1, :] + deriv_pred[:, :-1, :] * dt
    x_next_actual = x_input[:, 1:, :]
    L_consist = F.mse_loss(x_next_estimated, x_next_actual)
    loss = L_value + alpha * L_deriv + beta * L_consist
    return loss, {'L_value': L_value.item(), 'L_deriv': L_deriv.item(), 
                   'L_consist': L_consist.item()}


def train_one_epoch(model, loader, optimizer, epoch, model_type, dt, device):
    model.train()
    total_loss = 0
    n_batches = 0
    
    alpha, beta = get_loss_weights(epoch)
    
    for x, y_true, d_true in loader:
        x, y_true, d_true = x.to(device), y_true.to(device), d_true.to(device)
        optimizer.zero_grad()
        
        if model_type in ['baseline_lstm', 'baseline_transformer', 'nbeats']:
            y_pred = model(x)
            loss = F.mse_loss(y_pred, y_true)
        else:
            y_pred, deriv_pred, _ = model(x)
            if deriv_pred is not None:
                loss, components = dann_la_loss(
                    y_pred, y_true, deriv_pred, d_true, x,
                    dt=dt, alpha=alpha, beta=beta
                )
            else:
                loss = F.mse_loss(y_pred, y_true)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), TRAINING_CONFIG['grad_clip'])
        optimizer.step()
        
        total_loss += loss.item()
        n_batches += 1
    
    return total_loss / n_batches


@torch.no_grad()
def evaluate(model, loader, model_type, dt, device):
    model.eval()
    total_loss = 0
    n_batches = 0
    
    for x, y_true, d_true in loader:
        x, y_true, d_true = x.to(device), y_true.to(device), d_true.to(device)
        
        if model_type in ['baseline_lstm', 'baseline_transformer', 'nbeats']:
            y_pred = model(x)
        else:
            y_pred, _, _ = model(x)
        
        loss = F.mse_loss(y_pred, y_true)
        total_loss += loss.item()
        n_batches += 1
    
    return total_loss / n_batches


def train_ecg_model(model, model_type, train_loader, val_loader, 
                    dt, device, max_epochs, patience, seed, save_dir, verbose=True):
    set_seed(seed)
    
    optimizer = torch.optim.AdamW(model.parameters(), 
                                  lr=TRAINING_CONFIG['lr'],
                                  weight_decay=TRAINING_CONFIG['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=TRAINING_CONFIG['eta_min']
    )
    
    best_val_loss = float('inf')
    wait = 0
    history = {'train_loss': [], 'val_loss': []}
    
    model = model.to(device)
    
    for epoch in range(max_epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, epoch, model_type, dt, device)
        val_loss = evaluate(model, val_loader, model_type, dt, device)
        scheduler.step()
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs(save_dir, exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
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
            print(f"  Epoch {epoch+1}/{max_epochs}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}")
    
    np.save(os.path.join(save_dir, f'training_history_s{seed}.npy'), history)
    
    return best_val_loss, history


def train_ecg_system(record_name, model_type, seeds=None, 
                     data_dir='data/ecg', results_dir='results_ecg', verbose=True):
    """在 ECG 数据上训练指定模型"""
    if seeds is None:
        seeds = [42, 123, 456]
    
    input_dim = ECG_CONFIG['input_dim']
    window = ECG_CONFIG['window']
    horizon = ECG_CONFIG['horizon']
    dt = ECG_CONFIG['dt']
    
    # 加载数据
    data_splits, metadata = load_ecg_data_for_training(record_name, data_dir)
    
    (states_train, derivs_train), (states_val, derivs_val), (states_test, derivs_test) = \
        data_splits['train'], data_splits['val'], data_splits['test']
    
    train_loader, val_loader, test_loader = create_dataloaders(
        states_train, derivs_train,
        states_val, derivs_val,
        states_test, derivs_test,
        window=window, horizon=horizon,
        batch_size=TRAINING_CONFIG['batch_size']
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    results = {}
    
    for seed in seeds:
        if verbose:
            print(f"\n--- 训练 {model_type} on ECG_{record_name}, seed={seed} ---")
        
        model = create_ecg_model(model_type, input_dim, horizon)
        total_params, trainable_params = count_params(model)
        
        if verbose:
            print(f"  参数量: total={total_params:,}")
        
        save_dir = os.path.join(results_dir, record_name, model_type, f'seed_{seed}')
        os.makedirs(save_dir, exist_ok=True)
        
        t_start = time.time()
        best_val_loss, history = train_ecg_model(
            model, model_type, train_loader, val_loader,
            dt, device,
            max_epochs=TRAINING_CONFIG['max_epochs'],
            patience=TRAINING_CONFIG['patience'],
            seed=seed, save_dir=save_dir, verbose=verbose
        )
        t_elapsed = time.time() - t_start
        
        # 测试
        checkpoint = torch.load(os.path.join(save_dir, f'best_model_s{seed}.pt'),
                               map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        test_loss = evaluate(model, test_loader, model_type, dt, device)
        
        results[seed] = {
            'best_val_loss': best_val_loss,
            'test_loss': test_loss,
            'epochs_trained': len(history['val_loss']),
            'time': t_elapsed,
            'params': {'total': total_params, 'trainable': trainable_params},
        }
        
        if verbose:
            print(f"  ✅ seed={seed}: val_loss={best_val_loss:.6f}, test_loss={test_loss:.6f}")
    
    # 汇总
    val_losses = [r['best_val_loss'] for r in results.values()]
    test_losses = [r['test_loss'] for r in results.values()]
    
    summary = {
        'system': f'ECG_{record_name}',
        'model': model_type,
        'seeds': seeds,
        'mean_val_loss': float(np.mean(val_losses)),
        'std_val_loss': float(np.std(val_losses)),
        'mean_test_loss': float(np.mean(test_losses)),
        'std_test_loss': float(np.std(test_losses)),
        'mean_epochs': float(np.mean([r['epochs_trained'] for r in results.values()])),
    }
    
    # 保存汇总
    os.makedirs(os.path.join(results_dir, record_name, model_type), exist_ok=True)
    with open(os.path.join(results_dir, record_name, model_type, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    
    return summary


# ============================================================
# 主入口
# ============================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='ECG + N-BEATS Benchmark')
    parser.add_argument('--record', type=str, default='synthetic')
    parser.add_argument('--quick', action='store_true')
    
    args = parser.parse_args()
    
    if args.quick:
        TRAINING_CONFIG['max_epochs'] = 50
        TRAINING_CONFIG['patience'] = 20
        seeds = [42]
    else:
        seeds = [42, 123, 456]
    
    models = ['baseline_lstm', 'dann_la', 'nbeats']  # Core 3 models
    
    results_dir = 'results_ecg'
    os.makedirs(results_dir, exist_ok=True)
    
    all_results = {}
    
    for model_type in models:
        print(f"\n{'='*60}")
        print(f"ECG 实验: {model_type}")
        print(f"{'='*60}")
        
        summary = train_ecg_system(
            args.record, model_type, seeds=seeds,
            data_dir='data/ecg', results_dir=results_dir
        )
        
        all_results[model_type] = summary
        
        print(f"  {model_type}: val_loss={summary['mean_val_loss']:.6f} ± {summary['std_val_loss']:.6f}")
    
    # 打印对比表
    print(f"\n\n{'='*80}")
    print(f"ECG Benchmark 结果 ({args.record})")
    print(f"{'='*80}")
    print(f"{'Model':<25} {'Val Loss':<18} {'Test Loss':<18} {'Params':<10} {'Epochs':<10}")
    print("-" * 80)
    
    for model_type in models:
        s = all_results[model_type]
    params_str = str(s.get('params', {}).get('total', '?'))
    print(f"{model_type:<25} {s['mean_val_loss']:.6f}±{s['std_val_loss']:.6f}  "
          f"{s['mean_test_loss']:.6f}±{s['std_test_loss']:.6f}  "
          f"{params_str:<10} {s['mean_epochs']:<.0f}")
    
    # 保存汇总
    with open(os.path.join(results_dir, 'ecg_benchmark_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    
    print(f"\n结果已保存到 {results_dir}/")
