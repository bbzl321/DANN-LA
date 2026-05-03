"""
DANN-LA: Long-horizon 预测扩展

将预测时域从 25 步扩展到 50/100 步，使用迭代预测（iterative prediction）
和直接预测（direct prediction）两种策略。

评估指标聚焦：
1. sMAPE (short-term: 1-25步, medium: 26-50步, long: 51-100步)
2. VPT (Valid Prediction Time) — 直到 NRMSE > 1.0 的步数
3. D_stsp (吸引子几何 KL 散度) — 长时间步的动力学保真度
4. D_H (频谱 Hellinger 距离) — 长期频率特性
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

from data.dataset import ChaoticSystemDataset
from models.baseline_lstm import BaselineLSTM
from models.baseline_transformer import BaselineTransformer
from models.dann_la import DANN_LA, DANN_LA_Add, DANN_LA_NoDeriv
from experiments.config import SYSTEM_CONFIGS, MODEL_CONFIGS, TRAINING_CONFIG
from experiments.evaluate import compute_smape, compute_vpt, compute_d_stsp, compute_d_h, compute_spearman


def create_model(model_type, input_dim, horizon):
    """根据类型创建模型"""
    mc = MODEL_CONFIGS[model_type]
    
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
    else:
        raise ValueError(f"Unknown model type: {model_type}")


@torch.no_grad()
def iterative_prediction(model, x, n_steps=100, model_type='dann_la', window=50):
    """
    迭代预测：用已知输入生成第一步预测，然后逐步递归
    
    Args:
        x: (1, W, dim) 输入序列
        n_steps: 总共预测步数
    Returns:
        trajectory: (n_steps, dim) 完整预测轨迹
    """
    device = next(model.parameters()).device
    B, W, D = x.shape
    
    # 维护预测缓冲区
    pred_buffer = x.clone()  # (1, W, dim)
    
    trajectory = []
    
    for step in range(n_steps):
        # 用窗口中最后 W 步预测下一步
        if model_type in ['baseline_lstm', 'baseline_transformer']:
            y_pred = model(pred_buffer[:, -W:, :])  # (1, H, dim)
        else:
            y_pred, _, _ = model(pred_buffer[:, -W:, :])
        
        next_state = y_pred[:, 0:1, :]  # (1, 1, dim) — 只取第一步
        trajectory.append(next_state.cpu())
        
        # 更新缓冲区：丢弃最早的一步，添加预测的下一步
        pred_buffer = torch.cat([pred_buffer[:, 1:, :], next_state], dim=1)
    
    return torch.cat(trajectory, dim=1)[0].numpy()  # (n_steps, dim)


@torch.no_grad()
def direct_prediction(model, x, n_steps=100, model_type='dann_la', horizon=25):
    """
    直接预测：用多步直接预测拼接
    
    Args:
        x: (1, W, dim) 输入序列
        n_steps: 总共预测步数
    Returns:
        trajectory: (n_steps, dim) 完整预测轨迹
    """
    B, W, D = x.shape
    
    all_steps = []
    remaining = n_steps
    
    while remaining > 0:
        pred_len = min(horizon, remaining)
        
        if model_type in ['baseline_lstm', 'baseline_transformer']:
            y_pred = model(x)
        else:
            y_pred, _, _ = model(x)
        
        all_steps.append(y_pred[:, :pred_len, :].cpu())
        remaining -= pred_len
        
        if remaining <= 0:
            break
        
        # 用预测的最后几步作为新输入
        pred_used = y_pred[:, :pred_len, :]
        x = torch.cat([x[:, pred_len:, :], pred_used[:, -W+pred_len:, :] if W > pred_len else pred_used], dim=1)
    
    return torch.cat(all_steps, dim=1)[0].numpy()  # (n_steps, dim)


@torch.no_grad()
def evaluate_long_horizon(model, test_data, window, horizon, model_type, 
                          n_steps=100, dt=0.02, lyapunov_time=1.0):
    """
    评估模型的长时域预测能力
    
    Returns:
        dict of metrics
    """
    device = next(model.parameters()).device
    states, derivs = test_data
    
    # 创建滑动窗口测试
    test_dataset = ChaoticSystemDataset(states, derivs, window, horizon)
    n_samples = min(len(test_dataset), 200)  # 评估前200个样本
    
    all_metrics = {
        'smape_short': [],  # 1-25步
        'smape_medium': [], # 26-50步
        'smape_long': [],   # 51-100步
        'vpt_steps': [],
        'vpt_lyapunov': [],
        'd_stsp': [],
        'd_h': [],
    }
    
    for idx in range(n_samples):
        x, y_true, _ = test_dataset[idx]
        x = x.unsqueeze(0).to(device)  # (1, W, dim)
        y_true = y_true.numpy()  # (H, dim)
        
        # 迭代预测到 n_steps
        trajectory = iterative_prediction(model, x, n_steps, model_type, window)
        
        # 需要真实轨迹与之比较
        # 从数据集的后续时间步获取真实轨迹
        true_start = window + idx
        true_end = min(true_start + n_steps, len(states))
        actual_n = true_end - true_start
        true_trajectory = states[true_start:true_end]
        
        if actual_n < 10:
            continue
        
        # 对齐预测和真实长度
        pred_traj = trajectory[:actual_n]
        true_traj = true_trajectory
        
        # 转为 torch tensor
        pred_t = torch.from_numpy(pred_traj).unsqueeze(0)  # (1, T, D)
        true_t = torch.from_numpy(true_traj).unsqueeze(0)  # (1, T, D)
        
        # 分段 sMAPE
        if actual_n >= 25:
            short = compute_smape(pred_t[:, :25, :], true_t[:, :25, :])
            all_metrics['smape_short'].append(short)
        
        if actual_n >= 50:
            medium = compute_smape(pred_t[:, 25:50, :], true_t[:, 25:50, :])
            all_metrics['smape_medium'].append(medium)
        
        if actual_n >= 100:
            long_val = compute_smape(pred_t[:, 50:100, :], true_t[:, 50:100, :])
            all_metrics['smape_long'].append(long_val)
        
        # VPT
        vpt_steps, _ = compute_vpt(pred_t, true_t, threshold=1.0)
        vpt_lyap = vpt_steps * dt / lyapunov_time
        all_metrics['vpt_steps'].append(vpt_steps)
        all_metrics['vpt_lyapunov'].append(vpt_lyap)
        
        # D_stsp (吸引子几何)
        d_stsp = compute_d_stsp(pred_t, true_t)
        all_metrics['d_stsp'].append(d_stsp)
        
        # D_H (频谱)
        if actual_n >= 50:
            d_h = compute_d_h(pred_t, true_t, dt)
            all_metrics['d_h'].append(d_h)
    
    # 汇总
    summary = {}
    for key, values in all_metrics.items():
        if values:
            summary[key] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'n': len(values),
            }
        else:
            summary[key] = None
    
    return summary


def run_long_horizon_benchmark(systems=None, models=None, 
                               n_steps_list=[50, 100], seeds=None,
                               data_dir='data/', results_dir='results/'):
    """
    运行长时域预测 benchmark
    
    Args:
        n_steps_list: 预测长度 [50, 100]
    """
    if systems is None:
        systems = ['chen', 'lorenz96', 'mackey_glass']
    if models is None:
        models = ['baseline_lstm', 'dann_la', 'dann_la_add']
    if seeds is None:
        seeds = [42]  # 先用一个种子验证
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 从原结果加载预训练模型
    from data.generate_data import load_system_data
    
    results = {}
    
    for system_name in systems:
        sys_cfg = SYSTEM_CONFIGS[system_name]
        input_dim = sys_cfg['input_dim']
        window = sys_cfg['window']
        horizon = sys_cfg['horizon']
        lyapunov_time = sys_cfg['lyapunov_time']
        dt = 0.02
        
        print(f"\n{'='*60}")
        print(f"长时域预测: {system_name} (Lyapunov时间={lyapunov_time:.2f})")
        print(f"{'='*60}")
        
        # 加载数据
        data_splits, metadata = load_system_data(system_name, data_dir)
        test_data = data_splits['test']
        
        system_results = {}
        
        for model_type in models:
            print(f"\n  模型: {model_type}")
            
            for n_steps in n_steps_list:
                print(f"    预测长度: {n_steps}步 ({n_steps*dt:.2f}s ≈ {n_steps*dt/lyapunov_time:.1f} Lyapunov时间)")
                
                seed_metrics = []
                
                for seed in seeds:
                    # 加载预训练模型
                    model = create_model(model_type, input_dim, horizon)
                    ckpt_path = os.path.join(
                        results_dir, system_name, model_type,
                        f'seed_{seed}', f'best_model_s{seed}.pt'
                    )
                    
                    # 也尝试 GTF 检查点
                    if not os.path.exists(ckpt_path):
                        ckpt_path_gtf = os.path.join(
                            results_dir, system_name, model_type,
                            f'seed_{seed}_gtf', f'best_model_s{seed}.pt'
                        )
                        if os.path.exists(ckpt_path_gtf):
                            ckpt_path = ckpt_path_gtf
                    
                    if not os.path.exists(ckpt_path):
                        print(f"      ⚠️ 未找到: {ckpt_path}")
                        continue
                    
                    checkpoint = torch.load(ckpt_path, map_location=device)
                    model.load_state_dict(checkpoint['model_state_dict'])
                    model = model.to(device)
                    
                    # 评估
                    metrics = evaluate_long_horizon(
                        model, test_data, window, horizon, model_type,
                        n_steps=n_steps, dt=dt, lyapunov_time=lyapunov_time
                    )
                    if metrics:
                        seed_metrics.append(metrics)
                
                if seed_metrics:
                    avg_metrics = {}
                    for key in seed_metrics[0].keys():
                        values = [m[key] for m in seed_metrics if m[key] is not None]
                        if values:
                            avg_metrics[key] = {
                                'mean': float(np.mean([v['mean'] for v in values])),
                                'std': float(np.mean([v['std'] for v in values])),
                                'n': values[0].get('n', 0),
                            }
                        else:
                            avg_metrics[key] = None
                    
                    system_results[f"{model_type}_n{n_steps}"] = avg_metrics
                    
                    print(f"      ✅ sMAPE_short={avg_metrics.get('smape_short', {}).get('mean', 'N/A')}")
                    print(f"         VPT_lyapunov={avg_metrics.get('vpt_lyapunov', {}).get('mean', 'N/A')}")
                    print(f"         D_stsp={avg_metrics.get('d_stsp', {}).get('mean', 'N/A')}")
        
        results[system_name] = system_results
    
    return results


# ============================================================
# VPT + Lyapunov 时间分析
# ============================================================

def analyze_vpt_lyapunov_curve():
    """
    VPT vs Lyapunov 时间曲线分析
    
    计算每个模型在更长预测时域上的 VPT，
    绘制 Lyapunov 时间归一化的 RMSE 曲线
    """
    pass


# ============================================================
# 主入口
# ============================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='DANN-LA 长时域预测')
    parser.add_argument('--system', type=str, default='all',
                       help='混沌系统')
    parser.add_argument('--n_steps', type=int, default=100,
                       help='预测步数')
    parser.add_argument('--quick', action='store_true',
                       help='快速模式')
    
    args = parser.parse_args()
    
    systems = list(SYSTEM_CONFIGS.keys()) if args.system == 'all' else [args.system]
    n_steps_list = [25, 50, 100] if not args.quick else [50]
    
    results = run_long_horizon_benchmark(
        systems=systems,
        models=['baseline_lstm', 'dann_la'],
        n_steps_list=n_steps_list,
        seeds=[42]
    )
    
    # 保存结果
    save_dir = 'results_longhorizon'
    os.makedirs(save_dir, exist_ok=True)
    
    with open(os.path.join(save_dir, 'long_horizon_results.json'), 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n结果已保存到 {save_dir}/long_horizon_results.json")
