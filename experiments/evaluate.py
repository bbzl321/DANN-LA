"""
DANN-LA: 评估模块

包含所有评估指标：sMAPE, RMSE(k), VPT, Spearman ρ, D_stsp, D_H
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import create_dataloaders, ChaoticSystemDataset
from experiments.config import SYSTEM_CONFIGS, MODEL_CONFIGS, TRAINING_CONFIG
from experiments.train import create_model, count_params


# ============================================================
# 评估指标
# ============================================================

@torch.no_grad()
def compute_predictions(model, loader, model_type, device):
    """计算所有测试样本的预测值和真实值"""
    model.eval()
    all_y_pred = []
    all_y_true = []
    all_attn_weights = []
    
    for x, y_true, _ in loader:
        x = x.to(device)
        y_true = y_true.to(device)
        
        if model_type in ['baseline_lstm', 'baseline_transformer']:
            y_pred = model(x)
        else:
            y_pred, _, attn_w = model(x)
            if attn_w is not None:
                all_attn_weights.append(attn_w.cpu())
        
        all_y_pred.append(y_pred.cpu())
        all_y_true.append(y_true.cpu())
    
    y_pred = torch.cat(all_y_pred, dim=0)  # (N, H, dim)
    y_true = torch.cat(all_y_true, dim=0)  # (N, H, dim)
    
    attn_weights = torch.cat(all_attn_weights, dim=0) if all_attn_weights else None
    
    return y_pred, y_true, attn_weights


def compute_smape(y_pred, y_true, eps=1e-8):
    """对称平均绝对百分比误差 (sMAPE)
    
    sMAPE = 200/H * Σ|y_pred - y_true| / (|y_pred| + |y_true|)
    范围 [0, 200], 越小越好
    """
    denominator = torch.abs(y_pred) + torch.abs(y_true) + eps
    smape = 200.0 * torch.mean(torch.abs(y_pred - y_true) / denominator)
    return smape.item()


def compute_rmse_per_step(y_pred, y_true):
    """每步的 RMSE
    
    Returns: (H,) 每步 RMSE
    """
    mse = ((y_pred - y_true) ** 2).mean(dim=(0, 2))  # (H,)
    rmse = mse.sqrt()
    return rmse


def compute_vpt(y_pred, y_true, threshold=1.0):
    """有效预测时间 (Valid Prediction Time)
    
    连续 RMSE < threshold 的步数
    阈值通常设为 1.0（标准化后的标准差）
    """
    rmse_per_step = compute_rmse_per_step(y_pred, y_true)
    valid = rmse_per_step < threshold
    # 找到第一个越界的步
    vpt = valid.sum().item()
    return vpt, rmse_per_step


def compute_spearman(y_pred, y_true):
    """Spearman 秩相关系数
    
    衡量预测与真实值的序关系
    范围 [-1, 1], 越大越好
    """
    from scipy.stats import spearmanr
    
    N, H, D = y_pred.shape
    rho_list = []
    
    for h in range(H):
        for d in range(D):
            rho, _ = spearmanr(
                y_pred[:, h, d].numpy(),
                y_true[:, h, d].numpy()
            )
            rho_list.append(rho)
    
    return float(np.nanmean(rho_list))


def compute_nrmse(y_pred, y_true):
    """归一化 RMSE
    
    NRMSE = RMSE / std(y_true)
    """
    std = y_true.std(dim=(0, 2), keepdim=True)
    nrmse = torch.sqrt(((y_pred - y_true) ** 2).mean()) / std.mean()
    return nrmse.item()


@torch.no_grad()
def compute_d_stsp(y_pred, y_true, n_bins=50):
    """吸引子几何 KL 散度 (D_stsp)
    
    衡量预测轨迹在状态空间的分布与真实轨迹的差异
    使用直方图估计
    """
    N, H, D = y_pred.shape
    
    # 展平所有时间步
    pred_flat = y_pred.reshape(-1, D).numpy()
    true_flat = y_true.reshape(-1, D).numpy()
    
    kl_divs = []
    
    for d in range(D):
        # 计算直方图
        min_val = min(pred_flat[:, d].min(), true_flat[:, d].min())
        max_val = max(pred_flat[:, d].max(), true_flat[:, d].max())
        bins = np.linspace(min_val, max_val, n_bins)
        
        p_pred, _ = np.histogram(pred_flat[:, d], bins=bins, density=True)
        p_true, _ = np.histogram(true_flat[:, d], bins=bins, density=True)
        
        # 加小值避免除零
        p_pred = p_pred + 1e-10
        p_true = p_true + 1e-10
        p_pred /= p_pred.sum()
        p_true /= p_true.sum()
        
        # KL(P_true || P_pred)
        kl = (p_true * np.log(p_true / p_pred)).sum()
        kl_divs.append(kl)
    
    return float(np.mean(kl_divs))


@torch.no_grad()
def compute_d_h(y_pred, y_true, dt=0.02):
    """时间动力学 Hellinger 距离 (D_H)
    
    衡量预测和真实轨迹在频域（功率谱）上的差异
    """
    N, H, D = y_pred.shape
    
    hellinger_list = []
    
    for d in range(D):
        # 计算功率谱（使用每个样本前向）
        pred_psd_list = []
        true_psd_list = []
        
        for i in range(min(N, 100)):  # 限制样本数
            pred_psd = np.abs(np.fft.rfft(y_pred[i, :, d].numpy())) ** 2
            true_psd = np.abs(np.fft.rfft(y_true[i, :, d].numpy())) ** 2
            
            pred_psd_list.append(pred_psd)
            true_psd_list.append(true_psd)
        
        pred_mean = np.mean(pred_psd_list, axis=0)
        true_mean = np.mean(true_psd_list, axis=0)
        
        # 归一化
        pred_mean = pred_mean / (pred_mean.sum() + 1e-10)
        true_mean = true_mean / (true_mean.sum() + 1e-10)
        
        # Hellinger 距离: sqrt(1 - Σ√(p*q))
        bc = np.sqrt(pred_mean * true_mean).sum()
        hellinger = np.sqrt(1 - bc)
        hellinger_list.append(hellinger)
    
    return float(np.mean(hellinger_list))


@torch.no_grad()
def evaluate_model(model, model_type, test_loader, device, 
                   dt=0.02, vpt_threshold=1.0, lyapunov_time=1.0):
    """对模型进行全面评估"""
    
    y_pred, y_true, attn_weights = compute_predictions(model, test_loader, model_type, device)
    
    # 主要指标
    smape = compute_smape(y_pred, y_true)
    rmse_per_step = compute_rmse_per_step(y_pred, y_true)
    vpt_steps, _ = compute_vpt(y_pred, y_true, vpt_threshold)
    vpt_lyapunov = vpt_steps * dt / lyapunov_time  # Lyapunov 时间归一化
    spearman = compute_spearman(y_pred, y_true)
    nrmse = compute_nrmse(y_pred, y_true)
    
    # 高级指标（计算稍慢）
    d_stsp = compute_d_stsp(y_pred, y_true)
    d_h = compute_d_h(y_pred, y_true, dt)
    
    # 每步 RMSE 的 Lyapunov 时间对齐
    steps = np.arange(len(rmse_per_step)) * dt
    steps_lyapunov = steps / lyapunov_time
    
    return {
        'smape': smape,
        'nrmse': nrmse,
        'vpt_steps': int(vpt_steps),
        'vpt_lyapunov': vpt_lyapunov,
        'spearman': spearman,
        'd_stsp': d_stsp,
        'd_h': d_h,
        'rmse_per_step': rmse_per_step.numpy().tolist(),
        'steps': steps.tolist(),
        'steps_lyapunov': steps_lyapunov.tolist(),
    }


def evaluate_system_seeds(system_name, model_type, seeds=None, 
                          data_dir='data/', results_dir='results/'):
    """评估指定系统+模型的全部种子的指标"""
    if seeds is None:
        seeds = TRAINING_CONFIG['seeds']
    
    sys_cfg = SYSTEM_CONFIGS[system_name]
    input_dim = sys_cfg['input_dim']
    window = sys_cfg['window']
    horizon = sys_cfg['horizon']
    lyapunov_time = sys_cfg['lyapunov_time']
    dt = 0.02
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载测试数据
    from data.generate_data import load_system_data
    data_splits, metadata = load_system_data(system_name, data_dir)
    (_, _), (_, _), (states_test, derivs_test) = \
        data_splits['train'], data_splits['val'], data_splits['test']
    
    test_dataset = ChaoticSystemDataset(states_test, derivs_test, window, horizon)
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=128, shuffle=False
    )
    
    all_metrics = []
    
    for seed in seeds:
        model = create_model(model_type, input_dim, horizon)
        
        ckpt_path = os.path.join(
            results_dir, system_name, model_type, f'seed_{seed}',
            f'best_model_s{seed}.pt'
        )
        
        if not os.path.exists(ckpt_path):
            print(f"  ⚠️ 未找到 checkpoint: {ckpt_path}")
            continue
        
        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        
        metrics = evaluate_model(
            model, model_type, test_loader, device,
            dt=dt, vpt_threshold=EVAL_CONFIG['vpt_threshold'],
            lyapunov_time=lyapunov_time
        )
        metrics['seed'] = seed
        all_metrics.append(metrics)
    
    if not all_metrics:
        return None
    
    # 汇总统计
    summary = {}
    for key in ['smape', 'nrmse', 'vpt_steps', 'vpt_lyapunov', 'spearman', 'd_stsp', 'd_h']:
        values = [m[key] for m in all_metrics]
        summary[key] = {
            'mean': float(np.mean(values)),
            'std': float(np.std(values)),
            'values': values,
        }
    
    summary['system'] = system_name
    summary['model_type'] = model_type
    summary['seeds'] = seeds
    summary['rmse_per_step'] = all_metrics[0]['rmse_per_step']  # 第一个种子的逐步 RMSE
    
    return summary


# ============================================================
# 统计检验
# ============================================================

def statistical_test(proposed_results, baseline_results, metric='vpt_lyapunov'):
    """配对 t 检验，比较提出模型与基线"""
    from scipy import stats
    
    proposed_values = proposed_results[metric]['values']
    baseline_values = baseline_results[metric]['values']
    
    t_stat, p_value = stats.ttest_rel(proposed_values, baseline_values)
    
    mean_proposed = np.mean(proposed_values)
    mean_baseline = np.mean(baseline_values)
    improvement = (mean_proposed - mean_baseline) / abs(mean_baseline) * 100
    
    return {
        'metric': metric,
        'proposed_mean_std': f"{mean_proposed:.4f} ± {np.std(proposed_values):.4f}",
        'baseline_mean_std': f"{mean_baseline:.4f} ± {np.std(baseline_values):.4f}",
        'improvement_pct': improvement,
        't_statistic': float(t_stat),
        'p_value': float(p_value),
        'significant': bool(p_value < 0.05),
    }


# ============================================================
# 可视化
# ============================================================

def plot_rmse_curves(all_results, system_name, save_dir='results/'):
    """绘制所有模型的逐步 RMSE 曲线"""
    import matplotlib.pyplot as plt
    plt.rcParams['figure.dpi'] = 150
    
    plt.figure(figsize=(10, 6))
    
    for model_type, metrics in all_results.items():
        if metrics is None:
            continue
        rmse = np.array(metrics['rmse_per_step'])
        steps = np.arange(len(rmse)) * 0.02
        mean_val = metrics['smape']['mean']  # 近似用
        plt.plot(steps, rmse, label=f"{model_type}", linewidth=2)
    
    plt.axhline(y=EVAL_CONFIG['vpt_threshold'], color='red', 
                linestyle='--', label=f'VPT 阈值 ({EVAL_CONFIG["vpt_threshold"]})', 
                alpha=0.7)
    plt.xlabel('预测时间 (秒)')
    plt.ylabel('RMSE')
    plt.title(f'{system_name} - 逐步预测误差对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f'{system_name}_rmse_comparison.png'), 
                dpi=150, bbox_inches='tight')
    plt.close()


def plot_results_table(all_system_results, save_dir='results/'):
    """生成结果汇总表格"""
    import pandas as pd
    
    rows = []
    for system_name, model_results in all_system_results.items():
        for model_type, metrics in model_results.items():
            if metrics is None:
                continue
            rows.append({
                'System': system_name,
                'Model': model_type,
                'sMAPE': f"{metrics['smape']['mean']:.4f}±{metrics['smape']['std']:.4f}",
                'VPT_Lyapunov': f"{metrics['vpt_lyapunov']['mean']:.2f}±{metrics['vpt_lyapunov']['std']:.2f}",
                'Spearman': f"{metrics['spearman']['mean']:.4f}±{metrics['spearman']['std']:.4f}",
                'D_stsp': f"{metrics['d_stsp']['mean']:.4f}±{metrics['d_stsp']['std']:.4f}",
            })
    
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(save_dir, 'results_summary.csv'), index=False)
    
    # 打印
    print("\n" + "="*100)
    print("结果汇总表")
    print("="*100)
    print(df.to_string(index=False))
    print("="*100)
    
    return df


# ============================================================
# 主入口
# ============================================================

if __name__ == '__main__':
    from experiments.config import EVAL_CONFIG
    
    parser = argparse.ArgumentParser(description='DANN-LA 评估')
    parser.add_argument('--system', type=str, default='lorenz',
                       choices=list(SYSTEM_CONFIGS.keys()) + ['all'])
    parser.add_argument('--data_dir', type=str, default='data/')
    parser.add_argument('--results_dir', type=str, default='results/')
    parser.add_argument('--plot', action='store_true', help='生成可视化')
    parser.add_argument('--stat_test', action='store_true', help='执行统计检验')
    
    args = parser.parse_args()
    
    systems = list(SYSTEM_CONFIGS.keys()) if args.system == 'all' else [args.system]
    model_types = list(MODEL_CONFIGS.keys())
    
    all_system_results = {}
    
    for system_name in systems:
        print(f"\n{'='*60}")
        print(f"评估系统: {system_name}")
        print(f"{'='*60}")
        
        system_results = {}
        
        for model_type in model_types:
            print(f"\n  模型: {model_type}")
            metrics = evaluate_system_seeds(
                system_name, model_type,
                data_dir=args.data_dir, results_dir=args.results_dir
            )
            
            if metrics:
                system_results[model_type] = metrics
                print(f"    sMAPE={metrics['smape']['mean']:.4f}±{metrics['smape']['std']:.4f}")
                print(f"    VPT(Lya)={metrics['vpt_lyapunov']['mean']:.2f}±{metrics['vpt_lyapunov']['std']:.2f}")
                print(f"    Spearman={metrics['spearman']['mean']:.4f}±{metrics['spearman']['std']:.4f}")
        
        all_system_results[system_name] = system_results
        
        # 统计检验
        if args.stat_test and 'dann_la' in system_results and 'baseline_lstm' in system_results:
            print(f"\n  --- 统计检验 (DANN-LA vs LSTM) ---")
            test_result = statistical_test(
                system_results['dann_la'], system_results['baseline_lstm']
            )
            for k, v in test_result.items():
                print(f"    {k}: {v}")
        
        # 绘图
        if args.plot:
            plot_rmse_curves(system_results, system_name, args.results_dir)
    
    # 汇总表
    plot_results_table(all_system_results, args.results_dir)
