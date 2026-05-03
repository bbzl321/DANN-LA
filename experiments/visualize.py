"""
DANN-LA: 高级热力图和可视化
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.config import SYSTEM_CONFIGS, MODEL_CONFIGS, TRAINING_CONFIG
from experiments.train import create_model
from data.dataset import ChaoticSystemDataset


plt.rcParams.update({
    'figure.dpi': 150,
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 10,
    'legend.fontsize': 9,
    'figure.figsize': (12, 8),
})


@torch.no_grad()
def plot_attention_heatmap(model, test_loader, device, save_path):
    """绘制交叉注意力权重热力图"""
    model.eval()
    
    # 获取一批数据
    x, y_true, _ = next(iter(test_loader))
    x = x[:4].to(device)  # 取前4个样本
    
    _, _, attn_weights = model(x)
    
    if attn_weights is None:
        print("模型没有注意力权重输出")
        return
    
    # attn_weights: (B, nhead, W, W)
    attn_weights = attn_weights.cpu()
    
    fig, axes = plt.subplots(4, 4, figsize=(16, 16))
    
    for b in range(min(4, attn_weights.shape[0])):
        for h in range(min(4, attn_weights.shape[1])):
            ax = axes[b, h]
            attn = attn_weights[b, h].numpy()
            im = ax.imshow(attn, cmap='viridis', aspect='auto')
            ax.set_xlabel('导数分支时间步 (Key)')
            ax.set_ylabel('主干分支时间步 (Query)')
            ax.set_title(f'Sample {b}, Head {h}')
            plt.colorbar(im, ax=ax, shrink=0.8)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"注意力热力图已保存: {save_path}")


def plot_loss_curves(system_name, results_dir='results/', save_dir='results/'):
    """绘制所有模型的训练/验证损失曲线"""
    model_types = list(MODEL_CONFIGS.keys())
    seeds = TRAINING_CONFIG['seeds']
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    markers = ['o', 's', '^', 'D', 'v']
    
    for idx, model_type in enumerate(model_types):
        all_val_losses = []
        
        for seed in seeds:
            history_path = os.path.join(
                results_dir, system_name, model_type,
                f'seed_{seed}', f'training_history_s{seed}.npy'
            )
            if not os.path.exists(history_path):
                continue
            
            history = np.load(history_path, allow_pickle=True).item()
            all_val_losses.append(history['val_loss'])
        
        if not all_val_losses:
            continue
        
        # 对齐到最短序列
        min_len = min(len(l) for l in all_val_losses)
        aligned = np.array([l[:min_len] for l in all_val_losses])
        mean_loss = aligned.mean(axis=0)
        std_loss = aligned.std(axis=0)
        epochs = np.arange(1, min_len + 1)
        
        model_label = model_type.replace('_', ' ').title()
        
        # 左图：验证损失
        ax = axes[0]
        ax.plot(epochs, mean_loss, label=model_label, 
                color=colors[idx % len(colors)], linewidth=2)
        ax.fill_between(epochs, mean_loss - std_loss, mean_loss + std_loss,
                        alpha=0.15, color=colors[idx % len(colors)])
        
        # 右图：对数尺度
        ax = axes[1]
        ax.semilogy(epochs, mean_loss, label=model_label,
                    color=colors[idx % len(colors)], linewidth=2)
        ax.fill_between(epochs, mean_loss - std_loss, mean_loss + std_loss,
                        alpha=0.15, color=colors[idx % len(colors)])
    
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Validation Loss (MSE)')
    axes[0].set_title(f'{system_name} - 验证损失曲线')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Validation Loss (MSE, log scale)')
    axes[1].set_title(f'{system_name} - 验证损失曲线 (对数)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, f'{system_name}_loss_curves.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"损失曲线已保存: {save_path}")


def plot_phase_portraits(system_name, model_type, seeds=None,
                         data_dir='data/', results_dir='results/', 
                         save_dir='results/', n_steps=200):
    """绘制相空间重建对比图"""
    if seeds is None:
        seeds = [TRAINING_CONFIG['seeds'][0]]
    
    sys_cfg = SYSTEM_CONFIGS[system_name]
    input_dim = sys_cfg['input_dim']
    window = sys_cfg['window']
    horizon = sys_cfg['horizon']
    
    from data.generate_data import load_system_data
    data_splits, metadata = load_system_data(system_name, data_dir)
    (_, _), (_, _), (states_test, derivs_test) = \
        data_splits['train'], data_splits['val'], data_splits['test']
    
    test_dataset = ChaoticSystemDataset(states_test, derivs_test, window, horizon)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=False)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 获取一个测试样本
    x, y_true, _ = test_dataset[0]
    x = x.unsqueeze(0).to(device)  # (1, W, dim)
    y_true = y_true.numpy()  # (H, dim)
    
    # 加载模型
    model = create_model(model_type, input_dim, horizon)
    ckpt_path = os.path.join(
        results_dir, system_name, model_type,
        f'seed_{seeds[0]}', f'best_model_s{seeds[0]}.pt'
    )
    if not os.path.exists(ckpt_path):
        print(f"⚠️ 未找到: {ckpt_path}")
        return
    
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    with torch.no_grad():
        if model_type in ['baseline_lstm', 'baseline_transformer']:
            y_pred = model(x)
        else:
            y_pred, _, _ = model(x)
    
    y_pred = y_pred.cpu().numpy()[0]  # (H, dim)
    
    if input_dim >= 3:
        # 3D 相空间
        plot_steps = min(n_steps, horizon, y_true.shape[0], y_pred.shape[0])
        fig = plt.figure(figsize=(18, 6))
        
        ax1 = fig.add_subplot(131, projection='3d')
        ax1.plot(y_true[:plot_steps, 0], y_true[:plot_steps, 1], y_true[:plot_steps, 2],
                'b-', alpha=0.7, label='True')
        ax1.plot(y_pred[:plot_steps, 0], y_pred[:plot_steps, 1], y_pred[:plot_steps, 2],
                'r--', alpha=0.7, label='Predicted')
        ax1.set_title(f'{model_type} - 3D 相空间')
        ax1.legend()
        
        ax2 = fig.add_subplot(132)
        ax2.plot(y_true[:plot_steps, 0], y_true[:plot_steps, 2],
                'b-', alpha=0.5, label='True', linewidth=1)
        ax2.plot(y_pred[:plot_steps, 0], y_pred[:plot_steps, 2],
                'r--', alpha=0.5, label='Predicted', linewidth=1)
        ax2.set_xlabel('x')
        ax2.set_ylabel('z')
        ax2.set_title('x-z 投影')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        ax3 = fig.add_subplot(133)
        time_axis = np.arange(plot_steps) * 0.02
        ax3.plot(time_axis, y_true[:n_steps, 0], 'b-', alpha=0.7, label='True x(t)')
        ax3.plot(time_axis, y_pred[:n_steps, 0], 'r--', alpha=0.7, label='Predicted x(t)')
        ax3.set_xlabel('Time (s)')
        ax3.set_ylabel('x')
        ax3.set_title('x(t) 时间序列')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(save_dir, f'{system_name}_{model_type}_phase.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"相空间图已保存: {save_path}")
    else:
        # 1D 时间序列
        plot_steps = min(n_steps, horizon, y_true.shape[0], y_pred.shape[0])
        fig, ax = plt.subplots(figsize=(12, 4))
        time_axis = np.arange(plot_steps) * 0.02
        ax.plot(time_axis, y_true[:plot_steps, 0], 'b-', alpha=0.7, label='True')
        ax.plot(time_axis, y_pred[:plot_steps, 0], 'r--', alpha=0.7, label='Predicted')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Value')
        ax.set_title(f'{system_name} - {model_type} 时间序列预测')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        save_path = os.path.join(save_dir, f'{system_name}_{model_type}_timeseries.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"时间序列图已保存: {save_path}")


def plot_multi_system_rmse(all_system_results, save_dir='results/'):
    """绘制多系统 RMSE 对比（用 Lyapunov 时间归一化）"""
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    line_styles = ['-', '--', '-.', ':']
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    for idx, (system_name, model_results) in enumerate(all_system_results.items()):
        if idx >= 6:
            break
        ax = axes[idx]
        
        for midx, (model_type, metrics) in enumerate(model_results.items()):
            if metrics is None:
                continue
            
            rmse = np.array(metrics['rmse_per_step'])
            lyapunov_time = SYSTEM_CONFIGS[system_name]['lyapunov_time']
            steps_lyapunov = np.arange(len(rmse)) * 0.02 / lyapunov_time
            
            ax.plot(steps_lyapunov, rmse,
                   label=model_type.replace('_', ' ').title(),
                   color=colors[midx % len(colors)],
                   linestyle=line_styles[midx % len(line_styles)],
                   linewidth=2)
        
        ax.axhline(y=1.0, color='red', linestyle='--', 
                   label='Threshold', alpha=0.7)
        ax.set_xlabel('Lyapunov Times')
        ax.set_ylabel('RMSE')
        ax.set_title(f'{system_name}')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'multi_system_rmse.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"多系统 RMSE 对比已保存: {save_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='DANN-LA 可视化')
    parser.add_argument('--system', type=str, default='lorenz')
    parser.add_argument('--data_dir', type=str, default='data/')
    parser.add_argument('--results_dir', type=str, default='results/')
    parser.add_argument('--plot_all', action='store_true', help='绘制所有图表')
    
    args = parser.parse_args()
    
    if args.plot_all:
        systems = list(SYSTEM_CONFIGS.keys())
        for system_name in systems:
            print(f"\n绘制 {system_name}...")
            plot_loss_curves(system_name, args.results_dir, args.results_dir)
            
            for model_type in MODEL_CONFIGS.keys():
                try:
                    plot_phase_portraits(system_name, model_type, seeds=[42],
                                       data_dir=args.data_dir, results_dir=args.results_dir, 
                                       save_dir=args.results_dir)
                except Exception as e:
                    print(f"  ⚠️ {model_type} 绘图失败: {e}")
    else:
        plot_loss_curves(args.system, args.results_dir, args.results_dir)
        for model_type in MODEL_CONFIGS.keys():
            try:
                plot_phase_portraits(args.system, model_type, seeds=[42],
                                   data_dir=args.data_dir, results_dir=args.results_dir, 
                                   save_dir=args.results_dir)
            except Exception as e:
                print(f"  ⚠️ {model_type} 绘图失败: {e}")
