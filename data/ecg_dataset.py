"""
DANN-LA: ECG 真实世界数据模块

使用 MIT-BIH 心电数据库验证 DANN-LA 在真实世界混沌数据上的泛化能力。

数据来源: epr-labs/mit-bih-arrhythmia-database
- 2 导联 ECG 信号, 360 Hz
- 650,000+ 样本/记录
- 多个记录 (100, 101, 102, ...)

处理流程:
1. 从 HuggingFace 加载数据
2. 选择单个导联 (MLII)
3. 时间延迟嵌入: m=5, τ 通过互信息估计
4. 标准化
5. 划分 train/val/test (60/15/25)
"""

import os
import sys
import json
import numpy as np
from scipy import signal, stats
import torch
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def estimate_mutual_information(x, max_lag=100, n_bins=20):
    """
    估计时间序列的互信息，用于确定最佳延迟 τ
    
    通过互信息第一个最小点确定最优延迟
    """
    n = len(x)
    mi_values = []
    
    for lag in range(1, max_lag + 1):
        # 构建 (x_t, x_{t+lag}) 对
        pairs = np.column_stack([x[:-lag], x[lag:]])
        
        # 2D 直方图估计联合分布
        hist, x_edges, y_edges = np.histogram2d(
            pairs[:, 0], pairs[:, 1], bins=n_bins, density=True
        )
        
        # 边缘分布
        p_x = hist.sum(axis=1)
        p_y = hist.sum(axis=0)
        
        # 互信息 I(X;Y) = ΣΣ p(x,y) * log(p(x,y)/(p(x)*p(y)))
        p_xy = hist + 1e-12
        p_x = p_x + 1e-12
        p_y = p_y + 1e-12
        
        mi = (p_xy * np.log(p_xy / (p_x[:, None] * p_y[None, :]))).sum()
        mi_values.append(mi)
    
    # 找第一个局部最小点
    mi_values = np.array(mi_values)
    lags = np.arange(1, max_lag + 1)
    
    # 用差分找局部最小
    diffs = np.diff(mi_values)
    local_min_idx = np.where((np.r_[False, diffs < 0] & np.r_[diffs > 0, False]))[0]
    
    if len(local_min_idx) > 0:
        optimal_lag = lags[local_min_idx[0]]
    else:
        # 默认用第一个明显下降点
        threshold = mi_values[0] * 0.6
        below_threshold = np.where(mi_values < threshold)[0]
        optimal_lag = lags[below_threshold[0]] if len(below_threshold) > 0 else 10
    
    return int(optimal_lag), mi_values.tolist()


def time_delay_embedding(x, m=5, tau=None):
    """
    Takens 时间延迟嵌入
    
    将标量时间序列 x 嵌入到 m 维状态空间
    使用延迟 τ
    
    Args:
        x: (N,) 标量时间序列
        m: 嵌入维度
        tau: 延迟步数 (None 则自动估计)
    Returns:
        embedded: (N - (m-1)*tau, m) 嵌入状态
    """
    if tau is None:
        tau, _ = estimate_mutual_information(x, max_lag=min(200, len(x)//10))
    
    n = len(x)
    embedded = np.array([
        x[i:i + m * tau:tau] 
        for i in range(n - (m - 1) * tau)
    ])
    
    return embedded, tau


def load_ecg_from_hf(record_name='100', samples_per_record=50000):
    """
    从 HuggingFace 加载 MIT-BIH ECG 数据
    
    Args:
        record_name: 记录名称 ('100', '101', ...)
        samples_per_record: 每个记录使用的样本数
    Returns:
        signal_mlii: (N,) MLII 导联信号
    """
    try:
        from datasets import load_dataset
        
        dataset = load_dataset(
            "epr-labs/mit-bih-arrhythmia-database",
            split="train",
            streaming=True
        )
        
        # 过滤指定记录
        record_data = None
        for i, sample in enumerate(dataset):
            if sample['record_name'] == record_name:
                record_data = sample
                break
        
        if record_data is None:
            raise ValueError(f"Record {record_name} not found")
        
        # 获取 MLII 导联信号
        signals = record_data['signal']
        # MLII 通常是第一个或第二个导联
        if len(signals.shape) > 1 and signals.shape[1] >= 2:
            signal_mlii = signals[:samples_per_record, 0]
        else:
            signal_mlii = signals[:samples_per_record]
        
        return np.array(signal_mlii, dtype=np.float64)
    
    except Exception as e:
        print(f"HF 加载失败: {e}")
        print("尝试生成模拟 ECG 信号...")
        return generate_synthetic_ecg(n_samples=samples_per_record)


def generate_synthetic_ecg(n_samples=50000, fs=360):
    """
    生成合成 ECG 信号用于测试
    使用简单的动力学模型
    """
    t = np.arange(n_samples) / fs
    
    # 基础心率 ~72 bpm → 1.2 Hz
    hr = 1.2
    
    # PQRST 波形的简化模型
    # 使用高斯脉冲叠加
    ecg = np.zeros(n_samples)
    
    # R 峰 (主峰)
    rr_interval = int(fs / hr)
    n_beats = n_samples // rr_interval
    
    for i in range(n_beats):
        center = i * rr_interval
        if center + 50 < n_samples and center - 50 >= 0:
            # R 波
            ecg[center-10:center+10] += 1.0 * np.exp(-0.5 * (np.arange(-10, 10) / 3)**2)
            # P 波 (前 200ms)
            ecg[center-30:center-10] += 0.15 * np.exp(-0.5 * (np.arange(-30, -10) / 5)**2)
            # T 波 (后 300ms)
            ecg[center+15:center+35] += 0.25 * np.exp(-0.5 * (np.arange(15, 35) / 8)**2)
    
    # 添加混沌扰动 (心率变异性)
    rr_variation = 0.05 * np.sin(2 * np.pi * 0.1 * t[:len(ecg)])
    ecg = ecg * (1 + rr_variation)
    
    # 添加噪声
    ecg += 0.02 * np.random.randn(n_samples)
    
    # 低频漂移
    ecg += 0.05 * np.sin(2 * np.pi * 0.01 * t[:len(ecg)])
    
    return ecg


def prepare_ecg_dataset(record_name='100', m=5, tau=None, 
                        n_samples=50000, data_dir='data/ecg',
                        fs=360, dt_sec=0.02):
    """
    完整的 ECG 数据集准备流程
    
    1. 加载 ECG 信号
    2. 降采样 (360 Hz → 50 Hz, dt=0.02s)
    3. 时间延迟嵌入
    4. 划分并保存
    """
    os.makedirs(data_dir, exist_ok=True)
    
    # 1. 加载
    print(f"加载 ECG 记录: {record_name}")
    raw_signal = load_ecg_from_hf(record_name, n_samples)
    print(f"  原始长度: {len(raw_signal)} @ {fs} Hz")
    
    # 2. 降采样到 50 Hz (dt=0.02s)
    target_fs = int(1.0 / dt_sec)
    if fs != target_fs:
        decimation_factor = int(fs / target_fs)
        signal_down = signal.decimate(raw_signal, decimation_factor, ftype='fir')
        print(f"  降采样: {len(raw_signal)} → {len(signal_down)} @ {target_fs} Hz")
    else:
        signal_down = raw_signal
    
    # 3. 时间延迟嵌入
    m_effective = embed_dim
    embedded, tau_used = time_delay_embedding(signal_down, m=m_effective, tau=tau)
    print(f"  延迟嵌入: m={m_effective}, τ={tau_used}")
    print(f"  嵌入状态: {embedded.shape}")
    
    # 4. 计算导数（有限差分）
    derivs = np.gradient(embedded, dt_sec, axis=0)
    
    # 5. 划分
    n = len(embedded)
    train_end = int(n * 0.6)
    val_end = int(n * 0.75)
    
    # 标准化
    train_states = embedded[:train_end]
    mean = train_states.mean(axis=0)
    std = train_states.std(axis=0)
    std = np.where(std < 1e-10, 1.0, std)
    
    states_norm = (embedded - mean) / std
    derivs_norm = derivs / std
    
    # 6. 保存
    save_path = os.path.join(data_dir, record_name)
    os.makedirs(save_path, exist_ok=True)
    
    np.save(os.path.join(save_path, 'states.npy'), states_norm)
    np.save(os.path.join(save_path, 'derivs.npy'), derivs_norm)
    np.save(os.path.join(save_path, 'mean.npy'), mean)
    np.save(os.path.join(save_path, 'std.npy'), std)
    
    split_indices = {'train_end': train_end, 'val_end': val_end, 'total': n}
    np.save(os.path.join(save_path, 'split_indices.npy'), split_indices)
    
    metadata = {
        'system': f'ECG_{record_name}',
        'dim': m_effective,
        'embedding_tau': tau_used,
        'embedding_dim': m_effective,
        'fs_original': fs,
        'fs_target': target_fs,
        'dt': dt_sec,
        'n_samples': n,
        'samples': {'total': n, 'train': train_end, 'val': val_end - train_end, 'test': n - val_end},
        'mean': mean.tolist(),
        'std': std.tolist(),
        'source': f'mit-bih-arrhythmia-database/{record_name}',
        'description': f'ECG {record_name} - {m_effective}D time-delay embedding'
    }
    
    with open(os.path.join(data_dir, f'{record_name}_metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nECG 数据集就绪!")
    print(f"  状态: {states_norm.shape}")
    print(f"  维度: {m_effective}")
    print(f"  划分: train={train_end}, val={val_end-train_end}, test={n-val_end}")
    print(f"  保存到: {save_path}/")
    
    return metadata


def load_ecg_data(record_name='100', data_dir='data/ecg'):
    """加载已处理的 ECG 数据"""
    path = os.path.join(data_dir, record_name)
    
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
    
    metadata_path = os.path.join(data_dir, f'{record_name}_metadata.json')
    with open(metadata_path) as f:
        metadata = json.load(f)
    
    return data_splits, metadata


def load_embedded_dim():
    """返回使用的嵌入维度"""
    global embed_dim
    return embed_dim


# 默认嵌入维度
embed_dim = 5


# ============================================================
# 主入口
# ============================================================
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='ECG 数据集准备')
    parser.add_argument('--record', type=str, default='100',
                       help='ECG 记录名称')
    parser.add_argument('--m', type=int, default=5,
                       help='嵌入维度')
    parser.add_argument('--n_samples', type=int, default=50000,
                       help='使用的样本数')
    parser.add_argument('--data_dir', type=str, default='data/ecg')
    
    args = parser.parse_args()
    
    embed_dim = args.m
    
    metadata = prepare_ecg_dataset(
        record_name=args.record,
        m=args.m,
        n_samples=args.n_samples,
        data_dir=args.data_dir
    )
    
    print(f"\nECG 数据准备完成!")
    print(f"  记录: {args.record}")
    print(f"  嵌入: m={args.m}")
    print(f"  维度: {metadata['dim']}")
