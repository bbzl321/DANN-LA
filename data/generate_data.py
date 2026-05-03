"""
DANN-LA: 多混沌系统数据生成器

生成5个混沌动力系统的训练/验证/测试数据：
1. Lorenz-63 (3D)
2. Rössler (3D)
3. Chen (3D)
4. Lorenz-96 (20D)
5. Mackey-Glass (时滞系统)

所有系统统一输出格式:
    states: (N, dim) 时间序列数据
    derivs: (N, dim) 解析导数标签 (Mackey-Glass 用有限差分)
    metadata: 系统参数、Lyapunov 时间等
"""

import numpy as np
from scipy.integrate import solve_ivp
import os
import json

# ============================================================
# Lorenz-63 系统
# ============================================================
def lorenz_63(t, state, sigma=10.0, rho=28.0, beta=8.0/3.0):
    x, y, z = state
    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    return [dx, dy, dz]

def generate_lorenz(T=200.0, T_trans=20.0, dt_sim=0.01, dt=0.02,
                    sigma=10.0, rho=28.0, beta=8.0/3.0, seed=42):
    """生成 Lorenz-63 数据
    
    Args:
        T: 总仿真时间
        T_trans: 丢弃的瞬态时间
        dt_sim: 积分步长
        dt: 采样间隔
    Returns:
        states: (N, 3) 状态序列
        derivs: (N, 3) 解析导数
        lyapunov_time: Lyapunov 时间 ≈ 1/0.9056
    """
    np.random.seed(seed)
    
    def lorenz(t, state):
        x, y, z = state
        dx = sigma * (y - x)
        dy = x * (rho - z) - y
        dz = x * y - beta * z
        return [dx, dy, dz]
    
    # 数值积分
    sol = solve_ivp(
        lorenz, [0, T], [1.0, 1.0, 1.0],
        method='RK45', max_step=dt_sim, dense_output=True
    )
    
    # 采样（丢弃瞬态）
    t_eval = np.arange(T_trans, T, dt)
    states = sol.sol(t_eval).T  # (N, 3)
    
    # 解析导数
    derivs = np.array([lorenz(0, s) for s in states])
    
    # Lyapunov 时间：最大 Lyapunov 指数的倒数
    # Lorenz 标准参数下 λ ≈ 0.9056
    lyapunov_exponent = 0.9056
    lyapunov_time = 1.0 / lyapunov_exponent
    
    return states, derivs, {
        'system': 'Lorenz-63',
        'dim': 3,
        'sigma': sigma,
        'rho': rho,
        'beta': beta,
        'dt': dt,
        'n_samples': len(states),
        'lyapunov_exponent': lyapunov_exponent,
        'lyapunov_time': lyapunov_time,
        'dt_sim': dt_sim,
        'T': T,
        'T_trans': T_trans
    }


# ============================================================
# Rössler 系统
# ============================================================
def generate_rossler(T=300.0, T_trans=30.0, dt_sim=0.01, dt=0.02,
                     a=0.2, b=0.2, c=5.7, seed=42):
    """生成 Rössler 数据
    
    标准混沌参数: a=0.2, b=0.2, c=5.7
    Lyapunov 指数 ≈ 0.0714 → Lyapunov 时间 ≈ 14.0
    """
    np.random.seed(seed)
    
    def rossler(t, state):
        x, y, z = state
        dx = -y - z
        dy = x + a * y
        dz = b + z * (x - c)
        return [dx, dy, dz]
    
    sol = solve_ivp(
        rossler, [0, T], [0.1, 0.1, 0.1],
        method='RK45', max_step=dt_sim, dense_output=True
    )
    
    t_eval = np.arange(T_trans, T, dt)
    states = sol.sol(t_eval).T
    derivs = np.array([rossler(0, s) for s in states])
    
    lyapunov_exponent = 0.0714
    lyapunov_time = 1.0 / lyapunov_exponent
    
    return states, derivs, {
        'system': 'Rossler',
        'dim': 3,
        'a': a, 'b': b, 'c': c,
        'dt': dt,
        'n_samples': len(states),
        'lyapunov_exponent': lyapunov_exponent,
        'lyapunov_time': lyapunov_time,
        'dt_sim': dt_sim, 'T': T, 'T_trans': T_trans
    }


# ============================================================
# Chen 系统
# ============================================================
def generate_chen(T=200.0, T_trans=20.0, dt_sim=0.01, dt=0.02,
                  a=35.0, b=3.0, c=28.0, seed=42):
    """生成 Chen 系统数据
    
    标准混沌参数: a=35, b=3, c=28
    Lyapunov 指数 ≈ 1.064 → Lyapunov 时间 ≈ 0.94
    """
    np.random.seed(seed)
    
    def chen(t, state):
        x, y, z = state
        dx = a * (y - x)
        dy = (c - a) * x - x * z + c * y
        dz = x * y - b * z
        return [dx, dy, dz]
    
    sol = solve_ivp(
        chen, [0, T], [0.1, 0.1, 0.1],
        method='RK45', max_step=dt_sim, dense_output=True
    )
    
    t_eval = np.arange(T_trans, T, dt)
    states = sol.sol(t_eval).T
    derivs = np.array([chen(0, s) for s in states])
    
    lyapunov_exponent = 1.064
    lyapunov_time = 1.0 / lyapunov_exponent
    
    return states, derivs, {
        'system': 'Chen',
        'dim': 3,
        'a': a, 'b': b, 'c': c,
        'dt': dt,
        'n_samples': len(states),
        'lyapunov_exponent': lyapunov_exponent,
        'lyapunov_time': lyapunov_time,
        'dt_sim': dt_sim, 'T': T, 'T_trans': T_trans
    }


# ============================================================
# Lorenz-96 系统 (高维)
# ============================================================
def generate_lorenz96(T=50.0, T_trans=10.0, dt_sim=0.005, dt=0.02,
                      K=20, F=8.0, seed=42):
    """生成 Lorenz-96 数据（高维混沌系统）
    
    参数:
        K: 维度（变量数）
        F: 外力项（F=8 时充分混沌）
    Lyapunov 指数 ≈ 1.67 → Lyapunov 时间 ≈ 0.6
    """
    np.random.seed(seed)
    
    def lorenz96(t, state):
        x = state
        dx = np.zeros_like(x)
        # 边界周期条件
        dx[0] = (x[1] - x[K-2]) * x[K-1] - x[0] + F
        dx[1] = (x[2] - x[K-1]) * x[0] - x[1] + F
        for i in range(2, K-1):
            dx[i] = (x[i+1] - x[i-2]) * x[i-1] - x[i] + F
        dx[K-1] = (x[0] - x[K-3]) * x[K-2] - x[K-1] + F
        return dx.tolist()
    
    # 初始条件：小幅扰动
    x0 = F * np.ones(K)
    x0[0] += 0.01
    
    sol = solve_ivp(
        lorenz96, [0, T], x0,
        method='RK45', max_step=dt_sim, dense_output=True
    )
    
    t_eval = np.arange(T_trans, T, dt)
    states = sol.sol(t_eval).T  # (N, K)
    derivs = np.array([lorenz96(0, s) for s in states])
    
    lyapunov_exponent = 1.67
    lyapunov_time = 1.0 / lyapunov_exponent
    
    return states, derivs, {
        'system': 'Lorenz96',
        'dim': K,
        'F': F,
        'dt': dt,
        'n_samples': len(states),
        'lyapunov_exponent': lyapunov_exponent,
        'lyapunov_time': lyapunov_time,
        'dt_sim': dt_sim, 'T': T, 'T_trans': T_trans
    }


# ============================================================
# Mackey-Glass 系统 (时滞系统)
# ============================================================
def generate_mackey_glass(T=2500.0, T_trans=500.0, dt=1.0,
                          beta=0.2, gamma=0.1, tau=17.0, n=10.0,
                          seed=42):
    """生成 Mackey-Glass 时滞系统数据（四阶龙格-库塔法）
    
    标准混沌参数: beta=0.2, gamma=0.1, tau=17, n=10
    Lyapunov 指数 ≈ 0.006 → Lyapunov 时间 ≈ 167
    """
    np.random.seed(seed)
    
    history_len = int(tau / dt) + 1
    
    # 初始化历史
    history = np.zeros(history_len)
    history[0] = 1.2
    
    n_steps = int(T / dt)
    states_list = [history[0]]
    
    for i in range(1, n_steps):
        current_t = i * dt
        
        if i < history_len:
            x_tau = history[0] if i < int(tau/dt) else history[i - int(tau/dt)]
        else:
            x_tau = states_list[i - int(tau/dt)]
        
        x_current = states_list[-1]
        
        # RK4 积分
        def f(x, x_t):
            return beta * x_t / (1 + x_t**n) - gamma * x
        
        k1 = f(x_current, x_tau)
        k2 = f(x_current + 0.5 * dt * k1, x_tau)
        k3 = f(x_current + 0.5 * dt * k2, x_tau)
        k4 = f(x_current + dt * k3, x_tau)
        
        x_next = x_current + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        states_list.append(x_next)
    
    states = np.array(states_list).reshape(-1, 1)
    
    # 丢弃瞬态
    transient_idx = int(T_trans / dt)
    states = states[transient_idx:]
    
    # 用有限差分计算导数（没有解析形式）
    derivs = np.gradient(states.flatten(), dt).reshape(-1, 1)
    
    # 降采样（如果 dt_original 远小于 1）
    # 已经是 dt=1，不需要额外降采样
    
    # Mackey-Glass 的 Lyapunov 指数依赖于 tau
    # tau=17 时 λ ≈ 0.006
    lyapunov_exponent = 0.006
    lyapunov_time = 1.0 / lyapunov_exponent
    
    return states, derivs, {
        'system': 'MackeyGlass',
        'dim': 1,
        'beta': beta, 'gamma': gamma, 'tau': tau, 'n': n,
        'dt': dt,
        'n_samples': len(states),
        'lyapunov_exponent': lyapunov_exponent,
        'lyapunov_time': lyapunov_time,
        'T': T, 'T_trans': T_trans
    }


# ============================================================
# 统一数据生成入口
# ============================================================
ALL_SYSTEMS = {
    'lorenz': generate_lorenz,
    'rossler': generate_rossler,
    'chen': generate_chen,
    'lorenz96': generate_lorenz96,
    'mackey_glass': generate_mackey_glass,
}

def generate_all_data(output_dir='data/', overwrite=False):
    """生成所有系统的数据并保存"""
    os.makedirs(output_dir, exist_ok=True)
    
    metadata_all = {}
    
    for name, gen_fn in ALL_SYSTEMS.items():
        print(f"\n{'='*60}")
        print(f"生成 {name} 数据...")
        
        states, derivs, meta = gen_fn()
        print(f"  状态: {states.shape}, 导数: {derivs.shape}")
        print(f"  Lyapunov 时间: {meta['lyapunov_time']:.4f}")
        
        # 按时间顺序划分（不打乱）
        n = len(states)
        train_end = int(n * 0.6)
        val_end = int(n * 0.75)
        
        splits = {
            'train': (0, train_end),
            'val': (train_end, val_end),
            'test': (val_end, n)
        }
        
        # 标准化
        states_train = states[:train_end]
        mean = states_train.mean(axis=0)
        std = states_train.std(axis=0)
        std = np.where(std < 1e-10, 1.0, std)  # 避免除零
        
        states_norm = (states - mean) / std
        derivs_norm = derivs / std
        
        # 保存
        save_path = os.path.join(output_dir, name)
        os.makedirs(save_path, exist_ok=True)
        
        np.save(os.path.join(save_path, 'states.npy'), states_norm)
        np.save(os.path.join(save_path, 'derivs.npy'), derivs_norm)
        np.save(os.path.join(save_path, 'states_raw.npy'), states)
        np.save(os.path.join(save_path, 'derivs_raw.npy'), derivs)
        np.save(os.path.join(save_path, 'mean.npy'), mean)
        np.save(os.path.join(save_path, 'std.npy'), std)
        
        # 保存划分索引
        np.save(os.path.join(save_path, 'split_indices.npy'), {
            'train_end': train_end, 'val_end': val_end, 'total': n
        })
        
        meta['samples'] = {
            'total': n,
            'train': train_end,
            'val': val_end - train_end,
            'test': n - val_end
        }
        meta['mean'] = mean.tolist()
        meta['std'] = std.tolist()
        metadata_all[name] = meta
        
        print(f"  划分: train={train_end}, val={val_end-train_end}, test={n-val_end}")
        print(f"  已保存到 {save_path}/")
    
    # 保存全局元数据
    with open(os.path.join(output_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata_all, f, indent=2)
    print(f"\n元数据已保存到 {os.path.join(output_dir, 'metadata.json')}")


def load_system_data(system_name, data_dir='data/'):
    """加载指定系统的数据"""
    path = os.path.join(data_dir, system_name)
    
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
    
    with open(os.path.join('data/', 'metadata.json'), 'r') as f:
        metadata = json.load(f)
    
    return data_splits, metadata[system_name]


if __name__ == '__main__':
    import sys
    output_dir = sys.argv[1] if len(sys.argv) > 1 else 'data/'
    generate_all_data(output_dir)
    print("\n所有数据生成完成！")
