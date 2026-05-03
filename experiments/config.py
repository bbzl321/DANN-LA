"""
DANN-LA: 全局配置
"""

# ============================================================
# 系统配置
# ============================================================
SYSTEM_CONFIGS = {
    'lorenz': {
        'input_dim': 3,
        'window': 50,
        'horizon': 25,
        'lyapunov_time': 1.1042,
        'description': 'Lorenz-63 chaotic system',
    },
    'rossler': {
        'input_dim': 3,
        'window': 50,
        'horizon': 25,
        'lyapunov_time': 14.0056,
        'description': 'Rossler chaotic system',
    },
    'chen': {
        'input_dim': 3,
        'window': 50,
        'horizon': 25,
        'lyapunov_time': 0.9398,
        'description': 'Chen chaotic system',
    },
    'lorenz96': {
        'input_dim': 20,
        'window': 50,
        'horizon': 25,
        'lyapunov_time': 0.5988,
        'description': 'Lorenz-96 high-dimensional system',
    },
    'mackey_glass': {
        'input_dim': 1,
        'window': 50,
        'horizon': 25,
        'lyapunov_time': 166.6667,
        'description': 'Mackey-Glass delay system',
    },
}

# ============================================================
# 模型配置
# ============================================================
MODEL_CONFIGS = {
    'baseline_lstm': {
        'hidden': 128,
        'num_layers': 2,
        'dropout': 0.1,
    },
    'baseline_transformer': {
        'd_model': 96,
        'nhead': 4,
        'num_layers': 2,
        'dim_feedforward': 192,
        'dropout': 0.1,
    },
    'dann_la': {
        'd_main': 96,
        'd_deriv': 48,
        'main_layers': 2,
        'nhead': 4,
        'dropout': 0.1,
    },
    'dann_la_add': {
        'd_main': 96,
        'd_deriv': 48,
        'main_layers': 2,
        'dropout': 0.1,
    },
    'dann_la_noderiv': {
        'd_main': 96,
        'main_layers': 2,
        'dropout': 0.1,
    },
}

# ============================================================
# 训练配置
# ============================================================
TRAINING_CONFIG = {
    'optimizer': 'adamw',
    'lr': 1e-3,
    'weight_decay': 1e-4,
    'scheduler': 'cosine',
    'T_max': 300,
    'eta_min': 1e-6,
    'batch_size': 64,
    'max_epochs': 300,
    'patience': 30,
    'grad_clip': 1.0,
    'seeds': [42, 123, 456, 789, 1024],
    'device': 'cuda',
}

# ============================================================
# 损失配置
# ============================================================
LOSS_CONFIG = {
    'alpha_max': 0.3,       # 导数损失最大权重
    'beta_max': 0.1,        # 自洽性损失最大权重
    'gamma_max': 0.05,      # Sobolev 损失最大权重（可选）
    'warmup_epochs': 50,    # 损失权重预热
}

# ============================================================
# 评估配置
# ============================================================
EVAL_CONFIG = {
    'vpt_threshold': 1.0,       # VPT 阈值（标准化 RMSE）
    'lyapunov_times_max': 10,   # 最大 Lyapunov 时间评估
}
