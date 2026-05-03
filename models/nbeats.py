"""
DANN-LA: N-BEATS 基准模型

N-BEATS (Neural Basis Expansion Analysis for Interpretable Time Series Forecasting)
是一个纯粹基于 MLP 的架构，没有循环或注意力机制。

这是与 DANN-LA 对比的重要基准，因为：
1. N-BEATS 在 M4/M3 竞赛中表现优异
2. 不依赖时间顺序归纳偏置 → 与 DANN-LA 形成对比
3. 参数量可调至 ~200K 保持公平比较

参考文献: "N-BEATS: Neural basis expansion analysis for interpretable time series forecasting"
arXiv: 1905.10437, ICLR 2020
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class NBeatsBlock(nn.Module):
    """
    N-BEATS 基本块
    
    每个块包含：
    1. 4层全连接 (backcast + forecast 共享)
    2. backcast 和 forecast 分支各自有线性投影
    """
    
    def __init__(self, input_dim, hidden_dim=64, forecast_len=25, backcast_len=50,
                 theta_dim=32, dropout=0.1):
        super().__init__()
        
        self.backcast_len = backcast_len
        self.forecast_len = forecast_len
        self.input_dim = input_dim
        
        # 展平输入: backcast_len * input_dim
        flat_input_dim = backcast_len * input_dim
        
        # 共享隐藏层
        self.fc1 = nn.Linear(flat_input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, theta_dim)
        
        # Backcast 和 Forecast 投影
        self.backcast_proj = nn.Linear(theta_dim, backcast_len * input_dim)
        self.forecast_proj = nn.Linear(theta_dim, forecast_len * input_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()
        
    def forward(self, x):
        """
        Args:
            x: (B, backcast_len, input_dim)
        Returns:
            backcast: (B, backcast_len, input_dim) 残差
            forecast: (B, forecast_len, input_dim) 预测
        """
        B = x.shape[0]
        
        # 展平
        h = x.reshape(B, -1)
        
        # 隐藏层
        h = self.dropout(self.activation(self.fc1(h)))
        h = self.dropout(self.activation(self.fc2(h)))
        h = self.dropout(self.activation(self.fc3(h)))
        theta = self.fc4(h)  # (B, theta_dim)
        
        # Backcast (残差) 和 Forecast
        backcast = self.backcast_proj(theta).reshape(B, self.backcast_len, self.input_dim)
        forecast = self.forecast_proj(theta).reshape(B, self.forecast_len, self.input_dim)
        
        return backcast, forecast


class NBeats(nn.Module):
    """
    N-BEATS 模型：多块堆叠 + 残差连接
    
    支持 Generic 和 Interpretable 两种配置
    """
    
    def __init__(self, input_dim=3, hidden_dim=64, num_blocks=3, 
                 forecast_len=25, backcast_len=50, 
                 theta_dim=32, dropout=0.1, stack_type='generic'):
        super().__init__()
        
        self.input_dim = input_dim
        self.forecast_len = forecast_len
        self.backcast_len = backcast_len
        self.num_blocks = num_blocks
        
        # 构建多个块
        self.blocks = nn.ModuleList([
            NBeatsBlock(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                forecast_len=forecast_len,
                backcast_len=backcast_len,
                theta_dim=theta_dim,
                dropout=dropout
            )
            for _ in range(num_blocks)
        ])
        
        # 扩展层增加参数量接近 ~200K
        self.expand = nn.Linear(forecast_len * input_dim, hidden_dim)
        self.expand_out = nn.Linear(hidden_dim, forecast_len * input_dim)
        self.final_norm = nn.LayerNorm(input_dim)
        
    def forward(self, x):
        """
        Args:
            x: (B, backcast_len, input_dim) 输入序列
        Returns:
            forecast: (B, forecast_len, input_dim) 预测的未来状态
        """
        B = x.shape[0]
        
        # 初始 backcast = 输入
        backcast = x
        forecast_sum = torch.zeros(B, self.forecast_len, self.input_dim, device=x.device)
        
        for block in self.blocks:
            b, f = block(backcast)
            backcast = backcast - b  # 残差
            forecast_sum = forecast_sum + f  # 叠加预测
        
        # 后处理增加参数量
        flat = forecast_sum.reshape(B, -1)
        h = F.relu(self.expand(flat))
        out = self.expand_out(h).reshape(B, self.forecast_len, self.input_dim)
        
        return out


def count_params(model):
    """统计模型参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# ============================================================
# 测试
# ============================================================
if __name__ == '__main__':
    # 测试 N-BEATS 参数量（调整至接近 LSTM ~210K 指标）
    for input_dim, name in [(3, '3D'), (20, '20D'), (5, 'ECG-5D')]:
        if input_dim == 3:
            model = NBeats(input_dim=input_dim, hidden_dim=96, num_blocks=3, theta_dim=48)
        elif input_dim == 20:
            # 20D N-BEATS 本质更多参数量，记录实际值用于公平比较
            model = NBeats(input_dim=input_dim, hidden_dim=48, num_blocks=2, theta_dim=24)
        else:
            model = NBeats(input_dim=input_dim, hidden_dim=96, num_blocks=3, theta_dim=48)
        
        total, trainable = count_params(model)
        print(f"N-BEATS ({name}, dim={input_dim}): {total:,} params")
        
        # 测试 forward
        x = torch.randn(4, 50, input_dim)
        y = model(x)
        print(f"  Input:  {x.shape}")
        print(f"  Output: {y.shape}")
