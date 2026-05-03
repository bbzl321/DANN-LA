"""
DANN-LA: Baseline LSTM 模型

标准的2层 LSTM，后接线性投影到预测时域。
参数量 ~200K，作为对比基线。
"""

import torch
import torch.nn as nn


class BaselineLSTM(nn.Module):
    """标准 LSTM 基线模型"""
    
    def __init__(self, input_dim=3, hidden=128, num_layers=2, 
                 horizon=25, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.hidden = hidden
        self.horizon = horizon
        
        self.lstm = nn.LSTM(
            input_dim, hidden, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0
        )
        self.fc = nn.Linear(hidden, input_dim * horizon)
        
    def forward(self, x):
        """
        Args:
            x: (B, W, input_dim) 输入序列
        Returns:
            y_pred: (B, H, input_dim) 预测的未来状态
        """
        _, (h_n, _) = self.lstm(x)
        # h_n[-1]: (B, hidden)
        out = self.fc(h_n[-1])  # (B, input_dim * horizon)
        return out.view(-1, self.horizon, self.input_dim)


def count_params(model):
    """统计模型参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
