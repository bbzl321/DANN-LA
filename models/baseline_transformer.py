"""
DANN-LA: Baseline Transformer 模型

4层 Transformer 编码器，可学习位置编码，参数量 ~200K。
"""

import torch
import torch.nn as nn


class BaselineTransformer(nn.Module):
    """Transformer 编码器基线模型"""
    
    def __init__(self, input_dim=3, d_model=128, nhead=4,
                 num_layers=4, dim_feedforward=256, horizon=25,
                 dropout=0.1, max_window=200):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.horizon = horizon
        
        self.embed = nn.Linear(input_dim, d_model)
        self.pos_enc = nn.Parameter(
            torch.randn(1, max_window, d_model) * 0.02
        )
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, 
            activation='gelu'
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers,
            nn.LayerNorm(d_model)
        )
        
        self.fc = nn.Linear(d_model, input_dim * horizon)
        
    def forward(self, x):
        """
        Args:
            x: (B, W, input_dim) 输入序列
        Returns:
            y_pred: (B, H, input_dim) 预测的未来状态
        """
        B, W = x.shape[0], x.shape[1]
        h = self.embed(x) + self.pos_enc[:, :W, :]  # (B, W, d_model)
        h = self.encoder(h)                          # (B, W, d_model)
        out = self.fc(h[:, -1, :])                   # (B, input_dim * horizon)
        return out.view(-1, self.horizon, self.input_dim)
