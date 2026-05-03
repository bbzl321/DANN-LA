"""
DANN-LA: Derivative-Augmented Neural Network with LSTM-Attention

核心架构：主干 LSTM 预测值，并行 LSTM 模块追踪导数，交叉注意力融合。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DerivativeLSTM(nn.Module):
    """LSTM 导数追踪分支"""
    
    def __init__(self, input_dim=3, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, batch_first=True)
        self.deriv_proj = nn.Linear(hidden, input_dim)
        
    def forward(self, x):
        """
        Args:
            x: (B, W, input_dim)
        Returns:
            h_seq: (B, W, hidden) 隐藏状态序列
            deriv: (B, W, input_dim) 预测的导数
        """
        h_seq, _ = self.lstm(x)            # (B, W, hidden)
        deriv = self.deriv_proj(h_seq)      # (B, W, input_dim)
        return h_seq, deriv


class CrossAttentionFusion(nn.Module):
    """交叉注意力融合模块：主干查询导数历史"""
    
    def __init__(self, d_main=128, d_deriv=64, nhead=4):
        super().__init__()
        assert d_main % nhead == 0, f"d_main ({d_main}) 必须能被 nhead ({nhead}) 整除"
        
        self.d_main = d_main
        self.nhead = nhead
        self.head_dim = d_main // nhead
        self.scale = self.head_dim ** -0.5
        
        # Q: 主干分支, K/V: 导数分支
        self.q_proj = nn.Linear(d_main, d_main)
        self.k_proj = nn.Linear(d_deriv, d_main)
        self.v_proj = nn.Linear(d_deriv, d_main)
        
        self.out_proj = nn.Linear(d_main, d_main)
        self.norm = nn.LayerNorm(d_main)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, h_main, h_deriv):
        """
        Args:
            h_main: (B, W, d_main) 主干隐藏状态
            h_deriv: (B, W, d_deriv) 导数分支隐藏状态
        Returns:
            fused: (B, W, d_main) 融合后的状态
            attn_weights: (B, nhead, W, W) 注意力权重
        """
        B, W, _ = h_main.shape
        
        Q = self.q_proj(h_main)      # (B, W, d_main)
        K = self.k_proj(h_deriv)     # (B, W, d_main)
        V = self.v_proj(h_deriv)     # (B, W, d_main)
        
        # 多头重塑: (B, nhead, W, head_dim)
        Q = Q.view(B, W, self.nhead, self.head_dim).transpose(1, 2)
        K = K.view(B, W, self.nhead, self.head_dim).transpose(1, 2)
        V = V.view(B, W, self.nhead, self.head_dim).transpose(1, 2)
        
        # 缩放点积注意力
        attn = (Q @ K.transpose(-2, -1)) * self.scale  # (B, nhead, W, W)
        attn_weights = F.softmax(attn, dim=-1)
        
        out = attn_weights @ V  # (B, nhead, W, head_dim)
        out = out.transpose(1, 2).reshape(B, W, -1)  # (B, W, d_main)
        out = self.dropout(self.out_proj(out))
        
        # 残差连接 + LayerNorm
        fused = self.norm(h_main + out)
        
        return fused, attn_weights


class DANN_LA(nn.Module):
    """DANN-LA 完整版：导数增强神经网络 + LSTM-Attention"""
    
    def __init__(self, input_dim=3, d_main=128, d_deriv=64,
                 main_layers=2, nhead=4, horizon=25, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.d_main = d_main
        self.horizon = horizon
        
        # 主干分支：值预测
        self.main_embed = nn.Linear(input_dim, d_main)
        self.main_lstm = nn.LSTM(
            d_main, d_main, num_layers=main_layers,
            batch_first=True, dropout=dropout if main_layers > 1 else 0
        )
        
        # 导数分支
        self.deriv_module = DerivativeLSTM(input_dim, d_deriv)
        
        # 交叉注意力融合
        self.cross_attn = CrossAttentionFusion(d_main, d_deriv, nhead)
        
        # 输出头
        self.fc = nn.Linear(d_main, input_dim * horizon)
        
    def forward(self, x):
        """
        Args:
            x: (B, W, input_dim) 输入序列
        Returns:
            y_pred: (B, H, input_dim) 预测的未来状态
            pred_deriv: (B, W, input_dim) 预测的导数
            attn_weights: (B, nhead, W, W) 或 None
        """
        # 1. 主干分支
        h_main, _ = self.main_lstm(self.main_embed(x))  # (B, W, d_main)
        
        # 2. 导数分支
        h_deriv, pred_deriv = self.deriv_module(x)       # (B, W, d_deriv), (B, W, input_dim)
        
        # 3. 交叉注意力融合
        fused, attn_weights = self.cross_attn(h_main, h_deriv)  # (B, W, d_main)
        
        # 4. 输出预测
        out = self.fc(fused[:, -1])  # (B, input_dim * horizon)
        y_pred = out.view(-1, self.horizon, self.input_dim)
        
        return y_pred, pred_deriv, attn_weights


class DANN_LA_Add(nn.Module):
    """消融版 DANN-LA：加法融合替代交叉注意力"""
    
    def __init__(self, input_dim=3, d_main=128, d_deriv=64,
                 main_layers=2, horizon=25, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.d_main = d_main
        self.horizon = horizon
        
        # 主干分支
        self.main_embed = nn.Linear(input_dim, d_main)
        self.main_lstm = nn.LSTM(
            d_main, d_main, num_layers=main_layers,
            batch_first=True, dropout=dropout if main_layers > 1 else 0
        )
        
        # 导数分支
        self.deriv_module = DerivativeLSTM(input_dim, d_deriv)
        
        # 简单线性投影 + 加法融合
        self.deriv_to_main = nn.Linear(d_deriv, d_main)
        self.norm = nn.LayerNorm(d_main)
        
        self.fc = nn.Linear(d_main, input_dim * horizon)
        
    def forward(self, x):
        """
        Args:
            x: (B, W, input_dim)
        Returns:
            y_pred: (B, H, input_dim)
            pred_deriv: (B, W, input_dim)
            attn_weights: None (消融版没有注意力)
        """
        h_main, _ = self.main_lstm(self.main_embed(x))     # (B, W, d_main)
        h_deriv, pred_deriv = self.deriv_module(x)          # (B, W, d_deriv), (B, W, input_dim)
        
        # 加法融合
        fused = self.norm(h_main + self.deriv_to_main(h_deriv))  # (B, W, d_main)
        
        out = self.fc(fused[:, -1])
        y_pred = out.view(-1, self.horizon, self.input_dim)
        
        return y_pred, pred_deriv, None


class DANN_LA_NoDeriv(nn.Module):
    """消融版 DANN-LA：移除导数分支（等同于带嵌入的 LSTM）"""
    
    def __init__(self, input_dim=3, d_main=128, 
                 main_layers=2, horizon=25, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.d_main = d_main
        self.horizon = horizon
        
        # 主干分支（无导数分支）
        self.main_embed = nn.Linear(input_dim, d_main)
        self.main_lstm = nn.LSTM(
            d_main, d_main, num_layers=main_layers,
            batch_first=True, dropout=dropout if main_layers > 1 else 0
        )
        
        self.fc = nn.Linear(d_main, input_dim * horizon)
        
    def forward(self, x):
        h_main, _ = self.main_lstm(self.main_embed(x))
        out = self.fc(h_main[:, -1])
        y_pred = out.view(-1, self.horizon, self.input_dim)
        return y_pred, None, None


def count_params(model):
    """统计模型参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
