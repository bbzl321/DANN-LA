# 导数增强神经网络（DANN-LA）实验方案

**DANN-LA: Derivative-Augmented Neural Network with LSTM-Attention Architecture**

版本 1.0 | 2026-03-25

---

## 目录

1. [研究假设](#1-研究假设)
2. [实验测试平台：洛伦兹系统](#2-实验测试平台洛伦兹系统)
3. [数据流水线](#3-数据流水线)
4. [模型架构](#4-模型架构)
5. [损失函数设计](#5-损失函数设计)
6. [训练协议](#6-训练协议)
7. [评估指标](#7-评估指标)
8. [预期结果与成功标准](#8-预期结果与成功标准)
9. [可复现性清单](#9-可复现性清单)
10. [逐步执行计划](#10-逐步执行计划)
11. [后续扩展方向](#11-后续扩展方向)

---

## 1. 研究假设

### 1.1 核心思想

在动力系统中，精确的长期预测需要高阶导数信息。标准神经网络隐式地学习函数映射，没有显式的导数感知能力。通过添加一个并行的 LSTM 分支来显式追踪变化率，并通过交叉注意力机制与主干预测网络融合，我们假设该模型能够：

- **加速收敛**：导数一致性约束提供更丰富的梯度信号
- **提升长程预测精度**：尤其在非线性区域
- **产生可解释的注意力权重**：揭示哪些区域是可预测的，哪些是混沌的

### 1.2 理论基础

动力系统状态在未来时间的预测可以用泰勒展开表达：

```
x(t+Δt) = x(t) + x'(t)Δt + x''(t)Δt²/2! + x'''(t)Δt³/3! + ...
```

标准自回归模型仅从 `x(t)` 估计 `x(t+1)`，没有显式的导数追踪。而 LSTM 的 cell state 更新方程天然地执行类导数累积：

```
c_t = f_t ⊙ c_{t-1} + i_t ⊙ c̃_t
```

其含义为：**当前导数 = 保留多少旧导数 + 加入多少新的导数修正**。遗忘门控制导数的惯性，输入门控制导数的更新幅度。这与物理系统中导数的演化方式几乎完全一致。

### 1.3 架构概览

```
输入序列 x(t-W:t)
       │
       ├──────────────────┐
       ▼                  ▼
 ┌───────────┐    ┌──────────────┐
 │  主干网络  │    │ LSTM导数模块  │
 │ (LSTM×2层) │    │  (LSTM×1层)  │
 │ hidden=128 │    │  hidden=64   │
 └─────┬─────┘    └──┬───────┬───┘
       │             │       │
       │         h_deriv  pred_deriv ──→ L_deriv
       │             │                   L_consist
       ▼             ▼
 ┌─────────────────────────┐
 │    交叉注意力融合模块     │
 │  Q=主干, K/V=导数分支    │
 │       4-head            │
 └───────────┬─────────────┘
             │
             ▼
        ┌─────────┐
        │ 线性投影  │ ──→ ŷ(t+1:t+H)
        └─────────┘
```

---

## 2. 实验测试平台：洛伦兹系统

### 2.1 选择理由

洛伦兹系统具有确定性混沌特征，且其 Lyapunov 指数有解析值（λ ≈ 0.9056），允许我们量化每个模型距离理论预测极限的距离。

### 2.2 系统方程

```
dx/dt = σ(y - x)
dy/dt = x(ρ - z) - y
dz/dt = xy - βz
```

### 2.3 参数设置

| 参数 | 符号 | 值 | 说明 |
|------|------|------|------|
| σ | σ | 10.0 | 标准混沌参数 |
| ρ | ρ | 28.0 | 标准混沌参数 |
| β | β | 8/3 | 标准混沌参数 |
| 积分步长 | dt_sim | 0.01 | RK4 积分 |
| 采样间隔 | dt | 0.02 | 每2个积分步采样一次 |
| 总仿真时间 | T | 200.0 | 约10,000个采样点 |
| 丢弃瞬态 | T_trans | 20.0 | 去除初始瞬态 |

### 2.4 数据生成代码

```python
import numpy as np
from scipy.integrate import solve_ivp

def lorenz(t, state, sigma=10.0, rho=28.0, beta=8.0/3.0):
    x, y, z = state
    return [sigma * (y - x),
            x * (rho - z) - y,
            x * y - beta * z]

# 数值积分
sol = solve_ivp(
    lorenz, [0, 200], [1.0, 1.0, 1.0],
    method='RK45', max_step=0.01, dense_output=True
)

# 采样（丢弃瞬态）
t_eval = np.arange(20.0, 200.0, 0.02)
states = sol.sol(t_eval).T                            # shape: (N, 3)
derivs = np.array([lorenz(0, s) for s in states])     # shape: (N, 3)

# 保存
np.save('lorenz_states.npy', states)
np.save('lorenz_derivs.npy', derivs)

print(f"生成样本数: {len(states)}")
print(f"状态维度: {states.shape}")
print(f"导数维度: {derivs.shape}")
```

> **关键**：导数标签直接从洛伦兹方程解析计算，而非有限差分。这消除了导数标签中的噪声。

---

## 3. 数据流水线

### 3.1 滑动窗口构造

对于每个样本，构造过去观测的滑动窗口作为输入，预测多个未来步作为输出。

| 参数 | 值 | 说明 |
|------|------|------|
| 输入窗口 (W) | 50 | 过去50个时间步作为输入 |
| 预测时域 (H) | 25 | 预测未来25步 |
| 滑动步长 | 1 | 步长为1 |

```python
import torch
from torch.utils.data import Dataset

class LorenzDataset(Dataset):
    def __init__(self, states, derivs, window=50, horizon=25):
        self.states = torch.FloatTensor(states)
        self.derivs = torch.FloatTensor(derivs)
        self.window = window
        self.horizon = horizon
        self.n_samples = len(states) - window - horizon

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        x = self.states[idx : idx + self.window]                    # (W, 3)
        y = self.states[idx + self.window : idx + self.window + self.horizon]  # (H, 3)
        d = self.derivs[idx : idx + self.window]                    # (W, 3)
        return x, y, d
```

### 3.2 数据划分

按时间顺序划分（**不打乱**），避免数据泄漏：

| 划分 | 时间范围 | 样本数（约） | 用途 |
|------|----------|-------------|------|
| 训练集 | 前60% | ~5,400 | 模型训练 |
| 验证集 | 60%–75% | ~1,350 | 早停、超参数调优 |
| 测试集 | 75%–100% | ~2,250 | 最终评估 |

```python
n = len(states)
train_end = int(n * 0.6)
val_end   = int(n * 0.75)

states_train, derivs_train = states[:train_end], derivs[:train_end]
states_val,   derivs_val   = states[train_end:val_end], derivs[train_end:val_end]
states_test,  derivs_test  = states[val_end:], derivs[val_end:]
```

### 3.3 标准化

每个变量（x, y, z）使用训练集统计量独立标准化。导数标签使用相同的缩放：

```python
mean = states_train.mean(axis=0)     # (3,)
std  = states_train.std(axis=0)      # (3,)

# 状态标准化
states_train_norm = (states_train - mean) / std
states_val_norm   = (states_val   - mean) / std
states_test_norm  = (states_test  - mean) / std

# 导数标准化（使用相同的 std）
derivs_train_norm = derivs_train / std
derivs_val_norm   = derivs_val   / std
derivs_test_norm  = derivs_test  / std
```

---

## 4. 模型架构

我们对比四个模型，以隔离每个提出组件的贡献。

### 4.1 基线A：标准 LSTM

标准的2层 LSTM，隐藏维度128，后接线性投影到预测时域。

```python
import torch
import torch.nn as nn

class BaselineLSTM(nn.Module):
    def __init__(self, input_dim=3, hidden=128, horizon=25):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden, num_layers=2,
            batch_first=True, dropout=0.1
        )
        self.fc = nn.Linear(hidden, input_dim * horizon)
        self.horizon = horizon
        self.input_dim = input_dim

    def forward(self, x):
        # x: (B, W, 3)
        _, (h, _) = self.lstm(x)
        out = self.fc(h[-1])              # (B, 3*H)
        return out.view(-1, self.horizon, self.input_dim)
```

### 4.2 基线B：Transformer 编码器

4层 Transformer 编码器，4头注意力，d_model=128，使用可学习位置编码。

```python
class BaselineTransformer(nn.Module):
    def __init__(self, input_dim=3, d_model=128, nhead=4,
                 num_layers=4, horizon=25):
        super().__init__()
        self.embed = nn.Linear(input_dim, d_model)
        self.pos_enc = nn.Parameter(
            torch.randn(1, 200, d_model) * 0.02
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=256,
            dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers
        )
        self.fc = nn.Linear(d_model, input_dim * horizon)
        self.horizon = horizon
        self.input_dim = input_dim

    def forward(self, x):
        h = self.embed(x) + self.pos_enc[:, :x.size(1)]
        h = self.encoder(h)
        out = self.fc(h[:, -1])
        return out.view(-1, self.horizon, self.input_dim)
```

### 4.3 提出模型：DANN-LA（完整版）

核心架构：主干 LSTM 预测值，并行 LSTM 模块追踪导数，交叉注意力融合。

```python
class DerivativeLSTM(nn.Module):
    """LSTM 分支：追踪 dy/dt"""
    def __init__(self, input_dim=3, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, batch_first=True)
        self.deriv_proj = nn.Linear(hidden, input_dim)

    def forward(self, x):
        # x: (B, W, 3)
        h_seq, _ = self.lstm(x)           # (B, W, 64)
        deriv = self.deriv_proj(h_seq)     # (B, W, 3)
        return h_seq, deriv


class CrossAttentionFusion(nn.Module):
    """主干查询导数历史"""
    def __init__(self, d_main=128, d_deriv=64, nhead=4):
        super().__init__()
        d = d_main
        self.q_proj = nn.Linear(d_main, d)
        self.k_proj = nn.Linear(d_deriv, d)
        self.v_proj = nn.Linear(d_deriv, d)
        self.nhead = nhead
        self.scale = (d // nhead) ** -0.5
        self.out_proj = nn.Linear(d, d_main)
        self.norm = nn.LayerNorm(d_main)

    def forward(self, h_main, h_deriv):
        # h_main: (B, W, 128)
        # h_deriv: (B, W, 64)
        B, W, _ = h_main.shape
        Q = self.q_proj(h_main)       # (B, W, 128)
        K = self.k_proj(h_deriv)      # (B, W, 128)
        V = self.v_proj(h_deriv)      # (B, W, 128)

        # 多头重塑
        Q = Q.view(B, W, self.nhead, -1).transpose(1, 2)
        K = K.view(B, W, self.nhead, -1).transpose(1, 2)
        V = V.view(B, W, self.nhead, -1).transpose(1, 2)

        attn = (Q @ K.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = (attn @ V).transpose(1, 2).reshape(B, W, -1)
        return self.norm(h_main + self.out_proj(out)), attn


class DANN_LA(nn.Module):
    """导数增强神经网络 + LSTM-Attention 架构"""
    def __init__(self, input_dim=3, d_main=128,
                 d_deriv=64, horizon=25):
        super().__init__()
        # 主干分支
        self.main_embed = nn.Linear(input_dim, d_main)
        self.main_lstm = nn.LSTM(
            d_main, d_main, num_layers=2,
            batch_first=True, dropout=0.1
        )
        # 导数分支
        self.deriv_module = DerivativeLSTM(input_dim, d_deriv)
        # 交叉注意力融合
        self.cross_attn = CrossAttentionFusion(
            d_main, d_deriv, nhead=4
        )
        # 输出头
        self.fc = nn.Linear(d_main, input_dim * horizon)
        self.horizon = horizon
        self.input_dim = input_dim

    def forward(self, x):
        # 主干分支
        h_main, _ = self.main_lstm(self.main_embed(x))
        # 导数分支
        h_deriv, pred_deriv = self.deriv_module(x)
        # 交叉注意力融合
        fused, attn_weights = self.cross_attn(h_main, h_deriv)
        # 预测
        out = self.fc(fused[:, -1])
        out = out.view(-1, self.horizon, self.input_dim)
        return out, pred_deriv, attn_weights
```

### 4.4 消融模型：DANN-LA（加法融合）

与完整版相同，但将交叉注意力替换为简单的线性投影加法：

```python
class DANN_LA_Add(nn.Module):
    """消融实验：加法融合替代交叉注意力"""
    def __init__(self, input_dim=3, d_main=128,
                 d_deriv=64, horizon=25):
        super().__init__()
        self.main_embed = nn.Linear(input_dim, d_main)
        self.main_lstm = nn.LSTM(
            d_main, d_main, num_layers=2,
            batch_first=True, dropout=0.1
        )
        self.deriv_module = DerivativeLSTM(input_dim, d_deriv)
        # 简单线性投影 + 加法
        self.deriv_to_main = nn.Linear(d_deriv, d_main)
        self.norm = nn.LayerNorm(d_main)

        self.fc = nn.Linear(d_main, input_dim * horizon)
        self.horizon = horizon
        self.input_dim = input_dim

    def forward(self, x):
        h_main, _ = self.main_lstm(self.main_embed(x))
        h_deriv, pred_deriv = self.deriv_module(x)
        # 加法融合
        fused = self.norm(h_main + self.deriv_to_main(h_deriv))
        out = self.fc(fused[:, -1])
        out = out.view(-1, self.horizon, self.input_dim)
        return out, pred_deriv, None
```

### 4.5 参数量公平性

所有模型校准至约 200K 参数量，确保公平对比：

| 模型 | 主干分支 | 导数分支 | 融合模块 | 总参数量（约） |
|------|----------|----------|----------|--------------|
| 基线 LSTM | 128 hidden × 2层 | — | — | ~200K |
| 基线 Transformer | 128 d_model × 4层 | — | — | ~200K |
| DANN-LA（完整版） | 128 hidden × 2层 | 64 hidden LSTM | 4-head attention | ~200K |
| DANN-LA（加法版） | 128 hidden × 2层 | 64 hidden LSTM | 线性投影 | ~180K |

```python
# 参数量统计工具
def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数: {total:,} | 可训练: {trainable:,}")
    return total
```

---

## 5. 损失函数设计

### 5.1 三组分损失

DANN-LA 的损失函数由三个部分组成，分别对应值精度、导数精度和自洽性：

```python
def dann_la_loss(y_pred, y_true, deriv_pred, deriv_true,
                 x_input, dt=0.02, alpha=0.3, beta=0.1):
    """
    Args:
        y_pred:     (B, H, 3)  预测的未来状态
        y_true:     (B, H, 3)  真实的未来状态
        deriv_pred: (B, W, 3)  LSTM 分支预测的导数
        deriv_true: (B, W, 3)  解析导数标签
        x_input:    (B, W, 3)  输入序列
        dt:         采样间隔
        alpha:      导数损失权重
        beta:       自洽性损失权重
    """
    # 组分1：值预测损失
    L_value = F.mse_loss(y_pred, y_true)

    # 组分2：导数预测损失
    L_deriv = F.mse_loss(deriv_pred, deriv_true)

    # 组分3：自洽性损失（不需要额外标签）
    x_next_estimated = x_input[:, :-1, :] + deriv_pred[:, :-1, :] * dt
    x_next_actual    = x_input[:, 1:, :]
    L_consist = F.mse_loss(x_next_estimated, x_next_actual)

    return L_value + alpha * L_deriv + beta * L_consist
```

### 5.2 损失系数预热

导数和自洽性损失的权重在前50个 epoch 线性预热，防止辅助损失在早期训练中占主导：

```python
def get_loss_weights(epoch, warmup=50,
                     alpha_max=0.3, beta_max=0.1):
    ramp = min(epoch / warmup, 1.0)
    alpha = alpha_max * ramp
    beta  = beta_max  * ramp
    return alpha, beta
```

### 5.3 各模型损失函数对比

| 模型 | L_value | L_deriv | L_consist |
|------|---------|---------|-----------|
| 基线 LSTM | ✅ | — | — |
| 基线 Transformer | ✅ | — | — |
| DANN-LA（加法版） | ✅ | ✅ | ✅ |
| DANN-LA（完整版） | ✅ | ✅ | ✅ |

---

## 6. 训练协议

### 6.1 超参数

| 超参数 | 值 | 备注 |
|--------|------|------|
| 优化器 | AdamW | weight_decay=1e-4 |
| 学习率 | 1e-3 | 所有模型统一 |
| 学习率调度 | CosineAnnealingLR | T_max=300, eta_min=1e-6 |
| 批大小 | 64 | |
| 最大 epoch | 300 | |
| 早停 | patience=30 | 监控验证集 L_value |
| 梯度裁剪 | max_norm=1.0 | |
| 随机种子 | 42, 123, 456, 789, 1024 | 每个模型运行5次 |

### 6.2 训练脚本核心逻辑

```python
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def train_one_epoch(model, loader, optimizer, epoch,
                    model_type='baseline', dt=0.02):
    model.train()
    total_loss = 0
    alpha, beta = get_loss_weights(epoch)

    for x, y_true, d_true in loader:
        x, y_true, d_true = x.to(device), y_true.to(device), d_true.to(device)
        optimizer.zero_grad()

        if model_type == 'baseline':
            y_pred = model(x)
            loss = F.mse_loss(y_pred, y_true)
        else:
            y_pred, deriv_pred, attn_w = model(x)
            loss = dann_la_loss(
                y_pred, y_true, deriv_pred, d_true,
                x, dt=dt, alpha=alpha, beta=beta
            )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)

def train(model, train_loader, val_loader, model_type,
          seed, max_epochs=300, patience=30):
    set_seed(seed)
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)

    best_val_loss = float('inf')
    wait = 0

    for epoch in range(max_epochs):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, epoch, model_type
        )
        val_loss = evaluate(model, val_loader, model_type)
        scheduler.step()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f'best_{model_type}_s{seed}.pt')
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"早停于 epoch {epoch}")
                break

    return best_val_loss
```

---

## 7. 评估指标

### 7.1 主要指标

| 指标 | 公式/描述 | 用途 |
|------|-----------|------|
| MSE(k) | 第 k 步的均方误差 | 逐步精度 |
| RMSE(k) | √MSE(k) | 可解释的误差尺度 |
| 有效预测时间 (VPT) | RMSE(k) < 阈值 ε 的最大 k | 可用预测时域 |
| 收敛速度 | 验证损失达到目标值的 epoch 数 | 训练效率 |

### 7.2 VPT 阈值

VPT 阈值设定为吸引子的标准差，标准化后为 1.0。VPT = k 表示模型可以预测 k 步，之后误差超过系统的自然变异性。

```python
def compute_vpt(y_pred, y_true, threshold=1.0):
    """
    Args:
        y_pred: (N, H, 3) 所有测试样本的预测
        y_true: (N, H, 3) 所有测试样本的真实值
    Returns:
        vpt: 有效预测时间（步数）
        rmse_per_step: (H,) 每步的 RMSE
    """
    # 逐步计算 RMSE
    mse_per_step = ((y_pred - y_true) ** 2).mean(dim=(0, 2))  # (H,)
    rmse_per_step = mse_per_step.sqrt()

    # 找到第一个超过阈值的步
    valid = (rmse_per_step < threshold).cpu().numpy()
    vpt = valid.sum()  # 连续有效步数

    return vpt, rmse_per_step
```

### 7.3 辅助分析

- **注意力权重热力图**：可视化主干分支对导数分支各时间步的注意力，按预测难度分组
- **导数预测精度**：predicted vs. true 的散点图（dx/dt, dy/dt, dz/dt）
- **相空间重建**：在洛伦兹吸引子上叠加预测轨迹与真实轨迹
- **损失曲线对比**：所有模型的训练/验证损失曲线，按 epoch 和挂钟时间对齐

```python
import matplotlib.pyplot as plt

def plot_rmse_curves(results_dict, dt=0.02):
    """
    results_dict: {'model_name': rmse_per_step_tensor, ...}
    """
    plt.figure(figsize=(10, 6))
    for name, rmse in results_dict.items():
        steps = np.arange(len(rmse)) * dt
        plt.plot(steps, rmse.cpu().numpy(), label=name, linewidth=2)

    plt.axhline(y=1.0, color='red', linestyle='--',
                label='VPT 阈值', alpha=0.7)
    plt.xlabel('预测时间 (Lyapunov 时间)')
    plt.ylabel('RMSE')
    plt.title('逐步预测误差对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('rmse_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()

def plot_attention_heatmap(attn_weights, sample_idx=0):
    """
    attn_weights: (B, nhead, W, W) 注意力权重
    """
    attn = attn_weights[sample_idx].mean(dim=0).cpu().numpy()  # (W, W)
    plt.figure(figsize=(8, 8))
    plt.imshow(attn, cmap='viridis', aspect='auto')
    plt.xlabel('导数分支时间步 (Key)')
    plt.ylabel('主干分支时间步 (Query)')
    plt.title('交叉注意力权重热力图')
    plt.colorbar(label='注意力权重')
    plt.savefig('attention_heatmap.png', dpi=150, bbox_inches='tight')
    plt.show()

def plot_phase_portrait(y_true, y_pred, steps=200):
    """在洛伦兹吸引子上叠加预测轨迹"""
    fig = plt.figure(figsize=(12, 5))

    ax1 = fig.add_subplot(121, projection='3d')
    ax1.plot(y_true[:steps, 0], y_true[:steps, 1],
             y_true[:steps, 2], 'b-', alpha=0.7, label='真实')
    ax1.plot(y_pred[:steps, 0], y_pred[:steps, 1],
             y_pred[:steps, 2], 'r--', alpha=0.7, label='预测')
    ax1.set_title('3D 相空间')
    ax1.legend()

    ax2 = fig.add_subplot(122)
    ax2.plot(y_true[:steps, 0], y_true[:steps, 2],
             'b-', alpha=0.5, label='真实')
    ax2.plot(y_pred[:steps, 0], y_pred[:steps, 2],
             'r--', alpha=0.5, label='预测')
    ax2.set_xlabel('x')
    ax2.set_ylabel('z')
    ax2.set_title('x-z 投影')
    ax2.legend()

    plt.tight_layout()
    plt.savefig('phase_portrait.png', dpi=150, bbox_inches='tight')
    plt.show()
```

---

## 8. 预期结果与成功标准

### 8.1 定量目标

| 指标 | 基线 LSTM | 基线 Transformer | DANN-LA（预期） |
|------|-----------|-----------------|----------------|
| VPT（步数） | 8–12 | 10–15 | 15–20+ |
| 收敛 epoch | ~200 | ~180 | ~100–120 |
| 测试 RMSE (第10步) | 参考值 | 0.8–0.95× 参考 | 0.5–0.7× 参考 |

### 8.2 成功标准

实验满足以下**至少一项**（跨5个种子的配对 t 检验 p < 0.05）即视为成功：

1. **VPT 提升 ≥ 30%**：相对于最佳基线
2. **收敛速度提升 ≥ 30%**：达到基线最佳验证损失所需的更少 epoch
3. **注意力权重可解释性**：在平稳区域高权重、在混沌过渡区低权重

### 8.3 统计检验代码

```python
from scipy import stats

def statistical_test(vpt_proposed, vpt_baseline):
    """
    vpt_proposed: list of 5 VPT values (5 seeds)
    vpt_baseline: list of 5 VPT values (5 seeds)
    """
    t_stat, p_value = stats.ttest_rel(vpt_proposed, vpt_baseline)
    improvement = (np.mean(vpt_proposed) - np.mean(vpt_baseline)) / np.mean(vpt_baseline) * 100

    print(f"DANN-LA VPT: {np.mean(vpt_proposed):.2f} ± {np.std(vpt_proposed):.2f}")
    print(f"Baseline VPT: {np.mean(vpt_baseline):.2f} ± {np.std(vpt_baseline):.2f}")
    print(f"提升: {improvement:.1f}%")
    print(f"t-statistic: {t_stat:.4f}")
    print(f"p-value: {p_value:.6f}")
    print(f"显著 (p<0.05): {'是' if p_value < 0.05 else '否'}")
```

---

## 9. 可复现性清单

### 9.1 环境依赖

```
# requirements.txt
torch>=2.0
numpy>=1.24
scipy>=1.10
matplotlib>=3.7
pandas>=2.0
tqdm
tensorboard
pyyaml
```

### 9.2 项目结构

```
dann_la/
├── data/
│   ├── generate_lorenz.py          # 数据生成
│   └── dataset.py                  # PyTorch Dataset
├── models/
│   ├── baseline_lstm.py            # 基线 LSTM
│   ├── baseline_transformer.py     # 基线 Transformer
│   ├── dann_la.py                  # 提出模型（完整版）
│   └── dann_la_add.py              # 消融模型（加法版）
├── train.py                        # 统一训练脚本
├── evaluate.py                     # 评估 + 可视化
├── config.yaml                     # 所有超参数
├── run_all.sh                      # 完整实验运行器
├── requirements.txt
└── README.md
```

### 9.3 配置文件

```yaml
# config.yaml
data:
  sigma: 10.0
  rho: 28.0
  beta: 2.6667
  dt_sim: 0.01
  dt: 0.02
  T: 200.0
  T_trans: 20.0
  window: 50
  horizon: 25

training:
  optimizer: adamw
  lr: 0.001
  weight_decay: 0.0001
  scheduler: cosine
  T_max: 300
  eta_min: 0.000001
  batch_size: 64
  max_epochs: 300
  patience: 30
  grad_clip: 1.0
  seeds: [42, 123, 456, 789, 1024]

loss:
  alpha_max: 0.3
  beta_max: 0.1
  warmup_epochs: 50

models:
  baseline_lstm:
    hidden: 128
    num_layers: 2
  baseline_transformer:
    d_model: 128
    nhead: 4
    num_layers: 4
    dim_ff: 256
  dann_la:
    d_main: 128
    d_deriv: 64
    main_layers: 2
    nhead: 4
```

### 9.4 完整实验运行脚本

```bash
#!/bin/bash
# run_all.sh — 一键运行全部实验

set -e

echo "========== 步骤1: 生成数据 =========="
python data/generate_lorenz.py

echo "========== 步骤2: 训练基线 LSTM =========="
for seed in 42 123 456 789 1024; do
    python train.py --model baseline_lstm --seed $seed
done

echo "========== 步骤3: 训练基线 Transformer =========="
for seed in 42 123 456 789 1024; do
    python train.py --model baseline_transformer --seed $seed
done

echo "========== 步骤4: 训练 DANN-LA (加法版) =========="
for seed in 42 123 456 789 1024; do
    python train.py --model dann_la_add --seed $seed
done

echo "========== 步骤5: 训练 DANN-LA (完整版) =========="
for seed in 42 123 456 789 1024; do
    python train.py --model dann_la --seed $seed
done

echo "========== 步骤6: 评估所有模型 =========="
python evaluate.py --all

echo "========== 步骤7: 统计检验 =========="
python evaluate.py --stat-test

echo "========== 完成 =========="
```

### 9.5 关键实现注意事项

1. 随机种子必须同时设置 `torch`、`numpy` 和 CUDA（`torch.backends.cudnn.deterministic = True`）
2. 导数标签来自解析洛伦兹方程，**不是**有限差分
3. 所有模型使用相同的数据划分、相同的优化器设置、相同的早停标准
4. 梯度裁剪 `max_norm=1.0` 对所有模型统一应用
5. 结果报告为5个随机种子的均值和标准差
6. 参数量必须在结果中报告，确认公平性

---

## 10. 逐步执行计划

| 步骤 | 任务 | 验证标准 | 预计时间 |
|------|------|----------|----------|
| 1 | **生成洛伦兹数据** | 9,000个样本，3D状态+3D导数 | 1分钟 |
| 2 | **验证数据质量** | 绘制相图(x vs z)；解析导数与有限差分误差 < 1e-4 | 10分钟 |
| 3 | **训练基线 LSTM** | 5个种子，记录训练曲线和最佳检查点 | 1–2小时 |
| 4 | **训练基线 Transformer** | 5个种子，同样协议 | 1–2小时 |
| 5 | **训练 DANN-LA（加法版）** | 5个种子，消融模型 | 1–2小时 |
| 6 | **训练 DANN-LA（完整版）** | 5个种子，完整提出模型 | 1–2小时 |
| 7 | **评估所有模型** | 计算 MSE(k), RMSE(k), VPT | 30分钟 |
| 8 | **统计检验** | 配对 t 检验，报告 p 值 | 10分钟 |
| 9 | **可视化** | 注意力热力图、相图、导数散点图、损失曲线 | 30分钟 |
| 10 | **撰写报告** | 汇编结果表格和图表 | 2–4小时 |

**总预计时间**：约 8–12 小时（含 GPU 训练）

---

## 11. 后续扩展方向

如果核心实验成功，建议以下扩展：

- **多阶导数**：扩展导数分支输出 (y', y'')，使用两层堆叠 LSTM，第二层追踪第一层 cell state 的变化率
- **真实世界时间序列**：将 DANN-LA 应用于金融数据（股价）、气象站（温度、气压、湿度）、生理信号（ECG）
- **自适应预测时域**：利用注意力权重作为置信信号，动态决定何时停止预测（低置信度 = 停止预测）
- **Neural ODE 对比**：对比 DANN-LA 与 Neural ODE 方法，理解离散导数增强与连续时间建模之间的权衡
- **Lyapunov 指数估计**：利用学习到的导数模块估计局部 Lyapunov 指数，与已知解析值（λ ≈ 0.9056）对比
- **Sobolev 正则化**：在自洽性损失的基础上，添加更高阶的 Sobolev 范数约束，进一步提升泛化性

---

*文档结束 — DANN-LA 实验方案 v1.0*
