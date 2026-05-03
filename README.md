# DANN-LA: Derivative-Augmented Neural Network with LSTM-Attention Architecture

## 项目概述

**DANN-LA** 是一种新颖的时间序列预测架构，通过显式的导数追踪分支（LSTM）与交叉注意力融合机制，提升对混沌动力系统的长期预测能力。

### 核心创新

1. **并行导数追踪分支**：独立的 LSTM 模块专门学习状态变化率（导数），提供丰富的梯度信息
2. **交叉注意力融合**：主干网络（值预测）通过交叉注意力机制从导数分支选择性提取信息
3. **三组分损失函数**：值预测损失 + 导数预测损失 + 自洽性损失，确保物理一致性
4. **Sobolev 正则化**（扩展）：强制导数一致性，加速收敛，提升泛化

## 项目结构

```
dann_la/
├── data/
│   ├── generate_data.py          # 所有动力系统数据生成
│   └── dataset.py                # PyTorch Dataset & DataLoader
├── models/
│   ├── baseline_lstm.py          # 基线 LSTM
│   ├── baseline_transformer.py   # 基线 Transformer
│   ├── dann_la.py                # DANN-LA（完整版）
│   ├── dann_la_add.py            # DANN-LA（加法融合消融）
│   └── dann_la_noderiv.py        # DANN-LA（无导数分支消融）
├── experiments/
│   ├── config.py                 # 全局配置
│   ├── train.py                  # 统一训练脚本
│   ├── evaluate.py               # 评估 + 可视化
│   ├── run_experiments.py        # 批量实验调度器
│   └── benchmark.py              # 多系统 Benchmark 运行
├── results/                      # 实验结果输出
├── reports/                      # 阶段报告
├── requirements.txt
└── README.md
```

## 实验计划（4个阶段）

| 阶段 | 内容 | 预计时间 |
|------|------|----------|
| **Phase 1** | Lorenz 单系统验证 + 消融实验 | 1-2天 |
| **Phase 2** | 多混沌系统 Benchmark（5系统） | 2-3天 |
| **Phase 3** | 真实世界数据 + Sobolev 扩展 | 2-3天 |
| **Phase 4** | 统计分析 + 可视化 + 报告 | 1-2天 |

## 支持的混沌系统

| 系统 | 维度 | 类型 | 数据源 |
|------|------|------|--------|
| Lorenz-63 | 3D | 混沌 ODE | 解析积分 |
| Rössler | 3D | 混沌 ODE | 解析积分 |
| Chen | 3D | 混沌 ODE | 解析积分 |
| Lorenz-96 | 20D | 高维 ODE | 解析积分 |
| Mackey-Glass | 可变 | 时滞 ODE | 解析积分 |

## 评估指标

- **sMAPE**: 对称平均绝对百分比误差（主要指标）
- **RMSE(k)**: 第 k 步均方根误差
- **VPT**: 有效预测时间（Lyapunov 时间归一化）
- **Spearman ρ**: 预测秩相关性
- **D_stsp**: 吸引子几何 KL 散度
- **Lyapunov 时间**: 归一化预测时域

## 环境要求

```
torch>=2.0
numpy>=1.24
scipy>=1.10
matplotlib>=3.7
pandas>=2.0
tqdm
tensorboard
```

## 快速开始

```bash
# 1. 生成所有系统数据
python data/generate_data.py

# 2. 运行单系统实验（Lorenz）
python experiments/run_experiments.py --system lorenz

# 3. 运行全部 Benchmark
python experiments/benchmark.py --all

# 4. 评估结果
python experiments/evaluate.py --all
```

## 对比基线

1. **Baseline LSTM**: 标准2层 LSTM，~200K 参数
2. **Baseline Transformer**: 4层 Transformer 编码器，~200K 参数
3. **DANN-LA (Add)**: 加法融合消融版
4. **DANN-LA (NoDeriv)**: 无导数分支消融版
5. **DANN-LA (Full)**: 完整提出模型
