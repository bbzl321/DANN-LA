# DANN-LA 实验报告 - Phase 1: Lorenz 单系统验证

## 概述

Phase 1 完成 Lorenz-63 系统上的模型验证。实现了 5 个对比模型、数据流水线、训练脚本和评估指标模块。

## 已完成工作

### ✅ 数据生成 (Phase 1.1)
- 5个混沌系统数据生成器：Lorenz-63, Rössler, Chen, Lorenz-96, Mackey-Glass
- 统一的数据格式：states (N,dim) + derivs (N,dim) + metadata
- 时间顺序划分（不打乱）：60% train / 15% val / 25% test
- 训练集标准化，导数用相同缩放

### ✅ 模型架构 (Phase 1.2)
公平参数量对比 (~200K)：

| 模型 | 参数量 (dim=3) | 关键组件 |
|------|---------------|---------|
| Baseline LSTM | 209,867 | 2层 LSTM (128) + 线性投影 |
| Baseline Transformer | 176,619 | 2层 Transformer (96) + 位置编码 |
| **DANN-LA (Full)** | **195,198** | 主干LSTM(96) + 导数LSTM(48) + 交叉注意力(4头) |
| DANN-LA (Add) | 171,870 | 加法融合消融版 |
| DANN-LA (NoDeriv) | 156,651 | 无导数分支消融版 |

### ✅ 训练脚本 (Phase 1.3)
- 统一训练循环：AdamW + CosineAnnealingLR + 早停
- 三组分损失 + 权重预热
- 5个随机种子交叉验证
- 自动保存检查点 + 训练历史

### ✅ 评估指标 (Phase 1.4)
- **sMAPE**: 对称平均绝对百分比误差
- **RMSE(k)**: 逐步骤 RMSE
- **VPT**: 有效预测时间（步数 / Lyapunov 时间）
- **Spearman ρ**: 秩相关性 | **NRMSE**: 归一化 RMSE
- **D_stsp**: 吸引子几何 KL 散度
- **D_H**: 频谱 Hellinger 距离

## 快速验证结果 (5 epochs, 1 seed)

| 模型 | Val Loss | Test Loss | Δ vs LSTM |
|------|----------|-----------|-----------|
| Baseline LSTM | 0.007534 | 0.009379 | — |
| Baseline Transformer | 0.013340 | 0.015182 | +77% ❌ |
| **DANN-LA (Full)** | **0.004904** | **0.006016** | **-35% ✅** |
| DANN-LA (Add) | 0.008086 | 0.009741 | +7% |
| DANN-LA (NoDeriv) | 0.006559 | 0.008401 | -13% |

**DANN-LA (Full)** 在 5 个 epoch 后即展现最优性能，验证损失比 LSTM 低 35%。

## 下一步 (Phase 2)

1. 运行完整的 300 个 epoch 训练（5 种子）
2. 扩展至所有 5 个混沌系统（多系统 Benchmark）
3. 全面评估（sMAPE, VPT, Spearman, D_stsp, D_H）
4. 统计分析（配对 t 检验）
5. 可视化（RMSE 曲线、注意力热力图、相空间图）
