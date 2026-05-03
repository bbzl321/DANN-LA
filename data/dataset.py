"""
DANN-LA: PyTorch Dataset 实现

统一的滑动窗口数据集，适用于所有混沌系统
"""

import torch
from torch.utils.data import Dataset


class ChaoticSystemDataset(Dataset):
    """混沌系统滑动窗口数据集
    
    每个样本:
        x: (window, dim) 输入序列
        y: (horizon, dim) 预测目标
        d: (window, dim) 导数序列
    """
    def __init__(self, states, derivs, window=50, horizon=25):
        """
        Args:
            states: (N, dim) 标准化状态序列
            derivs: (N, dim) 标准化导数序列
            window: 输入窗口长度
            horizon: 预测时域
        """
        self.states = torch.FloatTensor(states)
        self.derivs = torch.FloatTensor(derivs)
        self.window = window
        self.horizon = horizon
        self.n_samples = len(states) - window - horizon + 1
        
        if self.n_samples <= 0:
            raise ValueError(f"样本数不足: len(states)={len(states)}, "
                           f"window={window}, horizon={horizon}")

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        x = self.states[idx: idx + self.window]                   # (W, dim)
        y = self.states[idx + self.window: idx + self.window + self.horizon]  # (H, dim)
        d = self.derivs[idx: idx + self.window]                   # (W, dim)
        return x, y, d


def create_dataloaders(states_train, derivs_train, 
                       states_val, derivs_val,
                       states_test, derivs_test,
                       window=50, horizon=25, batch_size=64,
                       num_workers=0):
    """创建训练/验证/测试 DataLoader"""
    
    train_dataset = ChaoticSystemDataset(
        states_train, derivs_train, window, horizon
    )
    val_dataset = ChaoticSystemDataset(
        states_val, derivs_val, window, horizon
    )
    test_dataset = ChaoticSystemDataset(
        states_test, derivs_test, window, horizon
    )
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    return train_loader, val_loader, test_loader,
