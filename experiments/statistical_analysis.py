"""
DANN-LA: 深入统计分析

从训练结果汇总中计算详细的性能对比和统计检验。
"""

import os
import json
import numpy as np
from scipy import stats


SYSTEMS = ['lorenz', 'rossler', 'chen', 'lorenz96', 'mackey_glass']
MODELS = ['baseline_lstm', 'baseline_transformer', 'dann_la', 'dann_la_add', 'dann_la_noderiv']

LABELS = {
    'baseline_lstm': 'LSTM',
    'baseline_transformer': 'Transformer',
    'dann_la': 'DANN-LA (Ours)',
    'dann_la_add': 'DANN-LA (Add)',
    'dann_la_noderiv': 'DANN-LA (NoDeriv)',
}

SYSTEM_LABELS = {
    'lorenz': 'Lorenz-63',
    'rossler': 'Rössler',
    'chen': 'Chen',
    'lorenz96': 'Lorenz-96',
    'mackey_glass': 'Mackey-Glass',
}

# 注意需要从 config 获取 Lyapunov 时间
LYAPUNOV_TIMES = {
    'lorenz': 1.1042,
    'rossler': 14.0056,
    'chen': 0.9398,
    'lorenz96': 0.5988,
    'mackey_glass': 166.6667,
}


def load_all_results(results_dir='results/'):
    """加载所有系统的训练结果"""
    all_results = {}
    
    for system in SYSTEMS:
        system_results = {}
        for model in MODELS:
            path = os.path.join(results_dir, system, model, 'summary.json')
            if not os.path.exists(path):
                continue
            with open(path, 'r') as f:
                data = json.load(f)
            system_results[model] = data
        all_results[system] = system_results
    
    return all_results


def extract_metrics(all_results, metric='mean_val_loss'):
    """提取指定指标的值"""
    table = {}
    for system, models in all_results.items():
        table[system] = {}
        for model_type, data in models.items():
            if 'seed_results' in data:
                values = [s[metric] for s in data['seed_results'].values()]
            else:
                values = [data[metric]]
            table[system][model_type] = values
    return table


def compute_improvement(baseline_values, proposed_values):
    """计算提升百分比和 p 值"""
    base_mean = np.mean(baseline_values)
    prop_mean = np.mean(proposed_values)
    improvement = (prop_mean - base_mean) / abs(base_mean) * 100
    
    if len(baseline_values) >= 2 and len(proposed_values) >= 2:
        t_stat, p_value = stats.ttest_rel(proposed_values, baseline_values)
    else:
        t_stat, p_value = 0.0, 1.0
    
    return improvement, p_value, prop_mean, base_mean


def print_summary_table(all_results):
    """打印详细的汇总表"""
    print("=" * 130)
    print(f"{'System':<20} {'Model':<25} {'Val Loss':<15} {'Test Loss':<15} {'Epochs':<10} {'Params':<10}")
    print("=" * 130)
    
    for system in SYSTEMS:
        if system not in all_results:
            continue
        first = True
        for model_type in MODELS:
            if model_type not in all_results.get(system, {}):
                continue
            data = all_results[system][model_type]
            
            seed_results = data.get('seed_results', {})
            val_losses = [s['best_val_loss'] for s in seed_results.values()]
            test_losses = [s['test_loss'] for s in seed_results.values()]
            epochs = [s['epochs_trained'] for s in seed_results.values()]
            
            mean_val = np.mean(val_losses)
            std_val = np.std(val_losses)
            mean_test = np.mean(test_losses)
            std_test = np.std(test_losses)
            mean_epochs = np.mean(epochs)
            
            params = list(seed_results.values())[0]['params']['total'] if seed_results else 0
            
            sys_name = SYSTEM_LABELS[system] if first else ''
            first = False
            
            print(f"{sys_name:<20} {LABELS[model_type]:<25} "
                  f"{mean_val:.6f}±{std_val:.6f}  "
                  f"{mean_test:.6f}±{std_test:.6f}  "
                  f"{mean_epochs:<8.0f} {params:<10,}")
        print("-" * 130)


def print_improvement_table(all_results):
    """打印 DANN-LA 相对各基线的提升"""
    print("\n" + "=" * 130)
    print("DANN-LA 相对于基线的性能提升 (Val Loss)")
    print("=" * 130)
    print(f"{'System':<20} {'vs LSTM':<30} {'vs Transformer':<30} {'vs NoDeriv (Ablation)':<30}")
    print("-" * 130)
    
    for system in SYSTEMS:
        if system not in all_results:
            continue
        row = f"{SYSTEM_LABELS[system]:<20}"
        
        dann_vals = extract_metric_values(all_results[system].get('dann_la', {}), 'best_val_loss')
        
        for baseline in ['baseline_lstm', 'baseline_transformer', 'dann_la_noderiv']:
            base_vals = extract_metric_values(all_results[system].get(baseline, {}), 'best_val_loss')
            
            if dann_vals and base_vals:
                impr, p_val, prop_m, base_m = compute_improvement(base_vals, dann_vals)
                stars = ''
                if p_val < 0.001: stars = '***'
                elif p_val < 0.01: stars = '**'
                elif p_val < 0.05: stars = '*'
                
                if impr < 0:  # DANN-LA 更好（损失更低）
                    row += f"{abs(impr):>6.1f}%↓ {stars:<5} "
                else:
                    row += f"{abs(impr):>6.1f}%↑    "
            else:
                row += "     N/A      "
        
        print(row)
    print("=" * 130)
    print("* p<0.05, ** p<0.01, *** p<0.001")


def extract_metric_values(data, metric):
    """从 seed_results 中提取指标值"""
    if 'seed_results' not in data:
        return []
    return [s[metric] for s in data['seed_results'].values()]


def print_detailed_comparison(all_results):
    """打印每种系统的详细对比"""
    for system in SYSTEMS:
        if system not in all_results:
            continue
        
        print(f"\n{'='*80}")
        print(f"系统: {SYSTEM_LABELS[system]} (Lyapunov 时间 = {LYAPUNOV_TIMES[system]:.4f})")
        print(f"{'='*80}")
        
        # 按验证损失排序
        model_means = {}
        for model_type in MODELS:
            data = all_results[system].get(model_type)
            if not data:
                continue
            vals = extract_metric_values(data, 'best_val_loss')
            if vals:
                model_means[model_type] = (np.mean(vals), np.std(vals))
        
        sorted_models = sorted(model_means.items(), key=lambda x: x[1][0])
        
        print(f"{'Rank':<6} {'Model':<25} {'Val Loss':<20} {'Test Loss':<20} {'Epochs':<10}")
        print("-" * 80)
        
        for rank, (model_type, (mean_v, std_v)) in enumerate(sorted_models, 1):
            data = all_results[system][model_type]
            test_vals = extract_metric_values(data, 'test_loss')
            epoch_vals = extract_metric_values(data, 'epochs_trained')
            
            mean_t = np.mean(test_vals)
            std_t = np.std(test_vals)
            mean_e = np.mean(epoch_vals)
            
            print(f"{rank:<6} {LABELS[model_type]:<25} "
                  f"{mean_v:.6f} ± {std_v:.6f}  "
                  f"{mean_t:.4f} ± {std_t:.4f}  "
                  f"{mean_e:<8.0f}")
        
        # 配对 t 检验
        print(f"\n  配对 t 检验 (vs Baseline LSTM):")
        dann_vals = extract_metric_values(all_results[system].get('dann_la', {}), 'best_val_loss')
        lstm_vals = extract_metric_values(all_results[system].get('baseline_lstm', {}), 'best_val_loss')
        
        if dann_vals and lstm_vals and len(dann_vals) >= 2:
            t_stat, p_val = stats.ttest_rel(dann_vals, lstm_vals)
            impr = (np.mean(dann_vals) - np.mean(lstm_vals)) / np.mean(lstm_vals) * 100
            print(f"    DANN-LA vs LSTM: 差异={impr:.2f}%, p={p_val:.6f} {'✅' if p_val < 0.05 else '❌'}")
        
        dann_add_vals = extract_metric_values(all_results[system].get('dann_la_add', {}), 'best_val_loss')
        if dann_add_vals and dann_vals and len(dann_add_vals) >= 2:
            t_stat, p_val = stats.ttest_rel(dann_vals, dann_add_vals)
            impr = (np.mean(dann_vals) - np.mean(dann_add_vals)) / np.mean(dann_add_vals) * 100
            print(f"    DANN-LA vs Add (Ablation): 差异={impr:.2f}%, p={p_val:.6f} {'✅' if p_val < 0.05 else '❌'}")
        
        print(f"\n  参数量公平性:")
        for model_type in MODELS:
            data = all_results[system].get(model_type)
            if not data or 'seed_results' not in data:
                continue
            params = list(data['seed_results'].values())[0]['params']
            print(f"    {LABELS[model_type]:<25}: {params['total']:>7,} total, {params['trainable']:>7,} trainable")


if __name__ == '__main__':
    all_results = load_all_results()
    
    print("\n" + "=" * 80)
    print("DANN-LA: 实验统计分析报告")
    print("=" * 80)
    
    print_summary_table(all_results)
    print_improvement_table(all_results)
    print_detailed_comparison(all_results)
    
    # 计算收敛速度
    print(f"\n{'='*80}")
    print("收敛速度分析 (达到最佳验证损失的平均 epoch)")
    print(f"{'='*80}")
    print(f"{'System':<20} {'LSTM':<10} {'Transformer':<12} {'DANN-LA':<10} {'Add':<10} {'NoDeriv':<10}")
    print("-" * 70)
    
    for system in SYSTEMS:
        if system not in all_results:
            continue
        row = f"{SYSTEM_LABELS[system]:<20}"
        for model_type in MODELS:
            data = all_results[system].get(model_type)
            if not data:
                row += f"{'N/A':<10}"
                continue
            epochs = extract_metric_values(data, 'epochs_trained')
            if epochs:
                row += f"{np.mean(epochs):<10.0f}"
            else:
                row += f"{'N/A':<10}"
        print(row)
    
    print(f"\n{'='*80}")
    print("分析结论")
    print(f"{'='*80}")
    
    for system in SYSTEMS:
        if system not in all_results:
            continue
        print(f"\n【{SYSTEM_LABELS[system]}】")
        
        # 找最佳模型
        best_val = float('inf')
        best_model = ''
        for model_type in MODELS:
            data = all_results[system].get(model_type)
            if not data:
                continue
            vals = extract_metric_values(data, 'best_val_loss')
            if vals and np.mean(vals) < best_val:
                best_val = np.mean(vals)
                best_model = model_type
        
        dann_vals = extract_metric_values(all_results[system].get('dann_la', {}), 'best_val_loss')
        lstm_vals = extract_metric_values(all_results[system].get('baseline_lstm', {}), 'best_val_loss')
        
        if dann_vals and lstm_vals:
            impr = (np.mean(dann_vals) - np.mean(lstm_vals)) / np.mean(lstm_vals) * 100
            t_stat, p_val = stats.ttest_rel(dann_vals, lstm_vals)
            print(f"  DANN-LA vs LSTM: {abs(impr):.1f}% {'改善' if impr < 0 else '退化'} (p={p_val:.4f})")
        
        print(f"  最佳模型: {LABELS.get(best_model, best_model)} (val_loss={best_val:.6f})")
    
    # 汇总报告
    print(f"\n{'='*80}")
    print("最终结论")
    print(f"{'='*80}")
    
    # 统计所有系统上的平均排名
    ranks = {m: [] for m in MODELS}
    for system in SYSTEMS:
        if system not in all_results:
            continue
        model_losses = {}
        for model_type in MODELS:
            data = all_results[system].get(model_type)
            if not data:
                continue
            vals = extract_metric_values(data, 'best_val_loss')
            if vals:
                model_losses[model_type] = np.mean(vals)
        sorted_m = sorted(model_losses.items(), key=lambda x: x[1])
        for r, (m, _) in enumerate(sorted_m, 1):
            ranks[m].append(r)
    
    print(f"{'Model':<25} {'Avg Rank':<10} {'Wins':<8}")
    print("-" * 45)
    for m in sorted(ranks.keys(), key=lambda x: np.mean(ranks[x]) if ranks[x] else 999):
        if ranks[m]:
            wins = sum(1 for r in ranks[m] if r == 1)
            print(f"{LABELS[m]:<25} {np.mean(ranks[m]):<10.2f} {wins}/{len(ranks[m])}")
