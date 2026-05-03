"""
DANN-LA: 批量实验调度器 + Benchmark 运行器

自动运行所有模型在所有系统上的训练和评估。
"""

import os
import sys
import json
import argparse
import time
import subprocess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.config import SYSTEM_CONFIGS, MODEL_CONFIGS, TRAINING_CONFIG


def run_training(system_name, model_type, seeds=None, 
                 data_dir='data/', results_dir='results/'):
    """运行单个训练任务"""
    if seeds is None:
        seeds = TRAINING_CONFIG['seeds']
    
    cmd = f"python experiments/train.py --system {system_name} --model {model_type}"
    
    print(f"\n{'='*60}")
    print(f"运行: {cmd}")
    print(f"{'='*60}")
    
    # 使用子进程运行
    import subprocess
    result = subprocess.run(
        cmd.split(),
        capture_output=True, text=True,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    
    if result.returncode != 0:
        print(f"❌ 失败: {result.stderr}")
        return False
    
    print(result.stdout[-500:] if len(result.stdout) > 500 else result.stdout)
    return True


def run_evaluation(system_name, data_dir='data/', results_dir='results/', 
                   plot=False, stat_test=False):
    """运行评估"""
    cmd = f"python experiments/evaluate.py --system {system_name} --data_dir {data_dir} --results_dir {results_dir}"
    if plot:
        cmd += " --plot"
    if stat_test:
        cmd += " --stat_test"
    
    print(f"\n{'='*60}")
    print(f"评估: {cmd}")
    print(f"{'='*60}")
    
    result = subprocess.run(
        cmd.split(),
        capture_output=True, text=True,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    
    print(result.stdout[-1000:] if len(result.stdout) > 1000 else result.stdout)
    if result.returncode != 0:
        print(f"⚠️ 评估警告: {result.stderr[-500:]}")


def run_all_experiments(systems=None, model_types=None, seeds=None,
                        data_dir='data/', results_dir='results/',
                        plot=True, stat_test=True):
    """运行所有实验"""
    if systems is None:
        systems = list(SYSTEM_CONFIGS.keys())
    if model_types is None:
        model_types = list(MODEL_CONFIGS.keys())
    
    total_tasks = len(systems) * len(model_types) * len(seeds or TRAINING_CONFIG['seeds'])
    print(f"总训练任务数: {total_tasks} ({len(systems)}系统 x {len(model_types)}模型 x {len(seeds or TRAINING_CONFIG['seeds'])}种子)")
    
    t_start = time.time()
    
    for system_name in systems:
        for model_type in model_types:
            success = run_training(system_name, model_type, seeds,
                                  data_dir, results_dir)
            if not success:
                print(f"⚠️ {system_name}/{model_type} 训练失败，继续下一个...")
    
    # 评估所有系统
    for system_name in systems:
        run_evaluation(system_name, data_dir, results_dir, plot, stat_test)
    
    # 汇总评估
    run_evaluation('all', data_dir, results_dir, plot=False, stat_test=False)
    
    t_elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"全部实验完成! 总耗时: {t_elapsed/3600:.2f}小时")
    print(f"{'='*60}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='DANN-LA 批量实验')
    parser.add_argument('--systems', nargs='+', 
                       default=list(SYSTEM_CONFIGS.keys()),
                       choices=list(SYSTEM_CONFIGS.keys()) + ['all'])
    parser.add_argument('--models', nargs='+',
                       default=list(MODEL_CONFIGS.keys()),
                       choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument('--seeds', type=int, nargs='+', default=None)
    parser.add_argument('--data_dir', type=str, default='data/')
    parser.add_argument('--results_dir', type=str, default='results/')
    parser.add_argument('--quick', action='store_true', 
                       help='快速模式：仅1个种子，1个epoch用于验证')
    
    args = parser.parse_args()
    
    if args.quick:
        # 快速验证模式
        TRAINING_CONFIG['seeds'] = [42]
        TRAINING_CONFIG['max_epochs'] = 5
        TRAINING_CONFIG['patience'] = 100
    
    systems = args.systems
    if 'all' in systems:
        systems = list(SYSTEM_CONFIGS.keys())
    
    seeds = args.seeds or TRAINING_CONFIG['seeds']
    
    for system_name in systems:
        for model_type in args.models:
            from experiments.train import train_system
            summary = train_system(
                system_name, model_type, seeds=seeds,
                data_dir=args.data_dir, results_dir=args.results_dir
            )
            print(f"  {system_name}/{model_type}: val_loss={summary['mean_val_loss']:.6f}±{summary['std_val_loss']:.6f}")
    
    print(f"\n所有实验完成!")
