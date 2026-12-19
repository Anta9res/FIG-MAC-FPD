#!/usr/bin/env python3
"""
子任务1.1: INSPIRED样本提取
从corrected_predictions_full_20251111.csv筛选prediction_corrected='INSPIRED'的样本
"""

import pandas as pd
import os
from pathlib import Path

def extract_inspired_samples():
    """提取INSPIRED样本"""
    
    # 输入输出路径
    input_file = "/path/to/data/analysis_results/corrected_predictions_full_20251111.csv"
    output_dir = "/path/to/data/data/reasoning_project"
    output_file = os.path.join(output_dir, "inspired_samples_raw.csv")
    
    # 创建输出目录
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"开始读取数据: {input_file}")
    
    # 读取CSV,只读取需要的列
    df = pd.read_csv(input_file, usecols=[
        'global_index', 
        'question_paper_id', 
        'solution_id', 
        'similarity',
        'prediction'
    ])
    
    print(f"总样本数: {len(df):,}")
    
    # 检查prediction列的分布
    print("\n原始prediction分布:")
    print(df['prediction'].value_counts())
    
    # 筛选INSPIRED样本
    inspired_df = df[df['prediction'] == 'INSPIRED'].copy()
    
    print(f"\nINSPIRED样本数: {len(inspired_df):,}")
    
    # 检查缺失值
    print("\n检查缺失值:")
    print(inspired_df.isnull().sum())
    
    # 检查ID字段是否有缺失
    missing_ids = inspired_df[
        inspired_df['question_paper_id'].isnull() | 
        inspired_df['solution_id'].isnull()
    ]
    
    if len(missing_ids) > 0:
        print(f"\n⚠️  警告: 发现{len(missing_ids)}个样本缺失ID字段")
        print(missing_ids.head())
    else:
        print("\n✅ 所有样本的ID字段完整")
    
    # 保存结果
    inspired_df.to_csv(output_file, index=False)
    print(f"\n✅ 已保存到: {output_file}")
    
    # 统计信息
    print("\n=== 统计摘要 ===")
    print(f"总样本数: {len(df):,}")
    print(f"INSPIRED样本数: {len(inspired_df):,}")
    print(f"占比: {len(inspired_df)/len(df)*100:.2f}%")
    print(f"预期范围: 52万-56万")
    
    # 验证是否在预期范围
    if 520000 <= len(inspired_df) <= 560000:
        print("✅ 样本数量在预期范围内")
    else:
        print("⚠️  样本数量超出预期范围")
    
    return inspired_df

if __name__ == "__main__":
    inspired_df = extract_inspired_samples()
