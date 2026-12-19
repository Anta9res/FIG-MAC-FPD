#!/usr/bin/env python3
"""
阶段10.5.1：Top-50筛选（应用min=10机制）
"""
import pandas as pd
import glob
import json
import os
import argparse
from datetime import datetime

def filter_with_min(df, threshold, top_k=50, min_k=10):
    """
    对每个solution应用新筛选机制
    
    Args:
        df: DataFrame包含所有关系（已按solution_id和相似度排序）
        threshold: 相似度阈值
        top_k: 最多保留的关系数（默认50）
        min_k: 最少保留的关系数（默认10）
    
    Returns:
        filtered_df: 筛选后的DataFrame
    """
    results = []
    
    for solution_id, group in df.groupby('solution_id'):
        # 已按相似度降序排列，取Top-K
        top_relations = group.head(top_k)
        
        # 分离>=阈值和<阈值的关系
        above = top_relations[top_relations['similarity'] >= threshold]
        below = top_relations[top_relations['similarity'] < threshold]
        
        # 应用Min-K规则
        if len(above) >= min_k:
            # Case A: >=阈值的关系已足够，只保留>=阈值的
            selected = above
        else:
            # Case B: >=阈值不足min_k，补充<阈值的关系
            needed = min_k - len(above)
            selected = pd.concat([above, below.head(needed)])
        
        results.append(selected)
    
    return pd.concat(results, ignore_index=True)


def analyze_filtered_data(df, threshold, threshold_name):
    """分析筛选后的数据"""
    relation_counts = df.groupby('solution_id').size()
    
    stats = {
        'threshold_name': threshold_name,
        'threshold_value': float(threshold),
        'total_relations': int(len(df)),
        'total_solutions': int(df['solution_id'].nunique()),
        'total_papers': int(df['paper_id'].nunique()),
        'avg_relations_per_solution': float(len(df) / df['solution_id'].nunique()),
        'median_relations_per_solution': float(relation_counts.median()),
        'min_relations': int(relation_counts.min()),
        'max_relations': int(relation_counts.max()),
        
        # 按solution统计
        'solutions_with_50': int((relation_counts == 50).sum()),
        'solutions_with_10_49': int(((relation_counts >= 10) & (relation_counts < 50)).sum()),
        'solutions_with_less_10': int((relation_counts < 10).sum()),
        
        # 阈值统计
        'relations_above_threshold': int((df['similarity'] >= threshold).sum()),
        'relations_below_threshold': int((df['similarity'] < threshold).sum()),
        'pct_above_threshold': float((df['similarity'] >= threshold).sum() / len(df) * 100),
        'pct_below_threshold': float((df['similarity'] < threshold).sum() / len(df) * 100),
        
        # 百分位数
        'percentiles': {
            '25%': float(relation_counts.quantile(0.25)),
            '50%': float(relation_counts.quantile(0.50)),
            '75%': float(relation_counts.quantile(0.75)),
            '90%': float(relation_counts.quantile(0.90)),
            '95%': float(relation_counts.quantile(0.95)),
            '99%': float(relation_counts.quantile(0.99))
        }
    }
    
    return stats


def main(threshold_id='T89', threshold=0.5788, top_k=50, min_k=10):
    print("=" * 80)
    print(f"阶段10.5.1：Top-{top_k}筛选（min={min_k}机制）")
    print("=" * 80)
    print(f"\n参数配置：")
    print(f"   阈值ID: {threshold_id}")
    print(f"   阈值: {threshold}")
    print(f"   Top-K: {top_k}")
    print(f"   Min-K: {min_k}")
    
    # 1. 读取原始数据
    print(f"\n🚀 步骤1: 读取{threshold_id}原始数据...")
    input_dir = f'/path/to/data/data/stage_10_3_relations/{threshold_id}'
    files = sorted(glob.glob(os.path.join(input_dir, f'{threshold_id}_batch_*.parquet')))
    
    print(f"   找到 {len(files)} 个batch文件")
    
    df_list = []
    for f in files:
        batch_df = pd.read_parquet(f)
        df_list.append(batch_df)
        print(f"   ✅ {os.path.basename(f)}: {len(batch_df):,} 条关系")
    
    df = pd.concat(df_list, ignore_index=True)
    print(f"\n   ✅ 总关系数: {len(df):,}")
    print(f"   ✅ 唯一solution数: {df['solution_id'].nunique():,}")
    print(f"   ✅ 唯一paper数: {df['paper_id'].nunique():,}")
    
    # 2. 应用新筛选机制
    print(f"\n🚀 步骤2: 应用Top-{top_k}筛选（min={min_k}）...")
    filtered_df = filter_with_min(df, threshold, top_k=top_k, min_k=min_k)
    
    print(f"\n   ✅ 筛选后关系数: {len(filtered_df):,}")
    print(f"   ✅ 压缩率: {(1 - len(filtered_df)/len(df))*100:.2f}%")
    
    # 3. 统计分析
    print(f"\n🚀 步骤3: 统计分析...")
    stats = analyze_filtered_data(filtered_df, threshold, threshold_id)
    
    print(f"\n   📊 统计摘要:")
    print(f"      总solution数: {stats['total_solutions']:,}")
    print(f"      总关系数: {stats['total_relations']:,}")
    print(f"      总paper数: {stats['total_papers']:,}")
    print(f"      平均关系数/solution: {stats['avg_relations_per_solution']:.1f}")
    print(f"      中位数: {stats['median_relations_per_solution']:.0f}")
    print(f"      范围: [{stats['min_relations']}, {stats['max_relations']}]")
    
    print(f"\n   📊 Solution分布:")
    print(f"      关系数=50: {stats['solutions_with_50']:,} ({stats['solutions_with_50']/stats['total_solutions']*100:.1f}%)")
    print(f"      关系数10-49: {stats['solutions_with_10_49']:,} ({stats['solutions_with_10_49']/stats['total_solutions']*100:.1f}%)")
    print(f"      关系数<10: {stats['solutions_with_less_10']:,} ({stats['solutions_with_less_10']/stats['total_solutions']*100:.1f}%)")
    
    print(f"\n   📊 阈值分布:")
    print(f"      >=阈值: {stats['relations_above_threshold']:,} ({stats['pct_above_threshold']:.2f}%)")
    print(f"      <阈值: {stats['relations_below_threshold']:,} ({stats['pct_below_threshold']:.2f}%)")
    
    # 4. 保存结果
    print(f"\n🚀 步骤4: 保存结果...")
    output_dir = f'/path/to/data/data/stage_10_5_top{top_k}'
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存筛选后的数据
    output_parquet = os.path.join(output_dir, f'{threshold_id.lower()}_top{top_k}_min{min_k}.parquet')
    filtered_df.to_parquet(output_parquet, index=False, compression='snappy')
    file_size_mb = os.path.getsize(output_parquet) / (1024 * 1024)
    print(f"   ✅ 筛选后数据已保存: {output_parquet}")
    print(f"      文件大小: {file_size_mb:.2f} MB")
    
    # 保存统计信息
    stats_path = os.path.join(output_dir, f'{threshold_id.lower()}_stats.json')
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"   ✅ 统计信息已保存: {stats_path}")
    
    # 保存每个solution的关系数
    relation_counts = filtered_df.groupby('solution_id').size().to_dict()
    counts_path = os.path.join(output_dir, f'{threshold_id.lower()}_solution_counts.json')
    with open(counts_path, 'w', encoding='utf-8') as f:
        json.dump(relation_counts, f, indent=2, ensure_ascii=False)
    print(f"   ✅ Solution关系数已保存: {counts_path}")
    
    print("\n" + "=" * 80)
    print(f"✅ {threshold_id} Top-{top_k}筛选完成！")
    print("=" * 80)
    print(f"\n📦 交付物:")
    print(f"   - {output_parquet}")
    print(f"   - {stats_path}")
    print(f"   - {counts_path}")
    
    return filtered_df, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Top-K筛选（min机制）')
    parser.add_argument('--threshold_id', type=str, default='T89', help='阈值ID')
    parser.add_argument('--threshold', type=float, default=0.5788, help='阈值数值')
    parser.add_argument('--top_k', type=int, default=50, help='最多保留的关系数')
    parser.add_argument('--min_k', type=int, default=10, help='最少保留的关系数')
    args = parser.parse_args()
    
    try:
        filtered_df, stats = main(
            threshold_id=args.threshold_id,
            threshold=args.threshold,
            top_k=args.top_k,
            min_k=args.min_k
        )
        print(f"\n✅ 成功！")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
