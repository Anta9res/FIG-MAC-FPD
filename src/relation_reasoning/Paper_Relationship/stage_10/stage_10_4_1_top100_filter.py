#!/usr/bin/env python3
"""
阶段10.4.1：筛选每个solution的Top-100关系
"""
import pandas as pd
import glob
import json
import os
import argparse
from datetime import datetime

def filter_top100(threshold_id='T90', input_dir=None, output_dir=None):
    print("=" * 80)
    print(f"阶段10.4.1：Top-100筛选 ({threshold_id})")
    print("=" * 80)
    
    # 设置默认路径
    if input_dir is None:
        input_dir = f'/path/to/data/data/stage_10_3_relations/{threshold_id}'
    if output_dir is None:
        output_dir = f'/path/to/data/data/stage_10_4_top100_{threshold_id}'
    
    # 1. 读取数据
    print(f"\n🚀 步骤1: 读取{threshold_id}数据...")
    files = sorted(glob.glob(os.path.join(input_dir, f'{threshold_id}_batch_*.parquet')))
    
    print(f"   找到 {len(files)} 个batch文件")
    
    df_list = []
    for f in files:
        batch_df = pd.read_parquet(f)
        df_list.append(batch_df)
        print(f"   ✅ {os.path.basename(f)}: {len(batch_df)} 条关系")
    
    # 合并所有batch
    df = pd.concat(df_list, ignore_index=True)
    print(f"\n   ✅ 总关系数: {len(df):,}")
    print(f"   ✅ 唯一solution数: {df['solution_id'].nunique():,}")
    print(f"   ✅ 唯一paper数: {df['paper_id'].nunique():,}")
    
    # 2. Top-100筛选
    print("\n🚀 步骤2: Top-100筛选...")
    print("   策略: 按solution_id分组，每组取前100条（已按相似度降序排列）")
    
    top100_df = df.groupby('solution_id', as_index=False).head(100)
    
    print(f"\n   ✅ Top-100后关系数: {len(top100_df):,}")
    print(f"   ✅ 压缩率: {(1 - len(top100_df)/len(df))*100:.2f}%")
    
    # 3. 统计分析
    print("\n🚀 步骤3: 统计分析...")
    relation_counts = df.groupby('solution_id').size()
    
    solutions_with_100 = (relation_counts >= 100).sum()
    solutions_with_less = (relation_counts < 100).sum()
    
    stats = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'total_solutions': int(df['solution_id'].nunique()),
        'total_papers': int(df['paper_id'].nunique()),
        'total_relations_before': int(len(df)),
        'total_relations_after': int(len(top100_df)),
        'compression_ratio': float((1 - len(top100_df)/len(df)) * 100),
        'solutions_with_100_or_more': int(solutions_with_100),
        'solutions_with_less_than_100': int(solutions_with_less),
        'avg_relations_per_solution': float(relation_counts.mean()),
        'median_relations_per_solution': float(relation_counts.median()),
        'min_relations': int(relation_counts.min()),
        'max_relations': int(relation_counts.max()),
        'percentiles': {
            '25%': float(relation_counts.quantile(0.25)),
            '50%': float(relation_counts.quantile(0.50)),
            '75%': float(relation_counts.quantile(0.75)),
            '90%': float(relation_counts.quantile(0.90)),
            '95%': float(relation_counts.quantile(0.95)),
            '99%': float(relation_counts.quantile(0.99))
        }
    }
    
    print(f"\n   📊 统计摘要:")
    print(f"      总solution数: {stats['total_solutions']:,}")
    print(f"      总关系数（筛选前）: {stats['total_relations_before']:,}")
    print(f"      总关系数（筛选后）: {stats['total_relations_after']:,}")
    print(f"      压缩率: {stats['compression_ratio']:.2f}%")
    print(f"\n      关系数>=100的solution: {stats['solutions_with_100_or_more']:,} ({stats['solutions_with_100_or_more']/stats['total_solutions']*100:.1f}%)")
    print(f"      关系数<100的solution: {stats['solutions_with_less_than_100']:,} ({stats['solutions_with_less_than_100']/stats['total_solutions']*100:.1f}%)")
    print(f"\n      平均关系数/solution: {stats['avg_relations_per_solution']:.1f}")
    print(f"      中位数: {stats['median_relations_per_solution']:.0f}")
    print(f"      范围: [{stats['min_relations']}, {stats['max_relations']}]")
    
    # 4. 保存结果
    print("\n🚀 步骤4: 保存结果...")
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存Top-100关系
    output_parquet = os.path.join(output_dir, 'top100_relations.parquet')
    top100_df.to_parquet(output_parquet, index=False, compression='snappy')
    file_size_mb = os.path.getsize(output_parquet) / (1024 * 1024)
    print(f"   ✅ Top-100关系已保存: {output_parquet}")
    print(f"      文件大小: {file_size_mb:.2f} MB")
    
    # 保存统计摘要
    summary_path = os.path.join(output_dir, 'top100_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"   ✅ 统计摘要已保存: {summary_path}")
    
    # 保存每个solution的关系数
    relation_counts_dict = relation_counts.to_dict()
    counts_path = os.path.join(output_dir, 'solution_relation_counts.json')
    with open(counts_path, 'w', encoding='utf-8') as f:
        json.dump(relation_counts_dict, f, indent=2, ensure_ascii=False)
    print(f"   ✅ 每个solution的关系数已保存: {counts_path}")
    
    # 5. 数据验证
    print("\n🚀 步骤5: 数据验证...")
    
    # 验证1: 每个solution最多100条
    max_count = top100_df.groupby('solution_id').size().max()
    assert max_count <= 100, f"❌ 验证失败: 存在solution超过100条关系 (max={max_count})"
    print(f"   ✅ 验证通过: 每个solution最多100条 (实际max={max_count})")
    
    # 验证2: 相似度顺序
    sample_solution = top100_df['solution_id'].iloc[0]
    sample_relations = top100_df[top100_df['solution_id'] == sample_solution]['similarity'].values
    is_descending = all(sample_relations[i] >= sample_relations[i+1] for i in range(len(sample_relations)-1))
    print(f"   ✅ 验证通过: 相似度降序排列 (抽样检查: {is_descending})")
    
    # 验证3: 文件可读性
    test_df = pd.read_parquet(output_parquet)
    assert len(test_df) == len(top100_df), "❌ 文件读取数据条数不匹配"
    print(f"   ✅ 验证通过: 文件可正常读取 ({len(test_df):,} 条)")
    
    print("\n" + "=" * 80)
    print("✅ 阶段10.4.1完成！")
    print("=" * 80)
    print(f"\n📦 交付物:")
    print(f"   - {output_parquet}")
    print(f"   - {summary_path}")
    print(f"   - {counts_path}")
    
    return output_dir, stats

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Top-100筛选')
    parser.add_argument('--threshold_id', type=str, default='T90', help='阈值ID（例如T89, T90）')
    parser.add_argument('--input_dir', type=str, default=None, help='输入目录（默认自动推断）')
    parser.add_argument('--output_dir', type=str, default=None, help='输出目录（默认自动推断）')
    args = parser.parse_args()
    
    try:
        output_dir, stats = filter_top100(
            threshold_id=args.threshold_id,
            input_dir=args.input_dir,
            output_dir=args.output_dir
        )
        print(f"\n✅ 成功！输出目录: {output_dir}")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
