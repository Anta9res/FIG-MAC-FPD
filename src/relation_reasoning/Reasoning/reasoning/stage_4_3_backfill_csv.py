#!/usr/bin/env python3
"""
阶段4.3: 回填原始CSV
在原始CSV中添加INSPIRED_reasoning列
"""

import pandas as pd
from pathlib import Path


def main():
    """主函数"""
    print("\n" + "="*80)
    print("🚀 阶段4.3: 回填原始CSV")
    print("="*80)
    
    # 步骤1: 加载合并的reasoning结果
    print("\n步骤1: 加载reasoning结果...")
    merged_file = '/path/to/data/data/reasoning_project/reasoning_results_merged.csv'
    reasoning_df = pd.read_csv(merged_file)
    print(f"  reasoning样本数: {len(reasoning_df)}")
    
    # 创建映射字典
    print("\n步骤2: 创建reasoning映射...")
    reasoning_map = dict(zip(reasoning_df['global_index'], reasoning_df['reasoning']))
    print(f"  映射条目数: {len(reasoning_map)}")
    
    # 步骤3: 加载原始CSV
    print("\n步骤3: 加载原始CSV...")
    original_file = '/path/to/data/analysis_results/corrected_predictions_full_20251111.csv'
    print(f"  文件: {original_file}")
    
    df = pd.read_csv(original_file)
    print(f"  原始总行数: {len(df)}")
    
    # 步骤4: 添加新列并填充
    print("\n步骤4: 添加INSPIRED_reasoning列...")
    df['INSPIRED_reasoning'] = df['global_index'].map(reasoning_map).fillna('')
    
    # 验证填充
    filled_count = (df['INSPIRED_reasoning'] != '').sum()
    print(f"  已填充行数: {filled_count}")
    
    # 步骤5: 保存最终CSV
    print("\n步骤5: 保存最终CSV...")
    output_file = '/path/to/data/analysis_results/corrected_predictions_with_reasoning_20251112.csv'
    df.to_csv(output_file, index=False, encoding='utf-8')
    
    file_size = Path(output_file).stat().st_size / 1024 / 1024
    print(f"  ✅ 已保存: {output_file}")
    print(f"  文件大小: {file_size:.2f} MB")
    print(f"  总行数: {len(df)}")
    
    # 步骤6: 抽样验证
    print("\n步骤6: 抽样验证...")
    sample_indices = df.sample(n=min(100, len(df)), random_state=42)['global_index'].tolist()
    
    verified = 0
    for idx in sample_indices[:10]:
        row = df[df['global_index'] == idx].iloc[0]
        if idx in reasoning_map:
            # 应该有reasoning
            if row['INSPIRED_reasoning'] == reasoning_map[idx]:
                verified += 1
        else:
            # 应该没有reasoning
            if row['INSPIRED_reasoning'] == '':
                verified += 1
    
    print(f"  抽样验证: {verified}/10 通过")
    
    # 总结
    print("\n" + "="*80)
    print("✅ 回填完成")
    print("="*80)
    print(f"\n最终数据产品:")
    print(f"  文件: {output_file}")
    print(f"  总行数: {len(df):,}")
    print(f"  INSPIRED样本: {filled_count:,}")
    print(f"  新增列: INSPIRED_reasoning")
    print(f"\n✅ 阶段4完成！")


if __name__ == "__main__":
    main()
