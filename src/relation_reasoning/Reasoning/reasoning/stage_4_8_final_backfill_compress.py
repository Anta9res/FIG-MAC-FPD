#!/usr/bin/env python3
"""
阶段4.8: 最终回填CSV并压缩
"""

import pandas as pd
import subprocess
from pathlib import Path


def main():
    """主函数"""
    print("\n" + "="*80)
    print("🚀 阶段4.8: 最终回填与压缩")
    print("="*80)
    
    # 步骤1: 加载更新后的reasoning结果
    print("\n步骤1: 加载更新后的reasoning...")
    reasoning_file = '/path/to/data/data/reasoning_project/reasoning_results_merged_v2.csv'
    reasoning_df = pd.read_csv(reasoning_file)
    print(f"  reasoning样本数: {len(reasoning_df)}")
    
    # 创建映射
    reasoning_map = dict(zip(reasoning_df['global_index'], reasoning_df['reasoning']))
    
    # 步骤2: 加载原始CSV
    print("\n步骤2: 加载原始CSV...")
    original_file = '/path/to/data/analysis_results/corrected_predictions_full_20251111.csv'
    df = pd.read_csv(original_file)
    print(f"  原始总行数: {len(df)}")
    
    # 步骤3: 回填
    print("\n步骤3: 回填INSPIRED_reasoning列...")
    df['INSPIRED_reasoning'] = df['global_index'].map(reasoning_map).fillna('')
    
    filled_count = (df['INSPIRED_reasoning'] != '').sum()
    print(f"  已填充: {filled_count}行")
    
    # 步骤4: 保存最终CSV
    print("\n步骤4: 保存最终CSV...")
    output_file = '/path/to/data/analysis_results/corrected_predictions_with_reasoning_20251112_final.csv'
    df.to_csv(output_file, index=False, encoding='utf-8')
    
    file_size = Path(output_file).stat().st_size / 1024 / 1024
    print(f"✅ 已保存: {output_file}")
    print(f"   文件大小: {file_size:.2f} MB")
    print(f"   总行数: {len(df)}")
    
    # 步骤5: 压缩
    print("\n步骤5: 压缩文件...")
    print("  压缩中（这可能需要10-15分钟）...")
    
    result = subprocess.run(
        ['gzip', '-9', '-k', output_file],
        capture_output=True,
        text=True
    )
    
    if result.returncode == 0:
        gz_file = output_file + '.gz'
        gz_size = Path(gz_file).stat().st_size / 1024 / 1024
        compression_ratio = (1 - gz_size / file_size) * 100
        
        print(f"✅ 压缩完成: {gz_file}")
        print(f"   压缩后大小: {gz_size:.2f} MB")
        print(f"   压缩比: {compression_ratio:.2f}%")
    else:
        print(f"⚠️  压缩失败: {result.stderr}")
    
    # 步骤6: 生成MD5
    print("\n步骤6: 生成MD5校验...")
    checksum_file = '/path/to/data/analysis_results/checksum.md5'
    
    result1 = subprocess.run(
        ['md5sum', output_file],
        capture_output=True,
        text=True
    )
    
    result2 = subprocess.run(
        ['md5sum', output_file + '.gz'],
        capture_output=True,
        text=True
    )
    
    if result1.returncode == 0 and result2.returncode == 0:
        with open(checksum_file, 'w') as f:
            f.write(result1.stdout)
            f.write(result2.stdout)
        print(f"✅ MD5校验已保存: {checksum_file}")
    
    # 总结
    print("\n" + "="*80)
    print("✅ 阶段4.8完成")
    print("="*80)
    print(f"\n最终数据产品:")
    print(f"  1. CSV文件: {output_file}")
    print(f"     - 大小: {file_size:.2f} MB")
    print(f"     - 行数: {len(df):,}")
    print(f"  2. 压缩文件: {output_file}.gz")
    print(f"     - 大小: {gz_size:.2f} MB")
    print(f"  3. 校验和: {checksum_file}")


if __name__ == "__main__":
    main()
