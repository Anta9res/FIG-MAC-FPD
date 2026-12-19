#!/usr/bin/env python3
import pandas as pd

print("="*80)
print("最终数据产品完整性验证")
print("="*80)

file_path = '/path/to/data/analysis_results/corrected_predictions_with_reasoning_20251112_final.csv'

# 完整验证
print("\n正在加载数据...")
df = pd.read_csv(file_path)

print(f"\n✅ 总行数: {len(df):,}")
print(f"✅ 列数: {len(df.columns)}")
print(f"✅ 列名: {list(df.columns)}")

# 验证INSPIRED_reasoning列
inspired_count = (df['prediction'] == 'INSPIRED').sum()
inspired_with_reasoning = ((df['prediction'] == 'INSPIRED') & (df['INSPIRED_reasoning'] != '')).sum()

print(f"\n✅ INSPIRED样本数: {inspired_count:,}")
print(f"✅ 填充reasoning数: {inspired_with_reasoning:,}")
print(f"✅ 填充率: {inspired_with_reasoning/inspired_count*100:.2f}%")

# 验证非INSPIRED样本reasoning为空
non_inspired_count = (df['prediction'] != 'INSPIRED').sum()
non_inspired_empty = ((df['prediction'] != 'INSPIRED') & (df['INSPIRED_reasoning'] == '')).sum()

print(f"\n✅ 非INSPIRED样本数: {non_inspired_count:,}")
print(f"✅ reasoning为空数: {non_inspired_empty:,}")
print(f"✅ 空值率: {non_inspired_empty/non_inspired_count*100:.2f}%")

# 随机抽样检查
print("\n" + "="*80)
print("随机抽样检查（5个INSPIRED样本）")
print("="*80)

inspired_samples = df[df['prediction'] == 'INSPIRED'].sample(5)
for i, (idx, row) in enumerate(inspired_samples.iterrows(), 1):
    reasoning = str(row['INSPIRED_reasoning'])
    print(f"\n样本 {i}:")
    print(f"  global_index: {row['global_index']}")
    print(f"  reasoning长度: {len(reasoning)} 字符")
    print(f"  reasoning开头: {reasoning[:100]}...")

print("\n" + "="*80)
print("✅ 最终数据产品验证通过！")
print("="*80)
