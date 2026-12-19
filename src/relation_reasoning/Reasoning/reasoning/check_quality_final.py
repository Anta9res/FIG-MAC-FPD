#!/usr/bin/env python3
"""
最终质量检测：检查INSPIRED_reasoning列是否存在异常
"""

import pandas as pd
import re

print("="*80)
print("质量检测：INSPIRED_reasoning列异常检测")
print("="*80)

# 读取CSV
print("\n正在读取CSV...")
df = pd.read_csv('/path/to/data/analysis_results/corrected_predictions_with_reasoning_20251112.csv')

print(f"总行数: {len(df):,}")
print(f"INSPIRED样本数: {(df['prediction'] == 'INSPIRED').sum():,}")

# 筛选INSPIRED样本
inspired_df = df[df['prediction'] == 'INSPIRED'].copy()
non_empty = (inspired_df['INSPIRED_reasoning'] != '').sum()

print(f"\nINSPIRED样本（应有reasoning）: {len(inspired_df):,}")
print(f"非空reasoning数: {non_empty:,}")
print(f"填充率: {non_empty/len(inspired_df)*100:.2f}%")

# 检测异常模式
print("\n" + "="*80)
print("异常模式检测")
print("="*80)

issues = {
    'meta_instructions': [],
    'prompt_leakage': [],
    'json_format': [],
    'markdown': [],
    'output_prefix': [],
    'empty_or_short': [],
}

# 定义检测模式
meta_patterns = [
    r'must strictly adhere',
    r'requirements',
    r'answer area',
    r'no extra explanation',
    r'format must be',
    r'output format',
    r'the sentence must',
    r'strictly follow',
]

prompt_patterns = [
    r'Paper A Abstract:',
    r'Paper A Core_problem:',
    r'Paper B Solution:',
    r'<\|im_start\|>',
    r'<\|im_end\|>',
]

json_patterns = [
    r'\{.*"reasoning".*\}',
]

markdown_patterns = [
    r'```',
    r'\*\*Output\*\*',
]

output_prefix_patterns = [
    r'^Output:',
    r'^Reasoning:',
    r'^The reasoning is:',
]

print("\n检测中（检测所有INSPIRED样本）...")
total_check = len(inspired_df)

for idx in range(total_check):
    if (idx + 1) % 100000 == 0:
        print(f"  已检测: {idx+1:,}/{total_check:,}")
    
    row = inspired_df.iloc[idx]
    reasoning = str(row['INSPIRED_reasoning'])
    global_idx = row['global_index']
    
    # 检测空或过短
    if len(reasoning.strip()) < 30:
        issues['empty_or_short'].append(global_idx)
        continue
    
    # 元指令检测
    for pattern in meta_patterns:
        if re.search(pattern, reasoning, re.IGNORECASE):
            issues['meta_instructions'].append(global_idx)
            break
    
    # 提示词泄露检测
    for pattern in prompt_patterns:
        if re.search(pattern, reasoning, re.IGNORECASE):
            issues['prompt_leakage'].append(global_idx)
            break
    
    # JSON格式检测
    for pattern in json_patterns:
        if re.search(pattern, reasoning):
            issues['json_format'].append(global_idx)
            break
    
    # Markdown检测
    for pattern in markdown_patterns:
        if re.search(pattern, reasoning):
            issues['markdown'].append(global_idx)
            break
    
    # 输出前缀检测
    for pattern in output_prefix_patterns:
        if re.search(pattern, reasoning):
            issues['output_prefix'].append(global_idx)
            break

print(f"已检测 {total_check:,} 个样本")

print("\n" + "="*80)
print("检测结果")
print("="*80)

total_issues = 0
for issue_type, samples in issues.items():
    count = len(samples)
    total_issues += count
    if count > 0:
        print(f"⚠️  {issue_type}: {count} 个")
        if count <= 10:
            print(f"   示例global_index: {samples[:10]}")
    else:
        print(f"✅ {issue_type}: 0 个")

print(f"\n总问题数: {total_issues}")
print(f"问题率: {total_issues/total_check*100:.4f}%")

# 保存问题样本
if total_issues > 0:
    print("\n保存问题样本...")
    import json
    with open('/path/to/data/data/reasoning_project/final_quality_issues.json', 'w') as f:
        json.dump(issues, f, indent=2)
    print("✅ 已保存到: /path/to/data/data/reasoning_project/final_quality_issues.json")

# 随机抽样检查
print("\n" + "="*80)
print("随机抽样检查（10个样本）")
print("="*80)

samples_to_check = inspired_df.sample(min(10, len(inspired_df)))
for i, (idx, row) in enumerate(samples_to_check.iterrows(), 1):
    print(f"\n样本 {i} (global_index={row['global_index']}):")
    reasoning = str(row['INSPIRED_reasoning'])
    print(f"  长度: {len(reasoning)} 字符")
    print(f"  内容: {reasoning[:200]}...")

print("\n" + "="*80)
print("质量检测完成")
print("="*80)
