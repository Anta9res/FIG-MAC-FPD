#!/usr/bin/env python3
"""重新处理20个测试样本，生成最终结果"""
import sys
sys.path.insert(0, '/path/to/method/reasoning')
from stage_3_inference_reasoning import extract_reasoning
import json
import csv
import os

# 加载测试数据
with open('/path/to/data/data/reasoning_project/test_results_20/reasoning_missing.json', 'r') as f:
    data = json.load(f)

print(f"重新处理{len(data)}个测试样本...")

valid_samples = []
missing_samples = []

for item in data:
    raw_output = item['raw_output']
    reasoning = extract_reasoning(raw_output)
    
    if reasoning:
        valid_samples.append({
            'global_index': item['global_index'],
            'question_paper_id': item['question_paper_id'],
            'solution_id': item['solution_id'],
            'reasoning': reasoning,
            'raw_output': raw_output
        })
    else:
        missing_samples.append(item)

print(f"\n成功: {len(valid_samples)}/{len(data)} ({len(valid_samples)/len(data)*100:.1f}%)")
print(f"失败: {len(missing_samples)}/{len(data)}")

# 保存结果
output_dir = '/path/to/data/data/reasoning_project/test_results_20_final'
os.makedirs(output_dir, exist_ok=True)

# CSV文件
csv_path = os.path.join(output_dir, 'reasoning_results.csv')
with open(csv_path, 'w', encoding='utf-8', newline='') as f:
    fieldnames = ['global_index', 'question_paper_id', 'solution_id', 'reasoning']
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for sample in valid_samples:
        writer.writerow({
            'global_index': sample['global_index'],
            'question_paper_id': sample['question_paper_id'],
            'solution_id': sample['solution_id'],
            'reasoning': sample['reasoning']
        })

print(f"\n✅ CSV已保存: {csv_path}")

# 完整JSON文件
full_json_path = os.path.join(output_dir, 'reasoning_results_full.json')
with open(full_json_path, 'w', encoding='utf-8') as f:
    json.dump(valid_samples, f, ensure_ascii=False, indent=2)

print(f"✅ 完整JSON已保存: {full_json_path}")

# 失败样本
if missing_samples:
    missing_path = os.path.join(output_dir, 'reasoning_missing.json')
    with open(missing_path, 'w', encoding='utf-8') as f:
        json.dump(missing_samples, f, ensure_ascii=False, indent=2)
    print(f"⚠️  失败样本已保存: {missing_path}")

# 显示前5个成功样本
print(f"\n前5个成功样本预览:")
for i, sample in enumerate(valid_samples[:5], 1):
    print(f"\n{i}. Global Index: {sample['global_index']}")
    print(f"   Reasoning: {sample['reasoning'][:150]}...")

print(f"\n✅ 测试结果重新处理完成！")
print(f"   输出目录: {output_dir}")
