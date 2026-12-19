#!/usr/bin/env python3
"""测试reasoning提取函数"""
import json
import re
import sys
sys.path.insert(0, '/path/to/method/reasoning')
from stage_3_inference_reasoning import extract_reasoning

# 加载失败样本
with open('/path/to/data/data/reasoning_project/test_results_20/reasoning_missing.json', 'r') as f:
    data = json.load(f)

print(f"测试前10个样本的提取效果:\n")

success_count = 0
for i, item in enumerate(data[:10]):
    raw_output = item['raw_output']
    reasoning = extract_reasoning(raw_output)
    
    if reasoning:
        success_count += 1
        print(f'样本{i}: ✅ 成功')
        print(f'  Global Index: {item["global_index"]}')
        print(f'  Reasoning: {reasoning[:120]}...')
    else:
        print(f'样本{i}: ❌ 失败')
        print(f'  Global Index: {item["global_index"]}')
        print(f'  Raw前150字符: {raw_output[:150]}...')
    print()

print(f'\n前10个样本成功率: {success_count}/10 ({success_count/10*100:.1f}%)')
