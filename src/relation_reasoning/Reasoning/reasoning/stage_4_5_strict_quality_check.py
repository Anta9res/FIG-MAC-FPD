#!/usr/bin/env python3
"""
阶段4.5: 严格质量检测
使用向量化操作，高效检测所有问题样本
"""

import pandas as pd
import json
import re
from pathlib import Path


def detect_issues_vectorized(df):
    """使用pandas向量化操作快速检测问题"""
    print("\n" + "="*80)
    print("🔍 严格质量检测（向量化）")
    print("="*80)
    
    issues = {
        'critical': set(),  # 0级：真实泄露
        'meta_instruction': set(),  # 1级：元指令
        'prompt_leak': set(),  # 2级：提示词泄露
    }
    
    # 0级：真实元指令泄露（绝对禁止）
    print("\n1. 检测真实元指令泄露（0级）...")
    critical_patterns = [
        r'\*\*Output Format Example:\*\*',
        r'You must follow the output format',
        r'Output strictly following',
        r'Do not add any additional explanation',
        r'must strictly adhere to',
        r'The format must be exactly',
    ]
    
    for pattern in critical_patterns:
        mask = df['reasoning'].str.contains(pattern, case=False, na=False, regex=True)
        count = mask.sum()
        if count > 0:
            issues['critical'].update(df[mask]['global_index'].tolist())
            print(f"   {pattern}: {count}个")
    
    print(f"   总计0级问题: {len(issues['critical'])}个")
    
    # 1级：元指令关键词
    print("\n2. 检测元指令关键词（1级）...")
    meta_patterns = [
        r'must strictly adhere',
        r'requirements',
        r'answer area',
        r'no extra explanation',
        r'format must be',
        r'output format',
        r'the sentence must',
        r'strictly follow',
        r'no additional explanations',
        r'must follow',
    ]
    
    for pattern in meta_patterns:
        mask = df['reasoning'].str.contains(pattern, case=False, na=False, regex=True)
        count = mask.sum()
        if count > 0:
            new_issues = set(df[mask]['global_index'].tolist()) - issues['critical']
            issues['meta_instruction'].update(new_issues)
    
    print(f"   总计1级问题: {len(issues['meta_instruction'])}个")
    
    # 2级：提示词泄露
    print("\n3. 检测提示词泄露（2级）...")
    prompt_patterns = [
        r'Paper A Abstract:',
        r'Paper A Core_problem:',
        r'Paper B Solution:',
        r'<\|im_start\|>',
        r'<\|im_end\|>',
    ]
    
    for pattern in prompt_patterns:
        mask = df['reasoning'].str.contains(pattern, case=False, na=False, regex=True)
        count = mask.sum()
        if count > 0:
            new_issues = set(df[mask]['global_index'].tolist()) - issues['critical'] - issues['meta_instruction']
            issues['prompt_leak'].update(new_issues)
    
    print(f"   总计2级问题: {len(issues['prompt_leak'])}个")
    
    # 合并所有问题
    all_issues = issues['critical'] | issues['meta_instruction'] | issues['prompt_leak']
    
    print("\n" + "="*80)
    print("检测总结")
    print("="*80)
    print(f"  0级（真实泄露）: {len(issues['critical'])}个")
    print(f"  1级（元指令）: {len(issues['meta_instruction'])}个")
    print(f"  2级（提示词）: {len(issues['prompt_leak'])}个")
    print(f"  总计问题样本: {len(all_issues)}个 ({len(all_issues)/len(df)*100:.4f}%)")
    
    return list(all_issues), issues


def main():
    """主函数"""
    print("\n" + "="*80)
    print("🚀 阶段4.5: 严格质量检测")
    print("="*80)
    
    # 加载合并结果
    merged_file = '/path/to/data/data/reasoning_project/reasoning_results_merged.csv'
    print(f"\n加载: {merged_file}")
    df = pd.read_csv(merged_file)
    print(f"总样本数: {len(df)}")
    
    # 执行检测
    issue_indices, issue_breakdown = detect_issues_vectorized(df)
    
    # 保存问题样本清单
    output_dir = Path('/path/to/data/data/reasoning_project')
    
    issue_list_file = output_dir / 'quality_issues_strict.json'
    with open(issue_list_file, 'w') as f:
        json.dump({
            'total_issues': len(issue_indices),
            'issue_indices': sorted(issue_indices),
            'breakdown': {
                'critical': sorted(list(issue_breakdown['critical'])),
                'meta_instruction': sorted(list(issue_breakdown['meta_instruction'])),
                'prompt_leak': sorted(list(issue_breakdown['prompt_leak']))
            }
        }, f, indent=2)
    
    print(f"\n✅ 问题样本清单已保存: {issue_list_file}")
    
    # 提取问题样本详情
    if len(issue_indices) > 0:
        problem_samples = df[df['global_index'].isin(issue_indices)].copy()
        problem_csv = output_dir / 'quality_issues_samples.csv'
        problem_samples.to_csv(problem_csv, index=False)
        print(f"✅ 问题样本详情已保存: {problem_csv}")
        
        # 显示示例
        print(f"\n问题样本示例（前3个）:")
        for i, (_, row) in enumerate(problem_samples.head(3).iterrows(), 1):
            print(f"\n  样本{i}: global_index={row['global_index']}")
            print(f"  reasoning前100字符: {row['reasoning'][:100]}...")
    else:
        print(f"\n✅ 无问题样本！质量检测通过")
    
    print("\n" + "="*80)
    print("✅ 检测完成")
    print("="*80)
    
    return len(issue_indices)


if __name__ == "__main__":
    issue_count = main()
    exit(0 if issue_count == 0 else 1)
