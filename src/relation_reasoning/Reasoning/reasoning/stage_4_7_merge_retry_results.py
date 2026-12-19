#!/usr/bin/env python3
"""
阶段4.7: 合并重推结果并验证质量
"""

import pandas as pd
import json
from pathlib import Path


def verify_retry_quality(retry_samples):
    """快速验证重推结果质量（向量化）"""
    print("\n" + "="*80)
    print("🔍 验证重推结果质量")
    print("="*80)
    
    df = pd.DataFrame(retry_samples)
    
    # 0级：真实元指令泄露
    critical_patterns = [
        r'\*\*Output Format Example:\*\*',
        r'You must follow the output format',
        r'Output strictly following',
        r'Do not add any additional explanation',
    ]
    
    issues = 0
    for pattern in critical_patterns:
        mask = df['reasoning'].str.contains(pattern, case=False, na=False, regex=True)
        count = mask.sum()
        issues += count
        if count > 0:
            print(f"⚠️  {pattern}: {count}个")
    
    if issues == 0:
        print(f"✅ 无0级问题（真实泄露）")
    
    # 1级：元指令关键词检测
    meta_patterns = [
        r'must strictly adhere',
        r'requirements',
        r'format must be',
        r'output format',
        r'the sentence must',
    ]
    
    meta_count = 0
    for pattern in meta_patterns:
        mask = df['reasoning'].str.contains(pattern, case=False, na=False, regex=True)
        count = mask.sum()
        meta_count += count
    
    print(f"\n元指令关键词: {meta_count}个")
    
    if issues == 0 and meta_count < 10:
        print(f"\n✅ 重推结果质量合格")
        return True
    else:
        print(f"\n⚠️  重推结果仍有{issues + meta_count}个问题")
        return False


def main():
    """主函数"""
    print("\n" + "="*80)
    print("🚀 阶段4.7: 合并重推结果")
    print("="*80)
    
    # 加载所有重推结果
    print("\n步骤1: 加载重推结果...")
    retry_paths = [
        '/path/to/data/data/reasoning_project/quality_issues_retry_1st/reasoning_results_full.json',
        '/path/to/data/data/reasoning_project/quality_issues_retry_2nd/reasoning_results_full.json',
        '/path/to/data/data/reasoning_project/quality_issues_retry_3rd/reasoning_results_full.json',
        '/path/to/data/data/reasoning_project/quality_issues_retry_4th/reasoning_results_full.json',
    ]
    
    all_retry = []
    for path in retry_paths:
        with open(path, 'r') as f:
            samples = json.load(f)
        all_retry.extend(samples)
        print(f"  {Path(path).parent.name}: {len(samples)}个")
    
    print(f"\n重推总数: {len(all_retry)}")
    
    # 步骤2: 验证重推质量
    quality_ok = verify_retry_quality(all_retry)
    
    if not quality_ok:
        print("\n⚠️  警告：重推结果仍有问题，但继续合并（后续会再次检测）")
    
    # 步骤3: 加载原始合并结果
    print("\n步骤2: 加载原始合并结果...")
    merged_file = '/path/to/data/data/reasoning_project/reasoning_results_merged.csv'
    df_original = pd.read_csv(merged_file)
    print(f"  原始样本数: {len(df_original)}")
    
    # 步骤4: 替换问题样本
    print("\n步骤3: 替换问题样本...")
    retry_indices = set(s['global_index'] for s in all_retry)
    print(f"  需要替换的global_index数: {len(retry_indices)}")
    
    # 删除原数据中的问题样本
    df_cleaned = df_original[~df_original['global_index'].isin(retry_indices)].copy()
    print(f"  删除后剩余: {len(df_cleaned)}个")
    
    # 添加重推样本
    retry_df = pd.DataFrame([{
        'global_index': s['global_index'],
        'question_paper_id': s['question_paper_id'],
        'solution_id': s['solution_id'],
        'reasoning': s['reasoning'],
        'source': 'quality_retry',
        'priority': 99,
        'temperature': 0.9
    } for s in all_retry])
    
    df_final = pd.concat([df_cleaned, retry_df], ignore_index=True)
    df_final = df_final.sort_values('global_index').reset_index(drop=True)
    
    print(f"  添加重推后总数: {len(df_final)}个")
    
    # 步骤5: 保存更新后的合并结果
    print("\n步骤4: 保存更新结果...")
    output_file = '/path/to/data/data/reasoning_project/reasoning_results_merged_v2.csv'
    df_final.to_csv(output_file, index=False)
    
    print(f"✅ 已保存: {output_file}")
    print(f"   样本数: {len(df_final)}")
    
    # 验证
    assert len(df_final) == 540005, f"样本数错误: {len(df_final)}"
    assert len(df_final['global_index'].unique()) == 540005, "存在重复"
    
    print(f"\n✅ 验证通过")
    print(f"  - 样本数: {len(df_final)}")
    print(f"  - Unique: {len(df_final['global_index'].unique())}")
    print(f"  - 重推替换: {len(retry_indices)}个")


if __name__ == "__main__":
    main()
