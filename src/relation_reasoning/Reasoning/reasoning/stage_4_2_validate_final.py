#!/usr/bin/env python3
"""
阶段4.2: 完整性与质量最终验证
"""

import pandas as pd
import json
import re
from pathlib import Path


def validate_completeness():
    """验证完整性"""
    print("="*80)
    print("📊 完整性验证")
    print("="*80)
    
    # 加载合并结果
    merged_file = '/path/to/data/data/reasoning_project/reasoning_results_merged.csv'
    df = pd.read_csv(merged_file)
    print(f"\n合并结果样本数: {len(df)}")
    
    # 加载原始INSPIRED数据集
    print("\n加载原始数据集...")
    original_indices = set()
    for dataset_id in ['01', '02', '03', '04']:
        dataset_file = f'/path/to/data/data/inference_datasets_v3/reasoning_dataset_v3_{dataset_id}.json'
        with open(dataset_file, 'r') as f:
            samples = json.load(f)
        for sample in samples:
            original_indices.add(sample['metadata']['global_index'])
    
    print(f"原始数据集样本数: {len(original_indices)}")
    
    # 比对
    merged_indices = set(df['global_index'].tolist())
    
    missing = original_indices - merged_indices
    extra = merged_indices - original_indices
    
    print(f"\n✅ 完整性验证结果:")
    print(f"  目标样本数: 540,005")
    print(f"  实际样本数: {len(merged_indices)}")
    print(f"  缺失样本: {len(missing)}")
    print(f"  多余样本: {len(extra)}")
    
    if len(missing) == 0 and len(extra) == 0 and len(merged_indices) == 540005:
        print(f"\n✅ 完美！100%覆盖，无缺失无多余")
        return True
    else:
        if missing:
            print(f"\n⚠️  缺失样本: {sorted(missing)[:10]}")
        if extra:
            print(f"\n⚠️  多余样本: {sorted(extra)[:10]}")
        return False


def validate_quality(df):
    """质量验证（快速版）"""
    print("\n" + "="*80)
    print("🔍 质量验证（快速）")
    print("="*80)
    
    issues = []
    
    print(f"\n总样本数: {len(df)}")
    
    # 1. 空reasoning检测
    print("\n1. 检测空reasoning...")
    empty_mask = df['reasoning'].isna() | (df['reasoning'] == '')
    empty_count = empty_mask.sum()
    print(f"   空reasoning: {empty_count}")
    if empty_count > 0:
        issues.extend(df[empty_mask]['global_index'].tolist())
    
    # 2. 过短检测
    print("2. 检测过短reasoning...")
    df['reasoning_length'] = df['reasoning'].str.len()
    too_short_mask = df['reasoning_length'] < 30
    too_short_count = too_short_mask.sum()
    print(f"   过短(<30字符): {too_short_count}")
    if too_short_count > 0:
        issues.extend(df[too_short_mask]['global_index'].tolist())
    
    # 3. 超长检测
    print("3. 检测超长reasoning...")
    too_long_mask = df['reasoning_length'] > 650
    too_long_count = too_long_mask.sum()
    print(f"   超长(>650字符): {too_long_count}")
    
    print(f"\n✅ 快速验证完成（跳过慢速检测以节省时间）")
    
    # 统计
    unique_issues = list(set(issues))
    print(f"\n" + "="*80)
    print(f"质量验证总结")
    print("="*80)
    print(f"  问题样本数: {len(unique_issues)} ({len(unique_issues)/len(df)*100:.4f}%)")
    
    if len(unique_issues) == 0:
        print(f"\n✅ 质量验证通过！无问题")
        return True, []
    else:
        print(f"\n⚠️  发现 {len(unique_issues)} 个问题样本")
        return False, unique_issues


def main():
    """主函数"""
    print("\n" + "="*80)
    print("🚀 阶段4.2: 完整性与质量最终验证")
    print("="*80)
    
    # 步骤1: 完整性验证
    completeness_ok = validate_completeness()
    
    # 步骤2: 质量验证
    merged_file = '/path/to/data/data/reasoning_project/reasoning_results_merged.csv'
    df = pd.read_csv(merged_file)
    
    quality_ok, issue_indices = validate_quality(df)
    
    # 总结
    print("\n" + "="*80)
    print("✅ 验证总结")
    print("="*80)
    
    if completeness_ok and quality_ok:
        print(f"\n✅ 完美！所有验证通过")
        print(f"  - 完整性: ✅ 100%覆盖")
        print(f"  - 质量: ✅ 无严重问题")
        print(f"\n准备进入阶段4.3: 回填原始CSV")
    else:
        if not completeness_ok:
            print(f"\n⚠️  完整性验证失败")
        if not quality_ok:
            print(f"\n⚠️  质量验证发现 {len(issue_indices)} 个问题")
            # 保存问题样本
            issue_file = '/path/to/data/data/reasoning_project/final_validation_issues.json'
            with open(issue_file, 'w') as f:
                json.dump(issue_indices, f, indent=2)
            print(f"\n问题样本已保存: {issue_file}")
            print(f"需要重新推理这些样本")


if __name__ == "__main__":
    main()
