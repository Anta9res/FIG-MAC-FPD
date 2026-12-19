#!/usr/bin/env python3
"""
阶段4.6: 准备问题样本重推数据集
"""

import json
import pandas as pd


def main():
    """主函数"""
    print("\n" + "="*80)
    print("🚀 阶段4.6: 准备问题样本重推数据集")
    print("="*80)
    
    # 加载问题样本清单
    issue_file = '/path/to/data/data/reasoning_project/quality_issues_strict.json'
    with open(issue_file, 'r') as f:
        issues = json.load(f)
    
    issue_indices = set(issues['issue_indices'])
    print(f"\n问题样本数: {len(issue_indices)}")
    
    # 加载原始数据集
    print("\n加载原始数据集...")
    original_samples = {}
    for dataset_id in ['01', '02', '03', '04']:
        dataset_file = f'/path/to/data/data/inference_datasets_v3/reasoning_dataset_v3_{dataset_id}.json'
        with open(dataset_file, 'r') as f:
            samples = json.load(f)
        for sample in samples:
            idx = sample['metadata']['global_index']
            if idx in issue_indices:
                original_samples[idx] = sample
    
    print(f"从原始数据集提取: {len(original_samples)}个样本")
    
    # 转换为列表并排序
    retry_samples = [original_samples[idx] for idx in sorted(original_samples.keys())]
    
    # 保存重推数据集
    output_file = '/path/to/data/data/inference_datasets_v3/quality_issues_retry.json'
    with open(output_file, 'w') as f:
        json.dump(retry_samples, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ 重推数据集已保存: {output_file}")
    print(f"   样本数: {len(retry_samples)}")
    
    # 验证
    assert len(retry_samples) == len(issue_indices), "样本数不匹配"
    print(f"\n✅ 验证通过")


if __name__ == "__main__":
    main()
