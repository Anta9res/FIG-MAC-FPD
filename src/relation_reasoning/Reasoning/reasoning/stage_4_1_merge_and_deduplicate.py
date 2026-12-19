#!/usr/bin/env python3
"""
阶段4.1: 合并所有推理结果并去重
采用优先级策略保留最优质样本
"""

import json
import pandas as pd
from pathlib import Path
from typing import Dict, List


def load_all_inference_results():
    """加载所有12个推理结果文件"""
    print("="*80)
    print("📂 加载所有推理结果")
    print("="*80)
    
    # 定义所有数据源（按优先级从低到高排列）
    sources = [
        # 优先级1-4: 原始推理（最低优先级）
        {
            'name': 'original_dataset_01',
            'path': '/path/to/data/data/reasoning_project/inference_results_v3_dataset_01/reasoning_results_full.json',
            'priority': 1,
            'temperature': 0.0
        },
        {
            'name': 'original_dataset_02',
            'path': '/path/to/data/data/reasoning_project/inference_results_v3_dataset_02/reasoning_results_full.json',
            'priority': 1,
            'temperature': 0.0
        },
        {
            'name': 'original_dataset_03',
            'path': '/path/to/data/data/reasoning_project/inference_results_v3_dataset_03/reasoning_results_full.json',
            'priority': 1,
            'temperature': 0.0
        },
        {
            'name': 'original_dataset_04',
            'path': '/path/to/data/data/reasoning_project/inference_results_v3_dataset_04/reasoning_results_full.json',
            'priority': 1,
            'temperature': 0.0
        },
        # 优先级5-8: 质量重试
        {
            'name': 'quality_retry_1st',
            'path': '/path/to/data/data/reasoning_project/inference_results_v3_final_retry/reasoning_results_full.json',
            'priority': 5,
            'temperature': 0.3
        },
        {
            'name': 'quality_retry_2nd',
            'path': '/path/to/data/data/reasoning_project/inference_results_v3_final_retry_2nd/reasoning_results_full.json',
            'priority': 6,
            'temperature': 0.5
        },
        {
            'name': 'quality_retry_3rd',
            'path': '/path/to/data/data/reasoning_project/inference_results_v3_final_retry_3rd/reasoning_results_full.json',
            'priority': 7,
            'temperature': 0.7
        },
        {
            'name': 'quality_retry_4th',
            'path': '/path/to/data/data/reasoning_project/inference_results_v3_final_retry_4th/reasoning_results_full.json',
            'priority': 8,
            'temperature': 0.9
        },
        # 优先级9-12: 补充推理（最高优先级）
        {
            'name': 'supplementary_1st',
            'path': '/path/to/data/data/reasoning_project/inference_results_all_remaining/reasoning_results_full.json',
            'priority': 9,
            'temperature': 0.3
        },
        {
            'name': 'supplementary_2nd',
            'path': '/path/to/data/data/reasoning_project/inference_results_remaining_2nd/reasoning_results_full.json',
            'priority': 10,
            'temperature': 0.5
        },
        {
            'name': 'supplementary_3rd',
            'path': '/path/to/data/data/reasoning_project/inference_results_remaining_3rd/reasoning_results_full.json',
            'priority': 11,
            'temperature': 0.7
        },
        {
            'name': 'supplementary_4th',
            'path': '/path/to/data/data/reasoning_project/inference_results_remaining_4th/reasoning_results_full.json',
            'priority': 12,
            'temperature': 0.9
        },
    ]
    
    all_samples = []
    total_count = 0
    
    for source in sources:
        print(f"\n加载: {source['name']}")
        print(f"  优先级: {source['priority']}, temperature: {source['temperature']}")
        
        with open(source['path'], 'r', encoding='utf-8') as f:
            samples = json.load(f)
        
        # 为每个样本添加元信息
        for sample in samples:
            sample['_source'] = source['name']
            sample['_priority'] = source['priority']
            sample['_temperature'] = source['temperature']
        
        count = len(samples)
        total_count += count
        all_samples.extend(samples)
        print(f"  样本数: {count}")
    
    print(f"\n✅ 总共加载 {total_count} 个样本（包含重复）")
    return all_samples


def deduplicate_samples(all_samples: List[Dict]) -> Dict:
    """按优先级去重"""
    print("\n" + "="*80)
    print("🔄 执行去重（优先级策略）")
    print("="*80)
    
    # 按优先级排序（从低到高，后面的会覆盖前面的）
    sorted_samples = sorted(all_samples, key=lambda x: x['_priority'])
    
    # 使用字典去重（key=global_index，后加入的会覆盖）
    unique_samples = {}
    replacement_stats = {}
    
    for sample in sorted_samples:
        global_index = sample['global_index']
        source = sample['_source']
        priority = sample['_priority']
        
        if global_index in unique_samples:
            # 记录被替换的情况
            old_source = unique_samples[global_index]['_source']
            old_priority = unique_samples[global_index]['_priority']
            
            key = f"{old_source} → {source}"
            replacement_stats[key] = replacement_stats.get(key, 0) + 1
            
            # 高优先级覆盖低优先级
            unique_samples[global_index] = sample
        else:
            unique_samples[global_index] = sample
    
    print(f"\n去重前总数: {len(all_samples)}")
    print(f"去重后总数: {len(unique_samples)}")
    print(f"去重数量: {len(all_samples) - len(unique_samples)}")
    
    if replacement_stats:
        print(f"\n替换统计（高优先级覆盖低优先级）:")
        for key, count in sorted(replacement_stats.items(), key=lambda x: x[1], reverse=True):
            print(f"  {key}: {count}次")
    
    # 统计最终来源分布
    source_dist = {}
    for sample in unique_samples.values():
        source = sample['_source']
        source_dist[source] = source_dist.get(source, 0) + 1
    
    print(f"\n最终样本来源分布:")
    for source, count in sorted(source_dist.items(), key=lambda x: x[1], reverse=True):
        print(f"  {source}: {count}个 ({count/len(unique_samples)*100:.2f}%)")
    
    return unique_samples


def save_merged_results(unique_samples: Dict):
    """保存合并后的结果"""
    print("\n" + "="*80)
    print("💾 保存合并结果")
    print("="*80)
    
    output_dir = Path('/path/to/data/data/reasoning_project')
    
    # 1. 保存为CSV
    csv_data = []
    for global_index in sorted(unique_samples.keys()):
        sample = unique_samples[global_index]
        csv_data.append({
            'global_index': global_index,
            'question_paper_id': sample['question_paper_id'],
            'solution_id': sample['solution_id'],
            'reasoning': sample['reasoning'],
            'source': sample['_source'],
            'priority': sample['_priority'],
            'temperature': sample['_temperature']
        })
    
    df = pd.DataFrame(csv_data)
    csv_file = output_dir / 'reasoning_results_merged.csv'
    df.to_csv(csv_file, index=False, encoding='utf-8')
    print(f"✅ CSV已保存: {csv_file}")
    print(f"   样本数: {len(df)}")
    print(f"   文件大小: {csv_file.stat().st_size / 1024 / 1024:.2f} MB")
    
    # 2. 保存基础统计（快速）
    stats = {
        'total_samples': len(unique_samples),
        'global_index_range': {
            'min': int(df['global_index'].min()),
            'max': int(df['global_index'].max())
        }
    }
    
    stats_file = output_dir / 'merge_statistics.json'
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"✅ 统计信息已保存: {stats_file}")
    
    return df


def main():
    """主函数"""
    print("\n" + "="*80)
    print("🚀 阶段4.1: 合并推理结果并去重")
    print("="*80)
    
    # 步骤1: 加载所有推理结果
    all_samples = load_all_inference_results()
    
    # 步骤2: 去重
    unique_samples = deduplicate_samples(all_samples)
    
    # 步骤3: 保存合并结果
    df = save_merged_results(unique_samples)
    
    # 步骤4: 验证
    print("\n" + "="*80)
    print("✅ 基础验证")
    print("="*80)
    
    expected_count = 540005
    actual_count = len(unique_samples)
    
    print(f"\n目标样本数: {expected_count}")
    print(f"实际样本数: {actual_count}")
    print(f"差异: {actual_count - expected_count}")
    
    if actual_count == expected_count:
        print(f"\n✅ 完美！样本数精确匹配 {expected_count}")
    elif actual_count > expected_count:
        print(f"\n⚠️  超出 {actual_count - expected_count} 个样本")
    else:
        print(f"\n⚠️  缺少 {expected_count - actual_count} 个样本")
    
    # 检查重复
    if len(set(unique_samples.keys())) == len(unique_samples):
        print(f"✅ 无重复global_index")
    else:
        print(f"⚠️  存在重复global_index")
    
    # 检查空reasoning
    empty_count = sum(1 for s in unique_samples.values() if not s['reasoning'] or len(s['reasoning']) < 10)
    if empty_count == 0:
        print(f"✅ 无空reasoning")
    else:
        print(f"⚠️  {empty_count}个样本reasoning过短(<10字符)")
    
    print("\n" + "="*80)
    print("✅ 合并去重完成")
    print("="*80)


if __name__ == "__main__":
    main()
