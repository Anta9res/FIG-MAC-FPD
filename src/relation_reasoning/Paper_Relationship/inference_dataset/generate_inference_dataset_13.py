#!/usr/bin/env python3
"""
生成dataset_13: 收集9-12号数据集的失败样本
特殊处理：12号数据集中来自1-8号的重推样本保持v8提示词，其他样本保持v9提示词
"""
import json
import os
from tqdm import tqdm

print("="*80)
print("📦 生成Dataset 13 - 收集9-12号失败样本")
print("="*80)

# 配置
INFERENCE_RESULTS_DIR = '/path/to/data/data/inference_result'
DATASETS_DIR = '/path/to/data/data/inference_datasets'
OUTPUT_PATH = '/path/to/data/data/inference_datasets/dataset_13.json'
SUMMARY_PATH = '/path/to/data/data/inference_datasets/dataset_13_summary.json'

# 步骤1: 收集所有missing索引
print(f"\n{'='*80}")
print(f"步骤1: 收集9-12号数据集的missing索引")
print(f"{'='*80}")

all_missing_by_dataset = {}
total_missing = 0

for dataset_id in [9, 10, 11, 12]:
    missing_path = f'{INFERENCE_RESULTS_DIR}/dataset_{dataset_id:02d}_full/missing.json'
    
    if not os.path.exists(missing_path):
        print(f"⚠️ 文件不存在: {missing_path}")
        all_missing_by_dataset[dataset_id] = []
        continue
    
    with open(missing_path, 'r', encoding='utf-8') as f:
        missing_indices = json.load(f)
    
    all_missing_by_dataset[dataset_id] = missing_indices
    total_missing += len(missing_indices)
    print(f"  dataset_{dataset_id:02d}: {len(missing_indices):,}条")

print(f"\n总计missing样本: {total_missing:,}条")

# 步骤2: 从原数据集提取失败样本
print(f"\n{'='*80}")
print(f"步骤2: 提取失败样本（保持原提示词）")
print(f"{'='*80}")

failed_samples = []
stats_by_source = {9: 0, 10: 0, 11: 0, 12: 0}
v8_samples_count = 0
v9_samples_count = 0

for dataset_id in [9, 10, 11, 12]:
    print(f"\n处理dataset_{dataset_id:02d}...")
    
    if not all_missing_by_dataset[dataset_id]:
        print(f"  跳过（无missing样本）")
        continue
    
    # 读取原始数据集
    dataset_path = f'{DATASETS_DIR}/dataset_{dataset_id:02d}.json'
    if not os.path.exists(dataset_path):
        print(f"  ⚠️ 数据集文件不存在: {dataset_path}")
        continue
    
    with open(dataset_path, 'r', encoding='utf-8') as f:
        original_samples = json.load(f)
    
    print(f"  原始数据集样本数: {len(original_samples):,}")
    print(f"  missing样本数: {len(all_missing_by_dataset[dataset_id]):,}")
    
    # 构建missing索引集合
    missing_set = set(all_missing_by_dataset[dataset_id])
    
    # 提取失败样本
    collected = 0
    for sample in tqdm(original_samples, desc=f"  提取失败样本"):
        global_idx = sample['metadata']['global_index']
        
        if global_idx in missing_set:
            # 保持原instruction（不转换提示词）
            # 添加标记
            sample['metadata']['is_dataset_13_retry'] = True
            sample['metadata']['failed_from_dataset'] = dataset_id
            
            # 特殊处理：标记提示词版本
            if dataset_id == 12:
                # 检查是否是来自1-8号的重推样本
                is_retry_from_1_8 = sample['metadata'].get('is_retry', False)
                if is_retry_from_1_8:
                    # 来自1-8号的重推样本，使用v8提示词
                    sample['metadata']['prompt_version_in_13'] = 'v8'
                    sample['metadata']['original_source'] = f"dataset_{sample['metadata'].get('retry_from_dataset', 'unknown')}"
                    v8_samples_count += 1
                else:
                    # dataset_12的新样本，使用v9提示词
                    sample['metadata']['prompt_version_in_13'] = 'v9'
                    sample['metadata']['original_source'] = 'dataset_12_new'
                    v9_samples_count += 1
            else:
                # dataset_09/10/11的失败样本，使用v9提示词
                sample['metadata']['prompt_version_in_13'] = 'v9'
                sample['metadata']['original_source'] = f'dataset_{dataset_id:02d}'
                v9_samples_count += 1
            
            failed_samples.append(sample)
            collected += 1
    
    stats_by_source[dataset_id] = collected
    print(f"  ✅ 收集到 {collected:,} 条失败样本")

print(f"\n{'='*80}")
print(f"✅ 失败样本提取完成")
print(f"   总计: {len(failed_samples):,}条")
print(f"   预期: {total_missing:,}条")
if len(failed_samples) == total_missing:
    print(f"   ✅ 数量匹配")
else:
    print(f"   ⚠️ 数量不匹配！差异: {total_missing - len(failed_samples)}")

print(f"\n提示词版本统计:")
print(f"   v8提示词: {v8_samples_count:,}条 (来自1-8号重推)")
print(f"   v9提示词: {v9_samples_count:,}条 (9-12号新样本)")
print(f"{'='*80}")

# 步骤3: 验证去重
print(f"\n{'='*80}")
print(f"步骤3: 验证数据完整性")
print(f"{'='*80}")

global_indices = [s['metadata']['global_index'] for s in failed_samples]
unique_indices = set(global_indices)

print(f"总样本数: {len(failed_samples):,}")
print(f"唯一索引数: {len(unique_indices):,}")

if len(global_indices) != len(unique_indices):
    print(f"⚠️ 警告: 存在{len(global_indices) - len(unique_indices)}个重复样本!")
    # 找出重复的索引
    from collections import Counter
    counter = Counter(global_indices)
    duplicates = [idx for idx, count in counter.items() if count > 1]
    print(f"   重复索引: {duplicates[:10]}...")
else:
    print(f"✅ 验证通过: 无重复样本")

# 步骤4: 按相似度降序排序
print(f"\n{'='*80}")
print(f"步骤4: 按相似度降序排序")
print(f"{'='*80}")

print(f"排序前相似度范围: [{min(s['metadata']['similarity'] for s in failed_samples):.4f}, {max(s['metadata']['similarity'] for s in failed_samples):.4f}]")

failed_samples.sort(key=lambda x: x['metadata']['similarity'], reverse=True)

print(f"排序后相似度范围: [{failed_samples[0]['metadata']['similarity']:.4f}, {failed_samples[-1]['metadata']['similarity']:.4f}]")
print(f"✅ 排序完成")

# 步骤5: 重新编号sample_index
print(f"\n{'='*80}")
print(f"步骤5: 重新编号sample_index")
print(f"{'='*80}")

for idx, sample in enumerate(failed_samples):
    sample['sample_index'] = idx

print(f"✅ sample_index已重新编号: [0, {len(failed_samples)-1}]")

# 步骤6: 保存dataset_13
print(f"\n{'='*80}")
print(f"步骤6: 保存dataset_13.json")
print(f"{'='*80}")

with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
    json.dump(failed_samples, f, ensure_ascii=False, indent=2)

file_size_mb = os.path.getsize(OUTPUT_PATH) / 1024 / 1024
print(f"✅ dataset_13.json已保存")
print(f"   路径: {OUTPUT_PATH}")
print(f"   样本数: {len(failed_samples):,}")
print(f"   文件大小: {file_size_mb:.2f} MB")

# 步骤7: 生成统计信息
print(f"\n{'='*80}")
print(f"步骤7: 生成统计信息")
print(f"{'='*80}")

# 计算相似度统计
similarities = [s['metadata']['similarity'] for s in failed_samples]

# 分析来源分布
source_distribution = {}
for sample in failed_samples:
    source = sample['metadata'].get('original_source', 'unknown')
    source_distribution[source] = source_distribution.get(source, 0) + 1

# 分析提示词版本分布（按来源）
prompt_version_by_source = {'v8': {}, 'v9': {}}
for sample in failed_samples:
    version = sample['metadata'].get('prompt_version_in_13', 'unknown')
    source = sample['metadata'].get('original_source', 'unknown')
    if version in prompt_version_by_source:
        prompt_version_by_source[version][source] = prompt_version_by_source[version].get(source, 0) + 1

stats = {
    "dataset_id": 13,
    "total_samples": len(failed_samples),
    "creation_time": "2025-11-09",
    "description": "Failed samples from datasets 09-12 for retry",
    "sources": {
        f"dataset_{i:02d}": stats_by_source[i] 
        for i in [9, 10, 11, 12]
    },
    "prompt_versions": {
        "v8_count": v8_samples_count,
        "v9_count": v9_samples_count,
        "v8_sources": prompt_version_by_source['v8'],
        "v9_sources": prompt_version_by_source['v9']
    },
    "source_distribution": source_distribution,
    "similarity_stats": {
        "min": min(similarities),
        "max": max(similarities),
        "mean": sum(similarities) / len(similarities),
        "median": sorted(similarities)[len(similarities) // 2]
    },
    "index_range": {
        "global_index_min": min(global_indices),
        "global_index_max": max(global_indices)
    },
    "file_info": {
        "path": OUTPUT_PATH,
        "size_mb": file_size_mb
    }
}

with open(SUMMARY_PATH, 'w', encoding='utf-8') as f:
    json.dump(stats, f, indent=2, ensure_ascii=False)

print(f"✅ 统计文件已生成: {SUMMARY_PATH}")

# 打印详细统计
print(f"\n{'='*80}")
print(f"📊 Dataset 13 统计信息")
print(f"{'='*80}")

print(f"\n基本信息:")
print(f"   总样本数: {len(failed_samples):,}")
print(f"   文件大小: {file_size_mb:.2f} MB")

print(f"\n来源分布:")
for dataset_id in [9, 10, 11, 12]:
    count = stats_by_source[dataset_id]
    pct = count / len(failed_samples) * 100 if failed_samples else 0
    print(f"   dataset_{dataset_id:02d}: {count:,}条 ({pct:.2f}%)")

print(f"\n提示词版本:")
print(f"   v8提示词: {v8_samples_count:,}条 ({v8_samples_count/len(failed_samples)*100:.2f}%)")
print(f"   v9提示词: {v9_samples_count:,}条 ({v9_samples_count/len(failed_samples)*100:.2f}%)")

print(f"\nv8提示词来源（来自1-8号重推）:")
for source, count in sorted(prompt_version_by_source['v8'].items()):
    print(f"   {source}: {count:,}条")

print(f"\nv9提示词来源:")
for source, count in sorted(prompt_version_by_source['v9'].items()):
    print(f"   {source}: {count:,}条")

print(f"\n相似度统计:")
print(f"   最小值: {stats['similarity_stats']['min']:.4f}")
print(f"   最大值: {stats['similarity_stats']['max']:.4f}")
print(f"   平均值: {stats['similarity_stats']['mean']:.4f}")
print(f"   中位数: {stats['similarity_stats']['median']:.4f}")

print(f"\nGlobal Index范围:")
print(f"   最小值: {stats['index_range']['global_index_min']:,}")
print(f"   最大值: {stats['index_range']['global_index_max']:,}")

print(f"\n{'='*80}")
print(f"✅ Dataset 13 制作完成！")
print(f"{'='*80}")
print(f"\n核心特点:")
print(f"   ✅ 收集9-12号全部失败样本: {len(failed_samples):,}条")
print(f"   ✅ 保持原提示词版本（v8或v9）")
print(f"   ✅ 保持原global_index（便于追溯）")
print(f"   ✅ 按相似度降序排序")
print(f"   ✅ 无重复样本")
print(f"\n特殊处理:")
print(f"   ⭐ 12号数据集中来自1-8号的重推样本保持v8提示词")
print(f"   ⭐ 其他样本保持v9提示词")
print(f"{'='*80}")
