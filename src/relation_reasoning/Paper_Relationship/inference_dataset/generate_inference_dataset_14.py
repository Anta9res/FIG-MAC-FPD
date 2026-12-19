#!/usr/bin/env python3
"""
生成dataset_14: 收集13号失败样本
关键：保持原提示词版本（v8或v9），不做任何转换
"""
import json
import os
from tqdm import tqdm

print("="*80)
print("📦 生成Dataset 14 - 收集13号失败样本（保持原提示词）")
print("="*80)

# 配置
DATASET_13_PATH = '/path/to/data/data/inference_datasets/dataset_13.json'
MISSING_13_PATH = '/path/to/data/data/inference_result/dataset_13_full/missing.json'
OUTPUT_PATH = '/path/to/data/data/inference_datasets/dataset_14.json'
SUMMARY_PATH = '/path/to/data/data/inference_datasets/dataset_14_summary.json'

# 步骤1: 读取13号missing索引
print(f"\n{'='*80}")
print(f"步骤1: 读取13号missing索引")
print(f"{'='*80}")

with open(MISSING_13_PATH, 'r', encoding='utf-8') as f:
    missing_indices = json.load(f)

print(f"失败样本数: {len(missing_indices):,}")

# 步骤2: 从dataset_13提取失败样本
print(f"\n{'='*80}")
print(f"步骤2: 提取失败样本（保持原提示词）")
print(f"{'='*80}")

with open(DATASET_13_PATH, 'r', encoding='utf-8') as f:
    dataset_13 = json.load(f)

print(f"dataset_13总样本数: {len(dataset_13):,}")

# 构建missing集合
missing_set = set(missing_indices)

# 提取失败样本
failed_samples = []
v8_count = 0
v9_count = 0
unknown_count = 0

# 检测提示词版本的函数
def detect_prompt_version(instruction):
    """从instruction中检测提示词版本"""
    if '<think>' in instruction or 'wrap your analysis in <think> tags' in instruction:
        return 'v8'
    elif 'Stop immediately after producing the JSON' in instruction:
        return 'v9'
    else:
        return 'unknown'

for sample in tqdm(dataset_13, desc="提取失败样本"):
    global_idx = sample['metadata']['global_index']
    
    if global_idx in missing_set:
        # ⚠️ 关键：保持原instruction，不做任何转换
        
        # 检测提示词版本
        prompt_version = detect_prompt_version(sample['instruction'])
        
        # 添加提示词版本标记到metadata
        sample['metadata']['prompt_version_in_14'] = prompt_version
        sample['metadata']['is_dataset_14_retry'] = True
        sample['metadata']['failed_from_dataset'] = 13
        
        # 推断推理次数
        # 如果来自1-8号重推样本（v8），这是第4次
        # 如果来自9-12号样本（v9），这是第3次
        if prompt_version == 'v8':
            sample['metadata']['retry_count'] = 4
            sample['metadata']['retry_history'] = "original(1-8) → retry1(12) → retry2(13) → retry3(14)"
        elif prompt_version == 'v9':
            sample['metadata']['retry_count'] = 3
            sample['metadata']['retry_history'] = "original(9-12) → retry1(13) → retry2(14)"
        else:
            sample['metadata']['retry_count'] = 'unknown'
            sample['metadata']['retry_history'] = 'unknown'
        
        failed_samples.append(sample)
        
        # 统计提示词版本
        if prompt_version == 'v8':
            v8_count += 1
        elif prompt_version == 'v9':
            v9_count += 1
        else:
            unknown_count += 1

print(f"\n✅ 失败样本提取完成")
print(f"   总计: {len(failed_samples):,}条")
print(f"   预期: {len(missing_indices):,}条")
if len(failed_samples) == len(missing_indices):
    print(f"   ✅ 数量匹配")
else:
    print(f"   ⚠️ 数量不匹配！差异: {abs(len(failed_samples) - len(missing_indices))}")

print(f"\n提示词版本统计:")
print(f"   v8提示词: {v8_count:,}条 ({v8_count/len(failed_samples)*100:.2f}%)")
print(f"   v9提示词: {v9_count:,}条 ({v9_count/len(failed_samples)*100:.2f}%)")
if unknown_count > 0:
    print(f"   未知版本: {unknown_count:,}条 ({unknown_count/len(failed_samples)*100:.2f}%)")

# 步骤3: 验证去重
print(f"\n{'='*80}")
print(f"步骤3: 验证数据完整性")
print(f"{'='*80}")

global_indices = [s['metadata']['global_index'] for s in failed_samples]
unique_indices = set(global_indices)

print(f"总样本数: {len(failed_samples):,}")
print(f"唯一索引数: {len(unique_indices):,}")

if len(global_indices) != len(unique_indices):
    print(f"⚠️ 警告: 存在重复样本!")
    duplicates = len(global_indices) - len(unique_indices)
    print(f"   重复数量: {duplicates}")
else:
    print(f"✅ 验证通过: 无重复样本")

# 步骤4: 按相似度降序排序
print(f"\n{'='*80}")
print(f"步骤4: 按相似度降序排序")
print(f"{'='*80}")

failed_samples.sort(key=lambda x: x['metadata']['similarity'], reverse=True)

print(f"排序后相似度范围: [{failed_samples[0]['metadata']['similarity']:.4f}, {failed_samples[-1]['metadata']['similarity']:.4f}]")

# 步骤5: 重新编号sample_index
for idx, sample in enumerate(failed_samples):
    sample['metadata']['sample_index'] = idx

# 步骤6: 保存dataset_14
print(f"\n{'='*80}")
print(f"步骤5: 保存dataset_14.json")
print(f"{'='*80}")

with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
    json.dump(failed_samples, f, ensure_ascii=False, indent=2)

file_size_mb = os.path.getsize(OUTPUT_PATH) / 1024 / 1024
print(f"\n✅ dataset_14.json已保存")
print(f"   路径: {OUTPUT_PATH}")
print(f"   样本数: {len(failed_samples):,}")
print(f"   文件大小: {file_size_mb:.2f} MB")

# 步骤7: 生成统计信息
print(f"\n{'='*80}")
print(f"步骤6: 生成统计信息")
print(f"{'='*80}")

similarities = [s['metadata']['similarity'] for s in failed_samples]

# 分析推理次数分布
retry_count_distribution = {}
for sample in failed_samples:
    count = sample['metadata'].get('retry_count', 'unknown')
    retry_count_distribution[str(count)] = retry_count_distribution.get(str(count), 0) + 1

# 分析相似度分布
similarity_ranges = {
    '[0.90-1.00]': 0,
    '[0.80-0.90)': 0,
    '[0.70-0.80)': 0,
    '[0.60-0.70)': 0,
    '[0.50-0.60)': 0,
    '[0.00-0.50)': 0
}

for sim in similarities:
    if sim >= 0.90:
        similarity_ranges['[0.90-1.00]'] += 1
    elif sim >= 0.80:
        similarity_ranges['[0.80-0.90)'] += 1
    elif sim >= 0.70:
        similarity_ranges['[0.70-0.80)'] += 1
    elif sim >= 0.60:
        similarity_ranges['[0.60-0.70)'] += 1
    elif sim >= 0.50:
        similarity_ranges['[0.50-0.60)'] += 1
    else:
        similarity_ranges['[0.00-0.50)'] += 1

stats = {
    "dataset_id": 14,
    "total_samples": len(failed_samples),
    "creation_time": "2025-11-10",
    "description": "Failed samples from dataset 13 for retry (4th attempt for v8, 3rd for v9)",
    "source": "dataset_13_missing",
    "source_dataset": 13,
    "prompt_versions": {
        "v8_count": v8_count,
        "v9_count": v9_count,
        "unknown_count": unknown_count,
        "v8_percentage": round(v8_count / len(failed_samples) * 100, 2),
        "v9_percentage": round(v9_count / len(failed_samples) * 100, 2)
    },
    "retry_count_distribution": retry_count_distribution,
    "similarity_stats": {
        "min": float(min(similarities)),
        "max": float(max(similarities)),
        "mean": float(sum(similarities) / len(similarities)),
        "median": float(sorted(similarities)[len(similarities) // 2])
    },
    "similarity_distribution": similarity_ranges,
    "index_range": {
        "global_index_min": int(min(global_indices)),
        "global_index_max": int(max(global_indices))
    },
    "file_info": {
        "path": OUTPUT_PATH,
        "size_mb": round(file_size_mb, 2)
    },
    "notes": [
        "保持原提示词版本（v8或v9），未做任何转换",
        "v8样本已失败4次，v9样本已失败3次",
        "建议使用max_tokens=8192应对困难样本"
    ]
}

with open(SUMMARY_PATH, 'w', encoding='utf-8') as f:
    json.dump(stats, f, indent=2, ensure_ascii=False)

print(f"\n✅ dataset_14_summary.json已保存")
print(f"   路径: {SUMMARY_PATH}")

# 打印详细统计
print(f"\n{'='*80}")
print(f"Dataset 14制作完成！")
print(f"{'='*80}")

print(f"\n📊 详细统计:")
print(f"   总样本数: {len(failed_samples):,}")
print(f"   v8提示词: {v8_count:,} ({v8_count/len(failed_samples)*100:.2f}%)")
print(f"   v9提示词: {v9_count:,} ({v9_count/len(failed_samples)*100:.2f}%)")
print(f"\n   相似度范围: [{min(similarities):.4f}, {max(similarities):.4f}]")
print(f"   平均相似度: {sum(similarities)/len(similarities):.4f}")
print(f"\n   推理次数分布:")
for count, num in sorted(retry_count_distribution.items()):
    print(f"     {count}次推理: {num:,}条")

print(f"\n   文件大小: {file_size_mb:.2f} MB")
print(f"\n✅ 可以开始推理！")
print(f"   ⚠️ 注意：这次使用max_tokens=8192应对困难样本")
