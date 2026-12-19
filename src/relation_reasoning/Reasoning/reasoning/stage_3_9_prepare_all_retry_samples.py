#!/usr/bin/env python3
"""
阶段3.9: 合并所有需要重新推理的样本
包括：
1. 136个之前失败的样本
2. 426个问题样本（元指令、重复、过短等）
"""

import json
from pathlib import Path


def main():
    """主函数"""
    print("\n" + "="*80)
    print("🚀 阶段3.9: 合并所有需要重新推理的样本")
    print("="*80)
    
    # 1. 加载之前失败的136个样本
    print("\n📂 加载之前失败的样本...")
    failed_file = '/path/to/data/data/reasoning_project/inference_results_v3_retry_failed_3rd/reasoning_missing.json'
    with open(failed_file, 'r', encoding='utf-8') as f:
        failed_samples = json.load(f)
    print(f"  失败样本: {len(failed_samples)} 个")
    
    # 2. 加载问题样本
    print("\n📂 加载问题样本...")
    bad_samples_file = '/path/to/data/data/reasoning_project/validation_issues_v2/all_bad_samples_for_retry.json'
    with open(bad_samples_file, 'r', encoding='utf-8') as f:
        bad_samples = json.load(f)
    print(f"  问题样本: {len(bad_samples)} 个")
    
    # 3. 合并并去重
    print("\n🔄 合并并去重...")
    all_retry_samples = []
    seen_indices = set()
    
    # 添加失败样本
    for sample in failed_samples:
        global_index = sample['global_index']
        if global_index not in seen_indices:
            all_retry_samples.append(sample)
            seen_indices.add(global_index)
    
    # 添加问题样本
    for sample in bad_samples:
        global_index = sample['global_index']
        if global_index not in seen_indices:
            all_retry_samples.append(sample)
            seen_indices.add(global_index)
    
    print(f"  合并后总数: {len(all_retry_samples)} 个（去重）")
    
    # 4. 转换为vLLM格式
    print("\n🔄 转换为vLLM格式...")
    vllm_samples = []
    for sample in all_retry_samples:
        vllm_sample = {
            'instruction': sample['instruction'],
            'input': '',
            'metadata': {
                'global_index': sample['global_index'],
                'question_paper_id': sample['question_paper_id'],
                'solution_id': sample['solution_id']
            }
        }
        vllm_samples.append(vllm_sample)
    
    print(f"  转换完成: {len(vllm_samples)} 个样本")
    
    # 5. 保存
    print("\n💾 保存重试数据集...")
    output_dir = Path('/path/to/data/data/inference_datasets_v3')
    output_file = output_dir / 'reasoning_dataset_v3_final_retry.json'
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(vllm_samples, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 已保存: {output_file}")
    print(f"   样本数: {len(vllm_samples)}")
    print(f"   文件大小: {output_file.stat().st_size / 1024 / 1024:.1f} MB")
    
    # 6. 统计信息
    print("\n" + "="*80)
    print("📊 统计信息")
    print("="*80)
    print(f"\n来源分布:")
    print(f"  - 之前失败: {len(failed_samples)} 个")
    print(f"  - 问题样本: {len(bad_samples)} 个")
    print(f"  - 重复样本: {len(failed_samples) + len(bad_samples) - len(all_retry_samples)} 个")
    print(f"  - 最终总数: {len(all_retry_samples)} 个")
    
    print(f"\n推荐推理参数:")
    print(f"  --max_tokens 128  (给模型充足表达空间)")
    print(f"  --temperature 0.3  (增加随机性，避免陷入循环)")
    print(f"  --gpu_memory_utilization 0.95")
    
    print("\n" + "="*80)
    print("✅ 数据准备完成！")
    print("="*80)
    
    return str(output_file)


if __name__ == "__main__":
    main()
