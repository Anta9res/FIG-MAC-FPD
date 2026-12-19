#!/usr/bin/env python3
"""
阶段3.5: 失败样本重新推理
从4个数据集的失败样本中提取，重新进行推理
"""

import json
import os
from pathlib import Path


def collect_failed_samples():
    """收集所有失败样本"""
    print("="*80)
    print("📂 收集失败样本")
    print("="*80)
    
    all_failed = []
    
    for dataset_id in ['01', '02', '03', '04']:
        missing_file = f'/path/to/data/data/reasoning_project/inference_results_v3_dataset_{dataset_id}/reasoning_missing.json'
        
        print(f"\n处理数据集{dataset_id}...")
        with open(missing_file, 'r', encoding='utf-8') as f:
            missing_samples = json.load(f)
        
        print(f"  找到 {len(missing_samples)} 个失败样本")
        all_failed.extend(missing_samples)
    
    print(f"\n✅ 总共收集到 {len(all_failed)} 个失败样本")
    return all_failed


def convert_to_vllm_format(failed_samples):
    """转换为vLLM格式"""
    print("\n" + "="*80)
    print("🔄 转换为vLLM格式")
    print("="*80)
    
    vllm_samples = []
    
    for sample in failed_samples:
        # 使用原始instruction
        vllm_sample = {
            'instruction': sample['instruction'],
            'input': '',  # vLLM要求的字段
            'metadata': {
                'global_index': sample['global_index'],
                'question_paper_id': sample['question_paper_id'],
                'solution_id': sample['solution_id']
            }
        }
        vllm_samples.append(vllm_sample)
    
    print(f"✅ 转换完成: {len(vllm_samples)} 个样本")
    return vllm_samples


def save_retry_dataset(vllm_samples):
    """保存重试数据集"""
    print("\n" + "="*80)
    print("💾 保存重试数据集")
    print("="*80)
    
    output_dir = Path('/path/to/data/data/inference_datasets_v3')
    output_file = output_dir / 'reasoning_dataset_v3_retry_failed.json'
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(vllm_samples, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 已保存: {output_file}")
    print(f"   样本数: {len(vllm_samples)}")
    print(f"   文件大小: {output_file.stat().st_size / 1024 / 1024:.1f} MB")
    
    return str(output_file)


def analyze_failed_samples(failed_samples):
    """分析失败样本"""
    print("\n" + "="*80)
    print("📊 失败样本分析")
    print("="*80)
    
    # 统计原因
    reasons = {}
    for sample in failed_samples:
        reason = sample.get('reason', 'unknown')
        reasons[reason] = reasons.get(reason, 0) + 1
    
    print("\n失败原因统计:")
    for reason, count in reasons.items():
        print(f"  - {reason}: {count} ({count/len(failed_samples)*100:.2f}%)")
    
    # 分析raw_output长度
    lengths = [len(sample.get('raw_output', '')) for sample in failed_samples]
    
    print("\nRaw output长度统计:")
    print(f"  - 平均长度: {sum(lengths)/len(lengths):.0f} 字符")
    print(f"  - 最小长度: {min(lengths)} 字符")
    print(f"  - 最大长度: {max(lengths)} 字符")
    print(f"  - >500字符: {sum(1 for l in lengths if l > 500)} 个 ({sum(1 for l in lengths if l > 500)/len(lengths)*100:.1f}%)")
    
    # 显示几个示例
    print("\n失败样本示例 (前3个):")
    for idx, sample in enumerate(failed_samples[:3], 1):
        print(f"\n  样本{idx}:")
        print(f"    global_index: {sample['global_index']}")
        print(f"    question_paper_id: {sample['question_paper_id']}")
        print(f"    solution_id: {sample['solution_id']}")
        raw = sample.get('raw_output', '')
        print(f"    raw_output长度: {len(raw)} 字符")
        print(f"    raw_output预览: {raw[:150]}...")


def main():
    """主函数"""
    print("\n" + "="*80)
    print("🚀 阶段3.5: 失败样本重新推理 - 数据准备")
    print("="*80)
    
    # 1. 收集失败样本
    failed_samples = collect_failed_samples()
    
    # 2. 分析失败样本
    analyze_failed_samples(failed_samples)
    
    # 3. 转换为vLLM格式
    vllm_samples = convert_to_vllm_format(failed_samples)
    
    # 4. 保存重试数据集
    dataset_path = save_retry_dataset(vllm_samples)
    
    # 5. 输出总结
    print("\n" + "="*80)
    print("📊 数据准备完成")
    print("="*80)
    print(f"\n总样本数: {len(vllm_samples)}")
    print(f"输出文件: {dataset_path}")
    print(f"\n⚠️  注意:")
    print(f"  - 这些样本在之前推理中失败（reasoning_extraction_failed）")
    print(f"  - 72% (444/613) 的样本raw_output超过500字符")
    print(f"  - 建议使用 max_tokens=100 重新推理，确保输出<500字符")
    print(f"\n✅ 阶段3.5数据准备完成！")
    print("="*80)
    
    return dataset_path


if __name__ == "__main__":
    dataset_path = main()
