#!/usr/bin/env python3
"""
阶段3.6: 再次重试失败样本
对仍然失败的388个样本进行第二次重试，使用更严格的限制
"""

import json
from pathlib import Path


def collect_still_failed_samples():
    """收集仍然失败的样本"""
    print("="*80)
    print("📂 收集仍然失败的样本")
    print("="*80)
    
    missing_file = '/path/to/data/data/reasoning_project/inference_results_v3_retry_failed/reasoning_missing.json'
    
    with open(missing_file, 'r', encoding='utf-8') as f:
        still_failed = json.load(f)
    
    print(f"✅ 找到 {len(still_failed)} 个仍然失败的样本")
    
    # 分析输出长度
    lengths = [len(item.get('raw_output', '')) for item in still_failed]
    print(f"\nRaw output长度统计:")
    print(f"  - 平均: {sum(lengths)/len(lengths):.0f} 字符")
    print(f"  - >500字符: {sum(1 for l in lengths if l > 500)} 个 ({sum(1 for l in lengths if l > 500)/len(lengths)*100:.1f}%)")
    
    return still_failed


def convert_to_vllm_format(failed_samples):
    """转换为vLLM格式"""
    print("\n" + "="*80)
    print("🔄 转换为vLLM格式")
    print("="*80)
    
    vllm_samples = []
    
    for sample in failed_samples:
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
    
    print(f"✅ 转换完成: {len(vllm_samples)} 个样本")
    return vllm_samples


def save_retry_dataset(vllm_samples):
    """保存重试数据集"""
    print("\n" + "="*80)
    print("💾 保存重试数据集")
    print("="*80)
    
    output_dir = Path('/path/to/data/data/inference_datasets_v3')
    output_file = output_dir / 'reasoning_dataset_v3_retry_failed_2nd.json'
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(vllm_samples, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 已保存: {output_file}")
    print(f"   样本数: {len(vllm_samples)}")
    print(f"   文件大小: {output_file.stat().st_size / 1024 / 1024:.1f} MB")
    
    return str(output_file)


def main():
    """主函数"""
    print("\n" + "="*80)
    print("🚀 阶段3.6: 再次重试失败样本 - 数据准备")
    print("="*80)
    
    # 1. 收集仍然失败的样本
    still_failed = collect_still_failed_samples()
    
    # 2. 转换为vLLM格式
    vllm_samples = convert_to_vllm_format(still_failed)
    
    # 3. 保存重试数据集
    dataset_path = save_retry_dataset(vllm_samples)
    
    # 4. 输出总结
    print("\n" + "="*80)
    print("📊 数据准备完成")
    print("="*80)
    print(f"\n总样本数: {len(vllm_samples)}")
    print(f"输出文件: {dataset_path}")
    print(f"\n⚠️  注意:")
    print(f"  - 这些样本已经失败2次")
    print(f"  - 建议使用 max_tokens=80 进行第二次重试")
    print(f"  - 如果仍然失败，可能需要手动处理或接受失败")
    print(f"\n✅ 阶段3.6数据准备完成！")
    print("="*80)
    
    return dataset_path


if __name__ == "__main__":
    dataset_path = main()
