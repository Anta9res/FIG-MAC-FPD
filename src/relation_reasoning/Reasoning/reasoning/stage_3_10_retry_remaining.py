#!/usr/bin/env python3
"""
阶段3.10: 继续重试剩余失败样本
"""

import json
from pathlib import Path


def main():
    """主函数"""
    print("\n" + "="*80)
    print("🚀 阶段3.10: 准备重试剩余失败样本")
    print("="*80)
    
    # 加载失败样本
    missing_file = '/path/to/data/data/reasoning_project/inference_results_v3_final_retry/reasoning_missing.json'
    
    with open(missing_file, 'r', encoding='utf-8') as f:
        failed_samples = json.load(f)
    
    print(f"\n✅ 找到 {len(failed_samples)} 个失败样本")
    
    # 转换为vLLM格式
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
    
    # 保存
    output_dir = Path('/path/to/data/data/inference_datasets_v3')
    output_file = output_dir / 'reasoning_dataset_v3_final_retry_2nd.json'
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(vllm_samples, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 已保存: {output_file}")
    print(f"   样本数: {len(vllm_samples)}")
    
    print(f"\n推荐推理参数:")
    print(f"  --max_tokens 128")
    print(f"  --temperature 0.5  (提高随机性，避免重复)")
    print(f"  --gpu_memory_utilization 0.95")
    
    print("\n" + "="*80)
    
    return str(output_file)


if __name__ == "__main__":
    main()
