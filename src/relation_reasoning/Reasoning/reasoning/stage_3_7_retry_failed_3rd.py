#!/usr/bin/env python3
"""
阶段3.7: 第三次重试失败样本
对最后159个失败样本进行第三次重试
"""

import json
from pathlib import Path


def main():
    """主函数"""
    print("\n" + "="*80)
    print("🚀 阶段3.7: 第三次重试失败样本 - 数据准备")
    print("="*80)
    
    # 加载第二次重试的失败样本
    missing_file = '/path/to/data/data/reasoning_project/inference_results_v3_retry_failed_2nd/reasoning_missing.json'
    
    with open(missing_file, 'r', encoding='utf-8') as f:
        still_failed = json.load(f)
    
    print(f"\n✅ 找到 {len(still_failed)} 个仍然失败的样本")
    
    # 转换为vLLM格式
    vllm_samples = []
    for sample in still_failed:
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
    output_file = output_dir / 'reasoning_dataset_v3_retry_failed_3rd.json'
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(vllm_samples, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 已保存: {output_file}")
    print(f"   样本数: {len(vllm_samples)}")
    print(f"\n⚠️  注意: 建议使用 max_tokens=70 进行第三次重试")
    print("="*80)
    
    return str(output_file)


if __name__ == "__main__":
    main()
