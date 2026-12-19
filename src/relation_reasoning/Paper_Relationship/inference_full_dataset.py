#!/usr/bin/env python3
"""
全量推理脚本 - 支持大规模数据集推理
功能：
- 加载Qwen3-8B + LoRA v4适配器
- 批量推理并提取预测和thinking
- 保存CSV和missing.json
- NONE样本直接抛弃
"""
import json
import csv
import argparse
import time
import os
import re
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest


def extract_thinking(text):
    """
    提取<think>到</think>之间的内容
    
    Args:
        text: 模型输出文本
    
    Returns:
        str or None: thinking内容，如果为空或不存在返回None
    """
    # 匹配 <think>...</think>
    pattern = r'<think>(.*?)</think>'
    match = re.search(pattern, text, re.DOTALL)
    
    if match:
        thinking = match.group(1).strip()
        return thinking if thinking else None
    
    return None


def extract_prediction(text):
    """
    从模型输出中提取relationship_type
    
    Args:
        text: 模型输出文本
    
    Returns:
        str or None: INSPIRED/RELATED/NONE，解析失败返回None
    """
    # 由于停止符包含'}'，需要先补全可能缺失的'}'
    # 如果文本以{"relationship_type": "XXX"结尾（缺少}），补充它
    if '{"relationship_type":' in text or '{ "relationship_type":' in text:
        # 检查是否缺少结尾的'}'
        if not text.rstrip().endswith('}'):
            text = text + '}'
    
    # 尝试找到 {"relationship_type": "..."}
    pattern = r'\{[\s]*"relationship_type"[\s]*:[\s]*"(INSPIRED|RELATED|NONE)"[\s]*\}'
    match = re.search(pattern, text)
    
    if match:
        return match.group(1)

    return None


def process_predictions(samples, outputs):
    """
    处理模型输出，分类为有效样本、NONE样本、失败样本
    
    Args:
        samples: 原始样本列表（包含metadata和instruction）
        outputs: vLLM输出列表
    
    Returns:
        dict: {
            'valid': [有效样本列表],
            'none_count': NONE样本数量,
            'missing': [失败样本的global_index列表]
        }
    """
    valid_samples = []
    none_count = 0
    missing_indices = []
    
    for sample, output in zip(samples, outputs):
        full_output = output.outputs[0].text
        metadata = sample['metadata']
        global_index = metadata['global_index']
        
        # 提取预测结果
        prediction = extract_prediction(full_output)
        
        # 规则1：NONE直接抛弃
        if prediction == 'NONE':
            none_count += 1
            continue
        
        # 规则2：JSON解析失败
        if prediction is None:
            missing_indices.append(global_index)
            continue
        
        # 提取thinking
        thinking = extract_thinking(full_output)
        
        # 规则3：thinking为空
        if thinking is None:
            missing_indices.append(global_index)
            continue
        
        # 规则4：正常样本
        valid_samples.append({
            'global_index': global_index,
            'question_paper_id': metadata['question_paper_id'],
            'solution_id': metadata['solution_id'],
            'similarity': metadata['similarity'],
            'prediction': prediction,
            'thinking': thinking,
            'full_instruction': sample['instruction']
        })
    
    return {
        'valid': valid_samples,
        'none_count': none_count,
        'missing': missing_indices
    }


def save_results(valid_samples, missing_indices, output_dir, stats):
    """
    保存推理结果
    
    Args:
        valid_samples: 有效样本列表
        missing_indices: 失败样本的global_index列表
        output_dir: 输出目录
        stats: 统计信息
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存CSV
    csv_path = os.path.join(output_dir, 'predictions.csv')
    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
        if valid_samples:
            fieldnames = ['global_index', 'question_paper_id', 'solution_id', 
                         'similarity', 'prediction', 'thinking', 'full_instruction']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(valid_samples)
    
    print(f"✅ CSV已保存: {csv_path} ({len(valid_samples)}条)")
    
    # 保存missing.json
    missing_path = os.path.join(output_dir, 'missing.json')
    with open(missing_path, 'w', encoding='utf-8') as f:
        json.dump(missing_indices, f, indent=2)
    
    print(f"✅ missing.json已保存: {missing_path} ({len(missing_indices)}条)")
    
    # 保存统计信息
    summary_path = os.path.join(output_dir, 'inference_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    
    print(f"✅ 统计信息已保存: {summary_path}")


def main_inference(args):
    """主推理函数"""
    
    print("="*80)
    print("🚀 全量推理任务")
    print("="*80)
    print(f"模型: {args.base_model}")
    print(f"适配器: {args.lora_adapter}")
    print(f"数据集: {args.dataset_path}")
    print(f"输出目录: {args.output_dir}")
    print(f"样本限制: {args.sample_limit if args.sample_limit else '全部'}")
    print(f"max_tokens: {args.max_tokens}")
    print(f"gpu_memory_utilization: {args.gpu_memory_utilization}")
    
    # 1. 加载数据集
    print(f"\n📂 加载数据集...")
    with open(args.dataset_path, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    
    # 应用offset
    if args.sample_offset > 0:
        samples = samples[args.sample_offset:]
        print(f"   应用offset: {args.sample_offset}")
    
    if args.sample_limit:
        samples = samples[:args.sample_limit]
    
    print(f"✅ 数据集加载完成: {len(samples)}个样本")
    
    # 2. 加载模型
    print(f"\n⏳ 加载模型...")
    
    llm = LLM(
        model=args.base_model,
        enable_lora=True if args.lora_adapter else False,
        max_loras=1 if args.lora_adapter else 0,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True
    )
    
    print(f"✅ 模型加载完成")
    
    # 3. 配置采样参数
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        stop=['<|im_end|>', '}']  # 添加 '}' 停止符
    )
    
    # 4. 执行推理
    print(f"\n🚀 开始推理...")
    prompts = [s['instruction'] for s in samples]
    
    start_time = time.time()
    
    if args.lora_adapter:
        outputs = llm.generate(
            prompts,
            sampling_params,
            lora_request=LoRARequest("lora_adapter", 1, args.lora_adapter)
        )
    else:
        outputs = llm.generate(prompts, sampling_params)
    
    end_time = time.time()
    total_time = end_time - start_time
    
    print(f"✅ 推理完成")
    print(f"   总耗时: {total_time:.2f}秒 ({total_time/60:.2f}分钟)")
    print(f"   吞吐量: {len(samples)/total_time:.2f} samples/s")
    
    # 5. 处理输出
    print(f"\n📊 处理输出...")
    results = process_predictions(samples, outputs)
    
    # 6. 统计信息
    stats = {
        'dataset_path': args.dataset_path,
        'base_model': args.base_model,
        'lora_adapter': args.lora_adapter,
        'max_tokens': args.max_tokens,
        'gpu_memory_utilization': args.gpu_memory_utilization,
        'sample_offset': args.sample_offset,
        'stop_tokens': ['<|im_end|>', '}'],
        'total_samples': len(samples),
        'valid_samples': len(results['valid']),
        'none_samples': results['none_count'],
        'missing_samples': len(results['missing']),
        'valid_rate': len(results['valid']) / len(samples) * 100,
        'none_rate': results['none_count'] / len(samples) * 100,
        'missing_rate': len(results['missing']) / len(samples) * 100,
        'total_time_seconds': total_time,
        'total_time_minutes': total_time / 60,
        'throughput_samples_per_sec': len(samples) / total_time
    }
    
    print(f"\n📊 统计结果:")
    print(f"   总样本数: {stats['total_samples']}")
    print(f"   有效样本: {stats['valid_samples']} ({stats['valid_rate']:.1f}%)")
    print(f"   NONE样本: {stats['none_samples']} ({stats['none_rate']:.1f}%)")
    print(f"   失败样本: {stats['missing_samples']} ({stats['missing_rate']:.1f}%)")
    
    # 预测分布
    if results['valid']:
        inspired_count = sum(1 for s in results['valid'] if s['prediction'] == 'INSPIRED')
        related_count = sum(1 for s in results['valid'] if s['prediction'] == 'RELATED')
        print(f"\n   预测分布:")
        print(f"      INSPIRED: {inspired_count} ({inspired_count/len(results['valid'])*100:.1f}%)")
        print(f"      RELATED: {related_count} ({related_count/len(results['valid'])*100:.1f}%)")
    
    # 7. 保存结果
    print(f"\n💾 保存结果...")
    save_results(results['valid'], results['missing'], args.output_dir, stats)
    
    print(f"\n✅ 推理任务完成！")
    print(f"="*80)
    
    return stats


def main():
    parser = argparse.ArgumentParser(description='全量推理脚本')
    
    parser.add_argument('--base_model', type=str, required=True, 
                       help='Base模型路径')
    parser.add_argument('--lora_adapter', type=str, default=None, 
                       help='LoRA适配器路径')
    parser.add_argument('--dataset_path', type=str, required=True, 
                       help='数据集JSON文件路径')
    parser.add_argument('--output_dir', type=str, required=True, 
                       help='输出目录路径')
    parser.add_argument('--sample_offset', type=int, default=0, 
                       help='样本起始偏移（用于选择后N条样本）')
    parser.add_argument('--sample_limit', type=int, default=None, 
                       help='限制样本数（用于测试）')
    parser.add_argument('--max_tokens', type=int, default=1024, 
                       help='最大生成tokens')
    parser.add_argument('--max_model_len', type=int, default=4096, 
                       help='最大模型长度')
    parser.add_argument('--gpu_memory_utilization', type=float, default=0.96, 
                       help='GPU显存使用率')
    
    args = parser.parse_args()
    
    # 执行推理
    stats = main_inference(args)
    
    return stats


if __name__ == '__main__':
    main()
