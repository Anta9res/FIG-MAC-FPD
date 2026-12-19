#!/usr/bin/env python3
"""
阶段3: INSPIRED Reasoning推理脚本
功能：
- 加载Qwen2.5-7B + LoRA适配器
- 批量推理并提取reasoning（JSON格式）
- 保存结果和失败样本
"""
import json
import csv
import argparse
import time
import os
import re
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest


def extract_reasoning(text):
    """
    从模型输出中提取reasoning字段（宽松解析）
    
    Args:
        text: 模型输出文本
    
    Returns:
        str or None: reasoning内容，解析失败返回None
    """
    # 策略1: 尝试提取JSON格式的reasoning
    # 由于停止符'}'可能截断JSON，先尝试补全
    if '{"reasoning":' in text or '{ "reasoning":' in text:
        # 添加缺失的结尾'}'
        if not text.rstrip().endswith('}'):
            text_fixed = text.rstrip() + '"}'  # 补全引号和花括号
        else:
            text_fixed = text
        
        # 尝试找到 {"reasoning": "..."}
        pattern = r'\{[\s]*"reasoning"[\s]*:[\s]*"([^"]+)"'
        match = re.search(pattern, text_fixed, re.DOTALL)
        
        if match:
            reasoning = match.group(1).strip()
            return reasoning if reasoning else None
    
    # 策略2: 尝试直接解析JSON（补全后）
    try:
        json_start = text.find('{')
        if json_start != -1:
            # 找到'reasoning'字段后的内容
            reasoning_key = text.find('"reasoning"', json_start)
            if reasoning_key != -1:
                # 找到冒号后的引号
                quote_start = text.find('"', reasoning_key + len('"reasoning"') + 1)
                if quote_start != -1:
                    # 找到结束引号（可能被截断）
                    quote_end = text.find('"', quote_start + 1)
                    if quote_end == -1:
                        # 被截断，取到文本结尾
                        reasoning = text[quote_start + 1:].strip()
                    else:
                        reasoning = text[quote_start + 1:quote_end].strip()
                    
                    # 清理可能的尾部字符
                    reasoning = reasoning.rstrip('\n }')
                    return reasoning if reasoning else None
    except:
        pass
    
    # 策略3: 如果文本以"The reasoning is that"开头，提取整个句子
    text_stripped = text.strip()
    if text_stripped.startswith('The reasoning is that'):
        reasoning = text_stripped[len('The reasoning is that'):].strip()
        # 移除可能的尾部标点
        reasoning = reasoning.rstrip('.')
        return reasoning if reasoning else None
    
    # 策略3.5: 其他常见开头模式
    prefixes = [
        'The proposed method in Paper B',
        'Paper B\'s',
        'The LEGAL-BERT model',
        'The reasoning is'
    ]
    for prefix in prefixes:
        if text_stripped.startswith(prefix):
            # 直接返回整个文本作为reasoning
            reasoning = text_stripped.rstrip('.')
            return reasoning if reasoning else None
    
    # 策略4: 查找"reasoning": "..."模式（不要求完整JSON）
    pattern2 = r'"reasoning"[\s]*:[\s]*"([^"]+)"'
    match2 = re.search(pattern2, text, re.DOTALL)
    if match2:
        reasoning = match2.group(1).strip()
        return reasoning if reasoning else None
    
    # 策略5（Fallback）: 如果前面所有策略都失败，检查文本是否为合理的reasoning
    # 如果文本包含关键词且长度合理，直接返回
    text_clean = text_stripped.rstrip('.')
    if len(text_clean) > 20 and len(text_clean) < 500:  # 合理的长度范围
        # 检查是否包含典型reasoning关键词
        keywords = ['Paper B', 'inspire', 'directly', 'method', 'approach', 'framework', 
                   'technique', 'can', 'provides', 'addresses']
        if any(keyword in text_clean for keyword in keywords):
            return text_clean
    
    return None


def process_predictions(samples, outputs):
    """
    处理模型输出，分类为有效样本和失败样本
    
    Args:
        samples: 原始样本列表（包含metadata和instruction）
        outputs: vLLM输出列表
    
    Returns:
        dict: {
            'valid': [有效样本列表],
            'missing': [失败样本信息列表]
        }
    """
    valid_samples = []
    missing_samples = []
    
    for sample, output in zip(samples, outputs):
        full_output = output.outputs[0].text
        metadata = sample['metadata']
        global_index = metadata['global_index']
        
        # 提取reasoning
        reasoning = extract_reasoning(full_output)
        
        # 解析失败
        if reasoning is None:
            missing_samples.append({
                'global_index': global_index,
                'question_paper_id': metadata['question_paper_id'],
                'solution_id': metadata['solution_id'],
                'raw_output': full_output,
                'reason': 'reasoning_parse_failed'
            })
            continue
        
        # 正常样本
        valid_samples.append({
            'global_index': global_index,
            'question_paper_id': metadata['question_paper_id'],
            'solution_id': metadata['solution_id'],
            'reasoning': reasoning,
            'raw_output': full_output
        })
    
    return {
        'valid': valid_samples,
        'missing': missing_samples
    }


def save_results(valid_samples, missing_samples, output_dir, stats):
    """
    保存推理结果
    
    Args:
        valid_samples: 有效样本列表
        missing_samples: 失败样本列表
        output_dir: 输出目录
        stats: 统计信息
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存CSV（仅包含成功样本）
    csv_path = os.path.join(output_dir, 'reasoning_results.csv')
    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
        if valid_samples:
            fieldnames = ['global_index', 'question_paper_id', 'solution_id', 'reasoning']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for sample in valid_samples:
                writer.writerow({
                    'global_index': sample['global_index'],
                    'question_paper_id': sample['question_paper_id'],
                    'solution_id': sample['solution_id'],
                    'reasoning': sample['reasoning']
                })
    
    print(f"✅ CSV已保存: {csv_path} ({len(valid_samples)}条)")
    
    # 保存完整结果（包含raw_output）
    full_results_path = os.path.join(output_dir, 'reasoning_results_full.json')
    with open(full_results_path, 'w', encoding='utf-8') as f:
        json.dump(valid_samples, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 完整结果已保存: {full_results_path}")
    
    # 保存失败样本
    if missing_samples:
        missing_path = os.path.join(output_dir, 'reasoning_missing.json')
        with open(missing_path, 'w', encoding='utf-8') as f:
            json.dump(missing_samples, f, ensure_ascii=False, indent=2)
        
        print(f"⚠️  失败样本已保存: {missing_path} ({len(missing_samples)}条)")
    
    # 保存统计信息
    summary_path = os.path.join(output_dir, 'inference_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    
    print(f"✅ 统计信息已保存: {summary_path}")


def main_inference(args):
    """主推理函数"""
    
    print("="*80)
    print("🚀 INSPIRED Reasoning 推理任务")
    print("="*80)
    print(f"模型: {args.base_model}")
    print(f"适配器: {args.lora_adapter}")
    print(f"数据集: {args.dataset_path}")
    print(f"输出目录: {args.output_dir}")
    print(f"样本限制: {args.sample_limit if args.sample_limit else '全部'}")
    print(f"max_tokens: {args.max_tokens}")
    print(f"temperature: 0.0 (确定性输出)")
    print(f"gpu_memory_utilization: {args.gpu_memory_utilization}")
    
    # 1. 加载数据集
    print(f"\n📂 加载数据集...")
    with open(args.dataset_path, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    
    # 应用offset和limit
    if args.sample_offset > 0:
        samples = samples[args.sample_offset:]
        print(f"   应用offset: {args.sample_offset}")
    
    if args.sample_limit:
        samples = samples[:args.sample_limit]
    
    print(f"✅ 数据集加载完成: {len(samples)}个样本")
    
    # 显示第一个样本预览
    if samples:
        first_sample = samples[0]
        print(f"\n第一个样本预览:")
        print(f"  global_index: {first_sample['metadata']['global_index']}")
        print(f"  question_paper_id: {first_sample['metadata']['question_paper_id']}")
        print(f"  solution_id: {first_sample['metadata']['solution_id']}")
        print(f"  instruction长度: {len(first_sample['instruction'])} 字符")
        print(f"  instruction前200字符:")
        print(f"    {first_sample['instruction'][:200]}...")
    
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
        temperature=0.0,  # 确定性输出
        max_tokens=args.max_tokens,
        stop=['<|im_end|>', '}']  # 添加 '}' 停止符
    )
    
    print(f"\n采样参数:")
    print(f"  temperature: 0.0")
    print(f"  max_tokens: {args.max_tokens}")
    print(f"  stop_tokens: ['<|im_end|>', '}}']")
    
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
        'sample_limit': args.sample_limit,
        'stop_tokens': ['<|im_end|>', '}'],
        'total_samples': len(samples),
        'valid_samples': len(results['valid']),
        'missing_samples': len(results['missing']),
        'valid_rate': len(results['valid']) / len(samples) * 100,
        'missing_rate': len(results['missing']) / len(samples) * 100,
        'total_time_seconds': total_time,
        'total_time_minutes': total_time / 60,
        'throughput_samples_per_sec': len(samples) / total_time
    }
    
    print(f"\n📊 统计结果:")
    print(f"   总样本数: {stats['total_samples']}")
    print(f"   成功样本: {stats['valid_samples']} ({stats['valid_rate']:.2f}%)")
    print(f"   失败样本: {stats['missing_samples']} ({stats['missing_rate']:.2f}%)")
    
    # 显示前3个成功样本
    if results['valid']:
        print(f"\n前3个成功样本预览:")
        for i, sample in enumerate(results['valid'][:3], 1):
            print(f"\n  样本 {i}:")
            print(f"    global_index: {sample['global_index']}")
            print(f"    reasoning: {sample['reasoning'][:150]}...")
            print(f"    reasoning长度: {len(sample['reasoning'])} 字符")
    
    # 显示失败样本（如果有）
    if results['missing']:
        print(f"\n⚠️  失败样本示例（前2个）:")
        for i, sample in enumerate(results['missing'][:2], 1):
            print(f"\n  失败样本 {i}:")
            print(f"    global_index: {sample['global_index']}")
            print(f"    reason: {sample['reason']}")
            print(f"    raw_output: {sample['raw_output'][:200]}...")
    
    # 7. 保存结果
    print(f"\n💾 保存结果...")
    save_results(results['valid'], results['missing'], args.output_dir, stats)
    
    print(f"\n✅ 推理任务完成！")
    print(f"="*80)
    
    return stats


def main():
    parser = argparse.ArgumentParser(description='INSPIRED Reasoning推理脚本')
    
    parser.add_argument('--base_model', type=str, required=True, 
                       help='Base模型路径')
    parser.add_argument('--lora_adapter', type=str, default=None, 
                       help='LoRA适配器路径')
    parser.add_argument('--dataset_path', type=str, required=True, 
                       help='数据集JSON文件路径')
    parser.add_argument('--output_dir', type=str, required=True, 
                       help='输出目录路径')
    parser.add_argument('--sample_offset', type=int, default=0, 
                       help='样本起始偏移')
    parser.add_argument('--sample_limit', type=int, default=None, 
                       help='限制样本数（用于测试）')
    parser.add_argument('--max_tokens', type=int, default=128, 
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
