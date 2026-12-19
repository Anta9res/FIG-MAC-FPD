#!/usr/bin/env python3
"""
阶段3: INSPIRED Reasoning推理脚本 v2
使用简化提示词（方案A），直接提取reasoning文本
"""
import json
import csv
import argparse
import time
import os
import re
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest


def extract_reasoning_simple(text):
    """
    简化版reasoning提取（方案A）
    直接提取模型输出的文本，无需解析JSON
    
    Args:
        text: 模型输出文本
    
    Returns:
        str or None: reasoning内容，提取失败返回None
    """
    # 去除前导和尾部空白
    text = text.strip()
    
    # 移除常见前缀
    prefixes_to_remove = [
        "The reasoning is that ",
        "The reasoning is: ",
        "Reasoning: ",
        "**Output:**\n\n",
        "**Output:**",
        "Output:\n\n",
        "Output:",
    ]
    
    for prefix in prefixes_to_remove:
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
            break
    
    # 移除Markdown代码块标记
    if text.startswith("```"):
        # 找到第一个换行后的内容
        lines = text.split('\n')
        if len(lines) > 1:
            text = '\n'.join(lines[1:]).strip()
    
    # 移除尾部的Markdown标记和JSON残留
    text = text.rstrip('`}\n "')
    
    # 如果文本包含JSON结构，尝试提取reasoning字段
    if '"reasoning":' in text or '"reasoning" :' in text:
        # 尝试提取JSON中的reasoning值
        pattern = r'"reasoning"\s*:\s*"([^"]+)"'
        match = re.search(pattern, text, re.DOTALL)
        if match:
            text = match.group(1).strip()
    
    # 如果有多行且第一行是纯文本（非格式标记），优先取第一行
    lines = text.split('\n')
    if len(lines) > 1:
        first_line = lines[0].strip()
        # 检查第一行是否为有效reasoning（长度合理且包含关键词）
        if len(first_line) > 20 and any(kw in first_line for kw in ['Paper B', 'inspire', 'method', 'approach']):
            text = first_line
    
    # 最终清理
    text = text.strip().rstrip('.')
    
    # 验证长度和内容
    if len(text) < 10 or len(text) > 500:
        return None
    
    # 检查是否包含典型reasoning关键词
    keywords = ['Paper B', 'Paper A', 'inspire', 'method', 'approach', 'technique', 
                'can', 'could', 'provide', 'address', 'solve', 'improve']
    if not any(keyword in text for keyword in keywords):
        return None
    
    return text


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
        instruction = sample['instruction']  # 获取完整输入
        global_index = metadata['global_index']
        
        # 提取reasoning（简化版）
        reasoning = extract_reasoning_simple(full_output)
        
        # 解析失败
        if reasoning is None:
            missing_samples.append({
                'global_index': global_index,
                'question_paper_id': metadata['question_paper_id'],
                'solution_id': metadata['solution_id'],
                'instruction': instruction,  # 保存完整输入
                'raw_output': full_output,
                'reason': 'reasoning_extraction_failed'
            })
            continue
        
        # 正常样本
        valid_samples.append({
            'global_index': global_index,
            'question_paper_id': metadata['question_paper_id'],
            'solution_id': metadata['solution_id'],
            'reasoning': reasoning,
            'instruction': instruction,  # 保存完整输入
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
        valid_samples: 有效样本列表（包含instruction, reasoning, raw_output等）
        missing_samples: 失败样本列表（包含instruction, raw_output等）
        output_dir: 输出目录
        stats: 统计信息
    
    输出文件：
        - reasoning_results.csv: 仅包含核心字段（global_index, question_paper_id, solution_id, reasoning）
        - reasoning_results_full.json: 包含完整字段（额外包含instruction和raw_output）
        - reasoning_missing.json: 失败样本（包含instruction和raw_output）
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存CSV（仅包含核心字段，不含instruction以保持文件可读性）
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
    
    # 保存完整结果（包含instruction和raw_output）
    full_results_path = os.path.join(output_dir, 'reasoning_results_full.json')
    with open(full_results_path, 'w', encoding='utf-8') as f:
        json.dump(valid_samples, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 完整结果已保存: {full_results_path}（包含instruction和raw_output）")
    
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
    print("🚀 INSPIRED Reasoning 推理任务 v2（方案A - 简化提取）")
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
    
    # 3. 配置采样参数（v2: 仅保留<|im_end|>停止符）
    sampling_params = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        stop=['<|im_end|>']  # v2: 不使用'}'停止符
    )
    
    print(f"\n采样参数:")
    print(f"  temperature: {args.temperature}")
    print(f"  max_tokens: {args.max_tokens}")
    print(f"  stop_tokens: ['<|im_end|>']")
    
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
        'temperature': args.temperature,
        'gpu_memory_utilization': args.gpu_memory_utilization,
        'sample_offset': args.sample_offset,
        'sample_limit': args.sample_limit,
        'stop_tokens': ['<|im_end|>'],
        'extraction_method': 'simplified_v2',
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
    parser = argparse.ArgumentParser(description='INSPIRED Reasoning推理脚本 v2')
    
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
    parser.add_argument('--gpu_memory_utilization', type=float, default=0.85, 
                       help='GPU显存使用率')
    parser.add_argument('--temperature', type=float, default=0.0, 
                       help='采样温度（0.0为确定性输出，>0增加随机性）')
    
    args = parser.parse_args()
    
    # 执行推理
    stats = main_inference(args)
    
    return stats


if __name__ == '__main__':
    main()
