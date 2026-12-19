#!/usr/bin/env python3
"""
vLLM推理脚本 - 基于LLaMA Factory配置的vLLM实现
使用 Qwen3 基座模型 + LoRA 适配器进行 vLLM 批量推理
"""

import os
import json
import time
import logging
import psutil
import torch
from typing import List, Dict, Any
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from transformers import AutoTokenizer

# 配置详细日志
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('/path/to/vllm_debug.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def log_memory_usage(stage: str):
    """记录内存使用情况"""
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.memory_allocated() / 1024**3  # GB
        gpu_memory_cached = torch.cuda.memory_reserved() / 1024**3  # GB
        gpu_memory_max = torch.cuda.max_memory_allocated() / 1024**3  # GB
        logger.info(f"[{stage}] GPU内存: 已分配={gpu_memory:.2f}GB, 缓存={gpu_memory_cached:.2f}GB, 峰值={gpu_memory_max:.2f}GB")
    
    cpu_memory = psutil.virtual_memory()
    logger.info(f"[{stage}] CPU内存: 使用={cpu_memory.used/1024**3:.2f}GB, 总计={cpu_memory.total/1024**3:.2f}GB, 使用率={cpu_memory.percent:.1f}%")

# 显式绑定GPU0（系统只有一个GPU）
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

def load_test_data(dataset_path: str, max_samples: int = None) -> List[Dict[str, Any]]:
    """加载测试数据集"""
    print(f"正在加载数据集: {dataset_path}")
    
    with open(dataset_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if max_samples:
        data = data[:max_samples]
    
    print(f"已加载 {len(data)} 条数据")
    return data

def format_prompt(item: Dict[str, Any], template: str = "qwen", tokenizer=None) -> str:
    """格式化输入提示词，使用Qwen官方chat_template，并默认关闭thinking"""
    if template == "qwen" and tokenizer is not None:
        # 使用Qwen官方chat template禁用thinking模式
        instruction = item.get('instruction', '')
        input_text = item.get('input', '')
        
        # 检查input_text是否为空，如果为空则跳过该样本
        if not input_text or input_text.strip() == '':
            raise ValueError(f"样本的input_text为空，跳过该样本")
        
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": f"{instruction}\n{input_text}"}
        ]
        
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True
        )
        return prompt
    else:
        # 简单格式或fallback
        return item.get('instruction', '') + '\n' + item.get('input', '')

def main():
    """主函数"""
    print("=== vLLM推理脚本启动 ===")
    
    # 配置参数 - 基于LLaMA Factory配置
    config = {
        # 模型配置
        "model_path": "/path/to/data/data/models/Qwen3-14B",
        "lora_adapter_path": "/path/to/data/outputs/lora_adapter_direct_14B",
        "trust_remote_code": True,
        
        # 数据配置
        "dataset_path": "/path/to/data/data/datasets/ACL-2020-main.json",
        "template": "qwen",
        "max_model_len": 32768,  # 根据vLLM建议调整，避免KV cache内存不足
        
        # 生成配置
        "max_new_tokens": 4400,
        "temperature": 0.0,  # 对应do_sample=false的贪婪解码
        "top_p": 1.0,
        "do_sample": False,
        "num_beams": 1,
        
        # 性能配置
        "dtype": "bfloat16",  # 对应pure_bf16
        "gpu_memory_utilization": 0.95,  # 降低GPU内存利用率，避免OOM
        "max_num_seqs": 12,  # 先降低并发数进行测试  
        
        # 输出配置
        "output_base_dir": "/path/to/model_output/Qwen3-14B",
        "max_samples": None  # 处理所有样本
    }
    
    # 根据输入数据文件名创建输出目录
    dataset_filename = os.path.splitext(os.path.basename(config["dataset_path"]))[0]  # 获取不带扩展名的文件名
    config["output_dir"] = os.path.join(config["output_base_dir"], dataset_filename)
    os.makedirs(config["output_dir"], exist_ok=True)
    
    print("配置参数:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    # 初始化tokenizer
    print("\n正在初始化tokenizer...")
    log_memory_usage("tokenizer初始化前")
    tokenizer = AutoTokenizer.from_pretrained(config["model_path"], trust_remote_code=True)
    print("tokenizer初始化成功!")
    log_memory_usage("tokenizer初始化后")
    
    # 初始化vLLM引擎
    print("\n正在初始化vLLM引擎...")
    log_memory_usage("vLLM引擎初始化前")
    try:
        llm = LLM(
            model=config["model_path"],
            trust_remote_code=config["trust_remote_code"],
            dtype=config["dtype"],
            max_model_len=config["max_model_len"],
            gpu_memory_utilization=config["gpu_memory_utilization"],
            max_num_seqs=config["max_num_seqs"],
            enable_lora=True,  # 启用LoRA支持
            max_loras=1,
            max_lora_rank=64,  # 根据您的LoRA配置调整
            disable_custom_all_reduce=True,
            # 添加调试参数
            disable_log_stats=False,  # 启用统计日志
        )
        print("vLLM引擎初始化成功!")
        log_memory_usage("vLLM引擎初始化后")
        
        # 记录引擎配置信息
        logger.info(f"vLLM引擎配置: max_model_len={config['max_model_len']}, max_num_seqs={config['max_num_seqs']}")
        logger.info(f"GPU内存利用率: {config['gpu_memory_utilization']}")
        
    except Exception as e:
        print(f"vLLM引擎初始化失败: {e}")
        logger.error(f"vLLM引擎初始化失败: {e}")
        return
    
    # 设置采样参数
    sampling_params = SamplingParams(
        temperature=config["temperature"],
        top_p=config["top_p"],
        max_tokens=config["max_new_tokens"],
        stop=["<|im_end|>"],  # Qwen停止词
    )
    
    # 创建LoRA请求
    lora_request = LoRARequest("lora_adapter", 1, config["lora_adapter_path"])
    
    # 加载测试数据
    try:
        test_data = load_test_data(config["dataset_path"], config["max_samples"])
    except Exception as e:
        print(f"加载数据集失败: {e}")
        return
    
    # 准备输入提示词
    print("\n正在准备输入提示词...")
    log_memory_usage("数据预处理前")
    prompts = []
    valid_items = []
    skipped_count = 0
    prompt_lengths = []
    
    for i, item in enumerate(test_data):
        try:
            prompt = format_prompt(item, config["template"], tokenizer)
            prompt_tokens = len(tokenizer.encode(prompt))
            prompts.append(prompt)
            valid_items.append(item)
            prompt_lengths.append(prompt_tokens)
            
            print(f"样本 {len(prompts)}: tokens={prompt_tokens}, 内容={prompt[:100]}...")
            logger.debug(f"样本 {len(prompts)}: prompt长度={prompt_tokens} tokens")
            
        except ValueError as e:
            print(f"跳过样本 {i+1}: {e}")
            logger.warning(f"跳过样本 {i+1}: {e}")
            skipped_count += 1
    
    # 统计prompt长度信息
    if prompt_lengths:
        avg_length = sum(prompt_lengths) / len(prompt_lengths)
        max_length = max(prompt_lengths)
        min_length = min(prompt_lengths)
        logger.info(f"Prompt统计: 平均长度={avg_length:.0f}, 最大长度={max_length}, 最小长度={min_length}")
        print(f"Prompt统计: 平均长度={avg_length:.0f}, 最大长度={max_length}, 最小长度={min_length}")
    
    print(f"\n有效样本数: {len(prompts)}, 跳过样本数: {skipped_count}")
    log_memory_usage("数据预处理后")
    
    # 创建输出文件并初始化
    output_file = os.path.join(config["output_dir"], f"{dataset_filename}_predictions.json")
    print(f"\n创建输出文件: {output_file}")
    
    # 初始化输出文件为空的JSON数组
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("[\n")
    
    # 执行推理
    print(f"\n开始推理 {len(prompts)} 个样本...")
    logger.info(f"开始推理: 样本数={len(prompts)}, max_num_seqs={config['max_num_seqs']}")
    log_memory_usage("推理开始前")
    
    # 计算预期的批次数
    expected_batches = (len(prompts) + config["max_num_seqs"] - 1) // config["max_num_seqs"]
    logger.info(f"预期批次数: {expected_batches} (每批最多{config['max_num_seqs']}个样本)")
    
    start_time = time.time()
    
    try:
        # 设置环境变量启用详细日志
        os.environ["VLLM_LOG_LEVEL"] = "DEBUG"
        
        outputs = llm.generate(
            prompts, 
            sampling_params,
            lora_request=lora_request
        )
        
        inference_time = time.time() - start_time
        print(f"推理完成! 总耗时: {inference_time:.2f}秒")
        print(f"平均每个样本: {inference_time/len(prompts):.2f}秒")
        
        log_memory_usage("推理完成后")
        logger.info(f"推理完成: 总耗时={inference_time:.2f}秒, 平均每样本={inference_time/len(prompts):.2f}秒")
        
    except Exception as e:
        print(f"推理过程中出错: {e}")
        logger.error(f"推理过程中出错: {e}")
        log_memory_usage("推理出错时")
        return
    
    # 处理和保存结果
    print("\n正在处理结果...")
    log_memory_usage("结果处理开始")
    
    # 质量检测统计
    quality_issues = {
        "contains_prompt": 0,
        "repetitive_content": 0,
        "placeholder_content": 0,
        "empty_output": 0,
        "abnormal_length": 0
    }
    
    for i, (output, original_data) in enumerate(zip(outputs, valid_items)):
        prompt = output.prompt
        generated_text = output.outputs[0].text
        
        # 质量检测
        quality_flags = []
        
        # 检测是否包含提示词
        if len(prompt) > 100 and prompt[:100] in generated_text:
            quality_issues["contains_prompt"] += 1
            quality_flags.append("包含提示词")
        
        # 检测重复内容
        if len(generated_text) > 50:
            words = generated_text.split()
            if len(words) > 10:
                word_freq = {}
                for word in words:
                    word_freq[word] = word_freq.get(word, 0) + 1
                max_freq = max(word_freq.values()) if word_freq else 0
                if max_freq > len(words) * 0.3:  # 如果某个词出现频率超过30%
                    quality_issues["repetitive_content"] += 1
                    quality_flags.append("重复内容")
        
        # 检测占位符
        placeholder_patterns = ["-", "—", "...", "***", "###"]
        for pattern in placeholder_patterns:
            if pattern * 3 in generated_text:  # 连续出现3次以上
                quality_issues["placeholder_content"] += 1
                quality_flags.append("占位符内容")
                break
        
        # 检测空输出
        if len(generated_text.strip()) == 0:
            quality_issues["empty_output"] += 1
            quality_flags.append("空输出")
        
        # 检测异常长度
        if len(generated_text) < 10 or len(generated_text) > 10000:
            quality_issues["abnormal_length"] += 1
            quality_flags.append("异常长度")
        
        result = {
            "id": i,
            "instruction": original_data.get("instruction", ""),
            "input": original_data.get("input", ""),
            "output": original_data.get("output", ""),
            "generated_text": generated_text,
            "prompt": prompt,
            "quality_flags": quality_flags,
            "generated_length": len(generated_text)
        }
        
        print(f"\n=== 样本 {i+1} ===")
        print(f"指令: {result['instruction'][:100]}...")
        print(f"生成长度: {len(generated_text)} 字符")
        print(f"生成: {generated_text[:200]}...")
        if quality_flags:
            print(f"质量问题: {', '.join(quality_flags)}")
            logger.warning(f"样本 {i+1} 质量问题: {', '.join(quality_flags)}")
        
        # 立即将当前样本结果写入文件
        with open(output_file, 'a', encoding='utf-8') as f:
            if i > 0:
                f.write(",\n")
            json.dump(result, f, ensure_ascii=False, indent=2)
    
    # 完成JSON数组
    with open(output_file, 'a', encoding='utf-8') as f:
        f.write("\n]")
    
    print(f"\n结果已保存到: {output_file}")
    
    # 输出质量统计
    print(f"\n=== 质量统计 ===")
    total_samples = len(outputs)
    for issue_type, count in quality_issues.items():
        percentage = (count / total_samples) * 100 if total_samples > 0 else 0
        print(f"{issue_type}: {count}/{total_samples} ({percentage:.1f}%)")
        logger.info(f"质量问题 {issue_type}: {count}/{total_samples} ({percentage:.1f}%)")
    
    # 生成统计信息
    stats = {
        "total_samples": len(outputs),
        "total_time": inference_time,
        "avg_time_per_sample": inference_time / len(outputs),
        "quality_issues": quality_issues,
        "quality_percentages": {k: (v/total_samples)*100 for k, v in quality_issues.items()},
        "config": config
    }
    
    stats_file = os.path.join(config["output_dir"], "inference_stats.json")
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    
    print(f"统计信息已保存到: {stats_file}")
    print("\n=== vLLM推理完成 ===")

if __name__ == "__main__":
    main()
