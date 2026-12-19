#!/usr/bin/env python3
"""
阶段2: 测试数据准备脚本
===========================
功能：
1. 从已标注数据中随机抽取100条样本
2. 移除标注信息，保留原始输入数据
3. 转换为vLLM推理所需的JSON格式
4. 集成提示词模板，生成完整输入
"""

import json
import random
import os
from typing import List, Dict
from datetime import datetime
from english_prompt_template import get_english_prompt_template

# 配置参数
CONFIG = {
    "SAMPLE_SIZE": 100,  # 抽取样本数量
    "SEED": 42,  # 随机种子
    "DATA_DIR": "/path/to/data/data",  # 标注数据目录
    "OUTPUT_DIR": "/path/to/test_data",  # 输出目录
    "ANNOTATORS": ["博士生A", "博士生B", "博士生C"],  # 标注员列表
}

# 使用英文提示词模板
PROMPT_TEMPLATE = get_english_prompt_template()


def load_annotated_data() -> List[Dict]:
    """加载所有标注数据"""
    all_samples = []
    
    print("正在加载标注数据...")
    
    for annotator in CONFIG["ANNOTATORS"]:
        annotator_dir = os.path.join(CONFIG["DATA_DIR"], annotator)
        
        # 加载独立校验数据
        independent_file = os.path.join(annotator_dir, f"独立校验数据_20251020_142018.json")
        if os.path.exists(independent_file):
            with open(independent_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                samples = data.get("samples", [])
                print(f"  - {annotator} 独立校验数据: {len(samples)} 条")
                all_samples.extend(samples)
        
        # 加载共同校验数据（只从第一个标注员处加载，避免重复）
        if annotator == CONFIG["ANNOTATORS"][0]:
            common_file = os.path.join(annotator_dir, f"共同校验数据_20251020_142018.json")
            if os.path.exists(common_file):
                with open(common_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    samples = data.get("samples", [])
                    print(f"  - 共同校验数据: {len(samples)} 条")
                    all_samples.extend(samples)
    
    print(f"总计加载 {len(all_samples)} 条标注数据")
    return all_samples


def sample_test_data(all_samples: List[Dict], sample_size: int) -> List[Dict]:
    """从所有标注数据中随机抽取测试样本"""
    print(f"\n正在从 {len(all_samples)} 条数据中随机抽取 {sample_size} 条测试样本...")
    
    # 设置随机种子确保可复现
    random.seed(CONFIG["SEED"])
    
    # 随机抽样
    if len(all_samples) < sample_size:
        print(f"⚠️ 警告: 可用数据量({len(all_samples)}) < 需要数量({sample_size})")
        selected_samples = all_samples
    else:
        selected_samples = random.sample(all_samples, sample_size)
    
    print(f"✅ 成功抽取 {len(selected_samples)} 条测试样本")
    return selected_samples


def remove_annotation_info(samples: List[Dict]) -> List[Dict]:
    """移除标注信息，保留原始输入数据"""
    print(f"\n正在移除标注信息...")
    
    clean_samples = []
    for i, sample in enumerate(samples):
        clean_sample = {
            "sample_id": f"test_{i+1:03d}",  # 重新编号
            "paper_a_id": sample.get("paper_a_id", ""),
            "paper_a_abstract": sample.get("paper_a_abstract", ""),
            "paper_a_core_problem": sample.get("paper_a_core_problem", ""),
            "paper_b_id": sample.get("paper_b_id", ""),
            "solution_text": sample.get("solution_text", ""),
            # 移除以下字段：
            # - llm_classification
            # - llm_reasoning  
            # - human_classification
            # - notes
        }
        clean_samples.append(clean_sample)
    
    print(f"✅ 成功移除标注信息，保留 {len(clean_samples)} 条原始输入数据")
    return clean_samples


def convert_to_vllm_format(samples: List[Dict]) -> List[Dict]:
    """转换为vLLM推理所需的JSON格式"""
    print(f"\n正在转换为vLLM推理格式...")
    
    vllm_samples = []
    for sample in samples:
        # 构建论文A的内容（abstract + core_problem）
        paper_content = f"Abstract: {sample['paper_a_abstract']}\n\nCore Problem: {sample['paper_a_core_problem']}"
        
        # 使用提示词模板生成完整输入
        prompt = PROMPT_TEMPLATE.format(
            paper_content=paper_content,
            solution_text=sample['solution_text']
        )
        
        vllm_sample = {
            "sample_id": sample["sample_id"],
            "paper_a_id": sample["paper_a_id"],
            "paper_b_id": sample["paper_b_id"],
            "prompt": prompt,
            "metadata": {
                "paper_a_abstract": sample["paper_a_abstract"],
                "paper_a_core_problem": sample["paper_a_core_problem"],
                "solution_text": sample["solution_text"]
            }
        }
        vllm_samples.append(vllm_sample)
    
    print(f"✅ 成功转换 {len(vllm_samples)} 条数据为vLLM格式")
    return vllm_samples


def save_test_data(vllm_samples: List[Dict], output_dir: str):
    """保存测试数据"""
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 保存完整的测试数据（英文版本）
    output_file = os.path.join(output_dir, f"test_data_english_{timestamp}.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            "metadata": {
                "sample_count": len(vllm_samples),
                "created_at": timestamp,
                "seed": CONFIG["SEED"],
                "description": "从已标注数据中抽取的100条测试样本，用于vLLM推理速度测试"
            },
            "samples": vllm_samples
        }, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 测试数据已保存到: {output_file}")
    
    # 保存简化版本（仅包含prompt，用于批量推理）
    prompts_file = os.path.join(output_dir, f"test_prompts_english_{timestamp}.jsonl")
    with open(prompts_file, 'w', encoding='utf-8') as f:
        for sample in vllm_samples:
            prompt_data = {
                "sample_id": sample["sample_id"],
                "prompt": sample["prompt"]
            }
            f.write(json.dumps(prompt_data, ensure_ascii=False) + '\n')
    
    print(f"✅ 推理用prompts已保存到: {prompts_file}")
    
    return output_file, prompts_file


def main():
    """主函数"""
    print("="*80)
    print("阶段2: 测试数据准备")
    print("="*80)
    
    try:
        # 任务2.1: 从已标注数据中随机抽取100条样本
        print("\n【任务2.1】从已标注数据中随机抽取100条样本")
        all_samples = load_annotated_data()
        selected_samples = sample_test_data(all_samples, CONFIG["SAMPLE_SIZE"])
        
        # 任务2.2: 移除标注信息，保留原始输入数据
        print("\n【任务2.2】移除标注信息，保留原始输入数据")
        clean_samples = remove_annotation_info(selected_samples)
        
        # 任务2.3: 转换为vLLM推理所需的JSON格式
        print("\n【任务2.3】转换为vLLM推理所需的JSON格式")
        vllm_samples = convert_to_vllm_format(clean_samples)
        
        # 任务2.4: 集成提示词模板，生成完整输入
        print("\n【任务2.4】集成提示词模板，生成完整输入")
        output_file, prompts_file = save_test_data(vllm_samples, CONFIG["OUTPUT_DIR"])
        
        print("\n" + "="*80)
        print("✅ 阶段2任务完成!")
        print("="*80)
        print(f"📁 输出文件:")
        print(f"  - 完整测试数据: {output_file}")
        print(f"  - 推理用prompts: {prompts_file}")
        print(f"📊 数据统计:")
        print(f"  - 测试样本数: {len(vllm_samples)}")
        print(f"  - 随机种子: {CONFIG['SEED']}")
        
        # 显示第一个样本的示例
        if vllm_samples:
            print(f"\n📝 第一个样本示例:")
            sample = vllm_samples[0]
            print(f"  - Sample ID: {sample['sample_id']}")
            print(f"  - Paper A ID: {sample['paper_a_id']}")
            print(f"  - Paper B ID: {sample['paper_b_id']}")
            print(f"  - Prompt长度: {len(sample['prompt'])} 字符")
        
    except Exception as e:
        print(f"\n❌ 错误: {str(e)}")
        raise


if __name__ == "__main__":
    main()
