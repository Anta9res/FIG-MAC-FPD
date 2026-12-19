#!/usr/bin/env python3
"""
阶段2: 推理数据集制作
将540,005个INSPIRED样本分割为4个子数据集，转换为vLLM格式
"""

import json
import os
from pathlib import Path

def load_data():
    """加载INSPIRED样本数据"""
    data_file = "/path/to/data/data/reasoning_project/inspired_samples_with_content.json"
    print(f"加载数据: {data_file}")
    with open(data_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"  数据量: {len(data):,} 条")
    return data

def load_prompt_template():
    """加载提示词模板"""
    prompt_file = "/path/to/data/data/prompt/prompt_reasoning.txt"
    print(f"\n加载提示词模板: {prompt_file}")
    with open(prompt_file, 'r', encoding='utf-8') as f:
        template = f.read()
    print(f"  模板长度: {len(template)} 字符")
    return template

def fill_prompt_template(template, paper_a_abstract, paper_a_core_problem, paper_b_solution):
    """填充提示词模板"""
    filled = template.replace("{paper_a_abstract}", paper_a_abstract)
    filled = filled.replace("{paper_a_core_problem}", paper_a_core_problem)
    filled = filled.replace("{paper_b_solution}", paper_b_solution)
    return filled

def split_into_datasets(data, num_datasets=4):
    """将数据分割为指定数量的子数据集"""
    total = len(data)
    size_per_dataset = total // num_datasets
    
    print(f"\n数据集分割策略:")
    print(f"  总样本数: {total:,}")
    print(f"  数据集数量: {num_datasets}")
    print(f"  每个数据集: 约{size_per_dataset:,} 个样本")
    
    datasets = []
    for i in range(num_datasets):
        start_idx = i * size_per_dataset
        if i == num_datasets - 1:
            # 最后一个数据集包含剩余所有样本
            end_idx = total
        else:
            end_idx = (i + 1) * size_per_dataset
        
        dataset = data[start_idx:end_idx]
        datasets.append(dataset)
        print(f"  数据集 {i+1}: [{start_idx:,}, {end_idx:,}) = {len(dataset):,} 个样本")
    
    # 验证无重复无遗漏
    total_samples = sum(len(ds) for ds in datasets)
    print(f"\n验证:")
    print(f"  总样本数: {total_samples:,}")
    print(f"  原始样本数: {total:,}")
    print(f"  ✅ 无遗漏" if total_samples == total else "❌ 有遗漏")
    
    return datasets

def convert_to_vllm_format(samples, template):
    """转换为vLLM格式"""
    vllm_samples = []
    
    for sample in samples:
        # 填充提示词模板
        instruction = fill_prompt_template(
            template,
            sample['paper_a_abstract'],
            sample['paper_a_core_problem'],
            sample['paper_b_solution']
        )
        
        # 构建vLLM格式
        vllm_sample = {
            "instruction": instruction,
            "input": "",  # 标准vLLM格式要求input为空字符串
            "metadata": {
                "global_index": sample['global_index'],
                "solution_id": sample['solution_id'],
                "question_paper_id": sample['question_paper_id']
            }
        }
        
        vllm_samples.append(vllm_sample)
    
    return vllm_samples

def save_datasets(datasets, template):
    """保存数据集"""
    output_dir = "/path/to/data/data/inference_datasets"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"\n保存数据集到: {output_dir}")
    
    saved_files = []
    
    for i, dataset in enumerate(datasets, 1):
        dataset_id = f"{i:02d}"
        output_file = os.path.join(output_dir, f"reasoning_dataset_{dataset_id}.json")
        
        print(f"\n处理数据集 {i}/{len(datasets)}...")
        print(f"  样本数: {len(dataset):,}")
        
        # 转换为vLLM格式
        print(f"  转换为vLLM格式...")
        vllm_samples = convert_to_vllm_format(dataset, template)
        
        # 保存
        print(f"  保存到: {output_file}")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(vllm_samples, f, ensure_ascii=False, indent=2)
        
        file_size = os.path.getsize(output_file) / 1024 / 1024
        print(f"  ✅ 已保存 {len(vllm_samples):,} 条记录")
        print(f"  文件大小: {file_size:.1f} MB")
        
        saved_files.append({
            'dataset_id': dataset_id,
            'file': output_file,
            'sample_count': len(vllm_samples),
            'file_size_mb': file_size
        })
    
    return saved_files

def validate_datasets(saved_files):
    """验证数据集质量"""
    print("\n" + "=" * 80)
    print("数据集验证")
    print("=" * 80)
    
    for file_info in saved_files:
        print(f"\n验证数据集 {file_info['dataset_id']}...")
        
        # 读取JSON
        with open(file_info['file'], 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"  ✅ JSON格式正确")
        print(f"  样本数: {len(data):,}")
        
        # 检查第一个样本的格式
        if data:
            first_sample = data[0]
            required_keys = ['instruction', 'input', 'metadata']
            has_all_keys = all(key in first_sample for key in required_keys)
            
            print(f"  必需字段: {'✅ 完整' if has_all_keys else '❌ 缺失'}")
            
            # 检查instruction是否包含提示词模板的关键部分
            instruction = first_sample['instruction']
            has_system = '<|im_start|>system' in instruction
            has_user = '<|im_start|>user' in instruction
            has_assistant = '<|im_start|>assistant' in instruction
            has_no_placeholder = (
                '{paper_a_abstract}' not in instruction and
                '{paper_a_core_problem}' not in instruction and
                '{paper_b_solution}' not in instruction
            )
            
            print(f"  对话模板: {'✅' if has_system and has_user and has_assistant else '❌'}")
            print(f"  占位符: {'✅ 无残留' if has_no_placeholder else '❌ 有残留'}")
            print(f"  input字段为空: {'✅' if first_sample['input'] == '' else '❌'}")
            
            # 检查metadata
            metadata = first_sample['metadata']
            has_global_index = 'global_index' in metadata
            has_solution_id = 'solution_id' in metadata
            has_question_paper_id = 'question_paper_id' in metadata
            
            print(f"  metadata完整: {'✅' if all([has_global_index, has_solution_id, has_question_paper_id]) else '❌'}")
            
            # 显示第一个样本的部分内容
            print(f"\n  第一个样本预览:")
            print(f"    global_index: {metadata.get('global_index')}")
            print(f"    question_paper_id: {metadata.get('question_paper_id')}")
            print(f"    solution_id: {metadata.get('solution_id')}")
            print(f"    instruction长度: {len(instruction)} 字符")
            print(f"    instruction前200字符:")
            print(f"      {instruction[:200]}...")

def main():
    """主函数"""
    
    print("=" * 80)
    print("阶段2: 推理数据集制作")
    print("=" * 80)
    
    # 子任务2.1: 数据集分割
    print("\n【子任务2.1: 数据集分割策略】")
    data = load_data()
    datasets = split_into_datasets(data, num_datasets=4)
    
    # 子任务2.2: vLLM数据格式转换 + 子任务2.3: 保存与验证
    print("\n【子任务2.2: vLLM数据格式转换】")
    template = load_prompt_template()
    
    print("\n【子任务2.3: 数据集保存与验证】")
    saved_files = save_datasets(datasets, template)
    
    # 验证数据集
    validate_datasets(saved_files)
    
    # 统计摘要
    print("\n" + "=" * 80)
    print("统计摘要")
    print("=" * 80)
    
    total_samples = sum(f['sample_count'] for f in saved_files)
    total_size = sum(f['file_size_mb'] for f in saved_files)
    
    print(f"\n数据集数量: {len(saved_files)}")
    print(f"总样本数: {total_samples:,}")
    print(f"总文件大小: {total_size:.1f} MB")
    
    print("\n各数据集详情:")
    for f in saved_files:
        print(f"  数据集 {f['dataset_id']}: {f['sample_count']:,} 样本, {f['file_size_mb']:.1f} MB")
    
    # 检查均衡性
    max_diff = max(f['sample_count'] for f in saved_files) - min(f['sample_count'] for f in saved_files)
    max_diff_pct = max_diff / (total_samples / len(saved_files)) * 100
    print(f"\n数据集大小差异: {max_diff:,} 样本 ({max_diff_pct:.1f}%)")
    
    if max_diff_pct < 5:
        print("✅ 数据集大小均衡（差异<5%）")
    else:
        print("⚠️ 数据集大小差异较大")
    
    print("\n✅ 阶段2全部完成!")
    print("\n输出文件:")
    for f in saved_files:
        print(f"  {f['file']}")
    
    return saved_files

if __name__ == "__main__":
    saved_files = main()
