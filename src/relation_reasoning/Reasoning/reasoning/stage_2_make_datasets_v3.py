#!/usr/bin/env python3
"""
阶段2: 推理数据集制作 v3
使用v3提示词（增强明确性要求）
"""

import json
import os
from pathlib import Path


def load_data():
    """加载INSPIRED样本数据"""
    data_path = '/path/to/data/data/reasoning_project/inspired_samples_with_content.json'
    print(f"📂 加载数据: {data_path}")
    
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"✅ 加载完成: {len(data)}个样本\n")
    return data


def load_prompt_template():
    """加载v3提示词模板"""
    prompt_path = '/path/to/data/data/prompt/prompt_reasoning_v3.txt'
    print(f"📄 加载提示词模板: {prompt_path}")
    
    with open(prompt_path, 'r', encoding='utf-8') as f:
        template = f.read()
    
    print(f"✅ 提示词加载完成\n")
    return template


def fill_prompt_template(template, paper_a_abstract, paper_a_core_problem, paper_b_solution):
    """填充提示词模板"""
    filled_prompt = template.replace('{paper_a_abstract}', paper_a_abstract)
    filled_prompt = filled_prompt.replace('{paper_a_core_problem}', paper_a_core_problem)
    filled_prompt = filled_prompt.replace('{paper_b_solution}', paper_b_solution)
    return filled_prompt


def split_into_datasets(data, num_datasets=4):
    """将数据分割为多个子数据集"""
    print(f"📊 分割数据集为{num_datasets}个子数据集...")
    
    chunk_size = len(data) // num_datasets
    datasets = []
    
    for i in range(num_datasets):
        start_idx = i * chunk_size
        if i == num_datasets - 1:
            # 最后一个数据集包含所有剩余数据
            end_idx = len(data)
        else:
            end_idx = (i + 1) * chunk_size
        
        datasets.append(data[start_idx:end_idx])
        print(f"   数据集{i+1}: {len(datasets[i])}个样本")
    
    print()
    return datasets


def convert_to_vllm_format(samples, template):
    """转换为vLLM格式"""
    vllm_samples = []
    
    for sample in samples:
        # 填充提示词
        instruction = fill_prompt_template(
            template,
            sample['paper_a_abstract'],
            sample['paper_a_core_problem'],
            sample['paper_b_solution']
        )
        
        # vLLM格式
        vllm_sample = {
            'instruction': instruction,
            'input': '',  # vLLM要求的字段，但这里不需要额外输入
            'metadata': {
                'global_index': sample['global_index'],
                'question_paper_id': sample['question_paper_id'],
                'solution_id': sample['solution_id']
            }
        }
        
        vllm_samples.append(vllm_sample)
    
    return vllm_samples


def save_datasets(datasets, template):
    """保存数据集"""
    output_dir = Path('/path/to/data/data/inference_datasets_v3')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"💾 保存数据集...")
    
    saved_files = []
    for i, dataset in enumerate(datasets, 1):
        # 转换为vLLM格式
        vllm_dataset = convert_to_vllm_format(dataset, template)
        
        # 保存
        output_file = output_dir / f'reasoning_dataset_v3_{i:02d}.json'
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(vllm_dataset, f, ensure_ascii=False, indent=2)
        
        print(f"✅ 已保存: {output_file.name} ({len(vllm_dataset)}个样本)")
        saved_files.append(str(output_file))
    
    print()
    return saved_files


def validate_datasets(saved_files):
    """验证数据集质量"""
    print(f"🔍 验证数据集质量...")
    
    for file_path in saved_files:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 检查必要字段
        assert all('instruction' in item for item in data), "缺少instruction字段"
        assert all('input' in item for item in data), "缺少input字段"
        assert all('metadata' in item for item in data), "缺少metadata字段"
        
        # 检查instruction中是否包含占位符
        for item in data:
            assert '{paper_a_abstract}' not in item['instruction'], "发现未替换的占位符"
            assert '{paper_a_core_problem}' not in item['instruction'], "发现未替换的占位符"
            assert '{paper_b_solution}' not in item['instruction'], "发现未替换的占位符"
        
        # 检查v3提示词特征
        first_instruction = data[0]['instruction']
        assert 'Clearly specify which technique or approach in Paper B addresses which specific problem or limitation in Paper A' in first_instruction, "v3提示词特征缺失"
        assert 'Output Format' not in first_instruction, "不应包含Output Format"
        assert '```' not in first_instruction, "不应包含markdown代码块"
        assert 'Provide only the explanation sentence' in first_instruction, "应包含v2/v3共有的指令"
        
        print(f"   ✅ {os.path.basename(file_path)}: 验证通过")
        
        # 只显示第一个文件的预览
        if file_path == saved_files[0]:
            print(f"\n第一个样本预览:")
            print(f"  global_index: {data[0]['metadata']['global_index']}")
            print(f"  instruction长度: {len(data[0]['instruction'])} 字符")
            print(f"  instruction前200字符:")
            print(f"    {data[0]['instruction'][:200]}...")
    
    print(f"\n✅ 所有数据集验证通过\n")


def main():
    """主函数"""
    print("="*80)
    print("🚀 阶段2: 推理数据集制作 v3（增强明确性要求）")
    print("="*80)
    
    # 1. 加载数据
    data = load_data()
    
    # 2. 加载提示词模板
    template = load_prompt_template()
    
    # 3. 分割数据
    datasets = split_into_datasets(data, num_datasets=4)
    
    # 4. 保存数据集
    saved_files = save_datasets(datasets, template)
    
    # 5. 验证数据集
    validate_datasets(saved_files)
    
    # 6. 输出总结
    total_samples = sum(len(d) for d in datasets)
    print(f"📊 数据集制作完成:")
    print(f"   总样本数: {total_samples}")
    print(f"   数据集数量: {len(datasets)}")
    print(f"   输出目录: /path/to/data/data/inference_datasets_v3/")
    
    print(f"\n✅ 阶段2完成！")
    print("="*80)
    
    return saved_files


if __name__ == "__main__":
    saved_files = main()
