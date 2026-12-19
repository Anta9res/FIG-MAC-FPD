#!/usr/bin/env python3
"""
阶段2: 推理数据集制作 v2
使用简化提示词（方案A），去除JSON格式要求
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
    
    print(f"✅ 加载完成: {len(data)}个样本")
    return data


def load_prompt_template():
    """加载v2提示词模板"""
    prompt_path = '/path/to/data/data/prompt/prompt_reasoning_v2.txt'
    print(f"\n📄 加载提示词模板: {prompt_path}")
    
    with open(prompt_path, 'r', encoding='utf-8') as f:
        template = f.read()
    
    print(f"✅ 提示词加载完成")
    return template


def fill_prompt_template(template, paper_a_abstract, paper_a_core_problem, paper_b_solution):
    """填充提示词模板"""
    filled = template.replace('{paper_a_abstract}', paper_a_abstract)
    filled = filled.replace('{paper_a_core_problem}', paper_a_core_problem)
    filled = filled.replace('{paper_b_solution}', paper_b_solution)
    return filled


def split_into_datasets(data, num_datasets=4):
    """将数据分割为指定数量的子数据集"""
    total = len(data)
    base_size = total // num_datasets
    remainder = total % num_datasets
    
    datasets = []
    start_idx = 0
    
    for i in range(num_datasets):
        # 前remainder个数据集多分配1个样本
        size = base_size + (1 if i < remainder else 0)
        end_idx = start_idx + size
        
        datasets.append(data[start_idx:end_idx])
        start_idx = end_idx
        
        print(f"   数据集{i+1}: {len(datasets[i])}个样本")
    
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
            'input': '',  # 保持空字符串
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
    output_dir = Path('/path/to/data/data/inference_datasets_v2')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    saved_files = []
    
    for i, dataset in enumerate(datasets, 1):
        # 转换为vLLM格式
        vllm_dataset = convert_to_vllm_format(dataset, template)
        
        # 保存文件
        output_file = output_dir / f'reasoning_dataset_v2_{i:02d}.json'
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(vllm_dataset, f, ensure_ascii=False, indent=2)
        
        saved_files.append(str(output_file))
        print(f"✅ 已保存: {output_file.name} ({len(vllm_dataset)}个样本)")
    
    return saved_files


def validate_datasets(saved_files):
    """验证数据集质量"""
    print(f"\n🔍 验证数据集质量...")
    
    for file_path in saved_files:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 验证1: 格式检查
        assert isinstance(data, list), f"数据集格式错误: {file_path}"
        assert len(data) > 0, f"数据集为空: {file_path}"
        
        # 验证2: 字段完整性
        first_sample = data[0]
        assert 'instruction' in first_sample, "缺少instruction字段"
        assert 'input' in first_sample, "缺少input字段"
        assert 'metadata' in first_sample, "缺少metadata字段"
        assert first_sample['input'] == '', "input字段应为空字符串"
        
        # 验证3: 占位符检查
        assert '{paper_a_abstract}' not in first_sample['instruction'], "存在未替换的占位符"
        assert '{paper_a_core_problem}' not in first_sample['instruction'], "存在未替换的占位符"
        assert '{paper_b_solution}' not in first_sample['instruction'], "存在未替换的占位符"
        
        # 验证4: 提示词v2特征检查
        assert 'Output Format' not in first_sample['instruction'], "v2提示词不应包含Output Format"
        assert '```' not in first_sample['instruction'], "v2提示词不应包含Markdown代码块"
        assert 'Provide only the explanation sentence' in first_sample['instruction'], "缺少v2提示词关键指令"
        
        print(f"   ✅ {os.path.basename(file_path)}: 验证通过")
        
        # 显示第一个样本预览
        if file_path == saved_files[0]:
            print(f"\n第一个样本预览:")
            print(f"  global_index: {first_sample['metadata']['global_index']}")
            print(f"  instruction长度: {len(first_sample['instruction'])} 字符")
            print(f"  instruction前200字符:")
            print(f"    {first_sample['instruction'][:200]}...")
    
    print(f"\n✅ 所有数据集验证通过")


def main():
    """主函数"""
    print("="*80)
    print("🚀 阶段2: 推理数据集制作 v2（方案A - 简化提示词）")
    print("="*80)
    
    # 1. 加载数据
    data = load_data()
    
    # 2. 加载v2提示词模板
    template = load_prompt_template()
    
    # 3. 分割数据集
    print(f"\n📊 分割数据集为4个子数据集...")
    datasets = split_into_datasets(data, num_datasets=4)
    
    # 4. 保存数据集
    print(f"\n💾 保存数据集...")
    saved_files = save_datasets(datasets, template)
    
    # 5. 验证数据集
    validate_datasets(saved_files)
    
    # 6. 统计信息
    total_samples = sum(len(d) for d in datasets)
    print(f"\n📊 数据集制作完成:")
    print(f"   总样本数: {total_samples}")
    print(f"   数据集数量: {len(datasets)}")
    print(f"   输出目录: /path/to/data/data/inference_datasets_v2/")
    
    print(f"\n✅ 阶段2完成！")
    print("="*80)
    
    return saved_files


if __name__ == "__main__":
    saved_files = main()
