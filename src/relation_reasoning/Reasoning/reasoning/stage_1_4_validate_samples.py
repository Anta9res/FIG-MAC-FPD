#!/usr/bin/env python3
"""
子任务1.4: 数据验证与采样检查
随机抽样10条样本,验证内容完整性和提示词填充效果
"""

import json
import random
import os

def load_prompt_template():
    """加载提示词模板"""
    prompt_file = "/path/to/data/data/prompt/prompt_reasoning.txt"
    print(f"加载提示词模板: {prompt_file}")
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

def sample_and_validate():
    """采样并验证数据"""
    
    # 加载数据
    data_file = "/path/to/data/data/reasoning_project/inspired_samples_with_content.json"
    print(f"加载数据: {data_file}")
    with open(data_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"  数据量: {len(data):,} 条")
    
    # 加载提示词模板
    template = load_prompt_template()
    
    # 随机抽样10条
    print("\n随机抽样10条样本...")
    random.seed(42)
    samples = random.sample(data, 10)
    
    # 保存采样结果
    output_dir = "/path/to/data/data/reasoning_project"
    sample_file = os.path.join(output_dir, "validation_samples_10.json")
    
    validation_results = []
    
    print("\n" + "=" * 80)
    print("采样样本验证")
    print("=" * 80)
    
    for i, sample in enumerate(samples, 1):
        print(f"\n【样本 {i}】")
        print(f"global_index: {sample['global_index']}")
        print(f"question_paper_id: {sample['question_paper_id']}")
        print(f"solution_id: {sample['solution_id']}")
        print(f"similarity: {sample['similarity']:.4f}")
        
        # 检查内容完整性
        abstract = sample['paper_a_abstract']
        core_problem = sample['paper_a_core_problem']
        solution = sample['paper_b_solution']
        
        print(f"\n内容长度:")
        print(f"  abstract: {len(abstract)} 字符")
        print(f"  core_problem: {len(core_problem)} 字符")
        print(f"  solution: {len(solution)} 字符")
        
        # 检查是否为空
        is_complete = all([abstract, core_problem, solution])
        print(f"  内容完整: {'✅' if is_complete else '❌'}")
        
        # 填充提示词模板
        filled_prompt = fill_prompt_template(template, abstract, core_problem, solution)
        
        # 检查占位符是否残留
        has_placeholder = (
            "{paper_a_abstract}" in filled_prompt or
            "{paper_a_core_problem}" in filled_prompt or
            "{paper_b_solution}" in filled_prompt
        )
        print(f"  占位符残留: {'❌' if has_placeholder else '✅ 无'}")
        print(f"  填充后长度: {len(filled_prompt)} 字符")
        
        # 显示前200字符
        print(f"\nAbstract前200字符:")
        print(f"  {abstract[:200]}...")
        
        print(f"\nCore Problem前150字符:")
        print(f"  {core_problem[:150]}...")
        
        print(f"\nSolution前200字符:")
        print(f"  {solution[:200]}...")
        
        print(f"\n填充后提示词前300字符:")
        print(f"  {filled_prompt[:300]}...")
        
        # 保存验证结果
        validation_results.append({
            'sample_id': i,
            'global_index': sample['global_index'],
            'question_paper_id': sample['question_paper_id'],
            'solution_id': sample['solution_id'],
            'similarity': sample['similarity'],
            'abstract_length': len(abstract),
            'core_problem_length': len(core_problem),
            'solution_length': len(solution),
            'is_complete': is_complete,
            'has_placeholder': has_placeholder,
            'filled_prompt_length': len(filled_prompt),
            'paper_a_abstract': abstract,
            'paper_a_core_problem': core_problem,
            'paper_b_solution': solution,
            'filled_prompt': filled_prompt
        })
    
    # 保存采样结果
    print(f"\n保存采样验证结果: {sample_file}")
    with open(sample_file, 'w', encoding='utf-8') as f:
        json.dump(validation_results, f, ensure_ascii=False, indent=2)
    print(f"  ✅ 已保存 {len(validation_results)} 条采样记录")
    
    # 统计摘要
    print("\n" + "=" * 80)
    print("验证摘要")
    print("=" * 80)
    
    complete_count = sum(1 for r in validation_results if r['is_complete'])
    no_placeholder_count = sum(1 for r in validation_results if not r['has_placeholder'])
    
    print(f"采样数量: {len(validation_results)}")
    print(f"内容完整: {complete_count} / {len(validation_results)}")
    print(f"无占位符残留: {no_placeholder_count} / {len(validation_results)}")
    
    avg_abstract_len = sum(r['abstract_length'] for r in validation_results) / len(validation_results)
    avg_core_problem_len = sum(r['core_problem_length'] for r in validation_results) / len(validation_results)
    avg_solution_len = sum(r['solution_length'] for r in validation_results) / len(validation_results)
    avg_prompt_len = sum(r['filled_prompt_length'] for r in validation_results) / len(validation_results)
    
    print(f"\n平均长度:")
    print(f"  abstract: {avg_abstract_len:.0f} 字符")
    print(f"  core_problem: {avg_core_problem_len:.0f} 字符")
    print(f"  solution: {avg_solution_len:.0f} 字符")
    print(f"  填充后提示词: {avg_prompt_len:.0f} 字符")
    
    if complete_count == len(validation_results) and no_placeholder_count == len(validation_results):
        print("\n✅ 所有采样样本验证通过!")
    else:
        print("\n⚠️  部分采样样本存在问题,需要检查")
    
    return validation_results

def main():
    """主函数"""
    
    print("=" * 80)
    print("子任务1.4: 数据验证与采样检查")
    print("=" * 80)
    print()
    
    validation_results = sample_and_validate()
    
    return validation_results

if __name__ == "__main__":
    results = main()
