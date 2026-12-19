#!/usr/bin/env python3
"""
子任务1.3: 数据匹配与内容提取
基于solution_id和question_paper_id从FAISS库提取完整内容
"""

import pickle
import pandas as pd
import json
import os
from pathlib import Path

def load_mappings():
    """加载FAISS映射字典"""
    
    mapping_dir = "/path/to/data/data/reasoning_project"
    
    print("加载Paper映射...")
    with open(os.path.join(mapping_dir, "paper_map.pkl"), 'rb') as f:
        paper_map = pickle.load(f)
    print(f"  Paper映射加载完成: {len(paper_map):,} 个paper")
    
    print("加载Solution映射...")
    with open(os.path.join(mapping_dir, "solution_map.pkl"), 'rb') as f:
        solution_map = pickle.load(f)
    print(f"  Solution映射加载完成: {len(solution_map):,} 个solution")
    
    return paper_map, solution_map

def extract_content(paper_map, solution_map):
    """提取INSPIRED样本的完整内容"""
    
    # 读取INSPIRED样本
    input_file = "/path/to/data/data/reasoning_project/inspired_samples_raw.csv"
    print(f"\n读取INSPIRED样本: {input_file}")
    df = pd.read_csv(input_file)
    print(f"  样本数: {len(df):,}")
    
    # 准备结果列表
    results = []
    missing_papers = []
    missing_solutions = []
    
    print("\n开始匹配内容...")
    for idx, row in df.iterrows():
        if (idx + 1) % 50000 == 0:
            print(f"  处理进度: {idx+1:,} / {len(df):,} ({(idx+1)/len(df)*100:.1f}%)")
        
        global_index = row['global_index']
        question_paper_id = row['question_paper_id']
        solution_id = row['solution_id']
        similarity = row['similarity']
        
        # 提取Paper A的内容
        paper_a = paper_map.get(question_paper_id)
        if paper_a is None:
            missing_papers.append({
                'global_index': global_index,
                'question_paper_id': question_paper_id
            })
            continue
        
        paper_a_abstract = paper_a.get('abstract', '')
        paper_a_core_problem = paper_a.get('core_problem', '')
        
        # 提取Paper B的solution
        paper_b_solution = solution_map.get(solution_id)
        if paper_b_solution is None:
            missing_solutions.append({
                'global_index': global_index,
                'solution_id': solution_id
            })
            continue
        
        # 检查内容完整性
        if not paper_a_abstract or not paper_a_core_problem or not paper_b_solution:
            missing_papers.append({
                'global_index': global_index,
                'reason': 'empty_content',
                'abstract_len': len(paper_a_abstract),
                'core_problem_len': len(paper_a_core_problem),
                'solution_len': len(paper_b_solution)
            })
            continue
        
        # 保存完整数据
        results.append({
            'global_index': global_index,
            'question_paper_id': question_paper_id,
            'solution_id': solution_id,
            'similarity': similarity,
            'paper_a_abstract': paper_a_abstract,
            'paper_a_core_problem': paper_a_core_problem,
            'paper_b_solution': paper_b_solution
        })
    
    print(f"\n匹配完成!")
    print(f"  成功匹配: {len(results):,}")
    print(f"  缺失paper: {len(missing_papers):,}")
    print(f"  缺失solution: {len(missing_solutions):,}")
    
    # 计算匹配成功率
    success_rate = len(results) / len(df) * 100
    print(f"  匹配成功率: {success_rate:.2f}%")
    
    return results, missing_papers, missing_solutions

def save_results(results, missing_papers, missing_solutions):
    """保存结果"""
    
    output_dir = "/path/to/data/data/reasoning_project"
    
    # 保存完整数据(JSON格式)
    output_file = os.path.join(output_dir, "inspired_samples_with_content.json")
    print(f"\n保存完整数据: {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"  ✅ 已保存 {len(results):,} 条记录")
    print(f"  文件大小: {os.path.getsize(output_file) / 1024 / 1024:.1f} MB")
    
    # 保存缺失记录
    if missing_papers:
        missing_file = os.path.join(output_dir, "missing_papers.json")
        with open(missing_file, 'w', encoding='utf-8') as f:
            json.dump(missing_papers, f, indent=2)
        print(f"  ⚠️  缺失paper记录: {missing_file} ({len(missing_papers)} 条)")
    
    if missing_solutions:
        missing_file = os.path.join(output_dir, "missing_solutions.json")
        with open(missing_file, 'w', encoding='utf-8') as f:
            json.dump(missing_solutions, f, indent=2)
        print(f"  ⚠️  缺失solution记录: {missing_file} ({len(missing_solutions)} 条)")
    
    return output_file

def main():
    """主函数"""
    
    print("=" * 60)
    print("子任务1.3: 数据匹配与内容提取")
    print("=" * 60)
    
    # 加载映射
    paper_map, solution_map = load_mappings()
    
    # 提取内容
    results, missing_papers, missing_solutions = extract_content(paper_map, solution_map)
    
    # 保存结果
    output_file = save_results(results, missing_papers, missing_solutions)
    
    # 统计摘要
    print("\n" + "=" * 60)
    print("统计摘要")
    print("=" * 60)
    print(f"成功匹配: {len(results):,}")
    print(f"缺失paper: {len(missing_papers):,}")
    print(f"缺失solution: {len(missing_solutions):,}")
    
    success_rate = len(results) / (len(results) + len(missing_papers) + len(missing_solutions)) * 100
    print(f"匹配成功率: {success_rate:.2f}%")
    
    if success_rate > 99:
        print("✅ 匹配成功率>99%,符合预期")
    else:
        print("⚠️  匹配成功率<99%,需要检查")
    
    # 显示第一个示例
    if results:
        print("\n第一个示例:")
        first = results[0]
        print(f"  global_index: {first['global_index']}")
        print(f"  question_paper_id: {first['question_paper_id']}")
        print(f"  solution_id: {first['solution_id']}")
        print(f"  abstract长度: {len(first['paper_a_abstract'])}")
        print(f"  core_problem长度: {len(first['paper_a_core_problem'])}")
        print(f"  solution长度: {len(first['paper_b_solution'])}")
    
    return results

if __name__ == "__main__":
    results = main()
