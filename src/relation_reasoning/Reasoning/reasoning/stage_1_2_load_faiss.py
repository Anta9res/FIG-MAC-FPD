#!/usr/bin/env python3
"""
子任务1.2: FAISS数据加载
加载paper库和solution库,构建ID到内容的映射字典
"""

import pickle
import os
from collections import defaultdict

def load_faiss_metadata(metadata_path):
    """加载FAISS metadata文件"""
    print(f"  加载: {os.path.basename(metadata_path)}")
    with open(metadata_path, 'rb') as f:
        data = pickle.load(f)
    # FAISS metadata结构: {'id_to_index', 'index_to_id', 'payloads', 'vectors', 'vector_dim', 'distance'}
    payloads = data['payloads']
    print(f"  Payloads数量: {len(payloads):,}")
    return payloads

def build_paper_mappings():
    """构建paper_id到abstract和core_problem的映射"""
    
    base_path = "/path/to/data/data/camel_faiss_storage/paper"
    
    # 加载abstract metadata
    print("\n1. 加载Paper Abstract数据...")
    abstract_metadata = load_faiss_metadata(
        os.path.join(base_path, "abstract/paper_abstract.metadata")
    )
    
    # 加载core_problem metadata
    print("\n2. 加载Paper Core Problem数据...")
    core_problem_metadata = load_faiss_metadata(
        os.path.join(base_path, "core_problem/paper_core_problem.metadata")
    )
    
    # 构建映射字典: paper_id -> {'abstract': ..., 'core_problem': ...}
    print("\n3. 构建paper_id映射字典...")
    paper_map = defaultdict(dict)
    
    # 添加abstract
    for uuid, payload in abstract_metadata.items():
        paper_id = payload['paper_id']
        paper_map[paper_id]['abstract'] = payload['text']
    
    print(f"  已添加 {len(paper_map)} 个paper的abstract")
    
    # 添加core_problem
    for uuid, payload in core_problem_metadata.items():
        paper_id = payload['paper_id']
        paper_map[paper_id]['core_problem'] = payload['text']
    
    # 统计完整数据
    complete_count = sum(
        1 for p in paper_map.values() 
        if 'abstract' in p and 'core_problem' in p
    )
    print(f"  已添加 {len(paper_map)} 个paper的core_problem")
    print(f"  完整数据(abstract + core_problem): {complete_count} / {len(paper_map)}")
    
    # 显示第一个示例
    first_paper_id = list(paper_map.keys())[0]
    first_paper = paper_map[first_paper_id]
    print(f"\n  示例paper_id: {first_paper_id}")
    print(f"    abstract长度: {len(first_paper.get('abstract', ''))}")
    print(f"    core_problem长度: {len(first_paper.get('core_problem', ''))}")
    print(f"    abstract前100字符: {first_paper.get('abstract', '')[:100]}")
    
    return dict(paper_map)

def build_solution_mappings():
    """构建solution_id到solution的映射"""
    
    base_path = "/path/to/data/data/camel_faiss_storage/solution"
    
    # 加载solution metadata
    print("\n4. 加载Solution数据...")
    solution_metadata = load_faiss_metadata(
        os.path.join(base_path, "solution/solution_solution.metadata")
    )
    
    # 构建映射字典: solution_id -> solution_content
    # solution_id格式: paper_id + "_" + UUID前8位
    print("\n5. 构建solution_id映射字典...")
    solution_map = {}
    
    for uuid, payload in solution_metadata.items():
        paper_id = payload['paper_id']
        uuid_prefix = uuid.split('-')[0]  # 提取UUID前8位
        solution_id = f"{paper_id}_{uuid_prefix}"
        solution_map[solution_id] = payload['text']
    
    print(f"  已添加 {len(solution_map)} 个solution")
    
    # 显示第一个示例
    first_solution_id = list(solution_map.keys())[0]
    first_solution = solution_map[first_solution_id]
    print(f"\n  示例solution_id: {first_solution_id}")
    print(f"    solution长度: {len(first_solution)}")
    print(f"    solution前100字符: {first_solution[:100]}")
    
    return solution_map

def main():
    """主函数"""
    
    print("=" * 60)
    print("子任务1.2: FAISS数据加载")
    print("=" * 60)
    
    # 构建paper映射
    paper_map = build_paper_mappings()
    
    # 构建solution映射
    solution_map = build_solution_mappings()
    
    # 保存映射字典
    output_dir = "/path/to/data/data/reasoning_project"
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "=" * 60)
    print("6. 保存映射字典...")
    print("=" * 60)
    
    paper_map_file = os.path.join(output_dir, "paper_map.pkl")
    solution_map_file = os.path.join(output_dir, "solution_map.pkl")
    
    with open(paper_map_file, 'wb') as f:
        pickle.dump(paper_map, f)
    print(f"  ✅ Paper映射已保存: {paper_map_file}")
    print(f"     大小: {os.path.getsize(paper_map_file) / 1024 / 1024:.1f} MB")
    
    with open(solution_map_file, 'wb') as f:
        pickle.dump(solution_map, f)
    print(f"  ✅ Solution映射已保存: {solution_map_file}")
    print(f"     大小: {os.path.getsize(solution_map_file) / 1024 / 1024:.1f} MB")
    
    # 统计摘要
    print("\n" + "=" * 60)
    print("统计摘要")
    print("=" * 60)
    print(f"Paper数量: {len(paper_map):,}")
    print(f"Solution数量: {len(solution_map):,}")
    
    # 验证数据完整性
    complete_papers = sum(
        1 for p in paper_map.values()
        if 'abstract' in p and 'core_problem' in p and p['abstract'] and p['core_problem']
    )
    print(f"\n数据完整性:")
    print(f"  完整paper数(abstract + core_problem): {complete_papers:,} / {len(paper_map):,}")
    print(f"  覆盖率: {complete_papers / len(paper_map) * 100:.2f}%")
    
    if complete_papers / len(paper_map) > 0.99:
        print("  ✅ 覆盖率>99%,符合预期")
    else:
        print("  ⚠️  覆盖率<99%,需要检查")
    
    return paper_map, solution_map

if __name__ == "__main__":
    paper_map, solution_map = main()
