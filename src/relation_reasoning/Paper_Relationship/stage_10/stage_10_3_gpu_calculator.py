#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阶段10.3: 大规模GPU相似度计算
执行者: Cascade
日期: 2025-11-06
目标: 计算20.97亿关系，使用GPU加速和向量化优化
"""

import numpy as np
import pandas as pd
import json
import os
import pickle
import faiss
import torch
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import argparse
from tqdm import tqdm
import time

print("\n" + "="*80)
print("阶段10.3: 大规模GPU相似度计算")
print("="*80 + "\n")


class Stage10_3_GPUCalculator:
    """
    高效GPU相似度计算器
    
    特点：
    1. GPU批量矩阵运算
    2. 向量化自关系过滤
    3. 断点续传支持
    4. 分批保存结果
    """
    
    def __init__(
        self, 
        threshold_id: str,
        threshold_value: float,
        batch_size: int = 10000,
        base_path: str = '/path/to/data/data/camel_faiss_storage',
        output_dir: str = '/path/to/data/data/stage_10_3_relations'
    ):
        """
        初始化GPU计算器
        
        Args:
            threshold_id: 'T97' | 'T98' | 'T99'
            threshold_value: 阈值数值
            batch_size: 批量大小（solution数量）
            base_path: FAISS存储路径
            output_dir: 输出目录
        """
        self.threshold_id = threshold_id
        self.threshold_value = threshold_value
        self.batch_size = batch_size
        self.base_path = base_path
        self.output_dir = os.path.join(output_dir, threshold_id)
        
        # 创建输出目录
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 进度文件路径
        self.progress_file = os.path.join(self.output_dir, f'progress_{threshold_id}.json')
        self.summary_file = os.path.join(self.output_dir, f'summary_{threshold_id}.json')
        
        # GPU设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"📌 使用设备: {self.device}")
        if torch.cuda.is_available():
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            print(f"   显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        
        # 数据容器
        self.solution_vectors = None
        self.abstract_vectors = None
        self.core_problem_vectors = None
        self.solution_ids = None
        self.paper_ids = None
        self.solution_to_paper = {}
        
        # 统计
        self.total_solutions = 0
        self.total_papers = 0
        self.total_relations_saved = 0
        self.start_time = None
    
    def load_faiss_vectors(self):
        """加载FAISS向量库"""
        print("\n🚀 步骤1: 加载FAISS向量库...")
        
        # 加载Solution向量
        solution_path = os.path.join(self.base_path, 'solution/solution')
        solution_index = faiss.read_index(os.path.join(solution_path, 'solution_solution.index'))
        with open(os.path.join(solution_path, 'solution_solution.metadata'), 'rb') as f:
            solution_metadata = pickle.load(f)
        
        print(f"   📂 Solution向量: {solution_index.ntotal}")
        
        # 提取所有solution向量和ID
        self.total_solutions = solution_index.ntotal
        self.solution_vectors = np.zeros((self.total_solutions, 1536), dtype=np.float32)
        self.solution_ids = []
        
        # 构建solution_id到索引的映射
        id_to_index = {}
        for uuid, payload in solution_metadata['payloads'].items():
            if uuid in solution_metadata['id_to_index']:
                faiss_idx = solution_metadata['id_to_index'][uuid]
                id_to_index[faiss_idx] = {
                    'uuid': uuid,
                    'paper_id': payload.get('paper_id'),
                    'solution_id': payload.get('solution_id', f"{payload.get('paper_id')}_{uuid[:8]}")
                }
        
        # 按FAISS索引顺序提取
        for i in range(self.total_solutions):
            self.solution_vectors[i] = solution_index.reconstruct(i)
            if i in id_to_index:
                self.solution_ids.append(id_to_index[i]['solution_id'])
                self.solution_to_paper[id_to_index[i]['solution_id']] = id_to_index[i]['paper_id']
            else:
                self.solution_ids.append(f"solution_{i}")
                self.solution_to_paper[f"solution_{i}"] = None
        
        print(f"   ✅ Solution: {len(self.solution_ids)} 个")
        
        # 加载Abstract向量
        abstract_path = os.path.join(self.base_path, 'paper/abstract')
        abstract_index = faiss.read_index(os.path.join(abstract_path, 'paper_abstract.index'))
        with open(os.path.join(abstract_path, 'paper_abstract.metadata'), 'rb') as f:
            abstract_metadata = pickle.load(f)
        
        # 加载Core_problem向量
        core_problem_path = os.path.join(self.base_path, 'paper/core_problem')
        core_problem_index = faiss.read_index(os.path.join(core_problem_path, 'paper_core_problem.index'))
        with open(os.path.join(core_problem_path, 'paper_core_problem.metadata'), 'rb') as f:
            core_problem_metadata = pickle.load(f)
        
        self.total_papers = abstract_index.ntotal
        print(f"   📂 Paper向量: {self.total_papers}")
        
        # 提取paper向量和ID
        self.abstract_vectors = np.zeros((self.total_papers, 1536), dtype=np.float32)
        self.core_problem_vectors = np.zeros((self.total_papers, 1536), dtype=np.float32)
        self.paper_ids = []
        
        # 构建paper_id到FAISS索引的映射
        abstract_paper_to_idx = {}
        for uuid, payload in abstract_metadata['payloads'].items():
            paper_id = payload.get('paper_id')
            if paper_id and uuid in abstract_metadata['id_to_index']:
                faiss_idx = abstract_metadata['id_to_index'][uuid]
                abstract_paper_to_idx[paper_id] = faiss_idx
        
        core_paper_to_idx = {}
        for uuid, payload in core_problem_metadata['payloads'].items():
            paper_id = payload.get('paper_id')
            if paper_id and uuid in core_problem_metadata['id_to_index']:
                faiss_idx = core_problem_metadata['id_to_index'][uuid]
                core_paper_to_idx[paper_id] = faiss_idx
        
        # 获取所有paper_id（取交集）
        common_paper_ids = set(abstract_paper_to_idx.keys()) & set(core_paper_to_idx.keys())
        self.paper_ids = sorted(list(common_paper_ids))
        self.total_papers = len(self.paper_ids)
        
        print(f"   📊 共同Paper数: {self.total_papers}")
        
        # 提取向量（按统一顺序）
        for i, paper_id in enumerate(self.paper_ids):
            abs_idx = abstract_paper_to_idx[paper_id]
            core_idx = core_paper_to_idx[paper_id]
            self.abstract_vectors[i] = abstract_index.reconstruct(abs_idx)
            self.core_problem_vectors[i] = core_problem_index.reconstruct(core_idx)
        
        # 只保留有效的paper向量
        self.abstract_vectors = self.abstract_vectors[:self.total_papers]
        self.core_problem_vectors = self.core_problem_vectors[:self.total_papers]
        
        print(f"   ✅ Abstract向量: {self.abstract_vectors.shape}")
        print(f"   ✅ Core_problem向量: {self.core_problem_vectors.shape}")
        
        # 转换为GPU tensor
        print(f"\n   🔄 转移向量到GPU...")
        self.abstract_vectors_gpu = torch.from_numpy(self.abstract_vectors).to(self.device)
        self.core_problem_vectors_gpu = torch.from_numpy(self.core_problem_vectors).to(self.device)
        print(f"   ✅ GPU向量准备完成")
        
        # 清理CPU内存
        del abstract_index, core_problem_index, solution_index
        del abstract_metadata, core_problem_metadata, solution_metadata
    
    def check_and_resume(self) -> int:
        """
        检查进度文件，返回起始batch_id
        
        Returns:
            int: 起始batch_id
        """
        if not os.path.exists(self.progress_file):
            print("\n📌 首次运行，从头开始")
            return 0
        
        with open(self.progress_file, 'r') as f:
            progress = json.load(f)
        
        last_batch = progress.get('last_batch_id', -1)
        start_batch = last_batch + 1
        
        print(f"\n📌 检测到进度文件")
        print(f"   已完成批次: {len(progress.get('completed_batches', []))}")
        print(f"   上次批次ID: {last_batch}")
        print(f"   从批次 {start_batch} 继续")
        
        return start_batch
    
    def compute_batch(self, batch_id: int, solution_start: int, solution_end: int) -> pd.DataFrame:
        """
        计算单个批次（GPU加速+向量化）
        
        Args:
            batch_id: 批次ID
            solution_start: solution起始索引
            solution_end: solution结束索引
        
        Returns:
            pd.DataFrame: 通过阈值的关系
        """
        # 1. 获取批次solution向量
        batch_solution_vecs = self.solution_vectors[solution_start:solution_end]
        batch_solution_ids = self.solution_ids[solution_start:solution_end]
        batch_size_actual = len(batch_solution_ids)
        
        # 转换为GPU tensor
        batch_solution_vecs_gpu = torch.from_numpy(batch_solution_vecs).to(self.device)
        
        # 2. GPU批量计算相似度（矩阵乘法）
        # sim_abstract: (batch_size, n_papers)
        sim_abstract = torch.mm(batch_solution_vecs_gpu, self.abstract_vectors_gpu.T)
        sim_core_problem = torch.mm(batch_solution_vecs_gpu, self.core_problem_vectors_gpu.T)
        
        # 3. 加权组合（40% abstract + 60% core_problem）
        similarity = 0.4 * sim_abstract + 0.6 * sim_core_problem
        
        # 转回CPU numpy
        similarity = similarity.cpu().numpy()
        
        # 4. 向量化自关系过滤
        batch_solution_papers = np.array([
            self.solution_to_paper.get(s_id) for s_id in batch_solution_ids
        ])
        all_paper_ids_array = np.array(self.paper_ids)
        
        # 广播比较：(batch_size, 1) != (1, n_papers) -> (batch_size, n_papers)
        self_mask = (batch_solution_papers[:, None] != all_paper_ids_array[None, :])
        
        # 将自关系设为-1（确保不会通过阈值）
        similarity[~self_mask] = -1.0
        
        # 5. 向量化阈值过滤
        above_threshold = similarity >= self.threshold_value
        indices = np.where(above_threshold)
        
        # 6. 提取结果
        relations = []
        for s_idx, p_idx in zip(indices[0], indices[1]):
            relations.append({
                'solution_id': batch_solution_ids[s_idx],
                'paper_id': self.paper_ids[p_idx],
                'similarity': float(similarity[s_idx, p_idx])
            })
        
        # 转换为DataFrame
        if len(relations) > 0:
            df = pd.DataFrame(relations)
            # 按solution_id分组，对每组按similarity降序排序
            df = df.sort_values(['solution_id', 'similarity'], ascending=[True, False])
        else:
            df = pd.DataFrame(columns=['solution_id', 'paper_id', 'similarity'])
        
        return df
    
    def save_batch(self, batch_id: int, relations_df: pd.DataFrame):
        """保存批次结果"""
        output_file = os.path.join(self.output_dir, f'{self.threshold_id}_batch_{batch_id:04d}.parquet')
        relations_df.to_parquet(output_file, index=False, compression='snappy')
        return output_file
    
    def update_progress(self, batch_id: int, output_file: str, batch_relations: int):
        """更新进度文件"""
        if os.path.exists(self.progress_file):
            with open(self.progress_file, 'r') as f:
                progress = json.load(f)
        else:
            progress = {
                'threshold': self.threshold_id,
                'threshold_value': self.threshold_value,
                'total_solutions': self.total_solutions,
                'batch_size': self.batch_size,
                'processed_solutions': 0,
                'completed_batches': [],
                'output_files': [],
                'total_relations': 0,
                'start_time': self.start_time.strftime('%Y-%m-%d %H:%M:%S')
            }
        
        progress['last_batch_id'] = batch_id
        progress['processed_solutions'] = min((batch_id + 1) * self.batch_size, self.total_solutions)
        progress['completed_batches'].append(batch_id)
        progress['output_files'].append(os.path.basename(output_file))
        progress['total_relations'] += batch_relations
        progress['last_update'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        with open(self.progress_file, 'w') as f:
            json.dump(progress, f, indent=2)
    
    def generate_summary(self, total_time: float):
        """生成summary文件"""
        print("\n🚀 步骤3: 生成Summary...")
        
        # 读取最终进度
        with open(self.progress_file, 'r') as f:
            progress = json.load(f)
        
        # 统计每个solution的关系数
        solution_relation_counts = []
        for batch_file in progress['output_files']:
            file_path = os.path.join(self.output_dir, batch_file)
            df = pd.read_parquet(file_path)
            counts = df.groupby('solution_id').size()
            solution_relation_counts.extend(counts.tolist())
        
        total_potential = self.total_solutions * (self.total_papers - 1)  # 排除自关系
        
        summary = {
            'threshold': self.threshold_id,
            'threshold_value': self.threshold_value,
            'total_solutions': self.total_solutions,
            'total_papers': self.total_papers,
            'total_potential_relations': total_potential,
            'total_saved_relations': progress['total_relations'],
            'filter_ratio': (1 - progress['total_relations'] / total_potential) * 100,
            'avg_relations_per_solution': progress['total_relations'] / self.total_solutions,
            'min_relations_per_solution': int(np.min(solution_relation_counts)) if solution_relation_counts else 0,
            'max_relations_per_solution': int(np.max(solution_relation_counts)) if solution_relation_counts else 0,
            'median_relations_per_solution': float(np.median(solution_relation_counts)) if solution_relation_counts else 0,
            'computation_time_seconds': total_time,
            'computation_time_hours': total_time / 3600,
            'batches': len(progress['output_files']),
            'batch_size': self.batch_size,
            'output_files': progress['output_files'],
            'start_time': progress['start_time'],
            'end_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        with open(self.summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"   ✅ Summary已保存: {self.summary_file}")
        
        return summary
    
    def run(self):
        """主执行流程"""
        self.start_time = datetime.now()
        
        print(f"\n{'='*80}")
        print(f"开始计算: {self.threshold_id} (阈值={self.threshold_value:.4f})")
        print(f"{'='*80}\n")
        
        # 加载向量
        self.load_faiss_vectors()
        
        # 检查并恢复进度
        start_batch = self.check_and_resume()
        
        # 计算总批次数
        total_batches = (self.total_solutions + self.batch_size - 1) // self.batch_size
        
        print(f"\n🚀 步骤2: 批量计算相似度...")
        print(f"   总Solution数: {self.total_solutions}")
        print(f"   总Paper数: {self.total_papers}")
        print(f"   批量大小: {self.batch_size}")
        print(f"   总批次数: {total_batches}")
        print(f"   起始批次: {start_batch}")
        print(f"   阈值: {self.threshold_value:.4f}")
        
        # 批量处理
        for batch_id in range(start_batch, total_batches):
            batch_start_time = time.time()
            
            solution_start = batch_id * self.batch_size
            solution_end = min((batch_id + 1) * self.batch_size, self.total_solutions)
            
            print(f"\n   📦 批次 {batch_id+1}/{total_batches}")
            print(f"      Solution范围: [{solution_start}, {solution_end})")
            
            # 计算批次
            relations_df = self.compute_batch(batch_id, solution_start, solution_end)
            
            # 保存批次
            output_file = self.save_batch(batch_id, relations_df)
            
            batch_time = time.time() - batch_start_time
            
            print(f"      ✅ 通过阈值: {len(relations_df)} 条关系")
            print(f"      💾 已保存: {os.path.basename(output_file)}")
            print(f"      ⏱️  耗时: {batch_time:.1f}秒")
            
            # 更新进度
            self.update_progress(batch_id, output_file, len(relations_df))
            self.total_relations_saved += len(relations_df)
        
        # 生成summary
        total_time = (datetime.now() - self.start_time).total_seconds()
        summary = self.generate_summary(total_time)
        
        # 打印最终统计
        print(f"\n{'='*80}")
        print(f"✅ {self.threshold_id} 计算完成！")
        print(f"{'='*80}")
        print(f"   总耗时: {total_time/3600:.2f} 小时")
        print(f"   潜在关系: {summary['total_potential_relations']:,}")
        print(f"   保存关系: {summary['total_saved_relations']:,}")
        print(f"   过滤率: {summary['filter_ratio']:.2f}%")
        print(f"   平均每solution: {summary['avg_relations_per_solution']:.1f} 条")
        print(f"   中位数: {summary['median_relations_per_solution']:.0f} 条")
        print(f"   范围: [{summary['min_relations_per_solution']}, {summary['max_relations_per_solution']}]")
        print(f"{'='*80}\n")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='阶段10.3 GPU相似度计算')
    parser.add_argument('--threshold', type=str, required=True, 
                       choices=['T89', 'T90', 'T92', 'T95', 'T97', 'T98', 'T99'],
                       help='阈值ID')
    parser.add_argument('--batch-size', type=int, default=10000,
                       help='批量大小（默认10000）')
    
    args = parser.parse_args()
    
    # 阈值映射
    threshold_map = {
        'T89': 0.5788,
        'T90': 0.5853,
        'T92': 0.5905,
        'T95': 0.5978,
        'T97': 0.6035,
        'T98': 0.6119,
        'T99': 0.6218
    }
    
    threshold_value = threshold_map[args.threshold]
    
    # 创建计算器
    calculator = Stage10_3_GPUCalculator(
        threshold_id=args.threshold,
        threshold_value=threshold_value,
        batch_size=args.batch_size
    )
    
    # 运行
    calculator.run()


if __name__ == '__main__':
    main()
