#!/usr/bin/env python3
"""
阶段10.3重新计算：优先队列机制（min=10, top_k=50）
在计算相似度时就应用优先队列过滤，保证每个solution至少10条、最多50条关系
"""
import torch
import numpy as np
import pandas as pd
import pickle
import faiss
import os
import json
import argparse
from tqdm import tqdm
from datetime import datetime
import time

class Stage10_3_PriorityQueueCalculator:
    """
    GPU相似度计算器（优先队列机制）
    """
    
    def __init__(self, threshold_id, threshold_value, min_k=10, top_k=50, batch_size=10000):
        """
        初始化计算器
        
        Args:
            threshold_id: 阈值ID（如T89）
            threshold_value: 阈值数值
            min_k: 最少保留关系数（默认10）
            top_k: 最多保留关系数（默认50）
            batch_size: 批次大小
        """
        self.threshold_id = threshold_id
        self.threshold_value = threshold_value
        self.min_k = min_k
        self.top_k = top_k
        self.batch_size = batch_size
        
        # 设置设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"📌 使用设备: {self.device}")
        if torch.cuda.is_available():
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            print(f"   显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        
        # 输出目录
        self.output_dir = f'/path/to/data/data/stage_10_3_relations_v2/{threshold_id}/'
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 加载FAISS数据
        print(f"\n🚀 步骤1: 加载FAISS向量库...")
        self.load_faiss_data()
    
    def load_faiss_data(self):
        """加载FAISS向量和元数据"""
        base_path = '/path/to/data/data/camel_faiss_storage'
        
        # 加载solution向量
        solution_path = f'{base_path}/solution/solution'
        solution_index = faiss.read_index(f'{solution_path}/solution_solution.index')
        with open(f'{solution_path}/solution_solution.metadata', 'rb') as f:
            solution_metadata = pickle.load(f)
        
        # 加载paper向量
        abstract_path = f'{base_path}/paper/abstract'
        abstract_index = faiss.read_index(f'{abstract_path}/paper_abstract.index')
        with open(f'{abstract_path}/paper_abstract.metadata', 'rb') as f:
            abstract_metadata = pickle.load(f)
        
        core_problem_path = f'{base_path}/paper/core_problem'
        core_problem_index = faiss.read_index(f'{core_problem_path}/paper_core_problem.index')
        with open(f'{core_problem_path}/paper_core_problem.metadata', 'rb') as f:
            core_problem_metadata = pickle.load(f)
        
        # 重构向量
        print(f"   📂 Solution向量: {solution_index.ntotal}")
        self.solution_vectors = np.vstack([solution_index.reconstruct(i) for i in range(solution_index.ntotal)])
        
        # 构建solution_id列表（格式：paper_id_uuid前8位）
        self.solution_ids = []
        for idx in range(solution_index.ntotal):
            uuid = solution_metadata['index_to_id'][idx]
            payload = solution_metadata['payloads'][uuid]
            paper_id = payload.get('paper_id')
            # solution_id = paper_id + '_' + uuid的前8位
            solution_id = f"{paper_id}_{uuid[:8]}"
            self.solution_ids.append(solution_id)
        
        print(f"   ✅ Solution: {len(self.solution_ids)} 个")
        
        print(f"   📂 Paper向量: {abstract_index.ntotal}")
        abstract_vectors = np.vstack([abstract_index.reconstruct(i) for i in range(abstract_index.ntotal)])
        core_problem_vectors = np.vstack([core_problem_index.reconstruct(i) for i in range(core_problem_index.ntotal)])
        
        # 从abstract metadata提取paper_id列表（index_to_id是UUID，需要从payload获取paper_id）
        abstract_uuid_to_idx = {uuid: idx for idx, uuid in abstract_metadata['index_to_id'].items()}
        core_problem_uuid_to_idx = {uuid: idx for idx, uuid in core_problem_metadata['index_to_id'].items()}
        
        # 构建paper_id到UUID的映射
        paper_id_to_abstract_uuid = {}
        for uuid, payload in abstract_metadata['payloads'].items():
            paper_id = payload.get('paper_id')
            if paper_id:
                paper_id_to_abstract_uuid[paper_id] = uuid
        
        paper_id_to_core_problem_uuid = {}
        for uuid, payload in core_problem_metadata['payloads'].items():
            paper_id = payload.get('paper_id')
            if paper_id:
                paper_id_to_core_problem_uuid[paper_id] = uuid
        
        # 找共同paper（都有abstract和core_problem的paper）
        common_papers = sorted(set(paper_id_to_abstract_uuid.keys()) & set(paper_id_to_core_problem_uuid.keys()))
        
        print(f"   📊 共同Paper数: {len(common_papers)}")
        
        # 按共同paper对齐向量
        aligned_abstract = []
        aligned_core_problem = []
        self.paper_ids = []
        
        for paper_id in common_papers:
            abstract_uuid = paper_id_to_abstract_uuid[paper_id]
            core_problem_uuid = paper_id_to_core_problem_uuid[paper_id]
            
            abstract_idx = abstract_uuid_to_idx[abstract_uuid]
            core_problem_idx = core_problem_uuid_to_idx[core_problem_uuid]
            
            aligned_abstract.append(abstract_vectors[abstract_idx])
            aligned_core_problem.append(core_problem_vectors[core_problem_idx])
            self.paper_ids.append(paper_id)
        
        self.abstract_vectors = np.vstack(aligned_abstract)
        self.core_problem_vectors = np.vstack(aligned_core_problem)
        
        print(f"   ✅ Abstract向量: {self.abstract_vectors.shape}")
        print(f"   ✅ Core_problem向量: {self.core_problem_vectors.shape}")
        
        # 转移到GPU
        print(f"\n   🔄 转移向量到GPU...")
        self.solution_vectors_gpu = torch.from_numpy(self.solution_vectors).float().to(self.device)
        self.abstract_vectors_gpu = torch.from_numpy(self.abstract_vectors).float().to(self.device)
        self.core_problem_vectors_gpu = torch.from_numpy(self.core_problem_vectors).float().to(self.device)
        print(f"   ✅ GPU向量准备完成")
        
        # 创建solution到paper的映射（排除自身所在paper）
        print(f"\n   🔄 构建solution→paper映射...")
        self.solution_to_paper = {}
        for solution_id in self.solution_ids:
            # 从solution_id提取paper_id（格式：paper_id_uuid）
            parts = solution_id.split('_')
            if len(parts) >= 2:
                solution_paper_id = '_'.join(parts[:-1])  # 移除最后的UUID部分
            else:
                solution_paper_id = solution_id
            self.solution_to_paper[solution_id] = solution_paper_id
        
        print(f"   ✅ 映射完成")
    
    def compute_batch(self, batch_id, solution_start, solution_end):
        """
        计算一个batch的相似度并应用优先队列过滤
        
        Args:
            batch_id: batch编号
            solution_start: solution起始索引
            solution_end: solution结束索引
        
        Returns:
            DataFrame: 筛选后的关系
        """
        # 获取batch的solution向量
        batch_solution_vecs = self.solution_vectors_gpu[solution_start:solution_end]
        batch_solution_ids = self.solution_ids[solution_start:solution_end]
        
        # 计算相似度（40% abstract + 60% core_problem）
        sim_abstract = torch.mm(batch_solution_vecs, self.abstract_vectors_gpu.T)
        sim_core_problem = torch.mm(batch_solution_vecs, self.core_problem_vectors_gpu.T)
        similarity = 0.4 * sim_abstract + 0.6 * sim_core_problem
        
        # 转到CPU进行后续处理
        similarity_cpu = similarity.cpu().numpy()
        
        # 对每个solution应用优先队列过滤
        results = []
        
        for i, solution_id in enumerate(batch_solution_ids):
            solution_paper_id = self.solution_to_paper.get(solution_id, '')
            
            # 获取该solution的所有相似度
            solution_similarities = similarity_cpu[i]
            
            # 排除自身所在paper
            valid_mask = np.array([pid != solution_paper_id for pid in self.paper_ids])
            valid_similarities = solution_similarities[valid_mask]
            valid_paper_ids = [pid for pid, m in zip(self.paper_ids, valid_mask) if m]
            
            # 按相似度降序排序
            sorted_indices = np.argsort(-valid_similarities)
            sorted_similarities = valid_similarities[sorted_indices]
            sorted_paper_ids = [valid_paper_ids[idx] for idx in sorted_indices]
            
            # 应用优先队列过滤
            filtered = self.apply_priority_queue_filter(
                sorted_similarities,
                sorted_paper_ids
            )
            
            # 添加solution_id
            for paper_id, sim in filtered:
                results.append({
                    'solution_id': solution_id,
                    'paper_id': paper_id,
                    'similarity': float(sim)
                })
        
        return pd.DataFrame(results)
    
    def apply_priority_queue_filter(self, similarities, paper_ids):
        """
        应用优先队列过滤机制
        
        Args:
            similarities: 相似度数组（已降序排列）
            paper_ids: paper ID列表（与similarities对应）
        
        Returns:
            filtered: [(paper_id, similarity), ...]
        """
        filtered = []
        
        for i, (sim, paper_id) in enumerate(zip(similarities, paper_ids)):
            # 规则1：前min_k名无条件保留
            if i < self.min_k:
                filtered.append((paper_id, sim))
            # 规则2：序号>=min_k的关系，必须>=阈值
            elif sim >= self.threshold_value:
                filtered.append((paper_id, sim))
            # 规则3：序号>=min_k且<阈值，丢弃（及后续所有）
            else:
                break
            
            # 规则4：达到top_k上限，停止
            if len(filtered) >= self.top_k:
                break
        
        return filtered
    
    def run(self):
        """运行计算"""
        print("\n" + "="*80)
        print(f"开始计算: {self.threshold_id} (阈值={self.threshold_value}, min_k={self.min_k}, top_k={self.top_k})")
        print("="*80)
        
        total_solutions = len(self.solution_ids)
        total_batches = (total_solutions + self.batch_size - 1) // self.batch_size
        
        print(f"\n🚀 步骤2: 批量计算相似度...")
        print(f"   总Solution数: {total_solutions}")
        print(f"   总Paper数: {len(self.paper_ids)}")
        print(f"   批量大小: {self.batch_size}")
        print(f"   总批次数: {total_batches}")
        print(f"   阈值: {self.threshold_value}")
        print(f"   min_k: {self.min_k}, top_k: {self.top_k}")
        
        start_time = time.time()
        all_results = []
        
        for batch_id in range(total_batches):
            batch_start_time = time.time()
            
            solution_start = batch_id * self.batch_size
            solution_end = min(solution_start + self.batch_size, total_solutions)
            
            print(f"\n   📦 批次 {batch_id+1}/{total_batches}")
            print(f"      Solution范围: [{solution_start}, {solution_end})")
            
            # 计算batch
            batch_df = self.compute_batch(batch_id, solution_start, solution_end)
            
            print(f"      ✅ 保留关系: {len(batch_df)} 条")
            
            # 保存batch
            batch_file = os.path.join(self.output_dir, f'{self.threshold_id}_batch_{batch_id:04d}.parquet')
            batch_df.to_parquet(batch_file, index=False, compression='snappy')
            print(f"      💾 已保存: {self.threshold_id}_batch_{batch_id:04d}.parquet")
            
            batch_time = time.time() - batch_start_time
            print(f"      ⏱️  耗时: {batch_time:.1f}秒")
            
            all_results.append(batch_df)
        
        total_time = time.time() - start_time
        
        # 生成汇总
        print(f"\n🚀 步骤3: 生成Summary...")
        summary = self.generate_summary(all_results, total_time)
        
        # 打印最终统计
        print(f"\n{'='*80}")
        print(f"✅ {self.threshold_id} 计算完成！")
        print(f"{'='*80}")
        print(f"   总耗时: {total_time/60:.2f} 分钟")
        print(f"   总关系数: {summary['total_relations']:,}")
        print(f"   有效solution数: {summary['total_solutions']:,}")
        print(f"   平均每solution: {summary['avg_relations_per_solution']:.1f} 条")
        print(f"   中位数: {summary['median_relations_per_solution']:.0f} 条")
        print(f"   范围: [{summary['min_relations']}, {summary['max_relations']}]")
        print(f"   >=阈值: {summary['relations_above_threshold']:,} ({summary['pct_above_threshold']:.2f}%)")
        print(f"   <阈值: {summary['relations_below_threshold']:,} ({summary['pct_below_threshold']:.2f}%)")
        print(f"{'='*80}\n")
    
    def generate_summary(self, all_results, total_time):
        """生成汇总统计"""
        # 合并所有结果
        df = pd.concat(all_results, ignore_index=True)
        
        # 统计
        relation_counts = df.groupby('solution_id').size()
        
        summary = {
            'threshold_id': self.threshold_id,
            'threshold_value': float(self.threshold_value),
            'min_k': self.min_k,
            'top_k': self.top_k,
            'total_relations': int(len(df)),
            'total_solutions': int(df['solution_id'].nunique()),
            'avg_relations_per_solution': float(len(df) / df['solution_id'].nunique()),
            'median_relations_per_solution': float(relation_counts.median()),
            'min_relations': int(relation_counts.min()),
            'max_relations': int(relation_counts.max()),
            'relations_above_threshold': int((df['similarity'] >= self.threshold_value).sum()),
            'relations_below_threshold': int((df['similarity'] < self.threshold_value).sum()),
            'pct_above_threshold': float((df['similarity'] >= self.threshold_value).sum() / len(df) * 100),
            'pct_below_threshold': float((df['similarity'] < self.threshold_value).sum() / len(df) * 100),
            'total_time_seconds': float(total_time),
            'percentiles': {
                '25%': float(relation_counts.quantile(0.25)),
                '50%': float(relation_counts.quantile(0.50)),
                '75%': float(relation_counts.quantile(0.75)),
                '90%': float(relation_counts.quantile(0.90)),
                '95%': float(relation_counts.quantile(0.95)),
                '99%': float(relation_counts.quantile(0.99))
            },
            'solution_distribution': {
                'with_50': int((relation_counts == 50).sum()),
                'with_10_49': int(((relation_counts >= 10) & (relation_counts < 50)).sum()),
                'with_less_10': int((relation_counts < 10).sum())
            }
        }
        
        # 保存summary
        summary_path = os.path.join(self.output_dir, f'summary_{self.threshold_id}.json')
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"   ✅ Summary已保存: {summary_path}")
        
        return summary


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='阶段10.3重新计算（优先队列机制）')
    parser.add_argument('--threshold', type=str, required=True,
                       choices=['T89', 'T90'],
                       help='阈值ID')
    parser.add_argument('--min_k', type=int, default=10,
                       help='最少保留关系数（默认10）')
    parser.add_argument('--top_k', type=int, default=50,
                       help='最多保留关系数（默认50）')
    parser.add_argument('--batch-size', type=int, default=10000,
                       help='批量大小（默认10000）')
    
    args = parser.parse_args()
    
    # 阈值映射
    threshold_map = {
        'T89': 0.5788,
        'T90': 0.5853
    }
    
    threshold_value = threshold_map[args.threshold]
    
    # 创建计算器
    calculator = Stage10_3_PriorityQueueCalculator(
        threshold_id=args.threshold,
        threshold_value=threshold_value,
        min_k=args.min_k,
        top_k=args.top_k,
        batch_size=args.batch_size
    )
    
    # 运行
    calculator.run()


if __name__ == '__main__':
    main()
