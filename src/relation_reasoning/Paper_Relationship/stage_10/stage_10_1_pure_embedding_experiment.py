#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阶段10.1: 纯Embedding权重实验
执行者: Cascade
日期: 2025-11-06
目标: 测试4种Abstract/Core_problem权重组合，重点分析最高值分布
"""

import numpy as np
import pandas as pd
import json
import os
import pickle
import faiss
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

print("\n" + "="*80)
print("阶段10.1: 纯Embedding权重实验")
print("="*80 + "\n")


class PureEmbeddingSimilarityCalculator:
    """纯Embedding相似度计算器（阶段10专用）"""
    
    def __init__(self, base_path='/path/to/data/data/camel_faiss_storage'):
        self.base_path = base_path
        print("🚀 步骤1: 初始化纯Embedding计算器...")
        
        self.indexes = {}
        self.metadatas = {}
        self.paper_id_to_uuid = {}
        
        fields_config = {
            'abstract': {
                'path': f'{base_path}/paper/abstract',
                'index_file': 'paper_abstract.index',
                'metadata_file': 'paper_abstract.metadata'
            },
            'core_problem': {
                'path': f'{base_path}/paper/core_problem',
                'index_file': 'paper_core_problem.index',
                'metadata_file': 'paper_core_problem.metadata'
            },
            'solution': {
                'path': f'{base_path}/solution/solution',
                'index_file': 'solution_solution.index',
                'metadata_file': 'solution_solution.metadata'
            }
        }
        
        for field_name, config in fields_config.items():
            print(f"  📂 加载 {field_name} FAISS索引...")
            index_path = os.path.join(config['path'], config['index_file'])
            self.indexes[field_name] = faiss.read_index(index_path)
            metadata_path = os.path.join(config['path'], config['metadata_file'])
            with open(metadata_path, 'rb') as f:
                self.metadatas[field_name] = pickle.load(f)
            self.paper_id_to_uuid[field_name] = self._build_paper_id_mapping(
                self.metadatas[field_name]
            )
            print(f"     ✅ {field_name}: {self.indexes[field_name].ntotal} 个向量")
        
        print(f"\n✅ 初始化完成")
    
    def _build_paper_id_mapping(self, metadata: Dict) -> Dict[str, List[str]]:
        paper_id_to_uuid = {}
        for uuid, payload in metadata['payloads'].items():
            paper_id = payload.get('paper_id')
            if paper_id:
                if paper_id not in paper_id_to_uuid:
                    paper_id_to_uuid[paper_id] = []
                paper_id_to_uuid[paper_id].append(uuid)
        return paper_id_to_uuid
    
    def get_vector(self, paper_id: str, field: str) -> Optional[np.ndarray]:
        if field not in self.indexes:
            return None
        if paper_id not in self.paper_id_to_uuid[field]:
            return None
        uuid_list = self.paper_id_to_uuid[field][paper_id]
        uuid = uuid_list[0]
        metadata = self.metadatas[field]
        if uuid not in metadata['id_to_index']:
            return None
        faiss_idx = metadata['id_to_index'][uuid]
        vector = self.indexes[field].reconstruct(int(faiss_idx))
        return vector
    
    def get_all_solution_vectors(self, paper_id: str) -> List[np.ndarray]:
        if paper_id not in self.paper_id_to_uuid['solution']:
            return []
        uuid_list = self.paper_id_to_uuid['solution'][paper_id]
        vectors = []
        metadata = self.metadatas['solution']
        index = self.indexes['solution']
        for uuid in uuid_list:
            if uuid in metadata['id_to_index']:
                faiss_idx = metadata['id_to_index'][uuid]
                vector = index.reconstruct(int(faiss_idx))
                vectors.append(vector)
        return vectors
    
    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        if vec1 is None or vec2 is None:
            return 0.0
        dot_product = np.dot(vec1, vec2)
        return float(np.clip(dot_product, 0.0, 1.0))
    
    def calculate_similarity_for_weights(
        self, paper_a_id: str, paper_b_id: str,
        weight_abstract: float, weight_core_problem: float
    ) -> Tuple[float, float, float]:
        vec_a_abstract = self.get_vector(paper_a_id, 'abstract')
        vec_a_core = self.get_vector(paper_a_id, 'core_problem')
        if vec_a_abstract is None or vec_a_core is None:
            return 0.0, 0.0, 0.0
        vec_b_solutions = self.get_all_solution_vectors(paper_b_id)
        if len(vec_b_solutions) == 0:
            return 0.0, 0.0, 0.0
        max_sim_abstract = 0.0
        max_sim_core = 0.0
        for vec_b in vec_b_solutions:
            sim_abstract = self.cosine_similarity(vec_a_abstract, vec_b)
            sim_core = self.cosine_similarity(vec_a_core, vec_b)
            max_sim_abstract = max(max_sim_abstract, sim_abstract)
            max_sim_core = max(max_sim_core, sim_core)
        weighted_sim = (weight_abstract * max_sim_abstract + 
                       weight_core_problem * max_sim_core)
        return weighted_sim, max_sim_abstract, max_sim_core
    
    def batch_calculate_all_weights(self, annotations_df: pd.DataFrame) -> pd.DataFrame:
        print("\n🚀 步骤2: 批量计算4种权重配置的相似度...")
        weight_configs = [
            (0.2, 0.8, '20/80'),
            (0.4, 0.6, '40/60'),
            (0.6, 0.4, '60/40'),
            (0.8, 0.2, '80/20')
        ]
        results = []
        total = len(annotations_df)
        failed_count = 0
        for idx, row in annotations_df.iterrows():
            paper_a_id = row['paper_a_id']
            paper_b_id = row['paper_b_id']
            try:
                result_row = {
                    'sample_id': row.get('sample_id', idx),
                    'paper_a_id': paper_a_id,
                    'paper_b_id': paper_b_id,
                    'human_classification': row['human_classification'],
                    'annotator': row.get('annotator', 'unknown')
                }
                for w_abs, w_core, label in weight_configs:
                    weighted_sim, sim_abs, sim_core = self.calculate_similarity_for_weights(
                        paper_a_id, paper_b_id, w_abs, w_core
                    )
                    result_row[f'weighted_sim_{label}'] = weighted_sim
                    if label == '20/80':
                        result_row['sim_abstract'] = sim_abs
                        result_row['sim_core_problem'] = sim_core
                results.append(result_row)
                if (idx + 1) % 100 == 0:
                    print(f"  > 进度: {idx + 1}/{total} ({(idx+1)/total*100:.1f}%)")
            except Exception as e:
                failed_count += 1
                print(f"  ⚠️ 第 {idx+1} 条样本失败: {e}")
        print(f"\n✅ 计算完成 - 成功: {total - failed_count}/{total}, 失败: {failed_count}/{total}")
        return pd.DataFrame(results)


def analyze_max_values(results_df: pd.DataFrame) -> Dict:
    print("\n🚀 步骤3: 分析最高值分布...")
    weight_configs = ['20/80', '40/60', '60/40', '80/20']
    statistics = {}
    for config in weight_configs:
        col_name = f'weighted_sim_{config}'
        stats_by_type = {}
        for rel_type in ['NONE', 'RELATED', 'INSPIRED']:
            subset = results_df[results_df['human_classification'] == rel_type][col_name]
            if len(subset) > 0:
                stats_by_type[rel_type] = {
                    'count': int(len(subset)),
                    'mean': float(subset.mean()),
                    'std': float(subset.std()),
                    'min': float(subset.min()),
                    'max': float(subset.max()),
                    'percentile_90': float(subset.quantile(0.90)),
                    'percentile_95': float(subset.quantile(0.95)),
                    'percentile_97': float(subset.quantile(0.97)),
                    'percentile_99': float(subset.quantile(0.99)),
                    'top_5_percent_mean': float(subset.nlargest(max(1, int(len(subset) * 0.05))).mean())
                }
        none_vals = results_df[results_df['human_classification'] == 'NONE'][col_name]
        other_vals = results_df[results_df['human_classification'].isin(['RELATED', 'INSPIRED'])][col_name]
        if len(none_vals) > 0 and len(other_vals) > 0:
            pooled_std = np.sqrt(
                ((len(none_vals) - 1) * none_vals.std()**2 + 
                 (len(other_vals) - 1) * other_vals.std()**2) / 
                (len(none_vals) + len(other_vals) - 2)
            )
            cohens_d = (other_vals.mean() - none_vals.mean()) / pooled_std if pooled_std > 0 else 0
            t_stat, p_value = stats.ttest_ind(other_vals, none_vals)
            max_diff_abs = other_vals.max() - none_vals.max()
            max_diff_pct = (max_diff_abs / none_vals.max() * 100) if none_vals.max() > 0 else 0
            stats_by_type['comparison'] = {
                'none_mean': float(none_vals.mean()),
                'other_mean': float(other_vals.mean()),
                'mean_diff_pct': float((other_vals.mean() - none_vals.mean()) / none_vals.mean() * 100) if none_vals.mean() > 0 else 0,
                'none_max': float(none_vals.max()),
                'other_max': float(other_vals.max()),
                'max_diff_abs': float(max_diff_abs),
                'max_diff_pct': float(max_diff_pct),
                'cohens_d': float(cohens_d),
                't_statistic': float(t_stat),
                'p_value': float(p_value)
            }
        statistics[config] = stats_by_type
    print("✅ 最高值统计完成")
    return statistics


def create_visualizations(results_df: pd.DataFrame, statistics: Dict, output_path: str):
    print("\n🚀 步骤4: 生成可视化图表...")
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    fig = plt.figure(figsize=(20, 12))
    
    # 找到最优配置
    best_config = max(statistics.keys(), 
                     key=lambda k: statistics[k]['comparison']['cohens_d'])
    
    # 图1: 最高值对比
    ax1 = plt.subplot(2, 3, 1)
    configs = list(statistics.keys())
    none_max = [statistics[c]['NONE']['max'] for c in configs]
    related_max = [statistics[c]['RELATED']['max'] for c in configs]
    inspired_max = [statistics[c]['INSPIRED']['max'] for c in configs]
    x = np.arange(len(configs))
    width = 0.25
    ax1.bar(x - width, none_max, width, label='NONE', color='#ff7f0e')
    ax1.bar(x, related_max, width, label='RELATED', color='#2ca02c')
    ax1.bar(x + width, inspired_max, width, label='INSPIRED', color='#1f77b4')
    ax1.set_xlabel('Weight Config', fontsize=12)
    ax1.set_ylabel('Max Similarity', fontsize=12)
    ax1.set_title('Max Value Comparison', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(configs)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 图2: 95分位点对比
    ax2 = plt.subplot(2, 3, 2)
    none_p95 = [statistics[c]['NONE']['percentile_95'] for c in configs]
    related_p95 = [statistics[c]['RELATED']['percentile_95'] for c in configs]
    inspired_p95 = [statistics[c]['INSPIRED']['percentile_95'] for c in configs]
    ax2.bar(x - width, none_p95, width, label='NONE', color='#ff7f0e')
    ax2.bar(x, related_p95, width, label='RELATED', color='#2ca02c')
    ax2.bar(x + width, inspired_p95, width, label='INSPIRED', color='#1f77b4')
    ax2.set_xlabel('Weight Config', fontsize=12)
    ax2.set_ylabel('95th Percentile', fontsize=12)
    ax2.set_title('95th Percentile Comparison', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(configs)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 图3: 均值差异
    ax3 = plt.subplot(2, 3, 3)
    mean_diffs = [statistics[c]['comparison']['mean_diff_pct'] for c in configs]
    colors = ['#1f77b4' if d > 0 else '#d62728' for d in mean_diffs]
    ax3.bar(configs, mean_diffs, color=colors)
    ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax3.set_xlabel('Weight Config', fontsize=12)
    ax3.set_ylabel('Mean Diff (%)', fontsize=12)
    ax3.set_title('NONE vs Other Mean Difference', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # 图4: Cohen's d
    ax4 = plt.subplot(2, 3, 4)
    cohens_d = [statistics[c]['comparison']['cohens_d'] for c in configs]
    ax4.bar(configs, cohens_d, color='#9467bd')
    ax4.axhline(y=0.2, color='gray', linestyle='--', label='small')
    ax4.axhline(y=0.5, color='orange', linestyle='--', label='medium')
    ax4.axhline(y=0.8, color='red', linestyle='--', label='large')
    ax4.set_xlabel('Weight Config', fontsize=12)
    ax4.set_ylabel("Cohen's d", fontsize=12)
    ax4.set_title("Effect Size", fontsize=14, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 图5: CDF曲线
    ax5 = plt.subplot(2, 3, 5)
    col_name = f'weighted_sim_{best_config}'
    for rel_type, color in [('NONE', '#ff7f0e'), ('RELATED', '#2ca02c'), ('INSPIRED', '#1f77b4')]:
        subset = results_df[results_df['human_classification'] == rel_type][col_name].sort_values()
        if len(subset) > 0:
            y = np.arange(1, len(subset) + 1) / len(subset)
            ax5.plot(subset, y, label=rel_type, linewidth=2, color=color)
    ax5.set_xlabel('Similarity', fontsize=12)
    ax5.set_ylabel('Cumulative Probability', fontsize=12)
    ax5.set_title(f'CDF Curves (Best: {best_config})', fontsize=14, fontweight='bold')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 图6: 箱线图
    ax6 = plt.subplot(2, 3, 6)
    data = []
    labels = []
    for rel_type in ['NONE', 'RELATED', 'INSPIRED']:
        subset = results_df[results_df['human_classification'] == rel_type][col_name]
        if len(subset) > 0:
            data.append(subset)
            labels.append(rel_type)
    bp = ax6.boxplot(data, labels=labels, patch_artist=True)
    colors = ['#ff7f0e', '#2ca02c', '#1f77b4']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax6.set_ylabel('Similarity', fontsize=12)
    ax6.set_title(f'Distribution (Best: {best_config})', fontsize=14, fontweight='bold')
    ax6.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✅ 可视化已保存: {output_path}")
    plt.close()


def main():
    start_time = datetime.now()
    INPUT_CSV = "/path/to/data/data/processed/human_annotations_only.csv"
    OUTPUT_CSV = "/path/to/data/data/processed/stage_10_1_embedding_experiments.csv"
    OUTPUT_JSON = "/path/to/data/analysis_results/stage_10_1_weight_comparison.json"
    OUTPUT_PNG = "/path/to/data/analysis_results/stage_10_1_visualization.png"
    
    print(f"📂 加载标注数据: {INPUT_CSV}")
    annotations_df = pd.read_csv(INPUT_CSV)
    print(f"✅ 加载 {len(annotations_df)} 条样本\n")
    
    calculator = PureEmbeddingSimilarityCalculator()
    results_df = calculator.batch_calculate_all_weights(annotations_df)
    
    print(f"\n💾 保存详细结果: {OUTPUT_CSV}")
    results_df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8')
    print(f"✅ 已保存 ({os.path.getsize(OUTPUT_CSV) / (1024*1024):.2f} MB)")
    
    statistics = analyze_max_values(results_df)
    
    print(f"\n💾 保存评估报告: {OUTPUT_JSON}")
    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(statistics, f, indent=2, ensure_ascii=False)
    print("✅ 已保存")
    
    create_visualizations(results_df, statistics, OUTPUT_PNG)
    
    print("\n" + "="*80)
    print("📊 关键发现摘要:")
    print("="*80)
    for config in ['20/80', '40/60', '60/40', '80/20']:
        comp = statistics[config]['comparison']
        print(f"\n{config}:")
        print(f"  均值差异: {comp['mean_diff_pct']:.2f}%")
        print(f"  最高值差异: {comp['max_diff_pct']:.2f}%")
        print(f"  Cohen's d: {comp['cohens_d']:.3f}")
        print(f"  NONE最高值: {comp['none_max']:.4f}")
        print(f"  其他最高值: {comp['other_max']:.4f}")
    
    best_config = max(statistics.keys(), 
                     key=lambda k: statistics[k]['comparison']['cohens_d'])
    print(f"\n🎯 最优配置: {best_config}")
    print(f"   Cohen's d: {statistics[best_config]['comparison']['cohens_d']:.3f}")
    
    duration = (datetime.now() - start_time).total_seconds()
    print(f"\n✅ 阶段10.1完成！总耗时: {duration:.2f}秒")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()
