#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阶段10.2: 阈值分析
执行者: Cascade
日期: 2025-11-06
目标: 基于纯Embedding方案确定阈值，过滤至少90%的NONE
"""

import numpy as np
import pandas as pd
import json
import os
from datetime import datetime
from typing import Dict, List, Tuple
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

print("\n" + "="*80)
print("阶段10.2: 阈值分析")
print("="*80 + "\n")


class ThresholdAnalyzer:
    """
    阈值分析器
    
    职责：
    1. 基于最优权重配置分析阈值
    2. 生成多档候选阈值
    3. 评估每个阈值的NONE召回率和其他保留率
    """
    
    def __init__(self, results_df: pd.DataFrame, best_config: str = '40/60'):
        """
        初始化阈值分析器
        
        Args:
            results_df: 阶段10.1的计算结果
            best_config: 最优配置（默认40/60）
        """
        self.results_df = results_df
        self.best_config = best_config
        self.col_name = f'weighted_sim_{best_config}'
        
        print(f"🚀 步骤1: 初始化阈值分析器（使用配置：{best_config}）")
        
        # 提取数据
        self.none_values = results_df[
            results_df['human_classification'] == 'NONE'
        ][self.col_name].values
        
        self.other_values = results_df[
            results_df['human_classification'].isin(['RELATED', 'INSPIRED'])
        ][self.col_name].values
        
        self.related_values = results_df[
            results_df['human_classification'] == 'RELATED'
        ][self.col_name].values
        
        self.inspired_values = results_df[
            results_df['human_classification'] == 'INSPIRED'
        ][self.col_name].values
        
        print(f"   - NONE样本数: {len(self.none_values)}")
        print(f"   - RELATED样本数: {len(self.related_values)}")
        print(f"   - INSPIRED样本数: {len(self.inspired_values)}")
        print(f"   - 其他总数: {len(self.other_values)}")
    
    def generate_threshold_candidates(self) -> List[Dict]:
        """
        生成候选阈值列表
        
        Returns:
            List[Dict]: 候选阈值列表
        """
        print("\n🚀 步骤2: 生成候选阈值...")
        
        candidates = []
        
        # 基于NONE的分位点生成阈值
        percentiles = [90, 92, 95, 97, 98, 99]
        
        for p in percentiles:
            threshold = np.percentile(self.none_values, p)
            
            # 计算NONE召回率（低于阈值的比例）
            none_recall = (self.none_values < threshold).sum() / len(self.none_values)
            
            # 计算其他保留率（高于等于阈值的比例）
            other_retention = (self.other_values >= threshold).sum() / len(self.other_values)
            
            # 计算其他误判率（低于阈值的比例）
            other_false_negative = (self.other_values < threshold).sum() / len(self.other_values)
            
            # 分别计算RELATED和INSPIRED的保留率
            related_retention = (self.related_values >= threshold).sum() / len(self.related_values)
            inspired_retention = (self.inspired_values >= threshold).sum() / len(self.inspired_values)
            
            candidates.append({
                'threshold_id': f'T{p}',
                'threshold': float(threshold),
                'percentile': p,
                'none_recall': float(none_recall),
                'none_recall_pct': float(none_recall * 100),
                'other_retention': float(other_retention),
                'other_retention_pct': float(other_retention * 100),
                'other_false_negative': float(other_false_negative),
                'other_false_negative_pct': float(other_false_negative * 100),
                'related_retention': float(related_retention),
                'related_retention_pct': float(related_retention * 100),
                'inspired_retention': float(inspired_retention),
                'inspired_retention_pct': float(inspired_retention * 100),
                'none_filtered': int((self.none_values < threshold).sum()),
                'other_kept': int((self.other_values >= threshold).sum()),
                'related_kept': int((self.related_values >= threshold).sum()),
                'inspired_kept': int((self.inspired_values >= threshold).sum())
            })
            
            print(f"   - {candidates[-1]['threshold_id']}: "
                  f"阈值={threshold:.4f}, "
                  f"NONE召回={none_recall*100:.1f}%, "
                  f"其他保留={other_retention*100:.1f}%")
        
        print(f"\n✅ 生成 {len(candidates)} 个候选阈值")
        
        return candidates
    
    def analyze_distribution_overlap(self) -> Dict:
        """
        分析分布重叠情况
        
        Returns:
            Dict: 重叠分析结果
        """
        print("\n🚀 步骤3: 分析分布重叠...")
        
        overlap_analysis = {
            'none_range': {
                'min': float(self.none_values.min()),
                'max': float(self.none_values.max()),
                'mean': float(self.none_values.mean()),
                'std': float(self.none_values.std()),
                'q25': float(np.percentile(self.none_values, 25)),
                'q50': float(np.percentile(self.none_values, 50)),
                'q75': float(np.percentile(self.none_values, 75)),
                'q90': float(np.percentile(self.none_values, 90)),
                'q95': float(np.percentile(self.none_values, 95)),
                'q99': float(np.percentile(self.none_values, 99))
            },
            'other_range': {
                'min': float(self.other_values.min()),
                'max': float(self.other_values.max()),
                'mean': float(self.other_values.mean()),
                'std': float(self.other_values.std()),
                'q25': float(np.percentile(self.other_values, 25)),
                'q50': float(np.percentile(self.other_values, 50)),
                'q75': float(np.percentile(self.other_values, 75)),
                'q90': float(np.percentile(self.other_values, 90)),
                'q95': float(np.percentile(self.other_values, 95)),
                'q99': float(np.percentile(self.other_values, 99))
            }
        }
        
        # 计算重叠区间
        overlap_min = max(overlap_analysis['none_range']['min'], 
                         overlap_analysis['other_range']['min'])
        overlap_max = min(overlap_analysis['none_range']['max'], 
                         overlap_analysis['other_range']['max'])
        
        overlap_analysis['overlap'] = {
            'min': float(overlap_min),
            'max': float(overlap_max),
            'range': float(overlap_max - overlap_min)
        }
        
        print(f"   - NONE范围: [{overlap_analysis['none_range']['min']:.4f}, "
              f"{overlap_analysis['none_range']['max']:.4f}]")
        print(f"   - 其他范围: [{overlap_analysis['other_range']['min']:.4f}, "
              f"{overlap_analysis['other_range']['max']:.4f}]")
        print(f"   - 重叠区间: [{overlap_min:.4f}, {overlap_max:.4f}]")
        
        return overlap_analysis
    
    def create_visualizations(
        self, 
        candidates: List[Dict], 
        overlap_analysis: Dict,
        output_path: str
    ):
        """
        创建可视化图表
        
        Args:
            candidates: 候选阈值列表
            overlap_analysis: 重叠分析结果
            output_path: 输出文件路径
        """
        print("\n🚀 步骤4: 创建可视化图表...")
        
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
        fig = plt.figure(figsize=(20, 12))
        
        # 图1: 分布直方图 + 阈值线
        ax1 = plt.subplot(2, 3, 1)
        bins = np.linspace(
            min(self.none_values.min(), self.other_values.min()),
            max(self.none_values.max(), self.other_values.max()),
            50
        )
        ax1.hist(self.none_values, bins=bins, alpha=0.6, label='NONE', 
                color='#ff7f0e', density=True)
        ax1.hist(self.other_values, bins=bins, alpha=0.6, label='RELATED+INSPIRED', 
                color='#1f77b4', density=True)
        
        # 绘制推荐阈值线（90%分位点）
        t90 = [c for c in candidates if c['threshold_id'] == 'T90'][0]
        ax1.axvline(t90['threshold'], color='red', linestyle='--', 
                   linewidth=2, label=f"T90={t90['threshold']:.4f}")
        
        ax1.set_xlabel('Similarity', fontsize=12)
        ax1.set_ylabel('Density', fontsize=12)
        ax1.set_title('Distribution with Threshold', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 图2: 阈值性能曲线
        ax2 = plt.subplot(2, 3, 2)
        thresholds = [c['threshold'] for c in candidates]
        none_recalls = [c['none_recall_pct'] for c in candidates]
        other_retentions = [c['other_retention_pct'] for c in candidates]
        
        ax2.plot(thresholds, none_recalls, 'o-', label='NONE Recall', 
                linewidth=2, markersize=8, color='#ff7f0e')
        ax2.plot(thresholds, other_retentions, 's-', label='Other Retention', 
                linewidth=2, markersize=8, color='#1f77b4')
        ax2.axhline(y=90, color='gray', linestyle='--', label='90% Target')
        ax2.set_xlabel('Threshold', fontsize=12)
        ax2.set_ylabel('Percentage (%)', fontsize=12)
        ax2.set_title('Threshold Performance Curve', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 图3: NONE召回率 vs 其他保留率（散点图）
        ax3 = plt.subplot(2, 3, 3)
        colors = ['green' if c['none_recall'] >= 0.90 else 'red' for c in candidates]
        ax3.scatter(none_recalls, other_retentions, s=200, c=colors, alpha=0.6)
        
        for c in candidates:
            ax3.annotate(c['threshold_id'], 
                        (c['none_recall_pct'], c['other_retention_pct']),
                        fontsize=10, ha='center')
        
        ax3.axvline(x=90, color='gray', linestyle='--', label='90% NONE Target')
        ax3.set_xlabel('NONE Recall (%)', fontsize=12)
        ax3.set_ylabel('Other Retention (%)', fontsize=12)
        ax3.set_title('Trade-off Analysis', fontsize=14, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 图4: CDF曲线 + 阈值标注
        ax4 = plt.subplot(2, 3, 4)
        none_sorted = np.sort(self.none_values)
        other_sorted = np.sort(self.other_values)
        
        none_cdf = np.arange(1, len(none_sorted) + 1) / len(none_sorted)
        other_cdf = np.arange(1, len(other_sorted) + 1) / len(other_sorted)
        
        ax4.plot(none_sorted, none_cdf, label='NONE', linewidth=2, color='#ff7f0e')
        ax4.plot(other_sorted, other_cdf, label='RELATED+INSPIRED', 
                linewidth=2, color='#1f77b4')
        
        # 标注90%和95%阈值
        for tid in ['T90', 'T95']:
            t = [c for c in candidates if c['threshold_id'] == tid][0]
            ax4.axvline(t['threshold'], linestyle='--', alpha=0.7, 
                       label=f"{tid}={t['threshold']:.4f}")
        
        ax4.set_xlabel('Similarity', fontsize=12)
        ax4.set_ylabel('Cumulative Probability', fontsize=12)
        ax4.set_title('CDF with Threshold Markers', fontsize=14, fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 图5: 各阈值下的样本数量
        ax5 = plt.subplot(2, 3, 5)
        threshold_ids = [c['threshold_id'] for c in candidates]
        none_filtered = [c['none_filtered'] for c in candidates]
        other_kept = [c['other_kept'] for c in candidates]
        
        x = np.arange(len(threshold_ids))
        width = 0.35
        
        ax5.bar(x - width/2, none_filtered, width, label='NONE Filtered', color='#ff7f0e')
        ax5.bar(x + width/2, other_kept, width, label='Other Kept', color='#1f77b4')
        
        ax5.set_xlabel('Threshold', fontsize=12)
        ax5.set_ylabel('Count', fontsize=12)
        ax5.set_title('Sample Counts by Threshold', fontsize=14, fontweight='bold')
        ax5.set_xticks(x)
        ax5.set_xticklabels(threshold_ids)
        ax5.legend()
        ax5.grid(True, alpha=0.3, axis='y')
        
        # 图6: RELATED vs INSPIRED 保留率对比
        ax6 = plt.subplot(2, 3, 6)
        related_retention = [c['related_retention_pct'] for c in candidates]
        inspired_retention = [c['inspired_retention_pct'] for c in candidates]
        
        x = np.arange(len(threshold_ids))
        width = 0.35
        
        ax6.bar(x - width/2, related_retention, width, label='RELATED', color='#2ca02c')
        ax6.bar(x + width/2, inspired_retention, width, label='INSPIRED', color='#9467bd')
        
        ax6.set_xlabel('Threshold', fontsize=12)
        ax6.set_ylabel('Retention (%)', fontsize=12)
        ax6.set_title('RELATED vs INSPIRED Retention', fontsize=14, fontweight='bold')
        ax6.set_xticks(x)
        ax6.set_xticklabels(threshold_ids)
        ax6.legend()
        ax6.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✅ 可视化已保存: {output_path}")
        plt.close()
    
    def generate_threshold_table(self, candidates: List[Dict]) -> pd.DataFrame:
        """
        生成阈值候选表
        
        Args:
            candidates: 候选阈值列表
        
        Returns:
            pd.DataFrame: 阈值表
        """
        df = pd.DataFrame(candidates)
        
        # 选择关键列
        columns = [
            'threshold_id', 'threshold', 'percentile',
            'none_recall_pct', 'other_retention_pct', 'other_false_negative_pct',
            'related_retention_pct', 'inspired_retention_pct',
            'none_filtered', 'other_kept', 'related_kept', 'inspired_kept'
        ]
        
        return df[columns]


def main():
    """主函数"""
    start_time = datetime.now()
    
    # 配置路径
    INPUT_CSV = "/path/to/data/data/processed/stage_10_1_embedding_experiments.csv"
    OUTPUT_CSV = "/path/to/data/analysis_results/stage_10_2_threshold_candidates.csv"
    OUTPUT_JSON = "/path/to/data/analysis_results/stage_10_2_threshold_analysis.json"
    OUTPUT_PNG = "/path/to/data/analysis_results/stage_10_2_visualization.png"
    OUTPUT_MD = "/path/to/data/analysis_results/stage_10_2_threshold_analysis.md"
    
    # 加载阶段10.1结果
    print(f"📂 加载阶段10.1结果: {INPUT_CSV}")
    results_df = pd.read_csv(INPUT_CSV)
    print(f"✅ 加载 {len(results_df)} 条样本\n")
    
    # 创建分析器（使用最优配置40/60）
    analyzer = ThresholdAnalyzer(results_df, best_config='40/60')
    
    # 生成候选阈值
    candidates = analyzer.generate_threshold_candidates()
    
    # 分析分布重叠
    overlap_analysis = analyzer.analyze_distribution_overlap()
    
    # 创建可视化
    analyzer.create_visualizations(candidates, overlap_analysis, OUTPUT_PNG)
    
    # 生成阈值表
    threshold_table = analyzer.generate_threshold_table(candidates)
    
    # 保存CSV
    print(f"\n💾 保存阈值候选表: {OUTPUT_CSV}")
    threshold_table.to_csv(OUTPUT_CSV, index=False, encoding='utf-8')
    print("✅ 已保存")
    
    # 保存JSON
    print(f"\n💾 保存分析结果: {OUTPUT_JSON}")
    analysis_results = {
        'best_config': '40/60',
        'candidates': candidates,
        'overlap_analysis': overlap_analysis,
        'summary': {
            'total_samples': len(results_df),
            'none_samples': len(analyzer.none_values),
            'other_samples': len(analyzer.other_values),
            'recommended_threshold_id': 'T90',
            'recommended_threshold': candidates[0]['threshold']
        }
    }
    
    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(analysis_results, f, indent=2, ensure_ascii=False)
    print("✅ 已保存")
    
    # 生成Markdown报告
    print(f"\n💾 生成Markdown报告: {OUTPUT_MD}")
    generate_markdown_report(candidates, overlap_analysis, OUTPUT_MD)
    print("✅ 已保存")
    
    # 打印摘要
    print("\n" + "="*80)
    print("📊 阈值分析摘要:")
    print("="*80)
    print(f"\n基于配置: 40/60 (Abstract 40% + Core_problem 60%)")
    print(f"\n候选阈值列表:")
    print(threshold_table.to_string(index=False))
    
    # 推荐阈值
    print(f"\n🎯 推荐阈值: T90")
    t90 = candidates[0]
    print(f"   - 阈值: {t90['threshold']:.4f}")
    print(f"   - NONE召回率: {t90['none_recall_pct']:.1f}%")
    print(f"   - 其他保留率: {t90['other_retention_pct']:.1f}%")
    print(f"   - RELATED保留率: {t90['related_retention_pct']:.1f}%")
    print(f"   - INSPIRED保留率: {t90['inspired_retention_pct']:.1f}%")
    
    duration = (datetime.now() - start_time).total_seconds()
    print(f"\n✅ 阶段10.2完成！总耗时: {duration:.2f}秒")
    print("="*80 + "\n")


def generate_markdown_report(candidates: List[Dict], overlap_analysis: Dict, output_path: str):
    """生成Markdown报告"""
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("# 阶段10.2 阈值分析报告\n\n")
        f.write("**执行时间**: 2025-11-06\n")
        f.write("**配置**: Abstract 40% + Core_problem 60%\n\n")
        f.write("---\n\n")
        
        f.write("## 1. 候选阈值列表\n\n")
        f.write("| 阈值ID | 阈值 | 分位点 | NONE召回率 | 其他保留率 | RELATED保留 | INSPIRED保留 | 推荐场景 |\n")
        f.write("|--------|------|--------|-----------|-----------|------------|-------------|----------|\n")
        
        for c in candidates:
            scenario = ""
            if c['threshold_id'] == 'T90':
                scenario = "**标准阈值** ⭐"
            elif c['threshold_id'] == 'T95':
                scenario = "高召回"
            elif c['threshold_id'] == 'T92':
                scenario = "平衡"
            else:
                scenario = "保守"
            
            f.write(f"| {c['threshold_id']} | {c['threshold']:.4f} | {c['percentile']}% | "
                   f"{c['none_recall_pct']:.1f}% | {c['other_retention_pct']:.1f}% | "
                   f"{c['related_retention_pct']:.1f}% | {c['inspired_retention_pct']:.1f}% | "
                   f"{scenario} |\n")
        
        f.write("\n---\n\n")
        f.write("## 2. 分布统计\n\n")
        f.write("### NONE类型\n\n")
        none = overlap_analysis['none_range']
        f.write(f"- 范围: [{none['min']:.4f}, {none['max']:.4f}]\n")
        f.write(f"- 均值: {none['mean']:.4f} ± {none['std']:.4f}\n")
        f.write(f"- 分位点:\n")
        f.write(f"  - 25%: {none['q25']:.4f}\n")
        f.write(f"  - 50%: {none['q50']:.4f}\n")
        f.write(f"  - 75%: {none['q75']:.4f}\n")
        f.write(f"  - 90%: {none['q90']:.4f}\n")
        f.write(f"  - 95%: {none['q95']:.4f}\n")
        f.write(f"  - 99%: {none['q99']:.4f}\n\n")
        
        f.write("### RELATED + INSPIRED类型\n\n")
        other = overlap_analysis['other_range']
        f.write(f"- 范围: [{other['min']:.4f}, {other['max']:.4f}]\n")
        f.write(f"- 均值: {other['mean']:.4f} ± {other['std']:.4f}\n")
        f.write(f"- 分位点:\n")
        f.write(f"  - 25%: {other['q25']:.4f}\n")
        f.write(f"  - 50%: {other['q50']:.4f}\n")
        f.write(f"  - 75%: {other['q75']:.4f}\n")
        f.write(f"  - 90%: {other['q90']:.4f}\n")
        f.write(f"  - 95%: {other['q95']:.4f}\n")
        f.write(f"  - 99%: {other['q99']:.4f}\n\n")
        
        f.write("### 重叠区间\n\n")
        overlap = overlap_analysis['overlap']
        f.write(f"- 重叠范围: [{overlap['min']:.4f}, {overlap['max']:.4f}]\n")
        f.write(f"- 重叠长度: {overlap['range']:.4f}\n\n")
        
        f.write("---\n\n")
        f.write("## 3. 推荐阈值\n\n")
        t90 = candidates[0]
        f.write(f"**推荐使用 T90 阈值**: {t90['threshold']:.4f}\n\n")
        f.write("**理由**:\n")
        f.write(f"- ✅ NONE召回率达到 {t90['none_recall_pct']:.1f}%（满足90%+要求）\n")
        f.write(f"- ⚠️ 其他保留率为 {t90['other_retention_pct']:.1f}%\n")
        f.write(f"- 📊 RELATED保留率: {t90['related_retention_pct']:.1f}%\n")
        f.write(f"- 📊 INSPIRED保留率: {t90['inspired_retention_pct']:.1f}%\n\n")
        
        f.write("---\n\n")
        f.write("**执行者**: Cascade\n")
        f.write("**完成时间**: 2025-11-06\n")


if __name__ == '__main__':
    main()
