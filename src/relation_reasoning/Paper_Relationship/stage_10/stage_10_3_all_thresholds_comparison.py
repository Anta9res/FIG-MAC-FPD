#!/usr/bin/env python3
"""生成所有6个阈值的完整对比报告"""

import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 读取6个summary
thresholds = ['T90', 'T92', 'T95', 'T97', 'T98', 'T99']
summaries = {}

for t in thresholds:
    with open(f'/path/to/data/data/stage_10_3_relations/{t}/summary_{t}.json') as f:
        summaries[t] = json.load(f)

# 生成对比表
comparison_data = []
for t in thresholds:
    s = summaries[t]
    comparison_data.append({
        '阈值ID': t,
        '阈值': s['threshold_value'],
        '保存关系数': s['total_saved_relations'],
        '过滤率%': s['filter_ratio'],
        '平均/solution': s['avg_relations_per_solution'],
        '中位数': s['median_relations_per_solution'],
        '最小值': s['min_relations_per_solution'],
        '最大值': s['max_relations_per_solution'],
        '计算时间(秒)': s['computation_time_seconds']
    })

comparison = pd.DataFrame(comparison_data)

print("\n" + "="*100)
print("阶段10.3 全部6个阈值对比报告")
print("="*100 + "\n")

print(comparison.to_string(index=False))

print("\n" + "="*100)
print("关键统计:")
print("="*100)
print(f"潜在关系总数: 2,096,839,990 (20.97亿)")
print(f"\n各阈值保存数:")
for t in thresholds:
    s = summaries[t]
    print(f"  {t}: {s['total_saved_relations']:>10,} ({s['total_saved_relations']/1e6:.1f}M, 过滤{s['filter_ratio']:.2f}%)")

print(f"\n总计算时间: {sum(s['computation_time_seconds'] for s in summaries.values()):.1f}秒 (约{sum(s['computation_time_seconds'] for s in summaries.values())/60:.1f}分钟)")

# 计算相邻阈值的关系数减少率
print(f"\n相邻阈值关系数变化:")
for i in range(len(thresholds)-1):
    t1, t2 = thresholds[i], thresholds[i+1]
    n1, n2 = summaries[t1]['total_saved_relations'], summaries[t2]['total_saved_relations']
    reduction = (n1 - n2) / n1 * 100
    print(f"  {t1} → {t2}: {n1:,} → {n2:,} (减少{reduction:.1f}%)")

# 保存对比结果
comparison.to_csv('/path/to/data/analysis_results/stage_10_3_all_thresholds_comparison.csv', index=False)
print(f"\n✅ 完整对比表已保存: stage_10_3_all_thresholds_comparison.csv")

# 生成可视化
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('阶段10.3 - 6个阈值完整对比分析', fontsize=16, fontweight='bold')

# 1. 保存关系数对比
ax1 = axes[0, 0]
x = range(len(thresholds))
relations = [summaries[t]['total_saved_relations']/1e6 for t in thresholds]
bars = ax1.bar(x, relations, color='steelblue', alpha=0.8)
ax1.set_xlabel('阈值ID', fontsize=11)
ax1.set_ylabel('保存关系数 (百万)', fontsize=11)
ax1.set_title('各阈值保存关系数对比', fontsize=12, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(thresholds)
ax1.grid(axis='y', alpha=0.3)
# 标注数值
for i, (bar, val) in enumerate(zip(bars, relations)):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(), 
             f'{val:.1f}M', ha='center', va='bottom', fontsize=9)

# 2. 平均每solution关系数
ax2 = axes[0, 1]
avg_relations = [summaries[t]['avg_relations_per_solution'] for t in thresholds]
median_relations = [summaries[t]['median_relations_per_solution'] for t in thresholds]
x_pos = np.arange(len(thresholds))
width = 0.35
bars1 = ax2.bar(x_pos - width/2, avg_relations, width, label='平均值', color='coral', alpha=0.8)
bars2 = ax2.bar(x_pos + width/2, median_relations, width, label='中位数', color='lightseagreen', alpha=0.8)
ax2.set_xlabel('阈值ID', fontsize=11)
ax2.set_ylabel('关系数/solution', fontsize=11)
ax2.set_title('每个Solution的关系数统计', fontsize=12, fontweight='bold')
ax2.set_xticks(x_pos)
ax2.set_xticklabels(thresholds)
ax2.legend()
ax2.grid(axis='y', alpha=0.3)

# 3. 过滤率对比
ax3 = axes[1, 0]
filter_ratios = [summaries[t]['filter_ratio'] for t in thresholds]
colors = plt.cm.RdYlGn([1 - (100 - r)/0.3 for r in filter_ratios])
bars = ax3.bar(x, filter_ratios, color=colors, alpha=0.8)
ax3.set_xlabel('阈值ID', fontsize=11)
ax3.set_ylabel('过滤率 (%)', fontsize=11)
ax3.set_title('各阈值过滤效率', fontsize=12, fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(thresholds)
ax3.set_ylim([99.6, 100])
ax3.grid(axis='y', alpha=0.3)
# 标注数值
for i, (bar, val) in enumerate(zip(bars, filter_ratios)):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height(), 
             f'{val:.2f}%', ha='center', va='bottom', fontsize=8)

# 4. 阈值数值和关系数趋势
ax4 = axes[1, 1]
threshold_values = [summaries[t]['threshold_value'] for t in thresholds]
ax4_twin = ax4.twinx()
line1 = ax4.plot(x, threshold_values, 'o-', color='darkblue', linewidth=2, markersize=8, label='阈值数值')
line2 = ax4_twin.plot(x, relations, 's-', color='darkred', linewidth=2, markersize=8, label='关系数(M)')
ax4.set_xlabel('阈值ID', fontsize=11)
ax4.set_ylabel('阈值数值', fontsize=11, color='darkblue')
ax4_twin.set_ylabel('保存关系数 (百万)', fontsize=11, color='darkred')
ax4.set_title('阈值数值与关系数趋势', fontsize=12, fontweight='bold')
ax4.set_xticks(x)
ax4.set_xticklabels(thresholds)
ax4.tick_params(axis='y', labelcolor='darkblue')
ax4_twin.tick_params(axis='y', labelcolor='darkred')
ax4.grid(alpha=0.3)
# 合并图例
lines = line1 + line2
labels = [l.get_label() for l in lines]
ax4.legend(lines, labels, loc='upper right')

plt.tight_layout()
plt.savefig('/path/to/data/analysis_results/stage_10_3_all_thresholds_visualization.png', dpi=300, bbox_inches='tight')
print(f"✅ 可视化图表已保存: stage_10_3_all_thresholds_visualization.png")

plt.close()

# 生成统计摘要JSON
summary_all = {
    'total_thresholds': 6,
    'thresholds': thresholds,
    'total_computation_time_seconds': sum(s['computation_time_seconds'] for s in summaries.values()),
    'total_computation_time_minutes': sum(s['computation_time_seconds'] for s in summaries.values()) / 60,
    'total_potential_relations': 2096839990,
    'threshold_details': {
        t: {
            'threshold_value': summaries[t]['threshold_value'],
            'saved_relations': summaries[t]['total_saved_relations'],
            'filter_ratio': summaries[t]['filter_ratio'],
            'avg_per_solution': summaries[t]['avg_relations_per_solution'],
            'median_per_solution': summaries[t]['median_relations_per_solution']
        } for t in thresholds
    },
    'recommendations': {
        'for_top_100': {
            'recommended': 'T90',
            'reason': '平均75.2条/solution，足够选择Top-100'
        },
        'for_high_precision': {
            'recommended': 'T97或T98',
            'reason': '过滤率>99.85%，关系质量更高'
        },
        'for_ultra_conservative': {
            'recommended': 'T99',
            'reason': '过滤率99.93%，最保守选择'
        }
    }
}

with open('/path/to/data/analysis_results/stage_10_3_all_thresholds_summary.json', 'w') as f:
    json.dump(summary_all, f, indent=2)

print(f"✅ 统计摘要已保存: stage_10_3_all_thresholds_summary.json")
print("\n" + "="*100)
