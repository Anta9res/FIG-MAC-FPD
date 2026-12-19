#!/usr/bin/env python3
"""生成三个阈值的对比报告"""

import json
import pandas as pd

# 读取三个summary
with open('/path/to/data/data/stage_10_3_relations/T97/summary_T97.json') as f:
    t97 = json.load(f)

with open('/path/to/data/data/stage_10_3_relations/T98/summary_T98.json') as f:
    t98 = json.load(f)

with open('/path/to/data/data/stage_10_3_relations/T99/summary_T99.json') as f:
    t99 = json.load(f)

# 生成对比表
comparison = pd.DataFrame({
    '阈值ID': ['T97', 'T98', 'T99'],
    '阈值': [t97['threshold_value'], t98['threshold_value'], t99['threshold_value']],
    '保存关系数': [t97['total_saved_relations'], t98['total_saved_relations'], t99['total_saved_relations']],
    '过滤率%': [t97['filter_ratio'], t98['filter_ratio'], t99['filter_ratio']],
    '平均每solution': [t97['avg_relations_per_solution'], t98['avg_relations_per_solution'], t99['avg_relations_per_solution']],
    '中位数': [t97['median_relations_per_solution'], t98['median_relations_per_solution'], t99['median_relations_per_solution']],
    '最小值': [t97['min_relations_per_solution'], t98['min_relations_per_solution'], t99['min_relations_per_solution']],
    '最大值': [t97['max_relations_per_solution'], t98['max_relations_per_solution'], t99['max_relations_per_solution']],
    '计算时间(秒)': [t97['computation_time_seconds'], t98['computation_time_seconds'], t99['computation_time_seconds']]
})

print("\n" + "="*100)
print("阶段10.3 三阈值对比报告")
print("="*100 + "\n")

print(comparison.to_string(index=False))

print("\n" + "="*100)
print("关键观察:")
print("="*100)
print(f"1. 潜在关系总数: {t97['total_potential_relations']:,} (20.97亿)")
print(f"2. T97保存: {t97['total_saved_relations']:,} (299万，过滤{t97['filter_ratio']:.2f}%)")
print(f"3. T98保存: {t98['total_saved_relations']:,} (216万，过滤{t98['filter_ratio']:.2f}%)")
print(f"4. T99保存: {t99['total_saved_relations']:,} (146万，过滤{t99['filter_ratio']:.2f}%)")
print(f"5. 总计算时间: {t97['computation_time_seconds'] + t98['computation_time_seconds'] + t99['computation_time_seconds']:.1f}秒 (约2分钟)")
print(f"6. 平均GPU速度: {3 * t97['total_potential_relations'] / (t97['computation_time_seconds'] + t98['computation_time_seconds'] + t99['computation_time_seconds']) / 1e9:.2f} 亿关系/秒")

# 保存对比结果
comparison.to_csv('/path/to/data/analysis_results/stage_10_3_comparison.csv', index=False)
print(f"\n✅ 对比表已保存: /path/to/data/analysis_results/stage_10_3_comparison.csv")
