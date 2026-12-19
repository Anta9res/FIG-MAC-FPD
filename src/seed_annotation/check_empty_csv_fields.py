#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CSV空字段检测脚本
检测CSV文件中的空字段并报告详细信息
"""

import pandas as pd
import os

def check_empty_fields(csv_file):
    """
    检测CSV文件中的空字段
    """
    print(f"\n正在检测文件: {csv_file}")
    print("=" * 60)
    
    try:
        # 读取CSV文件
        df = pd.read_csv(csv_file)
        print(f"文件行数: {len(df)} (不含表头)")
        print(f"文件列数: {len(df.columns)}")
        
        # 检测空字段
        empty_fields = []
        
        for index, row in df.iterrows():
            file_id = row['file_id']
            for col in df.columns:
                if col == 'file_id':
                    continue
                
                # 检查是否为空（NaN、空字符串或只有空白字符）
                value = row[col]
                if pd.isna(value) or (isinstance(value, str) and value.strip() == ''):
                    empty_fields.append({
                        'file_id': file_id,
                        'column': col,
                        'row_index': index + 2  # +2因为pandas从0开始，CSV有表头
                    })
        
        # 统计结果
        if empty_fields:
            print(f"\n发现 {len(empty_fields)} 个空字段:")
            print("-" * 60)
            
            # 按file_id分组显示
            current_file_id = None
            for field in empty_fields:
                if field['file_id'] != current_file_id:
                    current_file_id = field['file_id']
                    print(f"\n文件: {current_file_id}")
                print(f"  - 列: {field['column']} (行: {field['row_index']})")
            
            # 按列统计空字段数量
            print(f"\n按列统计空字段:")
            print("-" * 40)
            column_counts = {}
            for field in empty_fields:
                col = field['column']
                column_counts[col] = column_counts.get(col, 0) + 1
            
            for col, count in sorted(column_counts.items(), key=lambda x: x[1], reverse=True):
                print(f"{col}: {count} 个空字段")
                
        else:
            print("\n✅ 未发现空字段，所有字段都已填充")
            
        return empty_fields
        
    except Exception as e:
        print(f"❌ 读取文件时出错: {e}")
        return []

def main():
    """
    主函数
    """
    print("CSV空字段检测脚本")
    print("=" * 60)
    
    # 检测最终版CSV文件
    csv_files = [
        "fold_1_predictions_markdown_extracted_final.csv",
        "fold_7_predictions_markdown_extracted_final.csv"
    ]
    
    all_empty_fields = {}
    
    for csv_file in csv_files:
        if os.path.exists(csv_file):
            empty_fields = check_empty_fields(csv_file)
            all_empty_fields[csv_file] = empty_fields
        else:
            print(f"\n❌ 文件不存在: {csv_file}")
    
    # 总结报告
    print("\n" + "=" * 60)
    print("总结报告")
    print("=" * 60)
    
    total_empty = 0
    for csv_file, empty_fields in all_empty_fields.items():
        count = len(empty_fields)
        total_empty += count
        print(f"{csv_file}: {count} 个空字段")
    
    print(f"\n总计: {total_empty} 个空字段")
    
    if total_empty > 0:
        print("\n⚠️  需要改进提取逻辑来处理这些空字段")
    else:
        print("\n✅ 所有字段都已正确提取")

if __name__ == "__main__":
    main()
