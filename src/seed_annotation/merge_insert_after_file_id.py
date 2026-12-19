#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import os
import pandas as pd
import re

parser = argparse.ArgumentParser(description='按 file_id 合并并将final列插入到temp的file_id后方（包含鲁棒匹配）')
parser.add_argument('--final', type=str, default='citation_report_final.csv', help='final CSV路径（或清洗版 citation_report_final_clean.csv）')
parser.add_argument('--temp', type=str, default='citation_report_temp.csv', help='temp CSV路径（作为基表）')
parser.add_argument('--out', type=str, default='citation_report_merged.csv', help='输出CSV路径')
args = parser.parse_args()

final_path = args.final
temp_path = args.temp
out_path = args.out

if not os.path.exists(final_path):
    raise FileNotFoundError(f'未找到final CSV: {final_path}')
if not os.path.exists(temp_path):
    raise FileNotFoundError(f'未找到temp CSV: {temp_path}')

# 读取
temp_df = pd.read_csv(temp_path, encoding='utf-8-sig')
final_df = pd.read_csv(final_path, encoding='utf-8-sig')

# 统一file_id列
if 'file_id' not in temp_df.columns:
    if 'id' in temp_df.columns:
        temp_df['file_id'] = temp_df['id']
    else:
        raise ValueError('temp 缺少 file_id 或 id 列')
if 'file_id' not in final_df.columns:
    if 'id' in final_df.columns:
        final_df['file_id'] = final_df['id']
    else:
        raise ValueError('final 缺少 file_id 或 id 列')

# 标准化函数：去除路径/引号/空白/可选.pdf，统一小写
_bom = '\ufeff'

def normalize_file_id(val: object) -> str:
    s = '' if pd.isna(val) else str(val)
    s = s.replace(_bom, '')
    s = s.strip().strip('"').strip("'")
    s = s.replace('\\', '/')
    s = os.path.basename(s)
    s_lower = s.lower()
    if s_lower.endswith('.pdf'):
        s_lower = s_lower[:-4]
    # 压缩内部空白
    s_lower = re.sub(r'\s+', ' ', s_lower)
    return s_lower

# 构造连接键
temp_df['__join_key__'] = temp_df['file_id'].apply(normalize_file_id)
final_df['__join_key__'] = final_df['file_id'].apply(normalize_file_id)

# 去重，避免多对一
final_df = final_df.sort_index().drop_duplicates(subset='__join_key__', keep='first')

# 仅取final所需列
need_cols = ['title', 'authors', 'year', 'conference', 'venue', 'doi', 'citationCount']
for c in need_cols:
    if c not in final_df.columns:
        final_df[c] = None
final_pick = final_df[['__join_key__'] + need_cols].copy()

# 如果temp已有相同列名，为避免重复，先移除（以final为准）
for c in need_cols:
    if c in temp_df.columns:
        temp_df.drop(columns=[c], inplace=True)

# 左连接，保持temp为基表
merged = temp_df.merge(final_pick, on='__join_key__', how='left')

# 重排列：将 final 的 need_cols 插入到 temp 的 file_id 后方
cols = list(merged.columns)
if 'file_id' not in cols:
    raise ValueError('合并后缺少 file_id 列')

file_id_idx = cols.index('file_id')
insert_block = [c for c in need_cols if c in cols]

left = cols[:file_id_idx+1]
right = [c for c in cols[file_id_idx+1:] if c not in insert_block and c != '__join_key__']
new_order = left + insert_block + right

merged = merged[new_order]

# 输出
merged.to_csv(out_path, index=False, encoding='utf-8-sig')
print(f'合并完成 -> {out_path}  (temp行数: {len(temp_df)}, final行数: {len(final_df)})') 