#!/usr/bin/env python3
"""Debug FAISS metadata结构"""

import pickle

metadata_file = "/path/to/data/data/camel_faiss_storage/paper/abstract/paper_abstract.metadata"

with open(metadata_file, 'rb') as f:
    data = pickle.load(f)

print(f"数据类型: {type(data)}")
print(f"数据大小: {len(data) if hasattr(data, '__len__') else 'N/A'}")

if isinstance(data, dict):
    print(f"\n字典的键: {list(data.keys())}")
    for key, value in data.items():
        print(f"\nKey: {key}")
        print(f"Value类型: {type(value)}")
        if isinstance(value, dict):
            print(f"Value是字典,包含: {len(value)} 项")
            # 显示前3个项
            for i, (k, v) in enumerate(list(value.items())[:3]):
                print(f"  {k}: {type(v)} - {str(v)[:150]}")
        elif isinstance(value, list):
            print(f"Value是列表,包含: {len(value)} 项")
            if len(value) > 0:
                print(f"  第一项类型: {type(value[0])}")
                print(f"  第一项内容: {str(value[0])[:200]}")
        else:
            print(f"Value: {str(value)[:300]}")
