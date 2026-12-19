#!/usr/bin/env python3
"""检查FAISS metadata格式"""

import pickle
import json

# 尝试读取abstract metadata
metadata_file = "/path/to/data/data/camel_faiss_storage/paper/abstract/paper_abstract.metadata"

print(f"读取: {metadata_file}")

with open(metadata_file, 'rb') as f:
    data = pickle.load(f)

print(f"\n数据类型: {type(data)}")

if isinstance(data, dict):
    print(f"字典大小: {len(data)}")
    # 显示前3个键值对
    for i, (key, value) in enumerate(list(data.items())[:3]):
        print(f"\n示例 {i+1}:")
        print(f"  Key: {key}")
        print(f"  Value type: {type(value)}")
        if isinstance(value, dict):
            print(f"  Value keys: {list(value.keys())}")
            for vk, vv in value.items():
                print(f"    {vk}: {str(vv)[:100]}")
        else:
            print(f"  Value: {str(value)[:200]}")
elif isinstance(data, list):
    print(f"列表大小: {len(data)}")
    print(f"第一个元素: {data[0]}")
else:
    print(f"数据: {str(data)[:500]}")
