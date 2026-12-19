#!/usr/bin/env python3
"""检查FAISS metadata格式 - 详细版"""

import pickle
import json

# 检查abstract metadata
print("=" * 60)
print("检查 abstract metadata")
print("=" * 60)

metadata_file = "/path/to/data/data/camel_faiss_storage/paper/abstract/paper_abstract.metadata"

with open(metadata_file, 'rb') as f:
    data = pickle.load(f)

print(f"数据类型: {type(data)}")
print(f"字典大小: {len(data):,}")

# 获取第一个示例
first_key = list(data.keys())[0]
first_value = data[first_key]

print(f"\n第一个示例:")
print(f"  UUID: {first_key}")
print(f"  Value类型: {type(first_value)}")
print(f"  Value字段: {list(first_value.keys())}")
print(f"\n  详细内容:")
for k, v in first_value.items():
    if k == 'content':
        print(f"    {k}: {str(v)[:200]}...")
    else:
        print(f"    {k}: {v}")

# 检查core_problem metadata
print("\n" + "=" * 60)
print("检查 core_problem metadata")
print("=" * 60)

metadata_file2 = "/path/to/data/data/camel_faiss_storage/paper/core_problem/paper_core_problem.metadata"

with open(metadata_file2, 'rb') as f:
    data2 = pickle.load(f)

print(f"数据类型: {type(data2)}")
print(f"字典大小: {len(data2):,}")

first_key2 = list(data2.keys())[0]
first_value2 = data2[first_key2]

print(f"\n第一个示例:")
print(f"  UUID: {first_key2}")
print(f"  paper_id: {first_value2.get('paper_id')}")
print(f"  content: {str(first_value2.get('content', ''))[:150]}...")

# 检查solution metadata
print("\n" + "=" * 60)
print("检查 solution metadata")
print("=" * 60)

metadata_file3 = "/path/to/data/data/camel_faiss_storage/solution/solution/solution_solution.metadata"

with open(metadata_file3, 'rb') as f:
    data3 = pickle.load(f)

print(f"数据类型: {type(data3)}")
print(f"字典大小: {len(data3):,}")

first_key3 = list(data3.keys())[0]
first_value3 = data3[first_key3]

print(f"\n第一个示例:")
print(f"  UUID: {first_key3}")
print(f"  Value字段: {list(first_value3.keys())}")
if 'solution_id' in first_value3:
    print(f"  solution_id: {first_value3['solution_id']}")
if 'paper_id' in first_value3:
    print(f"  paper_id: {first_value3['paper_id']}")
if 'content' in first_value3:
    print(f"  content: {str(first_value3['content'])[:150]}...")
