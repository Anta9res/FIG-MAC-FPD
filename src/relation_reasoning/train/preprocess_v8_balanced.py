#!/usr/bin/env python3
"""V8-Balanced数据预处理"""
import os
import sys
sys.path.insert(0, '/root')
from data_preprocessing import DataPreprocessor

def main():
    print("="*60)
    print("V8-Balanced数据预处理")
    print("="*60)
    
    model_path = "/path/to/data/data/models/Qwen3-8B"
    train_file = "/path/to/data/data/datasets/paper_relation_train_v8_balanced.json"
    output_dir = "/path/to/data/data/processed"
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 初始化预处理器（V8使用更长的max_seq_length）
    preprocessor = DataPreprocessor(model_path, max_seq_length=12000)
    
    # 处理训练集
    if os.path.exists(train_file):
        print("\n处理V8-Balanced训练集...")
        train_dataset = preprocessor.process_dataset(train_file)
        train_output = os.path.join(output_dir, "train_dataset_v8_balanced")
        preprocessor.save_processed_dataset(train_dataset, train_output)
    else:
        print(f"❌ 文件不存在: {train_file}")
        return 1
    
    print("\n✅ V8-Balanced预处理完成！")
    return 0

if __name__ == "__main__":
    exit(main())
