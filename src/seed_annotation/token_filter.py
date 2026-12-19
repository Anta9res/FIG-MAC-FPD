import json
import tiktoken
import os

def filter_by_token_limit(input_path='data_final.json', output_path=None, max_instruction_input_tokens=16384):
    """
    对数据集进行更严格的Token过滤
    删除instruction+input的token数超过指定限制的样本
    """
    print("=== 开始执行严格 Token 过滤 ===")
    
    # 自动生成输出文件名（如果未指定）
    if output_path is None:
        base_name = os.path.splitext(input_path)[0]  # 去掉扩展名
        output_path = f"{base_name}_{max_instruction_input_tokens}.json"
    
    print(f"Token 限制: instruction + input < {max_instruction_input_tokens}")
    print(f"输出文件: {output_path}")
    
    # 加载数据
    print(f"\n[步骤1] 加载数据文件: {input_path}")
    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"✓ 成功加载 {len(data)} 条记录")
    except FileNotFoundError:
        print(f"❌ 文件未找到: {input_path}")
        return
    except Exception as e:
        print(f"❌ 加载文件时发生错误: {e}")
        return
    
    # 初始化tokenizer
    print(f"\n[步骤2] 初始化 Token 计算器...")
    try:
        encoding = tiktoken.get_encoding("cl100k_base")
        print("✓ Token 计算器初始化成功")
    except Exception as e:
        print(f"❌ Token 计算器初始化失败: {e}")
        return
    
    # 执行过滤
    print(f"\n[步骤3] 执行 Token 过滤 (限制: instruction+input < {max_instruction_input_tokens})")
    filtered_data = []
    removed_count = 0
    
    for i, item in enumerate(data):
        # 计算instruction和input的token数
        instruction_text = item.get('instruction', '')
        input_text = item.get('input', '')
        
        instruction_tokens = len(encoding.encode(instruction_text))
        input_tokens = len(encoding.encode(input_text))
        total_tokens = instruction_tokens + input_tokens
        
        if total_tokens < max_instruction_input_tokens:
            filtered_data.append(item)
        else:
            removed_count += 1
            if removed_count <= 5:  # 只显示前5个被过滤的样本信息
                print(f"  ❌ 过滤样本 {i+1}: instruction({instruction_tokens}) + input({input_tokens}) = {total_tokens} tokens")
        
        # 每处理100条显示进度
        if (i + 1) % 100 == 0:
            print(f"  已处理 {i+1}/{len(data)} 条记录...")
    
    print(f"\n✓ 过滤完成:")
    print(f"  原始记录数: {len(data)}")
    print(f"  过滤掉的记录: {removed_count}")
    print(f"  保留的记录: {len(filtered_data)}")
    print(f"  过滤比例: {removed_count/len(data)*100:.1f}%")
    
    # 保存过滤后的数据
    print(f"\n[步骤4] 保存过滤后的数据到: {output_path}")
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(filtered_data, f, indent=2, ensure_ascii=False)
        print(f"✓ 数据已成功保存")
        
        # 验证保存的文件
        file_size = os.path.getsize(output_path) / (1024 * 1024)  # MB
        print(f"✓ 文件大小: {file_size:.2f} MB")
        
    except Exception as e:
        print(f"❌ 保存文件时发生错误: {e}")
        return
    
    print(f"\n=== Token 过滤完成 ===")
    print(f"最终数据集: {len(filtered_data)} 条记录")
    return len(filtered_data)

def show_token_statistics(file_path='data_final_16384.json'):
    """
    显示过滤后数据的Token统计信息
    """
    print(f"\n=== Token 统计分析 ===")
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        encoding = tiktoken.get_encoding("cl100k_base")
        
        instruction_input_tokens = []
        output_tokens = []
        
        for item in data:
            instruction_text = item.get('instruction', '')
            input_text = item.get('input', '')
            output_text = item.get('output', '')
            
            ii_tokens = len(encoding.encode(instruction_text + input_text))
            o_tokens = len(encoding.encode(output_text))
            
            instruction_input_tokens.append(ii_tokens)
            output_tokens.append(o_tokens)
        
        print(f"Instruction+Input Token 统计:")
        print(f"  最小值: {min(instruction_input_tokens)}")
        print(f"  最大值: {max(instruction_input_tokens)}")
        print(f"  平均值: {sum(instruction_input_tokens)/len(instruction_input_tokens):.0f}")
        
        print(f"\nOutput Token 统计:")
        print(f"  最小值: {min(output_tokens)}")
        print(f"  最大值: {max(output_tokens)}")
        print(f"  平均值: {sum(output_tokens)/len(output_tokens):.0f}")
        
    except Exception as e:
        print(f"❌ 统计分析失败: {e}")

if __name__ == '__main__':
    # 执行过滤
    final_count = filter_by_token_limit()
    
    if final_count and final_count > 0:
        # 显示统计信息
        show_token_statistics()
