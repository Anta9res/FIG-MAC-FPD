#!/usr/bin/env python3
"""
生成v9平衡测试集
基于v8_balanced的样本分布（87样本），使用v9提示词
"""
import json

def generate_v9_balanced_test():
    print("="*80)
    print("🎯 生成v9平衡测试集")
    print("="*80)
    
    # 读取v9提示词
    v9_prompt_path = '/path/to/data/data/prompt/prompt_v9.txt'
    print(f"\n📂 读取v9提示词: {v9_prompt_path}")
    
    with open(v9_prompt_path, 'r', encoding='utf-8') as f:
        v9_prompt_template = f.read()
    
    print(f"✅ v9提示词加载完成（{len(v9_prompt_template)}字符）")
    
    # 读取v8_balanced测试集（作为样本来源）
    v8_balanced_path = '/path/to/data/data/dataset/paper_relation_test_v8_balanced.json'
    print(f"\n📂 读取v8_balanced测试集: {v8_balanced_path}")
    
    with open(v8_balanced_path, 'r', encoding='utf-8') as f:
        v8_data = json.load(f)
    
    print(f"✅ v8_balanced测试集加载完成: {len(v8_data)}样本")
    
    # 统计标签分布
    from collections import Counter
    labels = [json.loads(d['output'])['relationship_type'] for d in v8_data]
    label_dist = Counter(labels)
    
    print(f"\n📊 样本分布:")
    for label, count in sorted(label_dist.items()):
        print(f"   {label}: {count} ({count/len(v8_data)*100:.1f}%)")
    
    # 生成v9测试集（使用v8_balanced的样本，替换instruction为v9提示词）
    print(f"\n🔄 构建v9测试集...")
    v9_data = []
    
    for item in v8_data:
        # 提取原始instruction中的Paper A和Paper B内容
        old_instruction = item['instruction']
        
        # 找到Paper A和Paper B的位置
        # 在v8格式中，Paper内容在<|im_start|>user之后，<|im_end|>之前
        # Paper A从"**Paper A**"开始
        try:
            # 提取Paper内容（在最后一个<|im_start|>user之后的部分）
            if '**Paper A' in old_instruction:
                # 找到Paper A的位置
                paper_start = old_instruction.index('**Paper A')
                # 提取到<|im_end|>之前的内容
                if '<|im_end|>' in old_instruction[paper_start:]:
                    end_pos = old_instruction.index('<|im_end|>', paper_start)
                    paper_content = old_instruction[paper_start:end_pos].strip()
                else:
                    # 如果没有<|im_end|>，取到最后
                    paper_content = old_instruction[paper_start:].strip()
                
                # 替换v9模板中的{INPUT_PLACEHOLDER}
                new_instruction = v9_prompt_template.replace('{INPUT_PLACEHOLDER}', paper_content)
                
                v9_data.append({
                    'instruction': new_instruction,
                    'input': '',  # vLLM标准格式要求
                    'output': item['output']
                })
            else:
                print(f"⚠️ 未找到Paper A标记")
        except Exception as e:
            print(f"⚠️ 处理样本时出错: {e}")
    
    print(f"✅ v9测试集构建完成: {len(v9_data)}样本")
    
    # 验证
    if len(v9_data) != len(v8_data):
        print(f"⚠️ 警告：v9样本数({len(v9_data)})与v8样本数({len(v8_data)})不一致")
    
    # 保存v9测试集
    output_path = '/path/to/data/data/dataset/paper_relation_test_v9_balanced.json'
    print(f"\n💾 保存v9测试集: {output_path}")
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(v9_data, f, indent=2, ensure_ascii=False)
    
    import os
    file_size = os.path.getsize(output_path) / 1024
    print(f"✅ 已保存，文件大小: {file_size:.2f} KB")
    
    # 验证格式
    print(f"\n🔍 验证测试集...")
    for i, item in enumerate(v9_data):
        if 'instruction' not in item or 'output' not in item:
            raise ValueError(f"❌ 样本{i}格式错误")
        
        # 验证包含v9提示词的关键内容
        if '<|im_start|>system' not in item['instruction']:
            raise ValueError(f"❌ 样本{i}缺少system标签")
        
        if 'brief thinking' not in item['instruction']:
            raise ValueError(f"❌ 样本{i}缺少v9特征")
    
    print(f"✅ 格式验证通过")
    
    # 显示样本预览
    print(f"\n📋 样本预览（前2个instruction片段）:")
    for i in range(min(2, len(v9_data))):
        instruction = v9_data[i]['instruction']
        # 显示前200字符和后100字符
        if len(instruction) > 300:
            preview = instruction[:200] + "\n...[省略]...\n" + instruction[-100:]
        else:
            preview = instruction
        print(f"\n样本{i+1}:")
        print(f"  标签: {json.loads(v9_data[i]['output'])['relationship_type']}")
        print(f"  长度: {len(instruction)}字符")
        print(f"  预览: {preview[:300]}...")
    
    print("\n" + "="*80)
    print("✅ v9平衡测试集生成完成！")
    print("="*80)
    
    print(f"\n🎯 测试集信息:")
    print(f"   - 路径: {output_path}")
    print(f"   - 样本数: {len(v9_data)}")
    print(f"   - 分布: INSPIRED {label_dist['INSPIRED']}, RELATED {label_dist['RELATED']}, NONE {label_dist['NONE']}")
    print(f"   - 提示词版本: v9")
    print(f"   - 提示词特点: 更详细的类别定义，更严格的输出控制")
    
    return output_path


if __name__ == "__main__":
    try:
        output_path = generate_v9_balanced_test()
        print(f"\n✅ 成功！路径: {output_path}")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
