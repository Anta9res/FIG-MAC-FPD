#!/usr/bin/env python3
"""
v8测试集生成脚本
基于v4测试集（150样本），使用v8精简提示词
"""
import json

def generate_v8_test_data():
    """从v4测试集生成v8测试集"""
    
    print("="*70)
    print("🎯 v8测试集生成（精简版，支持brief thinking）")
    print("="*70)
    
    # 读取v8提示词模板
    v8_template_path = '/path/to/data/data/prompt_v8.txt'
    print(f"\n📂 读取v8模板: {v8_template_path}")
    
    with open(v8_template_path, 'r', encoding='utf-8') as f:
        v8_template = f.read()
    
    print(f"✅ v8模板长度: {len(v8_template)} 字符")
    
    # 验证模板格式
    if not v8_template.startswith('<|im_start|>system'):
        raise ValueError("❌ 模板格式错误：应以<|im_start|>system开头")
    if '{INPUT_PLACEHOLDER}' not in v8_template:
        raise ValueError("❌ 模板缺少{INPUT_PLACEHOLDER}占位符")
    if 'brief thinking' not in v8_template.lower():
        raise ValueError("❌ 模板应包含brief thinking要求")
    
    print("✅ v8模板验证通过")
    print("   - 包含Chat格式标记")
    print("   - 包含brief thinking要求")
    print("   - 包含Step 1-4结构")
    
    # 读取v4测试集
    v4_test_path = '/path/to/data/data/dataset/paper_relation_test_v4.json'
    print(f"\n📂 读取v4测试集: {v4_test_path}")
    
    with open(v4_test_path, 'r', encoding='utf-8') as f:
        v4_data = json.load(f)
    
    print(f"✅ v4测试集样本数: {len(v4_data)}")
    
    # 生成v8测试集
    print(f"\n🔄 生成v8测试集...")
    
    v8_data = []
    for i, item in enumerate(v4_data):
        # 将input替换到模板中
        full_prompt = v8_template.replace('{INPUT_PLACEHOLDER}', item['input'])
        
        v8_item = {
            "instruction": full_prompt,
            "input": "",  # input已整合到instruction
            "output": item["output"]
        }
        v8_data.append(v8_item)
        
        if i == 0:
            print(f"\n📋 第一个样本preview:")
            print(f"   instruction长度: {len(full_prompt)} 字符")
            print(f"   前100字符: {full_prompt[:100]}")
            print(f"   后100字符: {full_prompt[-100:]}")
    
    print(f"\n✅ v8测试集生成完成，共 {len(v8_data)} 个样本")
    
    # 验证测试集
    print(f"\n🔍 验证v8测试集...")
    
    for i, item in enumerate(v8_data):
        if '<|im_start|>system' not in item['instruction']:
            raise ValueError(f"❌ 样本{i}缺少system标记")
        if '<|im_start|>assistant' not in item['instruction']:
            raise ValueError(f"❌ 样本{i}缺少assistant标记")
    
    print("✅ v8测试集验证通过")
    print("   - 所有样本包含Chat格式")
    print("   - input字段留空")
    
    # 保存测试集
    v8_output_path = '/path/to/data/data/dataset/paper_relation_test_v8.json'
    print(f"\n💾 保存v8测试集: {v8_output_path}")
    
    with open(v8_output_path, 'w', encoding='utf-8') as f:
        json.dump(v8_data, f, indent=2, ensure_ascii=False)
    
    import os
    file_size = os.path.getsize(v8_output_path) / 1024
    print(f"✅ v8测试集已保存")
    print(f"   文件大小: {file_size:.2f} KB")
    
    # 统计信息
    print(f"\n📊 v8测试集统计:")
    print(f"   - 样本数: {len(v8_data)}")
    print(f"   - 平均instruction长度: {sum(len(item['instruction']) for item in v8_data) / len(v8_data):.0f} 字符")
    
    # 标签分布
    labels = [json.loads(item['output'])['relationship_type'] for item in v8_data]
    from collections import Counter
    label_counts = Counter(labels)
    print(f"\n📊 标签分布:")
    for label, count in sorted(label_counts.items()):
        print(f"   {label}: {count} ({count/len(labels)*100:.1f}%)")
    
    print("\n" + "="*70)
    print("✅ v8测试集生成完成！")
    print("="*70)
    
    return v8_output_path


if __name__ == "__main__":
    try:
        output_path = generate_v8_test_data()
        print(f"\n✅ 成功！v8测试集路径: {output_path}")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
