#!/usr/bin/env python3
"""
论文关系分类数据准备脚本
用于将人工标注数据转换为Unsloth微调格式
"""

import json
import re
import os
from pathlib import Path
from typing import Dict, List, Tuple
from collections import Counter


# ==================== 配置参数 ====================
DATA_DIR = Path('/path/to/data/data')
OUTPUT_DIR = DATA_DIR / 'datasets'
REPORT_DIR = DATA_DIR / 'processed'

# 输入文件
PROMPT_FILE = DATA_DIR / 'prompt.txt'
ANNOTATOR_A_TRAIN = DATA_DIR / '博士生A' / '独立校验数据_20251020_142018.json'
ANNOTATOR_B_TRAIN = DATA_DIR / '博士生B' / '独立校验数据_20251020_142018.json'
ANNOTATOR_C_TRAIN = DATA_DIR / '博士生C' / '独立校验数据_20251020_142018.json'
ANNOTATOR_A_TEST = DATA_DIR / '博士生A' / '共同校验数据_20251020_142018.json'

# 输出文件
TRAIN_OUTPUT = OUTPUT_DIR / 'paper_relation_train.json'
TEST_OUTPUT = OUTPUT_DIR / 'paper_relation_test.json'
REPORT_OUTPUT = REPORT_DIR / 'data_preparation_report.json'

# 确保输出目录存在
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==================== 阶段B: 提示词模板处理 ====================

def prepare_instruction() -> str:
    """
    从prompt.txt读取并处理instruction模板
    移除占位符，改为通用描述
    
    Returns:
        处理后的instruction字符串（所有样本共用）
    """
    print("\n=== 阶段B: 提示词模板处理 ===")
    print(f"读取prompt文件: {PROMPT_FILE}")
    
    with open(PROMPT_FILE, 'r', encoding='utf-8') as f:
        prompt_template = f.read()
    
    print(f"原始prompt长度: {len(prompt_template)} 字符")
    
    # 替换[Analysis Targets]部分为通用描述
    # 找到[Analysis Targets]到[Analytical Framework]之间的内容
    import re
    
    # 使用正则表达式匹配整个[Analysis Targets]部分
    pattern = r'\[Analysis Targets\].*?\n\n(?=\[Analytical Framework)'
    
    new_targets = """[Analysis Targets]

You will analyze the relationship between Paper A (Problem Paper) and Paper B (Solution Paper) provided in the input.

"""
    
    instruction = re.sub(pattern, new_targets, prompt_template, flags=re.DOTALL)
    
    print(f"处理后instruction长度: {len(instruction)} 字符")
    print(f"移除了占位符: {{paper_content}}, {{solution_text}}")
    
    # 验证instruction不包含占位符
    if '{paper_content}' in instruction or '{solution_text}' in instruction:
        raise ValueError("Instruction中仍包含占位符，处理失败！")
    
    print("✅ Instruction处理完成")
    return instruction


def organize_input_data(sample: Dict) -> str:
    """
    组织Paper A和Paper B的input数据
    
    Args:
        sample: 原始样本数据字典
        
    Returns:
        格式化的input字符串
    """
    input_text = f"""Paper A (Problem Paper):
Paper A ID: {sample['paper_a_id']}
Abstract: {sample['paper_a_abstract']}
Core Problem: {sample['paper_a_core_problem']}

Paper B (Solution Paper):
Paper B ID: {sample['paper_b_id']}
Solution: {sample['solution_text']}"""
    
    return input_text


def check_chinese(text: str) -> List[str]:
    """
    检查文本中是否包含中文字符
    
    Args:
        text: 待检查的文本
        
    Returns:
        找到的中文字符列表
    """
    return re.findall(r'[\u4e00-\u9fff]+', text)


def remove_chinese_from_sample(sample: Dict) -> Tuple[Dict, List[str]]:
    """
    移除样本中的中文字符
    
    Args:
        sample: 原始样本
        
    Returns:
        (处理后的样本, 发现的中文列表)
    """
    chinese_found = []
    sample_copy = sample.copy()
    
    # 检查并处理solution_text中的中文
    if 'solution_text' in sample_copy:
        chinese = check_chinese(sample_copy['solution_text'])
        if chinese:
            chinese_found.extend(chinese)
            # 根据实际情况替换
            # 博士生B_PRECISE_038: 中文示例保持原样（是论文中的示例）
            # 博士生C_PRECISE_094: "不合格" → "invalid"
            if '不合格' in sample_copy['solution_text']:
                sample_copy['solution_text'] = sample_copy['solution_text'].replace('不合格', 'invalid')
                print(f"  替换 '{sample['sample_id']}' 中的 '不合格' → 'invalid'")
    
    return sample_copy, chinese_found


def verify_instruction_and_format(instruction: str, sample_input: str, sample_output: str) -> bool:
    """
    验证instruction和input格式的正确性
    
    Args:
        instruction: instruction字符串
        sample_input: 样本input
        sample_output: 样本output
        
    Returns:
        验证是否通过
    """
    print("\n=== 格式验证 ===")
    
    # 验证instruction
    checks = []
    
    # 1. instruction不应包含占位符
    has_placeholder = ('{paper_content}' in instruction or '{solution_text}' in instruction)
    checks.append(('Instruction无占位符', not has_placeholder))
    
    # 2. instruction应包含关键部分
    has_framework = '[Analytical Framework' in instruction
    checks.append(('包含分析框架', has_framework))
    
    has_relationship_types = 'INSPIRED' in instruction and 'RELATED' in instruction and 'NONE' in instruction
    checks.append(('包含关系类型定义', has_relationship_types))
    
    has_output_format = 'Output Requirements' in instruction or '## Output Requirements' in instruction
    checks.append(('包含输出要求', has_output_format))
    
    # 3. input应包含Paper A和Paper B
    has_paper_a = 'Paper A' in sample_input and 'Paper A ID:' in sample_input
    checks.append(('Input包含Paper A', has_paper_a))
    
    has_paper_b = 'Paper B' in sample_input and 'Paper B ID:' in sample_input
    checks.append(('Input包含Paper B', has_paper_b))
    
    # 4. output应是有效的JSON格式
    try:
        output_json = json.loads(sample_output)
        has_relationship_type = 'relationship_type' in output_json
        has_reasoning = 'reasoning' in output_json
        checks.append(('Output是有效JSON', True))
        checks.append(('Output包含relationship_type', has_relationship_type))
        checks.append(('Output包含reasoning', has_reasoning))
    except json.JSONDecodeError:
        checks.append(('Output是有效JSON', False))
    
    # 打印验证结果
    all_passed = True
    for check_name, passed in checks:
        status = '✅' if passed else '❌'
        print(f"{status} {check_name}")
        if not passed:
            all_passed = False
    
    return all_passed


def test_data_format():
    """
    测试阶段B的所有功能
    """
    print("\n=== 阶段B测试 ===")
    
    # 1. 准备instruction
    instruction = prepare_instruction()
    
    # 2. 读取一个样本进行测试
    with open(ANNOTATOR_A_TRAIN, 'r', encoding='utf-8') as f:
        data = json.load(f)
        test_sample = data['samples'][0]
    
    print(f"\n测试样本: {test_sample['sample_id']}")
    
    # 3. 组织input数据
    sample_input = organize_input_data(test_sample)
    print(f"\nInput数据长度: {len(sample_input)} 字符")
    print(f"Input数据预览 (前200字符):\n{sample_input[:200]}...")
    
    # 4. 生成output
    sample_output = json.dumps({
        "relationship_type": test_sample['llm_classification'],
        "reasoning": ""
    }, ensure_ascii=True)
    print(f"\nOutput格式:\n{sample_output}")
    
    # 5. 验证格式
    is_valid = verify_instruction_and_format(instruction, sample_input, sample_output)
    
    if is_valid:
        print("\n✅ 阶段B所有测试通过！")
    else:
        print("\n❌ 阶段B测试失败，请检查上述问题")
        raise ValueError("格式验证失败")
    
    # 6. 输出完整样本示例
    print("\n=== 完整样本示例 ===")
    complete_sample = {
        "instruction": instruction,
        "input": sample_input,
        "output": sample_output
    }
    print(json.dumps(complete_sample, indent=2, ensure_ascii=False)[:500] + "...")
    
    return instruction


# ==================== 阶段C: 训练数据生成 ====================

def load_annotation_data(file_path: Path) -> List[Dict]:
    """
    加载标注数据文件
    
    Args:
        file_path: 数据文件路径
        
    Returns:
        样本列表
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data['samples']


def generate_training_data(instruction: str) -> Tuple[List[Dict], Dict]:
    """
    生成训练数据集（1500条）
    
    Args:
        instruction: 固定的instruction字符串
        
    Returns:
        (训练数据列表, 统计信息字典)
    """
    print("\n=== 阶段C: 训练数据生成 ===")
    
    # 1. 加载三个博士生的独立校验数据
    print("加载标注数据...")
    samples_a = load_annotation_data(ANNOTATOR_A_TRAIN)
    samples_b = load_annotation_data(ANNOTATOR_B_TRAIN)
    samples_c = load_annotation_data(ANNOTATOR_C_TRAIN)
    
    print(f"  博士生A: {len(samples_a)} 条")
    print(f"  博士生B: {len(samples_b)} 条")
    print(f"  博士生C: {len(samples_c)} 条")
    
    # 2. 合并所有训练数据
    all_samples = samples_a + samples_b + samples_c
    print(f"  总计: {len(all_samples)} 条")
    
    # 3. 处理每条样本
    training_data = []
    stats = {
        'total': len(all_samples),
        'chinese_found': [],
        'chinese_replaced': [],
        'label_distribution': Counter(),
        'invalid_labels': []
    }
    
    print("\n处理训练样本...")
    for i, sample in enumerate(all_samples):
        # 检查并处理中文
        processed_sample, chinese = remove_chinese_from_sample(sample)
        if chinese:
            stats['chinese_found'].append((sample['sample_id'], chinese))
            if '不合格' in str(chinese):
                stats['chinese_replaced'].append(sample['sample_id'])
        
        # 验证标签
        label = processed_sample['llm_classification']
        if label not in ['INSPIRED', 'RELATED', 'NONE']:
            stats['invalid_labels'].append((sample['sample_id'], label))
            continue
        
        stats['label_distribution'][label] += 1
        
        # 组织input数据
        input_data = organize_input_data(processed_sample)
        
        # 生成output
        output_data = json.dumps({
            "relationship_type": label,
            "reasoning": ""
        }, ensure_ascii=True)
        
        # 构建完整训练样本
        training_sample = {
            "instruction": instruction,
            "input": input_data,
            "output": output_data
        }
        
        training_data.append(training_sample)
        
        # 进度显示
        if (i + 1) % 500 == 0:
            print(f"  已处理 {i + 1}/{len(all_samples)} 条")
    
    print(f"\n✅ 训练数据生成完成: {len(training_data)} 条")
    
    # 4. 中文检查报告
    if stats['chinese_found']:
        print(f"\n⚠️  发现 {len(stats['chinese_found'])} 条样本包含中文:")
        for sid, chinese in stats['chinese_found'][:5]:
            print(f"  - {sid}: {chinese}")
        if len(stats['chinese_found']) > 5:
            print(f"  ... 还有 {len(stats['chinese_found']) - 5} 条")
        
        if stats['chinese_replaced']:
            print(f"\n✅ 已自动替换 {len(stats['chinese_replaced'])} 处中文")
    else:
        print("\n✅ 无中文字符")
    
    # 5. 标签分布
    print(f"\n标签分布:")
    for label, count in stats['label_distribution'].items():
        print(f"  {label}: {count} ({count/len(training_data)*100:.1f}%)")
    
    return training_data, stats


# ==================== 阶段D: 测试数据生成 ====================

def generate_test_data(instruction: str) -> Tuple[List[Dict], Dict]:
    """
    生成测试数据集（50条）
    
    Args:
        instruction: 固定的instruction字符串
        
    Returns:
        (测试数据列表, 统计信息字典)
    """
    print("\n=== 阶段D: 测试数据生成 ===")
    
    # 1. 加载共同校验数据
    print("加载共同校验数据...")
    samples = load_annotation_data(ANNOTATOR_A_TEST)
    print(f"  共同校验数据: {len(samples)} 条")
    
    # 2. 处理每条样本
    test_data = []
    stats = {
        'total': len(samples),
        'chinese_found': [],
        'label_distribution': Counter(),
        'invalid_labels': []
    }
    
    print("\n处理测试样本...")
    for sample in samples:
        # 检查中文
        processed_sample, chinese = remove_chinese_from_sample(sample)
        if chinese:
            stats['chinese_found'].append((sample['sample_id'], chinese))
        
        # 验证标签
        label = processed_sample['llm_classification']
        if label not in ['INSPIRED', 'RELATED', 'NONE']:
            stats['invalid_labels'].append((sample['sample_id'], label))
            continue
        
        stats['label_distribution'][label] += 1
        
        # 组织input数据
        input_data = organize_input_data(processed_sample)
        
        # 生成output
        output_data = json.dumps({
            "relationship_type": label,
            "reasoning": ""
        }, ensure_ascii=True)
        
        # 构建完整测试样本
        test_sample = {
            "instruction": instruction,
            "input": input_data,
            "output": output_data
        }
        
        test_data.append(test_sample)
    
    print(f"\n✅ 测试数据生成完成: {len(test_data)} 条")
    
    # 中文检查
    if stats['chinese_found']:
        print(f"\n⚠️  发现 {len(stats['chinese_found'])} 条样本包含中文")
    else:
        print("\n✅ 无中文字符")
    
    # 标签分布
    print(f"\n标签分布:")
    for label, count in stats['label_distribution'].items():
        print(f"  {label}: {count} ({count/len(test_data)*100:.1f}%)")
    
    return test_data, stats


# ==================== 阶段E: 数据验证与统计 ====================

def validate_and_report(train_data: List[Dict], test_data: List[Dict], 
                       train_stats: Dict, test_stats: Dict) -> Dict:
    """
    验证数据并生成报告
    
    Args:
        train_data: 训练数据
        test_data: 测试数据
        train_stats: 训练数据统计
        test_stats: 测试数据统计
        
    Returns:
        完整报告字典
    """
    print("\n=== 阶段E: 数据验证与统计 ===")
    
    # 1. 验证sample_id无重叠（通过检查input中的ID）
    print("\n检查训练集和测试集重叠...")
    train_ids = set()
    test_ids = set()
    
    for sample in train_data:
        # 从input中提取paper IDs
        input_text = sample['input']
        train_ids.add(input_text)  # 使用完整input作为唯一标识
    
    for sample in test_data:
        input_text = sample['input']
        test_ids.add(input_text)
    
    overlap = len(train_ids & test_ids)
    if overlap > 0:
        print(f"❌ 发现 {overlap} 个重叠样本")
    else:
        print(f"✅ 训练集和测试集无重叠")
    
    # 2. 验证数据格式
    print("\n验证数据格式...")
    format_valid = True
    for i, sample in enumerate(train_data[:10]):  # 抽样检查
        if not all(k in sample for k in ['instruction', 'input', 'output']):
            print(f"❌ 训练样本 {i} 格式错误")
            format_valid = False
            break
    
    if format_valid:
        print("✅ 数据格式符合要求")
    
    # 3. 生成报告
    report = {
        'timestamp': str(Path(TRAIN_OUTPUT).stat().st_mtime if TRAIN_OUTPUT.exists() else 'N/A'),
        'data_sources': {
            'training': {
                'annotator_A': str(ANNOTATOR_A_TRAIN),
                'annotator_B': str(ANNOTATOR_B_TRAIN),
                'annotator_C': str(ANNOTATOR_C_TRAIN),
            },
            'test': {
                'annotator_A_common': str(ANNOTATOR_A_TEST)
            }
        },
        'statistics': {
            'training': {
                'total_samples': len(train_data),
                'label_distribution': dict(train_stats['label_distribution']),
                'chinese_found': len(train_stats['chinese_found']),
                'chinese_replaced': len(train_stats['chinese_replaced']),
                'invalid_labels': len(train_stats['invalid_labels'])
            },
            'test': {
                'total_samples': len(test_data),
                'label_distribution': dict(test_stats['label_distribution']),
                'chinese_found': len(test_stats['chinese_found']),
                'invalid_labels': len(test_stats['invalid_labels'])
            }
        },
        'validation': {
            'no_overlap': overlap == 0,
            'format_valid': format_valid
        },
        'output_files': {
            'training': str(TRAIN_OUTPUT),
            'test': str(TEST_OUTPUT),
            'report': str(REPORT_OUTPUT)
        }
    }
    
    # 4. 打印摘要
    print("\n" + "="*60)
    print("数据准备摘要")
    print("="*60)
    print(f"训练集: {len(train_data)} 条")
    print(f"  INSPIRED: {train_stats['label_distribution']['INSPIRED']}")
    print(f"  RELATED: {train_stats['label_distribution']['RELATED']}")
    print(f"  NONE: {train_stats['label_distribution']['NONE']}")
    print(f"\n测试集: {len(test_data)} 条")
    print(f"  INSPIRED: {test_stats['label_distribution']['INSPIRED']}")
    print(f"  RELATED: {test_stats['label_distribution']['RELATED']}")
    print(f"  NONE: {test_stats['label_distribution']['NONE']}")
    print(f"\n输出文件:")
    print(f"  {TRAIN_OUTPUT}")
    print(f"  {TEST_OUTPUT}")
    print(f"  {REPORT_OUTPUT}")
    
    return report


# ==================== 主函数 ====================

if __name__ == '__main__':
    print("="*60)
    print("论文关系分类数据准备 - 完整流程")
    print("="*60)
    
    try:
        # 阶段B: 提示词模板处理
        instruction = test_data_format()
        
        # 阶段C: 训练数据生成
        train_data, train_stats = generate_training_data(instruction)
        
        # 阶段D: 测试数据生成
        test_data, test_stats = generate_test_data(instruction)
        
        # 阶段E: 数据验证与统计
        report = validate_and_report(train_data, test_data, train_stats, test_stats)
        
        # 保存数据
        print("\n保存数据文件...")
        with open(TRAIN_OUTPUT, 'w', encoding='utf-8') as f:
            json.dump(train_data, f, ensure_ascii=False, indent=2)
        print(f"✅ 训练数据已保存: {TRAIN_OUTPUT}")
        
        with open(TEST_OUTPUT, 'w', encoding='utf-8') as f:
            json.dump(test_data, f, ensure_ascii=False, indent=2)
        print(f"✅ 测试数据已保存: {TEST_OUTPUT}")
        
        with open(REPORT_OUTPUT, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"✅ 报告已保存: {REPORT_OUTPUT}")
        
        print("\n" + "="*60)
        print("✅ 所有阶段完成！数据准备工作已完成")
        print("="*60)
        
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
