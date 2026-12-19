#!/usr/bin/env python3
"""
阶段3.11: 修正和增强版质量检测
修正路径错误，添加第4轮重试，增强检测规则
"""

import json
import re
from pathlib import Path
from typing import Dict, List


def load_all_success_samples():
    """加载所有成功样本 - 修正版"""
    print("="*80)
    print("📂 加载所有成功样本（修正路径）")
    print("="*80)
    
    all_samples = []
    
    # 1. 原始1-4号数据集
    for dataset_id in ['01', '02', '03', '04']:
        result_file = f'/path/to/data/data/reasoning_project/inference_results_v3_dataset_{dataset_id}/reasoning_results_full.json'
        print(f"\n加载数据集{dataset_id}...")
        with open(result_file, 'r', encoding='utf-8') as f:
            samples = json.load(f)
        print(f"  样本数: {len(samples)}")
        all_samples.extend(samples)
    
    # 2. 第一次重试成功样本（修正路径）
    retry1_file = '/path/to/data/data/reasoning_project/inference_results_v3_final_retry/reasoning_results_full.json'
    print(f"\n加载第一次重试成功样本...")
    with open(retry1_file, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    print(f"  样本数: {len(samples)}")
    all_samples.extend(samples)
    
    # 3. 第二次重试成功样本（修正路径）
    retry2_file = '/path/to/data/data/reasoning_project/inference_results_v3_final_retry_2nd/reasoning_results_full.json'
    print(f"\n加载第二次重试成功样本...")
    with open(retry2_file, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    print(f"  样本数: {len(samples)}")
    all_samples.extend(samples)
    
    # 4. 第三次重试成功样本（修正路径）
    retry3_file = '/path/to/data/data/reasoning_project/inference_results_v3_final_retry_3rd/reasoning_results_full.json'
    print(f"\n加载第三次重试成功样本...")
    with open(retry3_file, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    print(f"  样本数: {len(samples)}")
    all_samples.extend(samples)
    
    # 5. 第四次重试成功样本（新增）
    retry4_file = '/path/to/data/data/reasoning_project/inference_results_v3_final_retry_4th/reasoning_results_full.json'
    print(f"\n加载第四次重试成功样本...")
    with open(retry4_file, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    print(f"  样本数: {len(samples)}")
    all_samples.extend(samples)
    
    print(f"\n✅ 总共加载 {len(all_samples)} 个成功样本")
    return all_samples


def validate_samples_enhanced(samples: List[Dict]) -> Dict:
    """验证样本质量 - 增强版"""
    print("\n" + "="*80)
    print("🔍 验证样本质量（增强检测规则）")
    print("="*80)
    
    issues = {
        'empty_reasoning': [],           # 空reasoning
        'too_short': [],                  # 过短（<30字符）
        'too_long': [],                   # 超长（>650字符）
        'word_truncated': [],             # 单词截断
        'missing_beginning': [],          # 开头缺失
        'meta_instructions': [],          # 包含元指令
        'repeated_patterns': [],          # 重复模式
        'format_residuals': [],           # 格式残留
        'missing_keywords': [],           # 缺少关键词
        'mixed_language': [],             # 语言混杂
    }
    
    # 定义检测规则
    
    # 1. 元指令模式
    meta_instruction_patterns = [
        r'must strictly adhere to',
        r'no extra explanation(?:s)? (?:is |are )?allowed',
        r'answer area',
        r'format must be',
        r'output format',
        r'the sentence must strictly',
        r'strictly follow the',
        r'no additional explanations? (?:is |are )?allowed',
        r'requirements and',
        r'input-output format must',
        r'without additional explanations',
    ]
    
    # 2. 重复模式
    repeat_patterns = [
        r'The answer is: The answer is: The answer is:',
        r'The sentence is: The sentence is: The sentence is:',
        r'(.{30,}?)\s*\1\s*\1',  # 任何30字符以上的内容重复3次
    ]
    
    # 3. 单词截断模式
    truncation_patterns = [
        r'cross-ling$',
        r'evalu$',
        r'addres$',
        r'demonstrat$',
        r'transferab$',
        r'capabilit$',
        r'multilingu$',
        r'\b\w{1,3}-$',
    ]
    
    # 4. 格式残留模式
    format_residual_patterns = [
        r'\{.*"reasoning".*\}',  # JSON残留
        r'```',  # Markdown代码块
        r'\*\*Output\*\*',  # Markdown加粗
        r'Output:',  # 输出标记
        r'\*\*Paper [AB]\*\*',  # Markdown加粗论文名
    ]
    
    # 5. 关键词要求
    required_keywords_paper = ['Paper B', 'Paper A']
    required_keywords_action = ['inspire', 'address', 'solve', 'improve', 'enhance', 
                                 'provide', 'can', 'method', 'approach', 'technique']
    
    print(f"\n正在验证 {len(samples)} 个样本...")
    
    for idx, sample in enumerate(samples, 1):
        if idx % 50000 == 0:
            print(f"  已验证: {idx}/{len(samples)} ({idx/len(samples)*100:.1f}%)")
        
        reasoning = sample.get('reasoning', '')
        global_index = sample.get('global_index', -1)
        
        # 构建样本信息
        sample_info = {
            'global_index': global_index,
            'reasoning': reasoning,
            'raw_output': sample.get('raw_output', ''),
            'instruction': sample.get('instruction', ''),
            'question_paper_id': sample.get('question_paper_id', ''),
            'solution_id': sample.get('solution_id', ''),
        }
        
        # 1. 检测空reasoning
        if not reasoning or reasoning.strip() == '':
            issues['empty_reasoning'].append(sample_info)
            continue
        
        # 2. 检测过短（调整为30字符）
        if len(reasoning) < 30:
            sample_info['length'] = len(reasoning)
            issues['too_short'].append(sample_info.copy())
        
        # 3. 检测超长（调整为650字符）
        if len(reasoning) > 650:
            sample_info['length'] = len(reasoning)
            issues['too_long'].append(sample_info.copy())
        
        # 4. 检测开头缺失（新增）
        if reasoning and reasoning[0].islower():
            issues['missing_beginning'].append(sample_info.copy())
        
        # 5. 检测语言混杂（新增）
        if re.search(r'[\u4e00-\u9fff]', reasoning):
            issues['mixed_language'].append(sample_info.copy())
        
        # 6. 检测元指令
        for pattern in meta_instruction_patterns:
            if re.search(pattern, reasoning, re.IGNORECASE):
                sample_info['pattern'] = pattern
                issues['meta_instructions'].append(sample_info.copy())
                break
        
        # 7. 检测重复模式
        for pattern in repeat_patterns:
            if re.search(pattern, reasoning):
                sample_info['pattern'] = pattern
                issues['repeated_patterns'].append(sample_info.copy())
                break
        
        # 8. 检测单词截断
        for pattern in truncation_patterns:
            if re.search(pattern, reasoning):
                sample_info['pattern'] = pattern
                issues['word_truncated'].append(sample_info.copy())
                break
        
        # 9. 检测格式残留（新增）
        for pattern in format_residual_patterns:
            if re.search(pattern, reasoning):
                sample_info['pattern'] = pattern
                issues['format_residuals'].append(sample_info.copy())
                break
        
        # 10. 检测关键词缺失（新增）
        has_paper = any(kw in reasoning for kw in required_keywords_paper)
        has_action = any(kw in reasoning for kw in required_keywords_action)
        if not (has_paper and has_action):
            sample_info['missing_paper'] = not has_paper
            sample_info['missing_action'] = not has_action
            issues['missing_keywords'].append(sample_info.copy())
    
    print(f"✅ 验证完成")
    return issues


def collect_all_bad_samples(issues: Dict) -> List[Dict]:
    """收集所有需要处理的样本（去重）"""
    print("\n" + "="*80)
    print("📦 收集所有问题样本（去重）")
    print("="*80)
    
    all_bad_samples = []
    seen_indices = set()
    
    for issue_type, samples in issues.items():
        print(f"\n{issue_type}: {len(samples)} 个")
        for sample in samples:
            global_index = sample['global_index']
            if global_index not in seen_indices:
                all_bad_samples.append(sample)
                seen_indices.add(global_index)
    
    print(f"\n✅ 去重后总计: {len(all_bad_samples)} 个问题样本")
    return all_bad_samples


def save_issues(issues: Dict, all_bad_samples: List[Dict]):
    """保存问题样本"""
    print("\n" + "="*80)
    print("💾 保存问题样本")
    print("="*80)
    
    output_dir = Path('/path/to/data/data/reasoning_project/validation_issues_final')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存各类问题
    for issue_type, samples in issues.items():
        if samples:
            output_file = output_dir / f'{issue_type}.json'
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(samples, f, ensure_ascii=False, indent=2)
            print(f"✅ {issue_type}: {len(samples)} 个 → {output_file.name}")
    
    # 保存汇总
    summary = {
        issue_type: len(samples) 
        for issue_type, samples in issues.items()
    }
    summary['total_unique_bad_samples'] = len(all_bad_samples)
    
    summary_file = output_dir / 'summary.json'
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    # 保存所有问题样本（去重后）
    bad_samples_file = output_dir / 'all_bad_samples.json'
    with open(bad_samples_file, 'w', encoding='utf-8') as f:
        json.dump(all_bad_samples, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ 汇总已保存: {summary_file.name}")
    print(f"✅ 所有问题样本已保存: {bad_samples_file.name} ({len(all_bad_samples)}个)")


def print_summary(issues: Dict, total_samples: int, all_bad_samples: List[Dict]):
    """打印摘要"""
    print("\n" + "="*80)
    print("📊 验证结果摘要")
    print("="*80)
    
    print(f"\n总成功样本数: {total_samples}")
    print(f"\n问题类型统计:")
    
    for issue_type, samples in issues.items():
        count = len(samples)
        if count > 0:
            print(f"  ⚠️  {issue_type}: {count} 个 ({count/total_samples*100:.4f}%)")
        else:
            print(f"  ✅ {issue_type}: 0 个")
    
    print(f"\n去重后问题样本总数: {len(all_bad_samples)} ({len(all_bad_samples)/total_samples*100:.4f}%)")
    
    # 质量评级
    problem_rate = len(all_bad_samples) / total_samples * 100
    if problem_rate < 0.05:
        grade = "✅ 优秀"
    elif problem_rate < 0.1:
        grade = "✅ 良好"
    elif problem_rate < 0.5:
        grade = "⚠️ 需改进"
    else:
        grade = "❌ 不合格"
    
    print(f"\n质量评级: {grade} (问题率: {problem_rate:.4f}%)")
    
    # 显示每种问题的示例
    if any(len(samples) > 0 for samples in issues.values()):
        print("\n" + "="*80)
        print("问题样本示例（每类显示首个）")
        print("="*80)
        
        for issue_type, samples in issues.items():
            if samples:
                print(f"\n### {issue_type} (共{len(samples)}个)")
                sample = samples[0]
                print(f"  global_index: {sample['global_index']}")
                print(f"  reasoning: {sample['reasoning'][:150]}...")
                if 'length' in sample:
                    print(f"  length: {sample['length']}")
                if 'pattern' in sample:
                    print(f"  matched_pattern: {sample['pattern']}")
                if 'missing_paper' in sample:
                    print(f"  missing_paper: {sample['missing_paper']}")
                if 'missing_action' in sample:
                    print(f"  missing_action: {sample['missing_action']}")


def main():
    """主函数"""
    print("\n" + "="*80)
    print("🚀 阶段3.11: 修正和增强版质量检测")
    print("="*80)
    
    # 1. 加载所有成功样本（修正路径+第4轮）
    all_samples = load_all_success_samples()
    
    # 2. 验证样本质量（增强规则）
    issues = validate_samples_enhanced(all_samples)
    
    # 3. 收集所有问题样本（去重）
    all_bad_samples = collect_all_bad_samples(issues)
    
    # 4. 保存问题样本
    save_issues(issues, all_bad_samples)
    
    # 5. 打印摘要
    print_summary(issues, len(all_samples), all_bad_samples)
    
    print("\n" + "="*80)
    print("✅ 检测完成")
    print("="*80)
    print(f"\n✅ 优质样本: {len(all_samples) - len(all_bad_samples)} 个 ({(len(all_samples) - len(all_bad_samples))/len(all_samples)*100:.4f}%)")
    print(f"⚠️  问题样本: {len(all_bad_samples)} 个 ({len(all_bad_samples)/len(all_samples)*100:.4f}%)")
    print(f"\n问题样本已保存到: /path/to/data/data/reasoning_project/validation_issues_final/")
    print("="*80)


if __name__ == "__main__":
    main()
