#!/usr/bin/env python3
"""
阶段3.11: 优化后的质量检测（减少误报）
"""

import json
import re
from pathlib import Path
from typing import Dict, List


def load_all_success_samples():
    """加载所有成功样本"""
    print("="*80)
    print("📂 加载所有成功样本")
    print("="*80)
    
    all_samples = []
    
    # 原始数据集
    for dataset_id in ['01', '02', '03', '04']:
        result_file = f'/path/to/data/data/reasoning_project/inference_results_v3_dataset_{dataset_id}/reasoning_results_full.json'
        with open(result_file, 'r', encoding='utf-8') as f:
            samples = json.load(f)
        all_samples.extend(samples)
    
    # 重试数据
    retry_files = [
        '/path/to/data/data/reasoning_project/inference_results_v3_final_retry/reasoning_results_full.json',
        '/path/to/data/data/reasoning_project/inference_results_v3_final_retry_2nd/reasoning_results_full.json',
        '/path/to/data/data/reasoning_project/inference_results_v3_final_retry_3rd/reasoning_results_full.json',
        '/path/to/data/data/reasoning_project/inference_results_v3_final_retry_4th/reasoning_results_full.json',
    ]
    
    for retry_file in retry_files:
        with open(retry_file, 'r', encoding='utf-8') as f:
            samples = json.load(f)
        all_samples.extend(samples)
    
    print(f"✅ 总共加载 {len(all_samples)} 个成功样本")
    return all_samples


def validate_samples_optimized(samples: List[Dict]) -> Dict:
    """优化的验证规则（减少误报）"""
    print("\n" + "="*80)
    print("🔍 验证样本质量（优化规则，减少误报）")
    print("="*80)
    
    issues = {
        'empty_reasoning': [],           # 空reasoning
        'too_short': [],                  # 过短（<30字符）
        'too_long': [],                   # 超长（>650字符）
        'word_truncated': [],             # 单词截断
        'missing_beginning': [],          # 开头缺失（小写字母且非常用词）
        'meta_instructions_strict': [],   # 真正的元指令（严格检测）
        'repeated_patterns': [],          # 重复模式
        'format_residuals_strict': [],    # 真正的格式残留（严格检测）
        'mixed_language': [],             # 语言混杂（中文）
        'missing_paper_ref': [],          # 完全缺少论文引用
    }
    
    # 1. 严格的元指令模式（排除误报）
    strict_meta_patterns = [
        r'must strictly adhere to',
        r'no extra explanation(?:s)? (?:is |are )?allowed',
        r'answer area',
        r'the sentence must strictly',
        r'without additional explanations',
        r'^The input-output format must',  # 开头的格式要求
    ]
    
    # 2. 重复模式
    repeat_patterns = [
        r'The answer is: The answer is: The answer is:',
        r'The sentence is: The sentence is: The sentence is:',
        r'(.{40,}?)\s*\1\s*\1',  # 40字符以上的内容重复3次
    ]
    
    # 3. 严格的格式残留（排除误报）
    strict_format_patterns = [
        r'\{.*"reasoning".*\}',  # JSON格式
        r'```reasoning',  # Markdown代码块
        r'\*\*Output\*\*:',  # 输出标记
    ]
    
    # 4. 单词截断
    truncation_patterns = [
        r'\b\w+-$',  # 以连字符结尾
        r'[a-z]{1,3}$',  # 以1-3个小写字母结尾（可能截断）
    ]
    
    print(f"\n正在验证 {len(samples)} 个样本...")
    
    for idx, sample in enumerate(samples, 1):
        if idx % 50000 == 0:
            print(f"  已验证: {idx}/{len(samples)} ({idx/len(samples)*100:.1f}%)")
        
        reasoning = sample.get('reasoning', '')
        global_index = sample.get('global_index', -1)
        
        sample_info = {
            'global_index': global_index,
            'reasoning': reasoning,
            'raw_output': sample.get('raw_output', ''),
            'question_paper_id': sample.get('question_paper_id', ''),
            'solution_id': sample.get('solution_id', ''),
        }
        
        # 1. 空reasoning
        if not reasoning or reasoning.strip() == '':
            issues['empty_reasoning'].append(sample_info)
            continue
        
        # 2. 过短
        if len(reasoning) < 30:
            sample_info['length'] = len(reasoning)
            issues['too_short'].append(sample_info.copy())
        
        # 3. 超长
        if len(reasoning) > 650:
            sample_info['length'] = len(reasoning)
            issues['too_long'].append(sample_info.copy())
        
        # 4. 开头缺失（仅限小写字母且非常用词开头）
        if reasoning and reasoning[0].islower():
            # 排除常用的小写开头（如"the", "a", "an", "in"等）
            first_word = reasoning.split()[0] if reasoning.split() else ""
            common_lowercase_starts = ['the', 'a', 'an', 'in', 'on', 'at', 'by', 
                                       'to', 'for', 'of', 'with', 'from']
            if first_word.lower() not in common_lowercase_starts:
                issues['missing_beginning'].append(sample_info.copy())
        
        # 5. 中文字符
        if re.search(r'[\u4e00-\u9fff]', reasoning):
            issues['mixed_language'].append(sample_info.copy())
        
        # 6. 严格的元指令检测
        for pattern in strict_meta_patterns:
            if re.search(pattern, reasoning, re.IGNORECASE):
                sample_info['pattern'] = pattern
                issues['meta_instructions_strict'].append(sample_info.copy())
                break
        
        # 7. 重复模式
        for pattern in repeat_patterns:
            if re.search(pattern, reasoning):
                sample_info['pattern'] = pattern
                issues['repeated_patterns'].append(sample_info.copy())
                break
        
        # 8. 单词截断（仅检查明显截断）
        last_word = reasoning.split()[-1] if reasoning.split() else ""
        # 排除正常的短词结尾
        if len(last_word) <= 3 and not last_word.endswith(('.', ',', '!', '?', ':', ';')):
            # 检查是否是常见短词
            common_short_words = ['the', 'a', 'an', 'in', 'on', 'at', 'by', 
                                  'to', 'for', 'of', 'and', 'or', 'but', 'as',
                                  'is', 'are', 'was', 'be', 'it', 'its', 'can']
            if last_word.lower() not in common_short_words:
                for pattern in truncation_patterns:
                    if re.search(pattern, reasoning):
                        sample_info['pattern'] = pattern
                        issues['word_truncated'].append(sample_info.copy())
                        break
        
        # 9. 严格的格式残留
        for pattern in strict_format_patterns:
            if re.search(pattern, reasoning):
                sample_info['pattern'] = pattern
                issues['format_residuals_strict'].append(sample_info.copy())
                break
        
        # 10. 完全缺少论文引用（同时缺少Paper A和Paper B）
        has_paper_a = 'Paper A' in reasoning
        has_paper_b = 'Paper B' in reasoning
        if not (has_paper_a or has_paper_b):
            issues['missing_paper_ref'].append(sample_info.copy())
    
    print(f"✅ 验证完成")
    return issues


def collect_all_bad_samples(issues: Dict) -> List[Dict]:
    """收集所有问题样本（去重）"""
    all_bad_samples = []
    seen_indices = set()
    
    for issue_type, samples in issues.items():
        for sample in samples:
            global_index = sample['global_index']
            if global_index not in seen_indices:
                all_bad_samples.append(sample)
                seen_indices.add(global_index)
    
    return all_bad_samples


def save_issues(issues: Dict, all_bad_samples: List[Dict]):
    """保存问题样本"""
    output_dir = Path('/path/to/data/data/reasoning_project/validation_issues_optimized')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存各类问题
    for issue_type, samples in issues.items():
        if samples:
            output_file = output_dir / f'{issue_type}.json'
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(samples, f, ensure_ascii=False, indent=2)
    
    # 保存汇总
    summary = {
        issue_type: len(samples) 
        for issue_type, samples in issues.items()
    }
    summary['total_unique_bad_samples'] = len(all_bad_samples)
    
    summary_file = output_dir / 'summary.json'
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    # 保存所有问题样本
    bad_samples_file = output_dir / 'all_bad_samples.json'
    with open(bad_samples_file, 'w', encoding='utf-8') as f:
        json.dump(all_bad_samples, f, ensure_ascii=False, indent=2)


def print_summary(issues: Dict, total_samples: int, all_bad_samples: List[Dict]):
    """打印摘要"""
    print("\n" + "="*80)
    print("📊 优化后验证结果摘要")
    print("="*80)
    
    print(f"\n总成功样本数: {total_samples:,}")
    print(f"\n问题类型统计:")
    
    total_issues = 0
    for issue_type, samples in issues.items():
        count = len(samples)
        total_issues += count
        if count > 0:
            print(f"  ⚠️  {issue_type}: {count} 个 ({count/total_samples*100:.4f}%)")
        else:
            print(f"  ✅ {issue_type}: 0 个")
    
    print(f"\n去重后问题样本总数: {len(all_bad_samples):,} ({len(all_bad_samples)/total_samples*100:.4f}%)")
    print(f"优质样本数: {total_samples - len(all_bad_samples):,} ({(total_samples - len(all_bad_samples))/total_samples*100:.4f}%)")
    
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
    
    # 显示示例
    if any(len(samples) > 0 for samples in issues.values()):
        print("\n" + "="*80)
        print("问题样本示例（每类显示前2个）")
        print("="*80)
        
        for issue_type, samples in issues.items():
            if samples:
                print(f"\n### {issue_type} (共{len(samples)}个)")
                for i, sample in enumerate(samples[:2], 1):
                    print(f"\n  示例 {i}:")
                    print(f"    global_index: {sample['global_index']}")
                    print(f"    reasoning: {sample['reasoning'][:200]}...")
                    if 'length' in sample:
                        print(f"    length: {sample['length']}")
                    if 'pattern' in sample:
                        print(f"    matched_pattern: {sample['pattern']}")


def main():
    """主函数"""
    print("\n" + "="*80)
    print("🚀 阶段3.11: 优化后的质量检测（减少误报）")
    print("="*80)
    
    # 加载样本
    all_samples = load_all_success_samples()
    
    # 验证
    issues = validate_samples_optimized(all_samples)
    
    # 收集问题样本
    all_bad_samples = collect_all_bad_samples(issues)
    
    # 保存
    save_issues(issues, all_bad_samples)
    
    # 打印摘要
    print_summary(issues, len(all_samples), all_bad_samples)
    
    print("\n" + "="*80)
    print("✅ 优化检测完成")
    print("="*80)
    print(f"\n结果已保存到: /path/to/data/data/reasoning_project/validation_issues_optimized/")


if __name__ == "__main__":
    main()
