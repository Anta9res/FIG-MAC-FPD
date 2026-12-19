#!/usr/bin/env python3
"""
阶段3.8: 验证已成功样本的质量 (优化版)
只检测真正的问题：空值、过短、元指令、重复模式、真正的截断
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
    
    # 1. 原始1-4号数据集
    for dataset_id in ['01', '02', '03', '04']:
        result_file = f'/path/to/data/data/reasoning_project/inference_results_v3_dataset_{dataset_id}/reasoning_results_full.json'
        print(f"\n加载数据集{dataset_id}...")
        with open(result_file, 'r', encoding='utf-8') as f:
            samples = json.load(f)
        print(f"  样本数: {len(samples)}")
        all_samples.extend(samples)
    
    # 2. 第一次重试成功样本
    retry1_file = '/path/to/data/data/reasoning_project/inference_results_v3_retry_failed/reasoning_results_full.json'
    print(f"\n加载第一次重试成功样本...")
    with open(retry1_file, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    print(f"  样本数: {len(samples)}")
    all_samples.extend(samples)
    
    # 3. 第二次重试成功样本
    retry2_file = '/path/to/data/data/reasoning_project/inference_results_v3_retry_failed_2nd/reasoning_results_full.json'
    print(f"\n加载第二次重试成功样本...")
    with open(retry2_file, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    print(f"  样本数: {len(samples)}")
    all_samples.extend(samples)
    
    # 4. 第三次重试成功样本
    retry3_file = '/path/to/data/data/reasoning_project/inference_results_v3_retry_failed_3rd/reasoning_results_full.json'
    print(f"\n加载第三次重试成功样本...")
    with open(retry3_file, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    print(f"  样本数: {len(samples)}")
    all_samples.extend(samples)
    
    print(f"\n✅ 总共加载 {len(all_samples)} 个成功样本")
    return all_samples


def validate_samples(samples: List[Dict]) -> Dict:
    """验证样本质量 - 优化版"""
    print("\n" + "="*80)
    print("🔍 验证样本质量 (优化检测规则)")
    print("="*80)
    
    issues = {
        'empty_reasoning': [],           # 空reasoning
        'too_short': [],                  # 过短（<30字符）
        'word_truncated': [],             # 单词截断
        'meta_instructions': [],          # 包含元指令
        'repeated_patterns': [],          # 重复模式
        'too_long': [],                   # 超过500字符
    }
    
    # 定义检测规则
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
    
    repeat_patterns = [
        r'The answer is: The answer is: The answer is:',  # 至少重复3次
        r'(.{30,}?)\s*\1\s*\1',  # 任何30字符以上的内容重复3次
    ]
    
    # 真正的截断：单词被截断（以不完整的单词结尾）
    # 常见的截断模式：
    truncation_patterns = [
        r'cross-ling$',      # 已知案例
        r'evalu$',
        r'addres$',
        r'demonstrat$',
        r'transferab$',
        r'capabilit$',
        r'multilingu$',
        r'\b\w{1,3}-$',      # 1-3字符后跟连字符结尾
    ]
    
    print(f"\n正在验证 {len(samples)} 个样本...")
    
    for idx, sample in enumerate(samples, 1):
        if idx % 50000 == 0:
            print(f"  已验证: {idx}/{len(samples)} ({idx/len(samples)*100:.1f}%)")
        
        reasoning = sample.get('reasoning', '')
        global_index = sample.get('global_index', -1)
        
        # 1. 检测空reasoning
        if not reasoning or reasoning.strip() == '':
            issues['empty_reasoning'].append({
                'global_index': global_index,
                'reasoning': reasoning,
                'raw_output': sample.get('raw_output', ''),
                'instruction': sample.get('instruction', ''),
                'question_paper_id': sample.get('question_paper_id', ''),
                'solution_id': sample.get('solution_id', ''),
            })
            continue
        
        # 2. 检测过短（降低阈值到30字符）
        if len(reasoning) < 30:
            issues['too_short'].append({
                'global_index': global_index,
                'reasoning': reasoning,
                'length': len(reasoning),
                'raw_output': sample.get('raw_output', ''),
                'instruction': sample.get('instruction', ''),
                'question_paper_id': sample.get('question_paper_id', ''),
                'solution_id': sample.get('solution_id', ''),
            })
        
        # 3. 检测超长
        if len(reasoning) > 500:
            issues['too_long'].append({
                'global_index': global_index,
                'reasoning': reasoning,
                'length': len(reasoning),
                'raw_output': sample.get('raw_output', ''),
                'instruction': sample.get('instruction', ''),
                'question_paper_id': sample.get('question_paper_id', ''),
                'solution_id': sample.get('solution_id', ''),
            })
        
        # 4. 检测元指令
        for pattern in meta_instruction_patterns:
            if re.search(pattern, reasoning, re.IGNORECASE):
                issues['meta_instructions'].append({
                    'global_index': global_index,
                    'reasoning': reasoning,
                    'pattern': pattern,
                    'raw_output': sample.get('raw_output', ''),
                    'instruction': sample.get('instruction', ''),
                    'question_paper_id': sample.get('question_paper_id', ''),
                    'solution_id': sample.get('solution_id', ''),
                })
                break
        
        # 5. 检测重复模式
        for pattern in repeat_patterns:
            if re.search(pattern, reasoning):
                issues['repeated_patterns'].append({
                    'global_index': global_index,
                    'reasoning': reasoning,
                    'pattern': pattern,
                    'raw_output': sample.get('raw_output', ''),
                    'instruction': sample.get('instruction', ''),
                    'question_paper_id': sample.get('question_paper_id', ''),
                    'solution_id': sample.get('solution_id', ''),
                })
                break
        
        # 6. 检测真正的单词截断
        for pattern in truncation_patterns:
            if re.search(pattern, reasoning):
                issues['word_truncated'].append({
                    'global_index': global_index,
                    'reasoning': reasoning,
                    'pattern': pattern,
                    'raw_output': sample.get('raw_output', ''),
                    'instruction': sample.get('instruction', ''),
                    'question_paper_id': sample.get('question_paper_id', ''),
                    'solution_id': sample.get('solution_id', ''),
                })
                break
    
    print(f"✅ 验证完成")
    return issues


def collect_all_bad_samples(issues: Dict) -> List[Dict]:
    """收集所有需要重新推理的样本"""
    print("\n" + "="*80)
    print("📦 收集需要重新推理的样本")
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
    
    print(f"\n✅ 去重后总计: {len(all_bad_samples)} 个需要重新推理的样本")
    return all_bad_samples


def save_issues(issues: Dict, all_bad_samples: List[Dict]):
    """保存问题样本"""
    print("\n" + "="*80)
    print("💾 保存问题样本")
    print("="*80)
    
    output_dir = Path('/path/to/data/data/reasoning_project/validation_issues_v2')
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
    
    # 保存所有需要重新推理的样本（去重后）
    bad_samples_file = output_dir / 'all_bad_samples_for_retry.json'
    with open(bad_samples_file, 'w', encoding='utf-8') as f:
        json.dump(all_bad_samples, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ 汇总已保存: {summary_file.name}")
    print(f"✅ 待重新推理样本已保存: {bad_samples_file.name} ({len(all_bad_samples)}个)")


def print_summary(issues: Dict, total_samples: int, all_bad_samples: List[Dict]):
    """打印摘要"""
    print("\n" + "="*80)
    print("📊 验证结果摘要")
    print("="*80)
    
    print(f"\n总成功样本数: {total_samples}")
    print(f"\n问题类型统计:")
    
    total_issues = 0
    for issue_type, samples in issues.items():
        count = len(samples)
        total_issues += count
        if count > 0:
            print(f"  ⚠️  {issue_type}: {count} 个 ({count/total_samples*100:.4f}%)")
        else:
            print(f"  ✅ {issue_type}: 0 个")
    
    print(f"\n去重后需要重新推理: {len(all_bad_samples)} 个 ({len(all_bad_samples)/total_samples*100:.4f}%)")
    
    # 显示每种问题的示例
    if any(len(samples) > 0 for samples in issues.values()):
        print("\n" + "="*80)
        print("问题样本示例")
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


def main():
    """主函数"""
    print("\n" + "="*80)
    print("🚀 阶段3.8: 验证已成功样本质量 (优化版)")
    print("="*80)
    
    # 1. 加载所有成功样本
    all_samples = load_all_success_samples()
    
    # 2. 验证样本质量
    issues = validate_samples(all_samples)
    
    # 3. 收集所有需要重新推理的样本（去重）
    all_bad_samples = collect_all_bad_samples(issues)
    
    # 4. 保存问题样本
    save_issues(issues, all_bad_samples)
    
    # 5. 打印摘要
    print_summary(issues, len(all_samples), all_bad_samples)
    
    print("\n" + "="*80)
    print("✅ 验证完成")
    print("="*80)
    print(f"\n✅ 成功样本: {len(all_samples) - len(all_bad_samples)} 个 ({(len(all_samples) - len(all_bad_samples))/len(all_samples)*100:.4f}%)")
    print(f"⚠️  问题样本: {len(all_bad_samples)} 个 ({len(all_bad_samples)/len(all_samples)*100:.4f}%)")
    print(f"\n问题样本已保存到: /path/to/data/data/reasoning_project/validation_issues_v2/")
    print("="*80)


if __name__ == "__main__":
    main()
