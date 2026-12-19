#!/usr/bin/env python3
"""
阶段3.8: 验证已成功样本的质量
检测空值、截断、提示词等异常情况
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
    """验证样本质量"""
    print("\n" + "="*80)
    print("🔍 验证样本质量")
    print("="*80)
    
    issues = {
        'empty_reasoning': [],           # 空reasoning
        'too_short': [],                  # 过短（<50字符）
        'truncated': [],                  # 疑似截断
        'meta_instructions': [],          # 包含元指令
        'repeated_patterns': [],          # 重复模式
        'invalid_format': [],             # 无效格式
        'too_long': [],                   # 超过500字符
    }
    
    # 定义检测规则
    meta_instruction_patterns = [
        r'must strictly adhere',
        r'requirements',
        r'answer area',
        r'no extra explanation',
        r'format must be',
        r'output format',
        r'the sentence must',
        r'strictly follow',
        r'no additional explanations',
    ]
    
    repeat_patterns = [
        r'The answer is: The answer is:',
        r'(.{20,})\1{2,}',  # 任何20字符以上的内容重复3次以上
    ]
    
    truncation_indicators = [
        r'[^.!?]$',  # 不以标点结尾
        r'\w{3,}$',  # 以单词片段结尾
        r'cross-ling$',  # 已知的截断案例
        r'addres$',
        r'demonstrat$',
        r'evalu$',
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
        
        # 2. 检测过短
        if len(reasoning) < 50:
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
        
        # 6. 检测截断
        for pattern in truncation_indicators:
            if re.search(pattern, reasoning):
                issues['truncated'].append({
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


def save_issues(issues: Dict):
    """保存问题样本"""
    print("\n" + "="*80)
    print("💾 保存问题样本")
    print("="*80)
    
    output_dir = Path('/path/to/data/data/reasoning_project/validation_issues')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    total_issues = 0
    for issue_type, samples in issues.items():
        if samples:
            output_file = output_dir / f'{issue_type}.json'
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(samples, f, ensure_ascii=False, indent=2)
            print(f"✅ {issue_type}: {len(samples)} 个样本 → {output_file}")
            total_issues += len(samples)
    
    # 保存汇总
    summary = {
        issue_type: len(samples) 
        for issue_type, samples in issues.items()
    }
    summary_file = output_dir / 'summary.json'
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ 汇总已保存: {summary_file}")
    print(f"   总问题样本数: {total_issues}")
    
    return total_issues


def print_summary(issues: Dict):
    """打印摘要"""
    print("\n" + "="*80)
    print("📊 验证结果摘要")
    print("="*80)
    
    print("\n问题类型统计:")
    total_issues = 0
    for issue_type, samples in issues.items():
        count = len(samples)
        total_issues += count
        if count > 0:
            print(f"  ⚠️  {issue_type}: {count} 个")
        else:
            print(f"  ✅ {issue_type}: 0 个")
    
    print(f"\n总问题样本数: {total_issues}")
    
    # 显示每种问题的示例
    print("\n" + "="*80)
    print("问题样本示例")
    print("="*80)
    
    for issue_type, samples in issues.items():
        if samples:
            print(f"\n### {issue_type} (共{len(samples)}个)")
            sample = samples[0]
            print(f"  global_index: {sample['global_index']}")
            print(f"  reasoning: {sample['reasoning'][:200]}...")
            if 'length' in sample:
                print(f"  length: {sample['length']}")
            if 'pattern' in sample:
                print(f"  matched_pattern: {sample['pattern']}")


def main():
    """主函数"""
    print("\n" + "="*80)
    print("🚀 阶段3.8: 验证已成功样本质量")
    print("="*80)
    
    # 1. 加载所有成功样本
    all_samples = load_all_success_samples()
    
    # 2. 验证样本质量
    issues = validate_samples(all_samples)
    
    # 3. 保存问题样本
    total_issues = save_issues(issues)
    
    # 4. 打印摘要
    print_summary(issues)
    
    print("\n" + "="*80)
    print("✅ 验证完成")
    print("="*80)
    print(f"\n成功样本总数: {len(all_samples)}")
    print(f"问题样本总数: {total_issues}")
    print(f"问题率: {total_issues/len(all_samples)*100:.4f}%")
    print("\n问题样本已保存到: /path/to/data/data/reasoning_project/validation_issues/")
    print("="*80)


if __name__ == "__main__":
    main()
