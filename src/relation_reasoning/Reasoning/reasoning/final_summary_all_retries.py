#!/usr/bin/env python3
"""
最终汇总：所有推理和重试结果统计
"""

import json


def main():
    """主函数"""
    print("\n" + "="*80)
    print("📊 最终汇总：所有推理和重试结果")
    print("="*80)
    
    # 原始推理
    original_success = 134827 + 134848 + 134837 + 134880
    original_failed = 613
    
    # 质量验证发现的问题样本
    validation_issues = 426
    
    # 第一轮重试（562个样本：136失败+426问题）
    retry1_success = 489
    retry1_failed = 73
    
    # 第二轮重试
    retry2_success = 57
    retry2_failed = 16
    
    # 第三轮重试
    retry3_success = 15
    retry3_failed = 1
    
    # 第四轮重试
    retry4_success = 1
    retry4_failed = 0
    
    print("\n" + "="*80)
    print("推理过程详细统计")
    print("="*80)
    
    print("\n1. 原始全量推理（1-4号数据集）:")
    print(f"   - 目标样本: 540,005")
    print(f"   - 成功: {original_success:,} ({original_success/540005*100:.4f}%)")
    print(f"   - 失败: {original_failed} ({original_failed/540005*100:.4f}%)")
    
    print("\n2. 质量验证（已成功样本）:")
    print(f"   - 检测样本: {original_success:,}")
    print(f"   - 问题样本: {validation_issues} ({validation_issues/original_success*100:.4f}%)")
    print(f"     • 元指令: 423")
    print(f"     • 重复模式: 2")
    print(f"     • 过短: 1")
    
    print("\n3. 第一轮重试（温度0.3）:")
    print(f"   - 目标样本: {136 + validation_issues} (136失败+{validation_issues}问题)")
    print(f"   - 成功: {retry1_success} ({retry1_success/(136+validation_issues)*100:.2f}%)")
    print(f"   - 失败: {retry1_failed} ({retry1_failed/(136+validation_issues)*100:.2f}%)")
    
    print("\n4. 第二轮重试（温度0.5）:")
    print(f"   - 目标样本: {retry1_failed}")
    print(f"   - 成功: {retry2_success} ({retry2_success/retry1_failed*100:.2f}%)")
    print(f"   - 失败: {retry2_failed} ({retry2_failed/retry1_failed*100:.2f}%)")
    
    print("\n5. 第三轮重试（温度0.7）:")
    print(f"   - 目标样本: {retry2_failed}")
    print(f"   - 成功: {retry3_success} ({retry3_success/retry2_failed*100:.2f}%)")
    print(f"   - 失败: {retry3_failed} ({retry3_failed/retry2_failed*100:.2f}%)")
    
    print("\n6. 第四轮重试（温度0.9）:")
    print(f"   - 目标样本: {retry4_failed}")
    print(f"   - 成功: {retry4_success} ({retry4_success/1*100:.2f}%)")
    print(f"   - 失败: {retry4_failed}")
    
    print("\n" + "="*80)
    print("最终统计")
    print("="*80)
    
    # 最终成功样本数
    final_success = (original_success - validation_issues) + retry1_success + retry2_success + retry3_success + retry4_success
    final_failed = retry4_failed
    
    print(f"\n总样本数: 540,005")
    print(f"✅ 成功样本: {final_success:,} ({final_success/540005*100:.6f}%)")
    print(f"❌ 失败样本: {final_failed} ({final_failed/540005*100:.6f}%)")
    
    print("\n成功样本来源:")
    print(f"  - 原始推理（优质）: {original_success - validation_issues:,}")
    print(f"  - 第一轮重试: {retry1_success}")
    print(f"  - 第二轮重试: {retry2_success}")
    print(f"  - 第三轮重试: {retry3_success}")
    print(f"  - 第四轮重试: {retry4_success}")
    
    print("\n" + "="*80)
    print("关键指标")
    print("="*80)
    
    print(f"\n✨ 最终成功率: {final_success/540005*100:.6f}%")
    print(f"⚡ 比原始成功率提升: {(final_success/540005 - original_success/540005)*100:.6f}个百分点")
    print(f"🎯 比未验证成功率提升: {(final_success/540005 - original_success/540005)*100:.6f}个百分点")
    
    print("\n" + "="*80)
    print("✅ 汇总完成")
    print("="*80)
    
    # 保存统计结果
    summary = {
        'total_samples': 540005,
        'original_inference': {
            'success': original_success,
            'failed': original_failed,
            'success_rate': original_success/540005*100
        },
        'quality_validation': {
            'inspected': original_success,
            'issues_found': validation_issues,
            'issue_types': {
                'meta_instructions': 423,
                'repeated_patterns': 2,
                'too_short': 1
            }
        },
        'retry_rounds': [
            {
                'round': 1,
                'temperature': 0.3,
                'target': 562,
                'success': retry1_success,
                'failed': retry1_failed
            },
            {
                'round': 2,
                'temperature': 0.5,
                'target': retry1_failed,
                'success': retry2_success,
                'failed': retry2_failed
            },
            {
                'round': 3,
                'temperature': 0.7,
                'target': retry2_failed,
                'success': retry3_success,
                'failed': retry3_failed
            },
            {
                'round': 4,
                'temperature': 0.9,
                'target': 1,
                'success': retry4_success,
                'failed': retry4_failed
            }
        ],
        'final_results': {
            'total_success': final_success,
            'total_failed': final_failed,
            'success_rate': final_success/540005*100,
            'success_sources': {
                'original_quality': original_success - validation_issues,
                'retry_1': retry1_success,
                'retry_2': retry2_success,
                'retry_3': retry3_success,
                'retry_4': retry4_success
            }
        }
    }
    
    output_file = '/path/to/data/data/reasoning_project/final_summary.json'
    with open(output_file, 'w') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    print(f"\n统计结果已保存: {output_file}")


if __name__ == "__main__":
    main()
