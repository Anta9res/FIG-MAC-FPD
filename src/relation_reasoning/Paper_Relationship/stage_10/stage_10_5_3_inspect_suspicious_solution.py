#!/usr/bin/env python3
"""
阶段10.5.3：检查可疑Solution
"""
import json
import sys
sys.path.append('/root')
from faiss_based_similarity_calculator import FAISSVectorRetriever

def inspect_solution(solution_id):
    """检查单个solution的详细信息"""
    print("=" * 80)
    print(f"检查可疑Solution: {solution_id}")
    print("=" * 80)
    
    # 1. 初始化retriever
    print("\n🚀 步骤1: 初始化FAISS检索器...")
    retriever = FAISSVectorRetriever()
    print("   ✅ FAISS检索器初始化完成")
    
    # 2. 解析solution_id
    print(f"\n🚀 步骤2: 解析solution_id...")
    parts = solution_id.split('_')
    if len(parts) == 2:
        paper_id = parts[0]
        uuid_prefix = parts[1]
        print(f"   ✅ Paper ID: {paper_id}")
        print(f"   ✅ UUID前缀: {uuid_prefix}")
    else:
        print(f"   ❌ 无法解析solution_id: {solution_id}")
        return
    
    # 查找完整UUID
    print(f"\n   查找完整UUID...")
    solution_metadata = retriever.metadatas['solution']
    full_uuid = None
    for uuid in solution_metadata['payloads'].keys():
        if uuid.startswith(uuid_prefix):
            full_uuid = uuid
            print(f"   ✅ 完整UUID: {full_uuid}")
            break
    
    if not full_uuid:
        print(f"   ❌ 未找到以'{uuid_prefix}'开头的UUID")
        return
    
    # 3. 获取solution文本
    print(f"\n🚀 步骤3: 获取solution文本...")
    try:
        # 通过metadata直接访问
        if full_uuid in solution_metadata['payloads']:
            solution_text = solution_metadata['payloads'][full_uuid].get('text')
            if solution_text:
                print(f"   ✅ Solution文本获取成功")
                print(f"   长度: {len(solution_text)} 字符")
                
                # 打印solution内容
                print(f"\n{'='*80}")
                print("📄 Solution完整内容:")
                print(f"{'='*80}")
                print(solution_text)
                print(f"{'='*80}\n")
            else:
                print(f"   ❌ Solution文本为空")
                return
        else:
            print(f"   ❌ UUID不存在于metadata中: {full_uuid}")
            return
        
    except Exception as e:
        print(f"   ❌ 获取solution文本失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 4. 获取solution所属paper的信息
    print(f"\n🚀 步骤4: 获取所属Paper信息...")
    try:
        # 获取abstract
        abstract = retriever.get_text(paper_id, 'abstract')
        print(f"   ✅ Abstract获取成功（{len(abstract)} 字符）")
        
        # 获取core_problem
        core_problem = retriever.get_text(paper_id, 'core_problem')
        print(f"   ✅ Core Problem获取成功（{len(core_problem)} 字符）")
        
        print(f"\n{'='*80}")
        print(f"📄 所属Paper信息 ({paper_id}):")
        print(f"{'='*80}")
        print(f"\nAbstract:")
        print(f"{'-'*80}")
        print(abstract)
        print(f"\nCore Problem:")
        print(f"{'-'*80}")
        print(core_problem)
        print(f"{'='*80}\n")
        
    except Exception as e:
        print(f"   ⚠️ 获取paper信息失败: {e}")
    
    # 5. 分析solution特征
    print(f"\n🚀 步骤5: 分析solution特征...")
    
    # 分析长度
    word_count = len(solution_text.split())
    char_count = len(solution_text)
    
    print(f"   字符数: {char_count}")
    print(f"   单词数: {word_count}")
    print(f"   平均词长: {char_count/word_count if word_count > 0 else 0:.1f}")
    
    # 分析关键词（简单统计）
    keywords = ['model', 'method', 'approach', 'algorithm', 'framework', 
                'system', 'network', 'learning', 'training', 'dataset']
    
    found_keywords = []
    for kw in keywords:
        if kw.lower() in solution_text.lower():
            found_keywords.append(kw)
    
    print(f"\n   关键词出现:")
    for kw in found_keywords:
        count = solution_text.lower().count(kw.lower())
        print(f"      - {kw}: {count}次")
    
    print("\n" + "=" * 80)
    print("✅ Solution检查完成")
    print("=" * 80)


if __name__ == "__main__":
    # 检查可疑solution
    suspicious_solution_id = "10.18653/v1/2023.emnlp-main.532_b3015568"
    inspect_solution(suspicious_solution_id)
