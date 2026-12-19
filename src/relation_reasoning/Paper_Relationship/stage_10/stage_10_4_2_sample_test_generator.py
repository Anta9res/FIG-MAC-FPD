#!/usr/bin/env python3
"""
阶段10.4.2：生成20样本测试集（v8格式）
"""
import pandas as pd
import json
import random
import os
import pickle
import faiss
import numpy as np
from datetime import datetime

class Top100TestGenerator:
    """生成Top-100样本测试集"""
    
    def __init__(self):
        self.base_path = '/path/to/data/data/camel_faiss_storage'
        self.v8_template = None
        self.solution_metadata = None
        self.abstract_metadata = None
        self.core_problem_metadata = None
        
    def load_faiss_metadata(self):
        """加载FAISS元数据"""
        print("\n🚀 步骤1: 加载FAISS元数据...")
        
        # 加载solution元数据
        solution_meta_path = os.path.join(self.base_path, 'solution/solution/solution_solution.metadata')
        with open(solution_meta_path, 'rb') as f:
            self.solution_metadata = pickle.load(f)
        print(f"   ✅ Solution元数据: {len(self.solution_metadata['payloads'])} 条")
        
        # 加载abstract元数据
        abstract_meta_path = os.path.join(self.base_path, 'paper/abstract/paper_abstract.metadata')
        with open(abstract_meta_path, 'rb') as f:
            self.abstract_metadata = pickle.load(f)
        print(f"   ✅ Abstract元数据: {len(self.abstract_metadata['payloads'])} 条")
        
        # 加载core_problem元数据
        core_meta_path = os.path.join(self.base_path, 'paper/core_problem/paper_core_problem.metadata')
        with open(core_meta_path, 'rb') as f:
            self.core_problem_metadata = pickle.load(f)
        print(f"   ✅ Core_problem元数据: {len(self.core_problem_metadata['payloads'])} 条")
    
    def load_v8_template(self):
        """加载v8 prompt模板"""
        print("\n🚀 步骤2: 加载v8 prompt模板...")
        template_path = '/path/to/data/data/prompt/prompt_v8.txt'
        with open(template_path, 'r', encoding='utf-8') as f:
            self.v8_template = f.read()
        print(f"   ✅ 模板长度: {len(self.v8_template)} 字符")
    
    def sample_solutions(self, relation_counts, n=20):
        """分层抽样20个solution"""
        print("\n🚀 步骤3: 分层抽样20个solution...")
        
        # 分层
        high_count = relation_counts[relation_counts >= 100]
        mid_count = relation_counts[(relation_counts >= 20) & (relation_counts < 100)]
        low_count = relation_counts[relation_counts < 20]
        
        print(f"   关系数>=100: {len(high_count)} 个solution")
        print(f"   关系数20-99: {len(mid_count)} 个solution")
        print(f"   关系数<20: {len(low_count)} 个solution")
        
        # 抽样（保证可复现）
        random.seed(42)
        selected = []
        
        # 从每层抽取
        if len(high_count) >= 5:
            selected.extend(high_count.sample(5, random_state=42).index.tolist())
        else:
            selected.extend(high_count.index.tolist())
        
        if len(mid_count) >= 10:
            selected.extend(mid_count.sample(10, random_state=42).index.tolist())
        else:
            selected.extend(mid_count.sample(min(10, len(mid_count)), random_state=42).index.tolist())
        
        remaining = 20 - len(selected)
        if len(low_count) >= remaining:
            selected.extend(low_count.sample(remaining, random_state=42).index.tolist())
        else:
            selected.extend(low_count.sample(min(remaining, len(low_count)), random_state=42).index.tolist())
        
        # 确保有20个
        if len(selected) < 20:
            # 从所有solution中随机补充
            all_solutions = relation_counts.index.tolist()
            remaining_solutions = [s for s in all_solutions if s not in selected]
            needed = 20 - len(selected)
            selected.extend(random.sample(remaining_solutions, needed))
        
        print(f"   ✅ 选取 {len(selected)} 个solution样本")
        
        # 打印样本的关系数分布
        sample_counts = relation_counts[selected]
        print(f"   样本关系数分布:")
        print(f"      平均: {sample_counts.mean():.1f}")
        print(f"      中位数: {sample_counts.median():.0f}")
        print(f"      范围: [{sample_counts.min()}, {sample_counts.max()}]")
        
        return selected
    
    def get_text_by_uuid(self, uuid, metadata):
        """通过UUID获取文本"""
        if uuid in metadata['payloads']:
            return metadata['payloads'][uuid].get('text', '')
        return ''
    
    def get_text_by_paper_id(self, paper_id, field_metadata):
        """通过paper_id获取文本（用于abstract和core_problem）"""
        # 在payloads中找到匹配的paper_id
        for uuid, payload in field_metadata['payloads'].items():
            if payload.get('paper_id') == paper_id:
                return payload.get('text', '')
        return ''
    
    def generate_test_items(self, selected_solutions, top100_df):
        """生成测试数据项"""
        print("\n🚀 步骤4: 生成测试数据...")
        
        test_items = []
        failed_count = 0
        
        for idx, solution_id in enumerate(selected_solutions):
            print(f"\n   处理 {idx+1}/{len(selected_solutions)}: {solution_id}")
            
            # 获取该solution的所有关系
            solution_relations = top100_df[top100_df['solution_id'] == solution_id]
            print(f"      关系数: {len(solution_relations)}")
            
            # 解析solution_id: paper_id + "_" + uuid前8位
            parts = solution_id.rsplit('_', 1)
            if len(parts) != 2:
                print(f"      ❌ solution_id格式错误: {solution_id}")
                failed_count += 1
                continue
            
            solution_paper_id = parts[0]
            solution_uuid_prefix = parts[1]
            
            # 在solution元数据中找到完整UUID
            solution_uuid = None
            for uuid in self.solution_metadata['payloads']:
                if uuid.startswith(solution_uuid_prefix):
                    solution_uuid = uuid
                    break
            
            if not solution_uuid:
                print(f"      ❌ 未找到solution UUID: {solution_uuid_prefix}")
                failed_count += 1
                continue
            
            # 获取solution文本
            solution_text = self.get_text_by_uuid(solution_uuid, self.solution_metadata)
            if not solution_text:
                print(f"      ❌ solution文本为空")
                failed_count += 1
                continue
            
            # 对每条关系生成测试项
            for rank, (_, row) in enumerate(solution_relations.iterrows(), 1):
                target_paper_id = row['paper_id']
                similarity = row['similarity']
                
                # 获取目标paper的abstract和core_problem
                abstract_text = self.get_text_by_paper_id(target_paper_id, self.abstract_metadata)
                core_problem_text = self.get_text_by_paper_id(target_paper_id, self.core_problem_metadata)
                
                if not abstract_text or not core_problem_text:
                    continue
                
                # 构建输入文本
                input_text = f"""Paper A:
Abstract: {abstract_text}
Core Problem: {core_problem_text}

Paper B (Solution):
{solution_text}"""
                
                # 应用v8模板
                full_prompt = self.v8_template.replace('{INPUT_PLACEHOLDER}', input_text)
                
                # 创建测试项
                item = {
                    "instruction": full_prompt,
                    "input": "",
                    "output": '{"relationship_type": "UNKNOWN"}',
                    "metadata": {
                        "solution_id": solution_id,
                        "solution_paper_id": solution_paper_id,
                        "target_paper_id": target_paper_id,
                        "similarity": float(similarity),
                        "rank": int(rank)
                    }
                }
                test_items.append(item)
            
            print(f"      ✅ 生成 {len(solution_relations)} 条测试项")
        
        if failed_count > 0:
            print(f"\n   ⚠️ {failed_count} 个solution处理失败")
        
        print(f"\n   ✅ 总计生成 {len(test_items)} 条测试数据")
        
        return test_items
    
    def run(self):
        """主流程"""
        print("=" * 80)
        print("阶段10.4.2：生成20样本测试集（v8格式）")
        print("=" * 80)
        
        # 1. 加载元数据和模板
        self.load_faiss_metadata()
        self.load_v8_template()
        
        # 2. 读取Top-100数据
        print("\n🚀 步骤2.5: 读取Top-100数据...")
        top100_path = '/path/to/data/data/stage_10_4_top100/top100_relations.parquet'
        top100_df = pd.read_parquet(top100_path)
        print(f"   ✅ Top-100关系: {len(top100_df):,} 条")
        
        # 读取关系数统计
        counts_path = '/path/to/data/data/stage_10_4_top100/solution_relation_counts.json'
        with open(counts_path, 'r') as f:
            relation_counts_dict = json.load(f)
        relation_counts = pd.Series(relation_counts_dict)
        
        # 3. 抽样20个solution
        selected_solutions = self.sample_solutions(relation_counts, n=20)
        
        # 4. 生成测试数据
        test_items = self.generate_test_items(selected_solutions, top100_df)
        
        # 5. 保存测试集
        print("\n🚀 步骤5: 保存测试集...")
        output_dir = '/path/to/data/data/dataset'
        os.makedirs(output_dir, exist_ok=True)
        
        test_data_path = os.path.join(output_dir, 'top100_sample_test_v8.json')
        with open(test_data_path, 'w', encoding='utf-8') as f:
            json.dump(test_items, f, indent=2, ensure_ascii=False)
        
        file_size_mb = os.path.getsize(test_data_path) / (1024 * 1024)
        print(f"   ✅ 测试集已保存: {test_data_path}")
        print(f"      文件大小: {file_size_mb:.2f} MB")
        
        # 保存样本列表
        solutions_path = os.path.join(output_dir, 'top100_sample_solutions.json')
        with open(solutions_path, 'w', encoding='utf-8') as f:
            json.dump(selected_solutions, f, indent=2, ensure_ascii=False)
        print(f"   ✅ 样本列表已保存: {solutions_path}")
        
        # 保存样本统计
        summary = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'total_solutions': len(selected_solutions),
            'total_relations': len(test_items),
            'avg_relations_per_solution': len(test_items) / len(selected_solutions),
            'sample_relation_counts': {
                s: int(relation_counts[s]) for s in selected_solutions
            }
        }
        
        summary_path = os.path.join(output_dir, 'top100_sample_summary.json')
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"   ✅ 样本统计已保存: {summary_path}")
        
        # 6. 验证
        print("\n🚀 步骤6: 验证测试集...")
        
        # 验证格式
        for i, item in enumerate(test_items[:3]):
            if 'instruction' not in item or 'output' not in item:
                raise ValueError(f"❌ 样本{i}格式错误")
        print(f"   ✅ 格式验证通过")
        
        # 验证prompt包含关键元素
        sample_prompt = test_items[0]['instruction']
        assert '<|im_start|>system' in sample_prompt
        assert 'Paper A:' in sample_prompt
        assert 'Paper B (Solution):' in sample_prompt
        assert '<|im_end|>' in sample_prompt
        print(f"   ✅ Prompt结构验证通过")
        
        print("\n" + "=" * 80)
        print("✅ 阶段10.4.2完成！")
        print("=" * 80)
        print(f"\n📦 交付物:")
        print(f"   - {test_data_path}")
        print(f"   - {solutions_path}")
        print(f"   - {summary_path}")
        print(f"\n📊 统计:")
        print(f"   - Solution样本数: {len(selected_solutions)}")
        print(f"   - 总测试关系数: {len(test_items)}")
        print(f"   - 平均关系数/solution: {len(test_items)/len(selected_solutions):.1f}")
        
        return test_data_path


if __name__ == "__main__":
    try:
        generator = Top100TestGenerator()
        test_data_path = generator.run()
        print(f"\n✅ 成功！测试集: {test_data_path}")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
