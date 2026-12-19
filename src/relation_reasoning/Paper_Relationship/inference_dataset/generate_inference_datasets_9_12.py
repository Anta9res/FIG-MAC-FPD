#!/usr/bin/env python3
"""
全量推理数据集制作：9-12号数据集（v9提示词 + 失败样本重推）
- 9-11号：T89剩余数据495,000条（相似度降序）
- 12号：新数据162,120条 + 1-8号失败样本39,501条
"""
import pandas as pd
import json
import os
import glob
import pickle
from tqdm import tqdm

class Dataset_9_12_Generator:
    """9-12号数据集生成器（v9提示词 + 失败样本重推）"""
    
    def __init__(self, t89_dir, faiss_dir, output_dir, prompt_v9_path, 
                 original_datasets_dir, inference_results_dir, start_global_index=1320000):
        self.t89_dir = t89_dir
        self.faiss_dir = faiss_dir
        self.output_dir = output_dir
        self.original_datasets_dir = original_datasets_dir
        self.inference_results_dir = inference_results_dir
        self.start_global_index = start_global_index
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 读取v9提示词模板
        with open(prompt_v9_path, 'r', encoding='utf-8') as f:
            self.prompt_v9_template = f.read()
        
        print(f"🚀 初始化9-12号数据集生成器（v9提示词）...")
        print(f"   起始全局索引: {start_global_index:,}")
        
        # 预先构建所有映射
        self.build_all_mappings()
        
        # 读取并排序T89数据
        self.load_and_sort_t89_data()
        
        # 预先计算所有排名
        self.precompute_ranks()
    
    def build_all_mappings(self):
        """预先构建所有映射表"""
        print("\n📂 构建映射表...")
        
        # 加载元数据
        abstract_path = f'{self.faiss_dir}/paper/abstract/paper_abstract.metadata'
        with open(abstract_path, 'rb') as f:
            abstract_metadata = pickle.load(f)
        
        core_problem_path = f'{self.faiss_dir}/paper/core_problem/paper_core_problem.metadata'
        with open(core_problem_path, 'rb') as f:
            core_problem_metadata = pickle.load(f)
        
        solution_path = f'{self.faiss_dir}/solution/solution/solution_solution.metadata'
        with open(solution_path, 'rb') as f:
            solution_metadata = pickle.load(f)
        
        print(f"   ✅ 元数据加载完成")
        
        # 构建paper_id -> text映射
        print(f"   🔄 构建paper映射...")
        self.paper_to_abstract = {}
        self.paper_to_core_problem = {}
        
        for uuid, payload in abstract_metadata['payloads'].items():
            paper_id = payload.get('paper_id')
            if paper_id:
                self.paper_to_abstract[paper_id] = payload.get('text', '')
        
        for uuid, payload in core_problem_metadata['payloads'].items():
            paper_id = payload.get('paper_id')
            if paper_id:
                self.paper_to_core_problem[paper_id] = payload.get('text', '')
        
        print(f"   ✅ Paper映射: {len(self.paper_to_abstract)} 个")
        
        # 构建solution_id -> (text, paper_id)映射
        print(f"   🔄 构建solution映射...")
        self.solution_id_to_info = {}
        
        for uuid, payload in solution_metadata['payloads'].items():
            paper_id = payload.get('paper_id', '')
            text = payload.get('text', '')
            solution_id = f"{paper_id}_{uuid[:8]}"
            self.solution_id_to_info[solution_id] = {
                'text': text,
                'paper_id': paper_id
            }
        
        print(f"   ✅ Solution映射: {len(self.solution_id_to_info)} 个")
    
    def load_and_sort_t89_data(self):
        """读取并排序T89数据"""
        print("\n📂 读取T89数据...")
        
        t89_files = sorted(glob.glob(f'{self.t89_dir}/T89_batch_*.parquet'))
        print(f"   找到 {len(t89_files)} 个batch文件")
        
        df_list = []
        for f in tqdm(t89_files, desc="   读取batch"):
            df_list.append(pd.read_parquet(f))
        
        self.df_all = pd.concat(df_list, ignore_index=True)
        print(f"   ✅ 总关系数: {len(self.df_all):,}")
        
        # 按相似度降序排序
        print("\n   🔄 按相似度降序排序...")
        self.df_sorted = self.df_all.sort_values('similarity', ascending=False).reset_index(drop=True)
        
        # 切片出9-12号需要的数据（索引1,320,000到末尾）
        print(f"\n   🔄 切片数据（索引 {self.start_global_index:,} 到末尾）...")
        self.df_sorted = self.df_sorted.iloc[self.start_global_index:].reset_index(drop=True)
        
        print(f"   ✅ 切片完成，当前数据集大小: {len(self.df_sorted):,}")
        print(f"      最高相似度: {self.df_sorted.iloc[0]['similarity']:.4f}")
        print(f"      最低相似度: {self.df_sorted.iloc[-1]['similarity']:.4f}")
        
        # 验证数据量
        expected_count = 657120  # T89剩余数据
        if len(self.df_sorted) < expected_count:
            print(f"   ⚠️ 警告：数据量{len(self.df_sorted):,}小于预期{expected_count:,}")
    
    def precompute_ranks(self):
        """预先计算所有关系的排名"""
        print("\n📊 预先计算排名...")
        
        # 为每个solution的关系添加排名
        print("   🔄 按solution分组并排名...")
        self.df_sorted['rank_in_solution'] = self.df_sorted.groupby('solution_id')['similarity'].rank(
            method='first', ascending=False
        ).astype(int)
        
        print(f"   ✅ 排名计算完成")
    
    def generate_instruction_v9(self, paper_a_id, solution_text):
        """生成v9格式的instruction（Paper B只包含solution）"""
        abstract_a = self.paper_to_abstract.get(paper_a_id, '')
        core_problem_a = self.paper_to_core_problem.get(paper_a_id, '')
        
        input_content = f"""
**Paper A (Problem Paper)**

**Abstract**: {abstract_a}

**Core Problem**: {core_problem_a}

---

**Paper B (Solution Paper)**

**Solution**: {solution_text}
"""
        
        instruction = self.prompt_v9_template.replace('{INPUT_PLACEHOLDER}', input_content)
        return instruction
    
    def update_to_v9_prompt(self, old_instruction):
        """将v8 instruction更新为v9（提取Paper内容，替换系统提示）"""
        # 提取Paper A和Paper B的内容
        # v8和v9的Paper内容格式相同，只需要替换系统提示部分
        
        # 查找Paper A和Paper B的内容
        if '**Paper A (Problem Paper)**' in old_instruction:
            # 提取Paper内容部分（从**Paper A开始到<|im_end|>之前）
            start_idx = old_instruction.find('**Paper A (Problem Paper)**')
            end_idx = old_instruction.rfind('<|im_end|>')
            
            if start_idx != -1 and end_idx != -1:
                paper_content = old_instruction[start_idx:end_idx].strip()
                
                # 使用v9模板
                new_instruction = self.prompt_v9_template.replace('{INPUT_PLACEHOLDER}', paper_content)
                return new_instruction
        
        # 如果提取失败，返回原instruction（不应该发生）
        print(f"   ⚠️ 警告：无法提取Paper内容，返回原instruction")
        return old_instruction
    
    def collect_failed_samples(self):
        """收集1-8号数据集的所有失败样本"""
        print(f"\n{'='*70}")
        print(f"📦 收集1-8号数据集的失败样本")
        print(f"{'='*70}")
        
        all_failed_samples = []
        total_missing = 0
        
        for dataset_id in range(1, 9):
            print(f"\n处理数据集 {dataset_id}...")
            
            # 读取missing.json
            missing_path = f'{self.inference_results_dir}/dataset_{dataset_id:02d}_full/missing.json'
            if not os.path.exists(missing_path):
                print(f"   ⚠️ missing.json不存在: {missing_path}")
                continue
            
            with open(missing_path, 'r', encoding='utf-8') as f:
                missing_indices = json.load(f)
            
            missing_set = set(missing_indices)
            print(f"   失败样本数: {len(missing_set)}")
            total_missing += len(missing_set)
            
            # 读取原始数据集
            dataset_path = f'{self.original_datasets_dir}/dataset_{dataset_id:02d}.json'
            if not os.path.exists(dataset_path):
                print(f"   ⚠️ 数据集文件不存在: {dataset_path}")
                continue
            
            with open(dataset_path, 'r', encoding='utf-8') as f:
                original_samples = json.load(f)
            
            print(f"   原始数据集样本数: {len(original_samples)}")
            
            # 提取失败样本（保持原提示词v8不变）
            collected = 0
            for sample in tqdm(original_samples, desc=f"   提取失败样本"):
                global_idx = sample['metadata']['global_index']
                if global_idx in missing_set:
                    # ⚠️ 重要：保持原instruction不变（v8提示词）
                    # 不转换为v9，以便追溯失败原因和测试模型稳定性
                    
                    # 添加标记说明这是重推样本
                    sample['metadata']['is_retry'] = True
                    sample['metadata']['retry_from_dataset'] = dataset_id
                    sample['metadata']['original_prompt_version'] = 'v8'  # 标记原提示词版本
                    
                    all_failed_samples.append(sample)
                    collected += 1
            
            print(f"   ✅ 收集到 {collected} 条失败样本")
        
        print(f"\n{'='*70}")
        print(f"✅ 失败样本收集完成")
        print(f"   预期总数: 39,501")
        print(f"   实际收集: {len(all_failed_samples):,}")
        print(f"   缺失统计: {total_missing:,}")
        print(f"{'='*70}")
        
        return all_failed_samples
    
    def generate_dataset(self, dataset_id, start_idx, end_idx):
        """生成单个数据集（9-11号，标准流程）"""
        print(f"\n{'='*70}")
        print(f"🔨 生成数据集 {dataset_id}")
        print(f"{'='*70}")
        print(f"局部索引范围: [{start_idx}, {end_idx})")
        print(f"全局索引范围: [{self.start_global_index + start_idx}, {self.start_global_index + end_idx})")
        print(f"样本数: {end_idx - start_idx:,}")
        
        df_segment = self.df_sorted.iloc[start_idx:end_idx]
        
        print(f"相似度范围: [{df_segment['similarity'].max():.4f}, "
              f"{df_segment['similarity'].min():.4f}]")
        
        # 生成数据集
        dataset = []
        
        print(f"\n🔄 生成instruction（v9提示词）...")
        for i in tqdm(range(len(df_segment)), desc="   处理"):
            row = df_segment.iloc[i]
            solution_id = row['solution_id']
            paper_id = row['paper_id']
            similarity = row['similarity']
            rank_in_solution = row['rank_in_solution']
            
            # 从预构建的映射快速获取solution信息
            solution_info = self.solution_id_to_info.get(solution_id, {'text': '', 'paper_id': ''})
            solution_text = solution_info['text']
            
            # 生成instruction（使用v9提示词）
            instruction = self.generate_instruction_v9(
                paper_a_id=paper_id,
                solution_text=solution_text
            )
            
            # 判断是否>=阈值
            above_threshold = bool(similarity >= 0.5788)
            
            # 构建数据样本
            sample = {
                'instruction': instruction,
                'input': '',
                'output': '',
                'metadata': {
                    'dataset_id': dataset_id,
                    'sample_index': i,
                    'global_index': self.start_global_index + start_idx + i,
                    'question_paper_id': paper_id,
                    'solution_id': solution_id,
                    'similarity': float(similarity),
                    'rank_in_solution': int(rank_in_solution),
                    'above_threshold': above_threshold,
                    'is_retry': False  # 新样本，不是重推
                }
            }
            
            dataset.append(sample)
        
        # 统计信息
        above_threshold_count = sum(1 for item in dataset if item['metadata']['above_threshold'])
        print(f"\n📊 统计:")
        print(f"   样本数: {len(dataset):,}")
        print(f"   >=阈值: {above_threshold_count:,} ({above_threshold_count/len(dataset)*100:.2f}%)")
        print(f"   <阈值: {len(dataset)-above_threshold_count:,} "
              f"({(len(dataset)-above_threshold_count)/len(dataset)*100:.2f}%)")
        
        return dataset
    
    def generate_dataset_12_mixed(self, new_sample_count=162120):
        """生成12号数据集（新样本 + 失败样本混合）"""
        print(f"\n{'='*70}")
        print(f"🔨 生成数据集 12（混合数据集）")
        print(f"{'='*70}")
        
        # Part 1: 新样本（T89最后的162,120条）
        print(f"\n📌 Part 1: 生成新样本（{new_sample_count:,}条）")
        local_start = 495000  # 9-11号已用495,000条
        local_end = local_start + new_sample_count
        
        if local_end > len(self.df_sorted):
            actual_count = len(self.df_sorted) - local_start
            print(f"   ⚠️ 调整：实际可用{actual_count:,}条")
            local_end = len(self.df_sorted)
            new_sample_count = actual_count
        
        df_segment = self.df_sorted.iloc[local_start:local_end]
        
        print(f"   局部索引: [{local_start}, {local_end})")
        print(f"   全局索引: [{self.start_global_index + local_start}, {self.start_global_index + local_end})")
        print(f"   相似度范围: [{df_segment['similarity'].max():.4f}, {df_segment['similarity'].min():.4f}]")
        
        new_samples = []
        print(f"\n   🔄 生成新样本instruction（v9提示词）...")
        for i in tqdm(range(len(df_segment)), desc="   处理"):
            row = df_segment.iloc[i]
            solution_id = row['solution_id']
            paper_id = row['paper_id']
            similarity = row['similarity']
            rank_in_solution = row['rank_in_solution']
            
            solution_info = self.solution_id_to_info.get(solution_id, {'text': '', 'paper_id': ''})
            solution_text = solution_info['text']
            
            instruction = self.generate_instruction_v9(
                paper_a_id=paper_id,
                solution_text=solution_text
            )
            
            above_threshold = bool(similarity >= 0.5788)
            
            sample = {
                'instruction': instruction,
                'input': '',
                'output': '',
                'metadata': {
                    'dataset_id': 12,
                    'sample_index': i,  # 会在合并后重新编号
                    'global_index': self.start_global_index + local_start + i,
                    'question_paper_id': paper_id,
                    'solution_id': solution_id,
                    'similarity': float(similarity),
                    'rank_in_solution': int(rank_in_solution),
                    'above_threshold': above_threshold,
                    'is_retry': False
                }
            }
            
            new_samples.append(sample)
        
        print(f"   ✅ 新样本生成完成: {len(new_samples):,}条")
        
        # Part 2: 失败样本（1-8号推理失败的39,501条）
        print(f"\n📌 Part 2: 收集失败样本（预期39,501条）")
        failed_samples = self.collect_failed_samples()
        print(f"   ✅ 失败样本收集完成: {len(failed_samples):,}条")
        
        # 合并并按相似度降序排序
        print(f"\n📌 Part 3: 合并并排序")
        dataset_12 = new_samples + failed_samples
        print(f"   合并前: 新{len(new_samples):,} + 失败{len(failed_samples):,} = {len(dataset_12):,}")
        
        # 按相似度降序排序
        dataset_12.sort(key=lambda x: x['metadata']['similarity'], reverse=True)
        
        # 重新编号sample_index
        for i, sample in enumerate(dataset_12):
            sample['metadata']['sample_index'] = i
        
        print(f"   ✅ 排序完成")
        print(f"   最高相似度: {dataset_12[0]['metadata']['similarity']:.4f}")
        print(f"   最低相似度: {dataset_12[-1]['metadata']['similarity']:.4f}")
        
        # 统计
        print(f"\n📊 dataset_12统计:")
        print(f"   总样本: {len(dataset_12):,}")
        print(f"   新样本: {len(new_samples):,} ({len(new_samples)/len(dataset_12)*100:.2f}%)")
        print(f"   失败样本: {len(failed_samples):,} ({len(failed_samples)/len(dataset_12)*100:.2f}%)")
        
        retry_count = sum(1 for s in dataset_12 if s['metadata'].get('is_retry', False))
        above_threshold = sum(1 for s in dataset_12 if s['metadata']['above_threshold'])
        print(f"   重推标记: {retry_count:,}条")
        print(f"   >=阈值: {above_threshold:,} ({above_threshold/len(dataset_12)*100:.2f}%)")
        
        return dataset_12
    
    def save_dataset(self, dataset, dataset_id):
        """保存数据集"""
        output_path = f'{self.output_dir}/dataset_{dataset_id:02d}.json'
        
        print(f"\n💾 保存数据集: {output_path}")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, indent=2, ensure_ascii=False)
        
        file_size = os.path.getsize(output_path) / 1024 / 1024
        print(f"✅ 已保存，文件大小: {file_size:.2f} MB")
        
        return output_path
    
    def generate_summary(self, datasets_info):
        """生成汇总报告"""
        print(f"\n{'='*70}")
        print(f"📊 生成汇总报告")
        print(f"{'='*70}")
        
        summary = {
            'total_datasets': len(datasets_info),
            'start_global_index': self.start_global_index,
            'prompt_version': 'v9',
            'special_notes': 'dataset_12包含新样本和1-8号失败样本重推',
            'datasets': []
        }
        
        total_samples = 0
        total_retry = 0
        
        for info in datasets_info:
            dataset_path = info['path']
            dataset_id = info['dataset_id']
            
            with open(dataset_path, 'r', encoding='utf-8') as f:
                dataset = json.load(f)
            
            # 统计
            similarities = [item['metadata']['similarity'] for item in dataset]
            above_threshold = sum(1 for item in dataset if item['metadata']['above_threshold'])
            retry_count = sum(1 for item in dataset if item['metadata'].get('is_retry', False))
            
            total_samples += len(dataset)
            total_retry += retry_count
            
            dataset_summary = {
                'dataset_id': dataset_id,
                'samples': len(dataset),
                'similarity_range': [max(similarities), min(similarities)],
                'similarity_mean': sum(similarities) / len(similarities),
                'above_threshold': above_threshold,
                'above_threshold_pct': above_threshold / len(dataset) * 100,
                'retry_samples': retry_count,
                'file_path': dataset_path
            }
            
            if dataset_id == 12:
                # 12号数据集额外信息
                new_samples = len(dataset) - retry_count
                dataset_summary['new_samples'] = new_samples
                dataset_summary['composition'] = f'{new_samples} new + {retry_count} retry'
            
            summary['datasets'].append(dataset_summary)
            
            print(f"\n数据集 {dataset_id}:")
            print(f"   样本数: {len(dataset):,}")
            if retry_count > 0:
                print(f"   重推样本: {retry_count:,}条")
            print(f"   相似度范围: [{max(similarities):.4f}, {min(similarities):.4f}]")
            print(f"   平均相似度: {sum(similarities)/len(similarities):.4f}")
            print(f"   >=阈值: {above_threshold:,} ({above_threshold/len(dataset)*100:.2f}%)")
        
        summary['total_samples'] = total_samples
        summary['total_retry_samples'] = total_retry
        
        # 保存汇总
        summary_path = f'{self.output_dir}/datasets_9_12_summary.json'
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        print(f"\n✅ 汇总报告已保存: {summary_path}")
        print(f"\n📊 总体统计:")
        print(f"   总样本数: {total_samples:,}")
        print(f"   重推样本: {total_retry:,}")
        
        # 更新进度标记
        progress_path = f'{self.output_dir}/progress_marker.json'
        with open(progress_path, 'w', encoding='utf-8') as f:
            json.dump({
                'last_dataset_id': 12,
                'next_start_index': 1977120,  # T89全部用完
                'total_processed': 1977120,
                'retry_samples_included': total_retry,
                'timestamp': pd.Timestamp.now().isoformat()
            }, f, indent=2)
        
        print(f"✅ 进度标记已更新: {progress_path}")
        print(f"   ⭐ T89所有数据已用完（1,977,120条）")
        print(f"   ⭐ 包含{total_retry:,}条重推样本")
        
        return summary


def main():
    """主函数"""
    print("="*70)
    print("全量推理数据集制作：9-12号数据集（v9提示词 + 失败样本重推）")
    print("="*70)
    
    T89_DIR = '/path/to/data/data/stage_10_3_relations_v2/T89'
    FAISS_DIR = '/path/to/data/data/camel_faiss_storage'
    OUTPUT_DIR = '/path/to/data/data/inference_datasets'
    PROMPT_V9_PATH = '/path/to/data/data/prompt/prompt_v9.txt'
    ORIGINAL_DATASETS_DIR = '/path/to/data/data/inference_datasets'
    INFERENCE_RESULTS_DIR = '/path/to/data/data/inference_result'
    
    START_GLOBAL_INDEX = 1320000  # 从1,320,000开始
    DATASET_SIZE = 165000
    
    # 创建生成器
    generator = Dataset_9_12_Generator(
        t89_dir=T89_DIR,
        faiss_dir=FAISS_DIR,
        output_dir=OUTPUT_DIR,
        prompt_v9_path=PROMPT_V9_PATH,
        original_datasets_dir=ORIGINAL_DATASETS_DIR,
        inference_results_dir=INFERENCE_RESULTS_DIR,
        start_global_index=START_GLOBAL_INDEX
    )
    
    # 生成数据集
    datasets_info = []
    
    # 生成9-11号数据集
    print(f"\n{'='*70}")
    print(f"阶段1：生成9-11号数据集（标准流程）")
    print(f"{'='*70}")
    
    for i, dataset_id in enumerate([9, 10, 11]):
        local_start_idx = i * DATASET_SIZE
        local_end_idx = local_start_idx + DATASET_SIZE
        
        dataset = generator.generate_dataset(dataset_id, local_start_idx, local_end_idx)
        dataset_path = generator.save_dataset(dataset, dataset_id)
        
        datasets_info.append({
            'dataset_id': dataset_id,
            'path': dataset_path
        })
    
    # 生成12号数据集（混合）
    print(f"\n{'='*70}")
    print(f"阶段2：生成12号数据集（新样本 + 失败样本）")
    print(f"{'='*70}")
    
    dataset_12 = generator.generate_dataset_12_mixed(new_sample_count=162120)
    dataset_12_path = generator.save_dataset(dataset_12, 12)
    
    datasets_info.append({
        'dataset_id': 12,
        'path': dataset_12_path
    })
    
    # 生成汇总报告
    summary = generator.generate_summary(datasets_info)
    
    print(f"\n{'='*70}")
    print(f"✅ 9-12号数据集制作完成！")
    print(f"{'='*70}")
    print(f"数据集目录: {OUTPUT_DIR}")
    print(f"提示词版本: v9")
    print(f"特殊说明: dataset_12包含39,501条失败样本重推")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    main()
