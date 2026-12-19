#!/usr/bin/env python3
"""
全量推理数据集制作：1-4号数据集（优化版）
预先构建所有映射，大幅提升速度
"""
import pandas as pd
import json
import os
import glob
import pickle
from tqdm import tqdm

class OptimizedInferenceDatasetGenerator:
    """优化的推理数据集生成器"""
    
    def __init__(self, t89_dir, faiss_dir, output_dir, prompt_template_path):
        self.t89_dir = t89_dir
        self.faiss_dir = faiss_dir
        self.output_dir = output_dir
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 读取v8提示词模板
        with open(prompt_template_path, 'r', encoding='utf-8') as f:
            self.prompt_template = f.read()
        
        print("🚀 初始化优化版数据集生成器...")
        
        # 预先构建所有映射
        self.build_all_mappings()
        
        # 读取并排序T89数据
        self.load_and_sort_t89_data()
    
    def build_all_mappings(self):
        """预先构建所有映射表"""
        print("\n📂 构建映射表...")
        
        # 加载abstract元数据
        abstract_path = f'{self.faiss_dir}/paper/abstract/paper_abstract.metadata'
        with open(abstract_path, 'rb') as f:
            abstract_metadata = pickle.load(f)
        
        # 加载core_problem元数据
        core_problem_path = f'{self.faiss_dir}/paper/core_problem/paper_core_problem.metadata'
        with open(core_problem_path, 'rb') as f:
            core_problem_metadata = pickle.load(f)
        
        # 加载solution元数据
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
        
        print(f"   ✅ Paper映射: {len(self.paper_to_abstract)} 个abstract, {len(self.paper_to_core_problem)} 个core_problem")
        
        # 构建solution_id -> (text, paper_id)映射
        print(f"   🔄 构建solution映射...")
        self.solution_id_to_info = {}
        
        for uuid, payload in solution_metadata['payloads'].items():
            paper_id = payload.get('paper_id', '')
            text = payload.get('text', '')
            # solution_id格式：paper_id_uuid前8位
            solution_id = f"{paper_id}_{uuid[:8]}"
            self.solution_id_to_info[solution_id] = {
                'text': text,
                'paper_id': paper_id
            }
        
        print(f"   ✅ Solution映射: {len(self.solution_id_to_info)} 个solution")
    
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
        
        print(f"   ✅ 排序完成")
        print(f"      最高相似度: {self.df_sorted.iloc[0]['similarity']:.4f}")
        print(f"      最低相似度: {self.df_sorted.iloc[-1]['similarity']:.4f}")
        print(f"      中位数: {self.df_sorted.iloc[len(self.df_sorted)//2]['similarity']:.4f}")
    
    def generate_instruction(self, paper_a_id, paper_b_id, solution_text):
        """生成v8格式的instruction（优化版）"""
        # 从预构建的映射获取文本（快速）
        abstract_a = self.paper_to_abstract.get(paper_a_id, '')
        core_problem_a = self.paper_to_core_problem.get(paper_a_id, '')
        abstract_b = self.paper_to_abstract.get(paper_b_id, '')
        
        # 构建INPUT_PLACEHOLDER内容
        input_content = f"""
**Paper A (Problem Paper)**

**Abstract**: {abstract_a}

**Core Problem**: {core_problem_a}

---

**Paper B (Solution Paper)**

**Abstract**: {abstract_b}

**Solution**: {solution_text}
"""
        
        # 替换占位符
        instruction = self.prompt_template.replace('{INPUT_PLACEHOLDER}', input_content)
        
        return instruction
    
    def calculate_rank_in_solution(self, solution_id, similarity):
        """计算该关系在solution的所有关系中的排名"""
        solution_relations = self.df_sorted[self.df_sorted['solution_id'] == solution_id]
        rank = (solution_relations['similarity'] > similarity).sum() + 1
        return int(rank)
    
    def generate_dataset(self, dataset_id, start_idx, end_idx):
        """生成单个数据集（优化版）"""
        print(f"\n{'='*70}")
        print(f"🔨 生成数据集 {dataset_id}")
        print(f"{'='*70}")
        print(f"索引范围: [{start_idx}, {end_idx})")
        print(f"样本数: {end_idx - start_idx:,}")
        
        df_segment = self.df_sorted.iloc[start_idx:end_idx]
        
        print(f"相似度范围: [{df_segment.iloc[0]['similarity']:.4f}, "
              f"{df_segment.iloc[-1]['similarity']:.4f}]")
        
        # 生成数据集
        dataset = []
        
        print(f"\n🔄 生成instruction...")
        for i in tqdm(range(len(df_segment)), desc="   处理"):
            row = df_segment.iloc[i]
            solution_id = row['solution_id']
            paper_id = row['paper_id']
            similarity = row['similarity']
            
            # 从预构建的映射快速获取solution信息
            solution_info = self.solution_id_to_info.get(solution_id, {'text': '', 'paper_id': ''})
            solution_text = solution_info['text']
            solution_paper_id = solution_info['paper_id']
            
            # 生成instruction
            instruction = self.generate_instruction(
                paper_a_id=paper_id,
                paper_b_id=solution_paper_id,
                solution_text=solution_text
            )
            
            # 计算排名
            rank_in_solution = self.calculate_rank_in_solution(solution_id, similarity)
            
            # 判断是否>=阈值
            above_threshold = similarity >= 0.5788
            
            # 构建数据样本
            sample = {
                'instruction': instruction,
                'input': '',
                'output': '',
                'metadata': {
                    'dataset_id': dataset_id,
                    'sample_index': i,
                    'global_index': start_idx + i,
                    'question_paper_id': paper_id,
                    'solution_paper_id': solution_paper_id,
                    'solution_id': solution_id,
                    'similarity': float(similarity),
                    'rank_in_solution': rank_in_solution,
                    'above_threshold': above_threshold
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
            'dataset_size': 165000,
            'total_samples': len(datasets_info) * 165000,
            'source': f'T89 ({len(self.df_all):,} relations)',
            'threshold': 0.5788,
            'prompt_version': 'v8',
            'datasets': []
        }
        
        for info in datasets_info:
            dataset_path = info['path']
            dataset_id = info['dataset_id']
            
            with open(dataset_path, 'r', encoding='utf-8') as f:
                dataset = json.load(f)
            
            # 统计
            similarities = [item['metadata']['similarity'] for item in dataset]
            above_threshold = sum(1 for item in dataset if item['metadata']['above_threshold'])
            
            summary['datasets'].append({
                'dataset_id': dataset_id,
                'samples': len(dataset),
                'global_index_range': [info['start_idx'], info['end_idx']],
                'similarity_range': [min(similarities), max(similarities)],
                'similarity_mean': sum(similarities) / len(similarities),
                'above_threshold': above_threshold,
                'above_threshold_pct': above_threshold / len(dataset) * 100,
                'file_path': dataset_path
            })
            
            print(f"\n数据集 {dataset_id}:")
            print(f"   样本数: {len(dataset):,}")
            print(f"   相似度范围: [{min(similarities):.4f}, {max(similarities):.4f}]")
            print(f"   平均相似度: {sum(similarities)/len(similarities):.4f}")
            print(f"   >=阈值: {above_threshold:,} ({above_threshold/len(dataset)*100:.2f}%)")
        
        # 保存汇总
        summary_path = f'{self.output_dir}/datasets_1_4_summary.json'
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        print(f"\n✅ 汇总报告已保存: {summary_path}")
        
        # 保存进度标记（用于后续数据集）
        progress_path = f'{self.output_dir}/progress_marker.json'
        with open(progress_path, 'w', encoding='utf-8') as f:
            json.dump({
                'last_dataset_id': 4,
                'next_start_index': 4 * 165000,
                'total_processed': 4 * 165000,
                'timestamp': pd.Timestamp.now().isoformat()
            }, f, indent=2)
        
        print(f"✅ 进度标记已保存: {progress_path}")
        print(f"   下一批数据集将从索引 {4 * 165000:,} 开始")
        
        return summary


def main():
    """主函数"""
    print("="*70)
    print("全量推理数据集制作：1-4号数据集（优化版）")
    print("="*70)
    
    # 配置参数
    T89_DIR = '/path/to/data/data/stage_10_3_relations_v2/T89'
    FAISS_DIR = '/path/to/data/data/camel_faiss_storage'
    OUTPUT_DIR = '/path/to/data/data/inference_datasets'
    PROMPT_PATH = '/path/to/data/data/prompt/prompt_v8.txt'
    
    DATASET_SIZE = 165000
    DATASETS = [1, 2, 3, 4]
    
    # 创建生成器
    generator = OptimizedInferenceDatasetGenerator(
        t89_dir=T89_DIR,
        faiss_dir=FAISS_DIR,
        output_dir=OUTPUT_DIR,
        prompt_template_path=PROMPT_PATH
    )
    
    # 生成数据集
    datasets_info = []
    
    for dataset_id in DATASETS:
        start_idx = (dataset_id - 1) * DATASET_SIZE
        end_idx = start_idx + DATASET_SIZE
        
        # 生成数据集
        dataset = generator.generate_dataset(dataset_id, start_idx, end_idx)
        
        # 保存数据集
        dataset_path = generator.save_dataset(dataset, dataset_id)
        
        # 记录信息
        datasets_info.append({
            'dataset_id': dataset_id,
            'start_idx': start_idx,
            'end_idx': end_idx,
            'path': dataset_path
        })
    
    # 生成汇总报告
    summary = generator.generate_summary(datasets_info)
    
    print(f"\n{'='*70}")
    print(f"✅ 1-4号数据集制作完成！")
    print(f"{'='*70}")
    print(f"总样本数: {len(DATASETS) * DATASET_SIZE:,}")
    print(f"数据集目录: {OUTPUT_DIR}")
    print(f"下一批起始索引: {4 * DATASET_SIZE:,}")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    main()
