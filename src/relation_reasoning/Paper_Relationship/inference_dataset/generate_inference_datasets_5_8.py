#!/usr/bin/env python3
"""
全量推理数据集制作：5-8号数据集（极速版）
从索引660,000开始，继续后续660,000个样本
"""
import pandas as pd
import json
import os
import glob
import pickle
from tqdm import tqdm

class FastInferenceDatasetGenerator:
    """极速版推理数据集生成器"""
    
    def __init__(self, t89_dir, faiss_dir, output_dir, prompt_template_path, start_global_index=660000):
        self.t89_dir = t89_dir
        self.faiss_dir = faiss_dir
        self.output_dir = output_dir
        self.start_global_index = start_global_index
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 读取v8提示词模板
        with open(prompt_template_path, 'r', encoding='utf-8') as f:
            self.prompt_template = f.read()
        
        print(f"🚀 初始化5-8号数据集生成器...")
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
        
        # ⭐ 从索引660,000开始切片，取660,000个样本（索引660,000到1,319,999）
        print(f"\n   🔄 切片数据（索引 {self.start_global_index:,} 到 {self.start_global_index + 660000 - 1:,}）...")
        self.df_sorted = self.df_sorted.iloc[self.start_global_index:self.start_global_index + 660000].reset_index(drop=True)
        
        print(f"   ✅ 切片完成，当前数据集大小: {len(self.df_sorted):,}")
        print(f"      最高相似度: {self.df_sorted.iloc[0]['similarity']:.4f}")
        print(f"      最低相似度: {self.df_sorted.iloc[-1]['similarity']:.4f}")
        print(f"      中位数: {self.df_sorted.iloc[len(self.df_sorted)//2]['similarity']:.4f}")
    
    def precompute_ranks(self):
        """预先计算所有关系的排名"""
        print("\n📊 预先计算排名...")
        
        # 为每个solution的关系添加排名
        print("   🔄 按solution分组并排名...")
        self.df_sorted['rank_in_solution'] = self.df_sorted.groupby('solution_id')['similarity'].rank(
            method='first', ascending=False
        ).astype(int)
        
        print(f"   ✅ 排名计算完成")
    
    def generate_instruction(self, paper_a_id, solution_text):
        """生成v8格式的instruction（Paper B只包含solution）"""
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
        
        instruction = self.prompt_template.replace('{INPUT_PLACEHOLDER}', input_content)
        return instruction
    
    def generate_dataset(self, dataset_id, start_idx, end_idx):
        """生成单个数据集（极速版）"""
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
        
        print(f"\n🔄 生成instruction...")
        for i in tqdm(range(len(df_segment)), desc="   处理"):
            row = df_segment.iloc[i]
            solution_id = row['solution_id']
            paper_id = row['paper_id']
            similarity = row['similarity']
            rank_in_solution = row['rank_in_solution']  # 直接读取预计算的排名
            
            # 从预构建的映射快速获取solution信息
            solution_info = self.solution_id_to_info.get(solution_id, {'text': '', 'paper_id': ''})
            solution_text = solution_info['text']
            
            # 生成instruction（Paper B只包含solution，不包含abstract）
            instruction = self.generate_instruction(
                paper_a_id=paper_id,
                solution_text=solution_text
            )
            
            # 判断是否>=阈值
            above_threshold = bool(similarity >= 0.5788)
            
            # 构建数据样本（metadata不包含solution_paper_id）
            # ⭐ global_index = start_global_index + start_idx + i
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
            'start_global_index': self.start_global_index,
            'source': f'T89 ({len(self.df_all):,} relations, slice [{self.start_global_index}, {self.start_global_index + 660000}))',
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
                'global_index_range': [info['global_start'], info['global_end']],
                'similarity_range': [min(similarities), max(similarities)],
                'similarity_mean': sum(similarities) / len(similarities),
                'above_threshold': above_threshold,
                'above_threshold_pct': above_threshold / len(dataset) * 100,
                'file_path': dataset_path
            })
            
            print(f"\n数据集 {dataset_id}:")
            print(f"   样本数: {len(dataset):,}")
            print(f"   全局索引: [{info['global_start']:,}, {info['global_end']:,})")
            print(f"   相似度范围: [{min(similarities):.4f}, {max(similarities):.4f}]")
            print(f"   平均相似度: {sum(similarities)/len(similarities):.4f}")
            print(f"   >=阈值: {above_threshold:,} ({above_threshold/len(dataset)*100:.2f}%)")
        
        # 保存汇总
        summary_path = f'{self.output_dir}/datasets_5_8_summary.json'
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        print(f"\n✅ 汇总报告已保存: {summary_path}")
        
        # 更新进度标记
        progress_path = f'{self.output_dir}/progress_marker.json'
        with open(progress_path, 'w', encoding='utf-8') as f:
            json.dump({
                'last_dataset_id': 8,
                'next_start_index': self.start_global_index + 660000,
                'total_processed': self.start_global_index + 660000,
                'timestamp': pd.Timestamp.now().isoformat()
            }, f, indent=2)
        
        print(f"✅ 进度标记已更新: {progress_path}")
        print(f"   ⭐ 下一批数据集将从索引 {self.start_global_index + 660000:,} 开始（不重复）")
        
        return summary


def main():
    """主函数"""
    print("="*70)
    print("全量推理数据集制作：5-8号数据集（极速版）")
    print("="*70)
    
    T89_DIR = '/path/to/data/data/stage_10_3_relations_v2/T89'
    FAISS_DIR = '/path/to/data/data/camel_faiss_storage'
    OUTPUT_DIR = '/path/to/data/data/inference_datasets'
    PROMPT_PATH = '/path/to/data/data/prompt/prompt_v8.txt'
    
    START_GLOBAL_INDEX = 660000  # ⭐ 从660,000开始
    DATASET_SIZE = 165000
    DATASETS = [5, 6, 7, 8]  # ⭐ 数据集5-8
    
    # 创建生成器
    generator = FastInferenceDatasetGenerator(
        t89_dir=T89_DIR,
        faiss_dir=FAISS_DIR,
        output_dir=OUTPUT_DIR,
        prompt_template_path=PROMPT_PATH,
        start_global_index=START_GLOBAL_INDEX
    )
    
    # 生成数据集
    datasets_info = []
    
    for i, dataset_id in enumerate(DATASETS):
        # 局部索引（相对于切片后的df_sorted）
        local_start_idx = i * DATASET_SIZE
        local_end_idx = local_start_idx + DATASET_SIZE
        
        # 全局索引
        global_start_idx = START_GLOBAL_INDEX + local_start_idx
        global_end_idx = START_GLOBAL_INDEX + local_end_idx
        
        dataset = generator.generate_dataset(dataset_id, local_start_idx, local_end_idx)
        dataset_path = generator.save_dataset(dataset, dataset_id)
        
        datasets_info.append({
            'dataset_id': dataset_id,
            'local_start': local_start_idx,
            'local_end': local_end_idx,
            'global_start': global_start_idx,
            'global_end': global_end_idx,
            'path': dataset_path
        })
    
    # 生成汇总报告
    summary = generator.generate_summary(datasets_info)
    
    print(f"\n{'='*70}")
    print(f"✅ 5-8号数据集制作完成！")
    print(f"{'='*70}")
    print(f"总样本数: {len(DATASETS) * DATASET_SIZE:,}")
    print(f"全局索引范围: [{START_GLOBAL_INDEX:,}, {START_GLOBAL_INDEX + len(DATASETS) * DATASET_SIZE:,})")
    print(f"数据集目录: {OUTPUT_DIR}")
    print(f"下一批起始索引: {START_GLOBAL_INDEX + len(DATASETS) * DATASET_SIZE:,}")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    main()
