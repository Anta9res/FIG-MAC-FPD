#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
论文内重复率分析工具
分析单篇论文内部各字段的重复情况，包括字段内重复和字段间重复

作者：执行者
创建时间：2025-10-11
修正版本：基于规划者需求澄清重新设计
"""

import os
import re
import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
from collections import Counter
import warnings
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from difflib import SequenceMatcher
import warnings
warnings.filterwarnings('ignore')

# 尝试下载必要的NLTK数据
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('paper_internal_duplication_analysis.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class PaperInternalDuplicationAnalyzer:
    """论文内重复率分析工具"""
    
    def __init__(self, csv_file_path: str):
        self.csv_file_path = csv_file_path
        self.df = None
        self.original_count = 0
        
        # 核心分析字段列表
        self.core_analysis_fields = [
            'core_problem', 'related_work', 'preliminary_innovation_analysis',
            'research_question_1', 'simplified_research_question_1', 
            'solution_1', 'simplified_solution_1',
            'research_question_2', 'simplified_research_question_2', 
            'solution_2', 'simplified_solution_2',
            'framework_summary'
        ]
        
        # 字段对分析配置
        self.field_pairs_to_analyze = [
            ('core_problem', 'research_question_1'),
            ('core_problem', 'research_question_2'),
            ('research_question_1', 'simplified_research_question_1'),
            ('solution_1', 'simplified_solution_1'),
            ('research_question_2', 'simplified_research_question_2'),
            ('solution_2', 'simplified_solution_2'),
            ('related_work', 'preliminary_innovation_analysis'),
            ('research_question_1', 'solution_1'),
            ('research_question_2', 'solution_2')
        ]
        
        # 分析结果
        self.analysis_results = {
            'papers_analyzed': 0,
            'field_internal_duplications': [],
            'field_pair_similarities': [],
            'paper_duplication_scores': [],
            'high_duplication_papers': []
        }
        
        # 英文停用词
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            self.stop_words = set()
    
    def load_data(self) -> bool:
        """加载CSV数据"""
        try:
            logger.info(f"加载数据文件: {self.csv_file_path}")
            self.df = pd.read_csv(self.csv_file_path)
            self.original_count = len(self.df)
            
            logger.info(f"成功加载数据，总计 {self.original_count} 篇论文")
            logger.info(f"数据列数: {len(self.df.columns)}")
            
            # 检查必要字段
            required_columns = ['doi', 'title']
            missing_columns = [col for col in required_columns if col not in self.df.columns]
            if missing_columns:
                logger.warning(f"缺少必要列: {missing_columns}")
            
            # 检查分析字段
            missing_analysis_fields = [field for field in self.core_analysis_fields if field not in self.df.columns]
            if missing_analysis_fields:
                logger.warning(f"以下分析字段在数据中不存在: {missing_analysis_fields}")
                self.core_analysis_fields = [field for field in self.core_analysis_fields if field in self.df.columns]
                logger.info(f"实际可用的分析字段: {len(self.core_analysis_fields)} 个")
            
            return True
            
        except Exception as e:
            logger.error(f"加载数据失败: {e}")
            return False
    
    def preprocess_text(self, text: str) -> str:
        """文本预处理"""
        if not isinstance(text, str) or pd.isna(text):
            return ""
        
        # 转换为小写
        text = text.lower()
        
        # 移除多余的空白字符
        text = re.sub(r'\s+', ' ', text)
        
        # 移除特殊字符，保留基本标点
        text = re.sub(r'[^\w\s\-:.,;!?()]', '', text)
        
        return text.strip()
    
    def detect_field_internal_duplication(self, field_content: str) -> Dict[str, Any]:
        """检测字段内部重复率（阶段5.13）"""
        if not field_content or pd.isna(field_content):
            return {
                'duplication_rate': 0.0,
                'duplicate_sentences': [],
                'total_sentences': 0,
                'duplicate_count': 0
            }
        
        # 预处理文本
        processed_text = self.preprocess_text(field_content)
        
        # 分句
        try:
            sentences = sent_tokenize(processed_text)
        except:
            # 如果NLTK分句失败，使用简单的句号分割
            sentences = [s.strip() for s in processed_text.split('.') if s.strip()]
        
        if len(sentences) < 2:
            return {
                'duplication_rate': 0.0,
                'duplicate_sentences': [],
                'total_sentences': len(sentences),
                'duplicate_count': 0
            }
        
        # 检测重复句子
        duplicate_sentences = []
        sentence_counts = Counter()
        
        for sentence in sentences:
            sentence_clean = re.sub(r'[^\w\s]', '', sentence.lower()).strip()
            if len(sentence_clean) > 10:  # 只考虑有意义的句子
                sentence_counts[sentence_clean] += 1
        
        # 找出重复的句子
        for sentence, count in sentence_counts.items():
            if count > 1:
                duplicate_sentences.append({
                    'sentence': sentence,
                    'count': count
                })
        
        # 计算重复率
        total_sentences = len(sentences)
        duplicate_count = sum(item['count'] - 1 for item in duplicate_sentences)
        duplication_rate = duplicate_count / total_sentences if total_sentences > 0 else 0.0
        
        return {
            'duplication_rate': duplication_rate,
            'duplicate_sentences': duplicate_sentences,
            'total_sentences': total_sentences,
            'duplicate_count': duplicate_count
        }
    
    def calculate_text_similarity(self, text1: str, text2: str) -> float:
        """计算两个文本的相似度"""
        if not text1 or not text2 or pd.isna(text1) or pd.isna(text2):
            return 0.0
        
        # 预处理文本
        processed_text1 = self.preprocess_text(text1)
        processed_text2 = self.preprocess_text(text2)
        
        if not processed_text1 or not processed_text2:
            return 0.0
        
        # 方法1：使用SequenceMatcher计算字符级相似度
        char_similarity = SequenceMatcher(None, processed_text1, processed_text2).ratio()
        
        # 方法2：使用TF-IDF + 余弦相似度
        try:
            vectorizer = TfidfVectorizer(
                stop_words='english',
                ngram_range=(1, 2),
                min_df=1,
                max_features=1000
            )
            
            tfidf_matrix = vectorizer.fit_transform([processed_text1, processed_text2])
            cosine_sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            
            # 组合两种相似度，权重分配
            combined_similarity = 0.4 * char_similarity + 0.6 * cosine_sim
            
        except:
            # 如果TF-IDF失败，只使用字符相似度
            combined_similarity = char_similarity
        
        return combined_similarity
    
    def detect_inter_field_duplication(self, paper_fields: Dict[str, str]) -> List[Dict[str, Any]]:
        """检测字段间重复率（阶段5.14）"""
        field_similarities = []
        
        for field1, field2 in self.field_pairs_to_analyze:
            if field1 in paper_fields and field2 in paper_fields:
                content1 = paper_fields.get(field1, "")
                content2 = paper_fields.get(field2, "")
                
                similarity = self.calculate_text_similarity(content1, content2)
                
                field_similarities.append({
                    'field1': field1,
                    'field2': field2,
                    'similarity': similarity,
                    'content1_length': len(str(content1)) if content1 else 0,
                    'content2_length': len(str(content2)) if content2 else 0
                })
        
        return field_similarities
    
    def calculate_paper_duplication_score(self, paper_data: Dict[str, Any]) -> Dict[str, Any]:
        """计算论文内综合重复评分（阶段5.15）"""
        
        # 获取论文字段
        paper_fields = {}
        for field in self.core_analysis_fields:
            if field in paper_data:
                paper_fields[field] = paper_data[field]
        
        # 1. 计算字段内重复率
        field_internal_scores = []
        for field, content in paper_fields.items():
            internal_dup = self.detect_field_internal_duplication(content)
            field_internal_scores.append({
                'field': field,
                'internal_duplication_rate': internal_dup['duplication_rate'],
                'duplicate_count': internal_dup['duplicate_count'],
                'total_sentences': internal_dup['total_sentences']
            })
        
        # 2. 计算字段间重复率
        inter_field_similarities = self.detect_inter_field_duplication(paper_fields)
        
        # 3. 计算综合评分
        # 字段内重复率平均值
        avg_internal_duplication = np.mean([score['internal_duplication_rate'] 
                                          for score in field_internal_scores]) if field_internal_scores else 0.0
        
        # 字段间相似度平均值
        avg_inter_field_similarity = np.mean([sim['similarity'] 
                                            for sim in inter_field_similarities]) if inter_field_similarities else 0.0
        
        # 高相似度字段对数量
        high_similarity_pairs = len([sim for sim in inter_field_similarities if sim['similarity'] > 0.7])
        
        # 综合重复评分 (0-1之间)
        comprehensive_score = 0.4 * avg_internal_duplication + 0.6 * avg_inter_field_similarity
        
        return {
            'doi': paper_data.get('doi', 'Unknown'),
            'title': str(paper_data.get('title', 'Unknown'))[:100] + '...' if len(str(paper_data.get('title', ''))) > 100 else str(paper_data.get('title', 'Unknown')),
            'conference': paper_data.get('conference', 'Unknown'),
            'year': paper_data.get('year', 'Unknown'),
            'venue': paper_data.get('venue', 'Unknown'),
            'comprehensive_duplication_score': comprehensive_score,
            'avg_internal_duplication': avg_internal_duplication,
            'avg_inter_field_similarity': avg_inter_field_similarity,
            'high_similarity_pairs_count': high_similarity_pairs,
            'field_internal_scores': field_internal_scores,
            'inter_field_similarities': inter_field_similarities,
            'total_analysis_fields': len(paper_fields)
        }
    
    def analyze_all_papers(self) -> bool:
        """分析所有论文的内部重复率"""
        logger.info("开始分析所有论文的内部重复率...")
        
        analyzed_count = 0
        
        for idx, row in self.df.iterrows():
            try:
                # 转换为字典格式
                paper_data = row.to_dict()
                
                # 计算论文重复评分
                duplication_analysis = self.calculate_paper_duplication_score(paper_data)
                
                # 保存结果
                self.analysis_results['paper_duplication_scores'].append(duplication_analysis)
                
                analyzed_count += 1
                
                # 每处理100篇论文输出一次进度
                if analyzed_count % 100 == 0:
                    logger.info(f"已分析 {analyzed_count}/{self.original_count} 篇论文")
                
            except Exception as e:
                logger.error(f"分析论文 {row.get('doi', 'Unknown')} 时出错: {e}")
                continue
        
        self.analysis_results['papers_analyzed'] = analyzed_count
        logger.info(f"论文内重复率分析完成，共分析 {analyzed_count} 篇论文")
        
        return True
    
    def identify_high_duplication_papers(self, threshold: float = 0.5) -> List[Dict[str, Any]]:
        """识别高重复率论文（阶段5.16）"""
        logger.info(f"识别重复率阈值 > {threshold} 的高重复率论文...")
        
        # 按综合重复评分排序
        sorted_papers = sorted(
            self.analysis_results['paper_duplication_scores'],
            key=lambda x: x['comprehensive_duplication_score'],
            reverse=True
        )
        
        # 筛选高重复率论文
        high_duplication_papers = [
            paper for paper in sorted_papers 
            if paper['comprehensive_duplication_score'] > threshold
        ]
        
        self.analysis_results['high_duplication_papers'] = high_duplication_papers
        
        logger.info(f"识别到 {len(high_duplication_papers)} 篇高重复率论文")
        return high_duplication_papers
    
    def generate_comprehensive_report(self) -> str:
        """生成综合分析报告"""
        
        total_papers = self.analysis_results['papers_analyzed']
        high_dup_papers = len(self.analysis_results['high_duplication_papers'])
        
        # 计算统计信息
        scores = [paper['comprehensive_duplication_score'] for paper in self.analysis_results['paper_duplication_scores']]
        avg_score = np.mean(scores) if scores else 0.0
        max_score = np.max(scores) if scores else 0.0
        min_score = np.min(scores) if scores else 0.0
        
        # 分级统计
        high_level = len([s for s in scores if s > 0.7])
        medium_level = len([s for s in scores if 0.3 < s <= 0.7])
        low_level = len([s for s in scores if s <= 0.3])
        
        report = f"""
论文内重复率分析综合报告
========================
分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
数据文件: {os.path.basename(self.csv_file_path)}

分析概况:
- 总论文数: {self.original_count}
- 成功分析: {total_papers}
- 分析成功率: {(total_papers/self.original_count)*100:.2f}%

重复率统计:
- 平均重复评分: {avg_score:.4f}
- 最高重复评分: {max_score:.4f}
- 最低重复评分: {min_score:.4f}
- 高重复率论文数 (>0.5): {high_dup_papers}
- 高重复率比例: {(high_dup_papers/total_papers)*100:.2f}%

重复率分级分布:
- 高重复率 (>0.7): {high_level} 篇 ({(high_level/total_papers)*100:.2f}%)
- 中重复率 (0.3-0.7): {medium_level} 篇 ({(medium_level/total_papers)*100:.2f}%)
- 低重复率 (≤0.3): {low_level} 篇 ({(low_level/total_papers)*100:.2f}%)

高重复率论文排名 (前20名):
"""
        
        # 添加高重复率论文排名
        for i, paper in enumerate(self.analysis_results['high_duplication_papers'][:20], 1):
            report += f"{i:2d}. 综合评分: {paper['comprehensive_duplication_score']:.4f} | DOI: {paper['doi']}\n"
            report += f"    会议: {paper['conference']}-{paper['year']}-{paper['venue']}\n"
            report += f"    标题: {paper['title']}\n"
            report += f"    字段内重复: {paper['avg_internal_duplication']:.4f} | 字段间相似: {paper['avg_inter_field_similarity']:.4f}\n"
            report += f"    高相似字段对: {paper['high_similarity_pairs_count']} 对\n\n"
        
        if len(self.analysis_results['high_duplication_papers']) > 20:
            report += f"... 还有 {len(self.analysis_results['high_duplication_papers']) - 20} 篇高重复率论文\n\n"
        
        report += f"数据质量评估:\n"
        if avg_score < 0.3:
            report += f"✅ 整体重复率较低，数据质量良好\n"
        elif avg_score < 0.5:
            report += f"⚠️ 整体重复率中等，建议关注高重复率论文\n"
        else:
            report += f"❌ 整体重复率较高，建议进一步清理数据\n"
        
        if high_dup_papers < total_papers * 0.1:
            report += f"✅ 高重复率论文比例较低 (<10%)\n"
        else:
            report += f"⚠️ 高重复率论文比例较高 (≥10%)，建议重点处理\n"
        
        return report
    
    def save_results(self):
        """保存所有分析结果"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 保存详细的重复率分析结果
        if self.analysis_results['paper_duplication_scores']:
            # 准备详细数据
            detailed_data = []
            for paper in self.analysis_results['paper_duplication_scores']:
                row_data = {
                    'doi': paper['doi'],
                    'title': paper['title'],
                    'conference': paper['conference'],
                    'year': paper['year'],
                    'venue': paper['venue'],
                    'comprehensive_duplication_score': paper['comprehensive_duplication_score'],
                    'avg_internal_duplication': paper['avg_internal_duplication'],
                    'avg_inter_field_similarity': paper['avg_inter_field_similarity'],
                    'high_similarity_pairs_count': paper['high_similarity_pairs_count'],
                    'total_analysis_fields': paper['total_analysis_fields']
                }
                
                # 添加字段内重复详情
                for field_score in paper['field_internal_scores']:
                    row_data[f"{field_score['field']}_internal_dup"] = field_score['internal_duplication_rate']
                
                # 添加字段间相似度详情
                for sim in paper['inter_field_similarities']:
                    pair_name = f"{sim['field1']}_vs_{sim['field2']}"
                    row_data[f"{pair_name}_similarity"] = sim['similarity']
                
                detailed_data.append(row_data)
            
            detailed_df = pd.DataFrame(detailed_data)
            detailed_file = f"paper_internal_duplication_analysis_{timestamp}.csv"
            detailed_df.to_csv(detailed_file, index=False, encoding='utf-8')
            logger.info(f"详细分析结果已保存: {detailed_file}")
        
        # 保存高重复率论文排名
        if self.analysis_results['high_duplication_papers']:
            ranking_data = []
            for paper in self.analysis_results['high_duplication_papers']:
                ranking_data.append({
                    'doi': paper['doi'],
                    'title': paper['title'],
                    'conference': paper['conference'],
                    'year': paper['year'],
                    'venue': paper['venue'],
                    'comprehensive_duplication_score': paper['comprehensive_duplication_score'],
                    'avg_internal_duplication': paper['avg_internal_duplication'],
                    'avg_inter_field_similarity': paper['avg_inter_field_similarity'],
                    'high_similarity_pairs_count': paper['high_similarity_pairs_count']
                })
            
            ranking_df = pd.DataFrame(ranking_data)
            ranking_file = f"high_duplication_papers_ranking_{timestamp}.csv"
            ranking_df.to_csv(ranking_file, index=False, encoding='utf-8')
            logger.info(f"高重复率论文排名已保存: {ranking_file}")
        
        # 保存综合报告
        report = self.generate_comprehensive_report()
        report_file = f"paper_internal_duplication_report_{timestamp}.txt"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        logger.info(f"综合报告已保存: {report_file}")
        logger.info(report)
    
    def run_full_analysis(self) -> bool:
        """运行完整的论文内重复率分析流程"""
        logger.info("开始论文内重复率分析流程...")
        
        # 分析所有论文
        if not self.analyze_all_papers():
            logger.error("论文分析失败")
            return False
        
        # 识别高重复率论文
        self.identify_high_duplication_papers(threshold=0.5)
        
        # 保存所有结果
        self.save_results()
        
        logger.info("论文内重复率分析流程完成！")
        return True


def main():
    """主函数"""
    csv_file_path = r"<LOCAL_WIN_PATH>\Desktop\Fine-grained_Paper_Dataset\data\merged_csv\all_merged.csv"
    
    logger.info("开始论文内重复率分析...")
    
    analyzer = PaperInternalDuplicationAnalyzer(csv_file_path)
    
    if not analyzer.load_data():
        logger.error("数据加载失败，退出程序")
        return
    
    success = analyzer.run_full_analysis()
    
    if success:
        logger.info("论文内重复率分析成功完成！")
    else:
        logger.error("分析失败，请查看日志获取详细信息。")


if __name__ == "__main__":
    main()
