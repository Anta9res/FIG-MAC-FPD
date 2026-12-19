#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
综合数据清理工具
对all_merged.csv进行全面的数据质量检查和清理

作者：执行者
创建时间：2025-10-11
"""

import pandas as pd
import numpy as np
import logging
import chardet
import shutil
from datetime import datetime
from typing import Dict, List, Any

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('comprehensive_data_cleaning.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ComprehensiveDataCleaner:
    """综合数据清理工具"""
    
    def __init__(self, csv_file_path: str):
        self.csv_file_path = csv_file_path
        self.df = None
        self.original_count = 0
        self.final_count = 0
        
        # 核心字段列表
        self.core_fields = [
            'core_problem', 'related_work', 'preliminary_innovation_analysis',
            'research_question_1', 'simplified_research_question_1', 
            'solution_1', 'simplified_solution_1',
            'research_question_2', 'simplified_research_question_2', 
            'solution_2', 'simplified_solution_2',
            'framework_summary'
        ]
        
        # 清理统计
        self.cleaning_stats = {
            'original_count': 0,
            'duplicate_dois_removed': 0,
            'empty_field_papers_removed': 0,
            'final_count': 0,
            'removed_duplicate_dois': [],
            'removed_empty_field_papers': []
        }
    
    def detect_file_encoding(self) -> Dict[str, Any]:
        """检测文件编码"""
        logger.info("=== 阶段1：检测文件编码 ===")
        
        try:
            with open(self.csv_file_path, 'rb') as f:
                raw_data = f.read(50000)  # 读取前50KB进行检测
                
            encoding_result = chardet.detect(raw_data)
            
            logger.info(f"检测到的编码: {encoding_result['encoding']}")
            logger.info(f"置信度: {encoding_result['confidence']:.2%}")
            
            return encoding_result
            
        except Exception as e:
            logger.error(f"编码检测失败: {e}")
            return {'encoding': 'utf-8', 'confidence': 0.0}
    
    def load_data(self) -> bool:
        """加载数据"""
        try:
            # 检测编码
            encoding_info = self.detect_file_encoding()
            
            logger.info(f"加载数据文件: {self.csv_file_path}")
            
            # 尝试使用检测到的编码加载
            try:
                self.df = pd.read_csv(self.csv_file_path, encoding=encoding_info['encoding'])
            except:
                # 如果失败，尝试UTF-8
                logger.warning("使用检测编码失败，尝试UTF-8")
                self.df = pd.read_csv(self.csv_file_path, encoding='utf-8')
            
            self.original_count = len(self.df)
            self.cleaning_stats['original_count'] = self.original_count
            
            logger.info(f"成功加载数据，总计 {self.original_count} 篇论文")
            logger.info(f"数据列数: {len(self.df.columns)}")
            
            return True
            
        except Exception as e:
            logger.error(f"加载数据失败: {e}")
            return False
    
    def remove_duplicate_dois(self) -> bool:
        """删除重复DOI论文"""
        logger.info("=== 阶段2：DOI重复检查和去重 ===")
        
        try:
            # 检查DOI重复情况
            initial_count = len(self.df)
            
            # 找出重复的DOI
            doi_counts = self.df['doi'].value_counts()
            duplicate_dois = doi_counts[doi_counts > 1]
            
            logger.info(f"发现 {len(duplicate_dois)} 个重复DOI，涉及 {duplicate_dois.sum()} 篇论文")
            
            if len(duplicate_dois) > 0:
                # 记录重复DOI详情
                for doi, count in duplicate_dois.items():
                    duplicate_papers = self.df[self.df['doi'] == doi]
                    self.cleaning_stats['removed_duplicate_dois'].append({
                        'doi': doi,
                        'duplicate_count': count,
                        'titles': duplicate_papers['title'].tolist()
                    })
                    logger.info(f"重复DOI: {doi} (出现{count}次)")
                
                # 去除重复，保留第一次出现的
                self.df = self.df.drop_duplicates(subset=['doi'], keep='first').reset_index(drop=True)
                
                removed_count = initial_count - len(self.df)
                self.cleaning_stats['duplicate_dois_removed'] = removed_count
                
                logger.info(f"删除了 {removed_count} 篇重复DOI论文")
                logger.info(f"去重后论文数: {len(self.df)}")
            else:
                logger.info("未发现重复DOI")
            
            return True
            
        except Exception as e:
            logger.error(f"DOI去重失败: {e}")
            return False
    
    def remove_empty_field_papers(self) -> bool:
        """删除核心字段为空的论文"""
        logger.info("=== 阶段3：核心字段空值检查和清理 ===")
        
        try:
            initial_count = len(self.df)
            
            # 检查核心字段
            missing_core_fields = [field for field in self.core_fields if field not in self.df.columns]
            if missing_core_fields:
                logger.warning(f"以下核心字段在数据中不存在: {missing_core_fields}")
                # 只检查存在的核心字段
                available_core_fields = [field for field in self.core_fields if field in self.df.columns]
            else:
                available_core_fields = self.core_fields
            
            logger.info(f"检查 {len(available_core_fields)} 个核心字段的空值情况")
            
            # 找出包含空核心字段的论文
            papers_to_remove = []
            
            for idx, row in self.df.iterrows():
                empty_fields = []
                
                for field in available_core_fields:
                    value = row[field]
                    # 检查是否为空值
                    if (pd.isna(value) or 
                        (isinstance(value, str) and value.strip() == '') or
                        str(value).lower() in ['nan', 'none', 'null']):
                        empty_fields.append(field)
                
                if empty_fields:
                    paper_info = {
                        'index': idx,
                        'doi': row.get('doi', 'Unknown'),
                        'title': str(row.get('title', 'Unknown'))[:100] + '...' if len(str(row.get('title', ''))) > 100 else str(row.get('title', 'Unknown')),
                        'empty_fields': empty_fields
                    }
                    papers_to_remove.append(paper_info)
                    self.cleaning_stats['removed_empty_field_papers'].append(paper_info)
            
            if papers_to_remove:
                logger.info(f"发现 {len(papers_to_remove)} 篇论文包含空核心字段")
                
                # 记录详情
                for paper in papers_to_remove[:10]:  # 只显示前10篇
                    logger.info(f"将删除: DOI={paper['doi']}, 空字段={', '.join(paper['empty_fields'])}")
                
                if len(papers_to_remove) > 10:
                    logger.info(f"... 还有 {len(papers_to_remove) - 10} 篇论文")
                
                # 删除这些论文
                indices_to_remove = [paper['index'] for paper in papers_to_remove]
                self.df = self.df.drop(indices_to_remove).reset_index(drop=True)
                
                removed_count = len(papers_to_remove)
                self.cleaning_stats['empty_field_papers_removed'] = removed_count
                
                logger.info(f"删除了 {removed_count} 篇包含空核心字段的论文")
                logger.info(f"清理后论文数: {len(self.df)}")
            else:
                logger.info("未发现包含空核心字段的论文")
            
            return True
            
        except Exception as e:
            logger.error(f"空字段清理失败: {e}")
            return False
    
    def backup_original_file(self) -> bool:
        """备份原始文件"""
        try:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            backup_path = f"{self.csv_file_path}.backup_{timestamp}"
            
            shutil.copy2(self.csv_file_path, backup_path)
            logger.info(f"原始文件已备份至: {backup_path}")
            return True
            
        except Exception as e:
            logger.error(f"备份文件失败: {e}")
            return False
    
    def save_cleaned_data(self) -> bool:
        """保存清理后的数据"""
        try:
            # 备份原始文件
            if not self.backup_original_file():
                logger.error("备份失败，停止保存操作")
                return False
            
            # 保存清理后的数据到原文件
            self.df.to_csv(self.csv_file_path, index=False, encoding='utf-8')
            logger.info(f"清理后的数据已保存至: {self.csv_file_path}")
            
            self.final_count = len(self.df)
            self.cleaning_stats['final_count'] = self.final_count
            
            return True
            
        except Exception as e:
            logger.error(f"保存数据失败: {e}")
            return False
    
    def verify_cleaned_data(self) -> bool:
        """验证清理后的数据"""
        logger.info("=== 阶段4：最终验证 ===")
        
        try:
            # 重新加载数据进行验证
            verification_df = pd.read_csv(self.csv_file_path, encoding='utf-8')
            
            logger.info(f"验证数据加载成功，共 {len(verification_df)} 篇论文")
            
            # 验证DOI唯一性
            doi_duplicates = verification_df['doi'].duplicated().sum()
            if doi_duplicates == 0:
                logger.info("✅ DOI唯一性验证通过")
            else:
                logger.error(f"❌ 仍存在 {doi_duplicates} 个重复DOI")
                return False
            
            # 验证核心字段完整性
            available_core_fields = [field for field in self.core_fields if field in verification_df.columns]
            empty_field_count = 0
            
            for field in available_core_fields:
                empty_count = verification_df[field].isna().sum()
                empty_count += verification_df[field].eq('').sum()
                if empty_count > 0:
                    empty_field_count += empty_count
                    logger.warning(f"字段 {field} 仍有 {empty_count} 个空值")
            
            if empty_field_count == 0:
                logger.info("✅ 核心字段完整性验证通过")
            else:
                logger.error(f"❌ 仍存在 {empty_field_count} 个空核心字段")
                return False
            
            logger.info("✅ 数据验证全部通过")
            return True
            
        except Exception as e:
            logger.error(f"数据验证失败: {e}")
            return False
    
    def generate_cleaning_report(self) -> str:
        """生成清理报告"""
        
        report = f"""
综合数据清理报告
================
清理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
数据文件: {self.csv_file_path}

清理结果统计:
- 原始论文数: {self.cleaning_stats['original_count']}
- 删除重复DOI论文数: {self.cleaning_stats['duplicate_dois_removed']}
- 删除空字段论文数: {self.cleaning_stats['empty_field_papers_removed']}
- 最终论文数: {self.cleaning_stats['final_count']}
- 总删除论文数: {self.cleaning_stats['duplicate_dois_removed'] + self.cleaning_stats['empty_field_papers_removed']}
- 数据保留率: {(self.cleaning_stats['final_count']/self.cleaning_stats['original_count'])*100:.2f}%

重复DOI清理详情:
"""
        
        if self.cleaning_stats['removed_duplicate_dois']:
            for i, dup_info in enumerate(self.cleaning_stats['removed_duplicate_dois'][:10], 1):
                report += f"{i}. DOI: {dup_info['doi']} (重复{dup_info['duplicate_count']}次)\n"
            
            if len(self.cleaning_stats['removed_duplicate_dois']) > 10:
                report += f"... 还有 {len(self.cleaning_stats['removed_duplicate_dois']) - 10} 个重复DOI\n"
        else:
            report += "无重复DOI\n"
        
        report += f"\n空字段论文清理详情:\n"
        
        if self.cleaning_stats['removed_empty_field_papers']:
            for i, paper in enumerate(self.cleaning_stats['removed_empty_field_papers'][:10], 1):
                report += f"{i}. DOI: {paper['doi']}\n"
                report += f"   标题: {paper['title']}\n"
                report += f"   空字段: {', '.join(paper['empty_fields'])}\n\n"
            
            if len(self.cleaning_stats['removed_empty_field_papers']) > 10:
                report += f"... 还有 {len(self.cleaning_stats['removed_empty_field_papers']) - 10} 篇论文\n"
        else:
            report += "无空字段论文\n"
        
        report += f"\n数据质量状态:\n"
        report += f"✅ DOI唯一性: 已确保\n"
        report += f"✅ 核心字段完整性: 已确保\n"
        report += f"✅ 数据清理完成: 高质量数据集\n"
        
        return report
    
    def run_comprehensive_cleaning(self) -> bool:
        """运行完整的数据清理流程"""
        logger.info("开始综合数据清理流程...")
        
        # 阶段2：DOI去重
        if not self.remove_duplicate_dois():
            logger.error("DOI去重失败")
            return False
        
        # 阶段3：空字段清理
        if not self.remove_empty_field_papers():
            logger.error("空字段清理失败")
            return False
        
        # 保存清理后的数据
        if not self.save_cleaned_data():
            logger.error("保存清理后数据失败")
            return False
        
        # 阶段4：最终验证
        if not self.verify_cleaned_data():
            logger.error("数据验证失败")
            return False
        
        # 生成并保存报告
        report = self.generate_cleaning_report()
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_file = f"comprehensive_cleaning_report_{timestamp}.txt"
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        logger.info(f"清理报告已保存: {report_file}")
        logger.info(report)
        
        logger.info("综合数据清理流程完成！")
        return True


def main():
    """主函数"""
    csv_file_path = r"<LOCAL_WIN_PATH>\Desktop\Fine-grained_Paper_Dataset\data\merged_csv\all_merged.csv"
    
    logger.info("开始综合数据清理...")
    
    cleaner = ComprehensiveDataCleaner(csv_file_path)
    
    if not cleaner.load_data():
        logger.error("数据加载失败，退出程序")
        return
    
    success = cleaner.run_comprehensive_cleaning()
    
    if success:
        logger.info("综合数据清理成功完成！")
    else:
        logger.error("清理失败，请查看日志获取详细信息。")


if __name__ == "__main__":
    main()
