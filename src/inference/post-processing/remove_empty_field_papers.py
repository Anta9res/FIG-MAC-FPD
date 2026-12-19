#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
删除包含空字段的论文工具
根据规划者的检查结果，删除all_merged_cleaned.csv中包含空字段的论文

作者：执行者
创建时间：2025-10-11
"""

import pandas as pd
import numpy as np
import logging
from datetime import datetime
import shutil
import os

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('remove_empty_fields.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class EmptyFieldRemover:
    """删除空字段论文工具"""
    
    def __init__(self, csv_file_path: str):
        self.csv_file_path = csv_file_path
        self.df = None
        self.original_count = 0
        self.cleaned_count = 0
        
        # 核心必需字段列表（从scratchpad.md更新的完整列表）
        self.core_required_fields = [
            'core_problem', 'related_work', 'preliminary_innovation_analysis',
            'research_question_1', 'simplified_research_question_1', 
            'solution_1', 'simplified_solution_1',
            'research_question_2', 'simplified_research_question_2', 
            'solution_2', 'simplified_solution_2',
            'research_question_3', 'simplified_research_question_3', 
            'solution_3', 'simplified_solution_3',
            'research_question_4', 'simplified_research_question_4', 
            'solution_4', 'simplified_solution_4',
            'framework_summary'
        ]
        
        # 被删除的论文记录
        self.removed_papers = []
    
    def load_data(self) -> bool:
        """加载CSV数据"""
        try:
            logger.info(f"加载数据文件: {self.csv_file_path}")
            self.df = pd.read_csv(self.csv_file_path)
            self.original_count = len(self.df)
            
            logger.info(f"成功加载数据，总计 {self.original_count} 篇论文")
            logger.info(f"数据列数: {len(self.df.columns)}")
            
            # 检查核心字段
            missing_core_fields = [field for field in self.core_required_fields if field not in self.df.columns]
            if missing_core_fields:
                logger.warning(f"以下核心字段在数据中不存在: {missing_core_fields}")
                self.core_required_fields = [field for field in self.core_required_fields if field in self.df.columns]
                logger.info(f"实际可用的核心字段: {len(self.core_required_fields)} 个")
            
            return True
            
        except Exception as e:
            logger.error(f"加载数据失败: {e}")
            return False
    
    def identify_empty_field_papers(self) -> list:
        """识别包含空字段的论文"""
        logger.info("识别包含空字段的论文...")
        
        papers_to_remove = []
        
        for idx, row in self.df.iterrows():
            empty_fields = []
            
            # 检查每个核心字段
            for field in self.core_required_fields:
                if field in self.df.columns:
                    value = row[field]
                    # 检查是否为空值
                    if (pd.isna(value) or 
                        (isinstance(value, str) and value.strip() == '') or
                        str(value).lower() in ['nan', 'none', 'null']):
                        empty_fields.append(field)
            
            # 如果有空字段，标记为需要删除
            if empty_fields:
                paper_info = {
                    'index': idx,
                    'doi': row.get('doi', 'Unknown'),
                    'title': str(row.get('title', 'Unknown')),
                    'conference': row.get('conference', 'Unknown'),
                    'year': row.get('year', 'Unknown'),
                    'venue': row.get('venue', 'Unknown'),
                    'empty_fields': empty_fields,
                    'empty_field_count': len(empty_fields)
                }
                papers_to_remove.append(paper_info)
                self.removed_papers.append(paper_info)
        
        logger.info(f"识别到 {len(papers_to_remove)} 篇包含空字段的论文需要删除")
        
        # 打印详细信息
        for paper in papers_to_remove:
            logger.info(f"将删除论文: DOI={paper['doi']}")
            logger.info(f"  标题: {paper['title']}")
            logger.info(f"  会议: {paper['conference']}-{paper['year']}-{paper['venue']}")
            logger.info(f"  空字段: {', '.join(paper['empty_fields'])}")
        
        return papers_to_remove
    
    def remove_empty_field_papers(self) -> bool:
        """删除包含空字段的论文"""
        logger.info("开始删除包含空字段的论文...")
        
        # 识别需要删除的论文
        papers_to_remove = self.identify_empty_field_papers()
        
        if not papers_to_remove:
            logger.info("未发现包含空字段的论文，无需删除")
            self.cleaned_count = self.original_count
            return True
        
        # 获取需要删除的索引
        indices_to_remove = [paper['index'] for paper in papers_to_remove]
        
        # 删除这些行
        self.df = self.df.drop(indices_to_remove).reset_index(drop=True)
        self.cleaned_count = len(self.df)
        
        logger.info(f"成功删除 {len(papers_to_remove)} 篇包含空字段的论文")
        logger.info(f"原始论文数: {self.original_count}")
        logger.info(f"清理后论文数: {self.cleaned_count}")
        logger.info(f"删除比例: {(len(papers_to_remove)/self.original_count)*100:.4f}%")
        
        return True
    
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
            
            # 保存删除记录
            if self.removed_papers:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                removed_data = []
                for paper in self.removed_papers:
                    removed_data.append({
                        'doi': paper['doi'],
                        'title': paper['title'],
                        'conference': paper['conference'],
                        'year': paper['year'],
                        'venue': paper['venue'],
                        'empty_field_count': paper['empty_field_count'],
                        'empty_fields': ', '.join(paper['empty_fields'])
                    })
                
                removed_df = pd.DataFrame(removed_data)
                removed_file = f"removed_empty_field_papers_{timestamp}.csv"
                removed_df.to_csv(removed_file, index=False, encoding='utf-8')
                logger.info(f"删除记录已保存至: {removed_file}")
            
            return True
            
        except Exception as e:
            logger.error(f"保存数据失败: {e}")
            return False
    
    def generate_summary_report(self) -> str:
        """生成清理总结报告"""
        
        report = f"""
空字段论文删除总结报告
====================
处理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
数据文件: {os.path.basename(self.csv_file_path)}

处理结果:
- 原始论文数: {self.original_count}
- 清理后论文数: {self.cleaned_count}
- 删除论文数: {len(self.removed_papers)}
- 删除比例: {(len(self.removed_papers)/self.original_count)*100:.4f}%

删除的论文详情:
"""
        
        if self.removed_papers:
            for i, paper in enumerate(self.removed_papers, 1):
                report += f"{i}. DOI: {paper['doi']}\n"
                report += f"   标题: {paper['title']}\n"
                report += f"   会议: {paper['conference']}-{paper['year']}-{paper['venue']}\n"
                report += f"   空字段数: {paper['empty_field_count']}\n"
                report += f"   空字段: {', '.join(paper['empty_fields'])}\n\n"
        else:
            report += "无论文被删除\n"
        
        report += f"\n数据质量状态:\n"
        if len(self.removed_papers) == 0:
            report += f"✅ 数据集无空字段问题\n"
        else:
            report += f"✅ 空字段论文已成功清理\n"
        
        report += f"✅ 数据集现已达到完整性要求\n"
        
        return report
    
    def run_cleaning_process(self) -> bool:
        """运行完整的清理流程"""
        logger.info("开始空字段论文清理流程...")
        
        # 删除空字段论文
        if not self.remove_empty_field_papers():
            logger.error("删除空字段论文失败")
            return False
        
        # 保存清理后的数据
        if not self.save_cleaned_data():
            logger.error("保存清理后数据失败")
            return False
        
        # 生成并保存报告
        report = self.generate_summary_report()
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_file = f"empty_field_cleaning_report_{timestamp}.txt"
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        logger.info(f"清理报告已保存: {report_file}")
        logger.info(report)
        
        logger.info("空字段论文清理流程完成！")
        return True


def main():
    """主函数"""
    csv_file_path = r"<LOCAL_WIN_PATH>\Desktop\Fine-grained_Paper_Dataset\data\merged_csv\all_merged_cleaned.csv"
    
    logger.info("开始空字段论文清理...")
    
    remover = EmptyFieldRemover(csv_file_path)
    
    if not remover.load_data():
        logger.error("数据加载失败，退出程序")
        return
    
    success = remover.run_cleaning_process()
    
    if success:
        logger.info("空字段论文清理成功完成！")
    else:
        logger.error("清理失败，请查看日志获取详细信息。")


if __name__ == "__main__":
    main()
