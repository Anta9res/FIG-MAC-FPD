#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据质量检查工具
检查all_merged_cleaned.csv文件的空字段和DOI重复情况

作者：规划者
创建时间：2025-10-11
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Any
from datetime import datetime

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data_quality_check.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class DataQualityChecker:
    """数据质量检查工具"""
    
    def __init__(self, csv_file_path: str):
        self.csv_file_path = csv_file_path
        self.df = None
        
        # 核心必需字段列表（来自scratchpad.md L857）
        self.core_required_fields = [
            'core_problem', 'related_work', 'preliminary_innovation_analysis',
            'research_question_1', 'simplified_research_question_1', 
            'solution_1', 'simplified_solution_1',
            'research_question_2', 'simplified_research_question_2', 
            'solution_2', 'simplified_solution_2',
            'framework_summary'
        ]
        
        # 检查结果
        self.check_results = {
            'total_papers': 0,
            'empty_field_papers': [],
            'duplicate_dois': [],
            'empty_field_count': 0,
            'duplicate_doi_count': 0
        }
    
    def load_data(self) -> bool:
        """加载CSV数据"""
        try:
            logger.info(f"加载数据文件: {self.csv_file_path}")
            self.df = pd.read_csv(self.csv_file_path)
            self.check_results['total_papers'] = len(self.df)
            
            logger.info(f"成功加载数据，总计 {len(self.df)} 篇论文")
            logger.info(f"数据列数: {len(self.df.columns)}")
            
            # 检查必要字段
            required_columns = ['doi']
            missing_columns = [col for col in required_columns if col not in self.df.columns]
            if missing_columns:
                logger.error(f"缺少必要列: {missing_columns}")
                return False
            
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
    
    def check_empty_fields(self) -> Dict[str, Any]:
        """检查空字段情况"""
        logger.info("开始检查空字段...")
        
        empty_field_papers = []
        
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
            
            # 如果有空字段，记录这篇论文
            if empty_fields:
                paper_info = {
                    'index': idx,
                    'doi': row.get('doi', 'Unknown'),
                    'title': str(row.get('title', 'Unknown'))[:100] + '...' if len(str(row.get('title', ''))) > 100 else str(row.get('title', 'Unknown')),
                    'conference': row.get('conference', 'Unknown'),
                    'year': row.get('year', 'Unknown'),
                    'venue': row.get('venue', 'Unknown'),
                    'empty_fields': empty_fields,
                    'empty_field_count': len(empty_fields)
                }
                empty_field_papers.append(paper_info)
        
        self.check_results['empty_field_papers'] = empty_field_papers
        self.check_results['empty_field_count'] = len(empty_field_papers)
        
        logger.info(f"空字段检查完成，发现 {len(empty_field_papers)} 篇论文包含空字段")
        
        return {
            'total_papers_with_empty_fields': len(empty_field_papers),
            'empty_field_papers': empty_field_papers
        }
    
    def check_duplicate_dois(self) -> Dict[str, Any]:
        """检查DOI重复情况"""
        logger.info("开始检查DOI重复情况...")
        
        # 检查DOI重复
        doi_counts = self.df['doi'].value_counts()
        duplicate_dois = doi_counts[doi_counts > 1]
        
        duplicate_doi_details = []
        
        for doi, count in duplicate_dois.items():
            # 获取所有重复的论文信息
            duplicate_papers = self.df[self.df['doi'] == doi]
            
            papers_info = []
            for idx, row in duplicate_papers.iterrows():
                papers_info.append({
                    'index': idx,
                    'title': str(row.get('title', 'Unknown'))[:100] + '...' if len(str(row.get('title', ''))) > 100 else str(row.get('title', 'Unknown')),
                    'conference': row.get('conference', 'Unknown'),
                    'year': row.get('year', 'Unknown'),
                    'venue': row.get('venue', 'Unknown')
                })
            
            duplicate_doi_details.append({
                'doi': doi,
                'duplicate_count': count,
                'papers': papers_info
            })
        
        self.check_results['duplicate_dois'] = duplicate_doi_details
        self.check_results['duplicate_doi_count'] = len(duplicate_dois)
        
        logger.info(f"DOI重复检查完成，发现 {len(duplicate_dois)} 个重复DOI，涉及 {duplicate_dois.sum()} 篇论文")
        
        return {
            'duplicate_doi_count': len(duplicate_dois),
            'total_duplicate_papers': duplicate_dois.sum(),
            'duplicate_doi_details': duplicate_doi_details
        }
    
    def generate_detailed_report(self) -> str:
        """生成详细的质量检查报告"""
        
        report = f"""
数据质量检查详细报告
==================
检查时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
数据文件: {self.csv_file_path}

数据概况:
- 总论文数: {self.check_results['total_papers']}

空字段检查结果:
- 包含空字段的论文数: {self.check_results['empty_field_count']}
- 空字段论文比例: {(self.check_results['empty_field_count']/self.check_results['total_papers'])*100:.2f}%

DOI重复检查结果:
- 重复DOI数量: {self.check_results['duplicate_doi_count']}
- 涉及重复的论文数: {sum(item['duplicate_count'] for item in self.check_results['duplicate_dois'])}
- DOI重复率: {(self.check_results['duplicate_doi_count']/self.check_results['total_papers'])*100:.2f}%

详细空字段分析:
"""
        
        if self.check_results['empty_field_papers']:
            # 按空字段数量排序
            sorted_empty_papers = sorted(
                self.check_results['empty_field_papers'], 
                key=lambda x: x['empty_field_count'], 
                reverse=True
            )
            
            report += f"\n空字段论文详情 (前20篇):\n"
            for i, paper in enumerate(sorted_empty_papers[:20], 1):
                report += f"{i:2d}. DOI: {paper['doi']}\n"
                report += f"    会议: {paper['conference']}-{paper['year']}-{paper['venue']}\n"
                report += f"    标题: {paper['title']}\n"
                report += f"    空字段数: {paper['empty_field_count']}\n"
                report += f"    空字段: {', '.join(paper['empty_fields'])}\n\n"
            
            if len(sorted_empty_papers) > 20:
                report += f"... 还有 {len(sorted_empty_papers) - 20} 篇论文包含空字段\n\n"
            
            # 空字段统计
            field_empty_counts = {}
            for paper in self.check_results['empty_field_papers']:
                for field in paper['empty_fields']:
                    field_empty_counts[field] = field_empty_counts.get(field, 0) + 1
            
            report += f"各字段空值统计:\n"
            for field, count in sorted(field_empty_counts.items(), key=lambda x: x[1], reverse=True):
                report += f"- {field}: {count} 篇论文 ({(count/self.check_results['total_papers'])*100:.2f}%)\n"
        else:
            report += "✅ 未发现空字段问题\n"
        
        report += f"\n详细DOI重复分析:\n"
        
        if self.check_results['duplicate_dois']:
            report += f"\nDOI重复详情:\n"
            for i, dup_info in enumerate(self.check_results['duplicate_dois'], 1):
                report += f"{i:2d}. DOI: {dup_info['doi']}\n"
                report += f"    重复次数: {dup_info['duplicate_count']}\n"
                report += f"    涉及论文:\n"
                for j, paper in enumerate(dup_info['papers'], 1):
                    report += f"      {j}. {paper['conference']}-{paper['year']}-{paper['venue']}\n"
                    report += f"         标题: {paper['title']}\n"
                report += "\n"
        else:
            report += "✅ 未发现DOI重复问题\n"
        
        report += f"\n数据质量评估:\n"
        if self.check_results['empty_field_count'] == 0:
            report += f"✅ 空字段检查通过，所有核心字段完整\n"
        else:
            report += f"⚠️ 发现 {self.check_results['empty_field_count']} 篇论文包含空字段，建议清理\n"
        
        if self.check_results['duplicate_doi_count'] == 0:
            report += f"✅ DOI唯一性检查通过，无重复DOI\n"
        else:
            report += f"❌ 发现 {self.check_results['duplicate_doi_count']} 个重复DOI，必须处理\n"
        
        return report
    
    def save_results(self):
        """保存检查结果"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 保存空字段详情
        if self.check_results['empty_field_papers']:
            empty_fields_data = []
            for paper in self.check_results['empty_field_papers']:
                empty_fields_data.append({
                    'doi': paper['doi'],
                    'title': paper['title'],
                    'conference': paper['conference'],
                    'year': paper['year'],
                    'venue': paper['venue'],
                    'empty_field_count': paper['empty_field_count'],
                    'empty_fields': ', '.join(paper['empty_fields'])
                })
            
            empty_df = pd.DataFrame(empty_fields_data)
            empty_file = f"empty_fields_report_{timestamp}.csv"
            empty_df.to_csv(empty_file, index=False, encoding='utf-8')
            logger.info(f"空字段报告已保存: {empty_file}")
        
        # 保存DOI重复详情
        if self.check_results['duplicate_dois']:
            duplicate_data = []
            for dup_info in self.check_results['duplicate_dois']:
                for paper in dup_info['papers']:
                    duplicate_data.append({
                        'doi': dup_info['doi'],
                        'duplicate_count': dup_info['duplicate_count'],
                        'title': paper['title'],
                        'conference': paper['conference'],
                        'year': paper['year'],
                        'venue': paper['venue']
                    })
            
            duplicate_df = pd.DataFrame(duplicate_data)
            duplicate_file = f"duplicate_dois_report_{timestamp}.csv"
            duplicate_df.to_csv(duplicate_file, index=False, encoding='utf-8')
            logger.info(f"DOI重复报告已保存: {duplicate_file}")
        
        # 保存综合报告
        report = self.generate_detailed_report()
        report_file = f"data_quality_report_{timestamp}.txt"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        logger.info(f"质量检查报告已保存: {report_file}")
        logger.info(report)
    
    def run_full_check(self) -> bool:
        """运行完整的数据质量检查"""
        logger.info("开始数据质量检查...")
        
        # 检查空字段
        self.check_empty_fields()
        
        # 检查DOI重复
        self.check_duplicate_dois()
        
        # 保存结果
        self.save_results()
        
        logger.info("数据质量检查完成！")
        return True


def main():
    """主函数"""
    csv_file_path = r"<LOCAL_WIN_PATH>\Desktop\Fine-grained_Paper_Dataset\data\merged_csv\all_merged.csv"
    
    logger.info("开始数据质量检查...")
    
    checker = DataQualityChecker(csv_file_path)
    
    if not checker.load_data():
        logger.error("数据加载失败，退出程序")
        return
    
    success = checker.run_full_check()
    
    if success:
        logger.info("数据质量检查成功完成！")
    else:
        logger.error("检查失败，请查看日志获取详细信息。")


if __name__ == "__main__":
    main()
