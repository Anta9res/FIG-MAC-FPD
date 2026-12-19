#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量CSV数据库匹配补全脚本
用于批量处理CSV文件中的论文信息，通过数据库匹配获取完整的论文数据
支持多种文件格式和匹配策略，并将结果合并到all_merged.csv

作者：执行者
创建时间：2025-10-09
"""

import os
import re
import csv
import glob
import logging
import pandas as pd
import mysql.connector
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from datetime import datetime

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('batch_csv_matcher.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class DatabaseConnection:
    """数据库连接管理类"""
    
    def __init__(self):
        self.connection = None
        self.cursor = None
    
    def connect(self):
        """创建数据库连接"""
        try:
            self.connection = mysql.connector.connect(
                host="localhost",
                user="root", 
                password=os.getenv("MYSQL_PASSWORD", "<YOUR_MYSQL_PASSWORD>"),
                database="academic_papers_db",
                port=3413,
                use_pure=True
            )
            self.cursor = self.connection.cursor(dictionary=True)
            logger.info("数据库连接成功")
            return True
        except mysql.connector.Error as err:
            logger.error(f"数据库连接失败: {err}")
            return False
    
    def close(self):
        """关闭数据库连接"""
        if self.cursor:
            self.cursor.close()
        logger.info("数据库连接已关闭")


class BatchCSVMatcher:
    """批量CSV文件处理和数据库匹配器"""
    
    def __init__(self):
        self.db = DatabaseConnection()
        self.processed_files = []
        self.failed_files = []
        self.total_papers = 0
        self.total_matches = 0
        
        # 无DOI论文统计
        self.no_doi_stats = {
            'total_count': 0,
            'by_conference': {},  # 按会议统计
            'by_year': {},        # 按年份统计
            'by_type': {},        # 按类型统计
            'detailed_list': []   # 详细列表
        }
    
    def record_no_doi_paper(self, paper_info: Dict, conference: str, year: int, venue: str = None):
        """记录无DOI论文信息"""
        self.no_doi_stats['total_count'] += 1
        
        # 按会议统计
        if conference not in self.no_doi_stats['by_conference']:
            self.no_doi_stats['by_conference'][conference] = 0
        self.no_doi_stats['by_conference'][conference] += 1
        
        # 按年份统计
        year_str = str(year)
        if year_str not in self.no_doi_stats['by_year']:
            self.no_doi_stats['by_year'][year_str] = 0
        self.no_doi_stats['by_year'][year_str] += 1
        
        # 按类型统计
        paper_type = venue or 'unknown'
        if paper_type not in self.no_doi_stats['by_type']:
            self.no_doi_stats['by_type'][paper_type] = 0
        self.no_doi_stats['by_type'][paper_type] += 1
        
        # 详细信息
        detail_info = f"{conference}-{year}-{paper_type}"
        title = paper_info.get('title', 'Unknown Title')[:50] + '...' if len(paper_info.get('title', '')) > 50 else paper_info.get('title', 'Unknown Title')
        
        self.no_doi_stats['detailed_list'].append({
            'conference_year_type': detail_info,
            'title': title,
            'paper_id': paper_info.get('paper_id', 'Unknown')
        })
        
        logger.info(f"记录无DOI论文: {detail_info} - {title}")
    
    def process_matched_paper(self, paper_data: Dict, matched_paper: Dict, conference: str, year: int, venue: str = None) -> Optional[Dict]:
        """处理匹配的论文，实现DOI过滤和替换"""
        
        # 检查DOI是否存在且有效
        doi = matched_paper.get('doi', '').strip() if matched_paper.get('doi') else ''
        
        if not doi or doi.lower() in ['null', 'none', '']:
            # 记录无DOI论文信息
            self.record_no_doi_paper(matched_paper, conference, year, venue)
            return None  # 不包含在最终输出中
        
        # 替换file_id为doi
        result = paper_data.copy()
        result['doi'] = doi  # 新增doi字段
        if 'file_id' in result:
            del result['file_id']  # 删除file_id字段
        
        # 添加其他论文信息
        result['title'] = matched_paper.get('title', '') or ''
        result['authors'] = matched_paper.get('authors', '') or ''
        result['year'] = year
        result['conference'] = conference
        result['venue'] = venue or ''
        # 处理citation_count字段，NULL值设为空
        citation_count = matched_paper.get('citation_count')
        result['citationcount'] = str(citation_count) if citation_count is not None else ''
        result['abstract'] = matched_paper.get('abstract', '') or ''
        
        return result
    
    def generate_no_doi_report(self) -> str:
        """生成无DOI论文报告"""
        
        report = f"""
无DOI论文过滤报告
================
处理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
总计过滤论文数: {self.no_doi_stats['total_count']}

按会议分布:
"""
        
        for conference, count in sorted(self.no_doi_stats['by_conference'].items()):
            report += f"- {conference}: {count}篇\n"
        
        report += "\n按年份分布:\n"
        for year, count in sorted(self.no_doi_stats['by_year'].items()):
            report += f"- {year}: {count}篇\n"
        
        report += "\n按类型分布:\n"
        for paper_type, count in sorted(self.no_doi_stats['by_type'].items()):
            report += f"- {paper_type}: {count}篇\n"
        
        report += "\n详细列表:\n"
        for item in self.no_doi_stats['detailed_list']:
            report += f"- {item['conference_year_type']} | {item['title']} (ID: {item['paper_id']})\n"
        
        return report
    
    def generate_and_save_no_doi_report(self):
        """生成并保存无DOI论文报告"""
        if self.no_doi_stats['total_count'] > 0:
            report = self.generate_no_doi_report()
            
            # 保存报告到文件
            report_file = f"no_doi_papers_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write(report)
            
            logger.info(f"无DOI论文报告已保存: {report_file}")
            logger.info(f"总计过滤无DOI论文: {self.no_doi_stats['total_count']}篇")
            
            # 同时输出到日志
            logger.info(report)
        else:
            logger.info("所有论文都有DOI，无需生成过滤报告")
        
    def identify_file_format(self, filename: str) -> str:
        """
        识别文件格式类型
        
        Args:
            filename: 文件名
            
        Returns:
            str: 格式类型 ('aaai_format', '2019_format', 'standard_format')
        """
        basename = Path(filename).stem
        
        if basename.startswith('AAAI-'):
            return 'aaai_format'
        elif any(basename.startswith(f'{conf}-2019-') for conf in ['ACL', 'NAACL', 'EMNLP']):
            return '2019_format'
        else:
            return 'standard_format'
    
    def extract_conference_info_from_filename(self, csv_filename: str, file_format: str) -> Dict[str, str]:
        """
        从CSV文件名提取会议信息
        
        Args:
            csv_filename: CSV文件名
            file_format: 文件格式类型
            
        Returns:
            Dict: 包含conference, year, venue的字典
        """
        basename = Path(csv_filename).stem
        
        # 移除_predictions后缀
        if basename.endswith('_predictions'):
            basename = basename[:-12]
        
        if file_format == 'aaai_format':
            # AAAI-YEAR格式
            parts = basename.split('-')
            if len(parts) >= 2:
                conference = parts[0].upper()
                year = int(parts[1])
                
                logger.info(f"从文件名提取会议信息(AAAI): {conference}-{year}")
                return {
                    'conference': conference,
                    'year': year,
                    'venue': None  # AAAI没有venue信息
                }
        else:
            # CONFERENCE-YEAR-TYPE格式
            parts = basename.split('-')
            if len(parts) >= 3:
                conference = parts[0].upper()
                year = int(parts[1])
                venue = parts[2].lower()
                
                logger.info(f"从文件名提取会议信息: {conference}-{year}-{venue}")
                return {
                    'conference': conference,
                    'year': year,
                    'venue': venue
                }
        
        logger.error(f"无法解析文件名格式: {basename}")
        return {}
    
    def extract_doi_number(self, doi: str) -> Optional[int]:
        """从DOI字符串中提取最后的数字"""
        if not doi:
            return None
        
        parts = doi.split('.')
        if len(parts) >= 2:
            try:
                last_part = parts[-1]
                return int(last_part)
            except ValueError:
                return None
        return None
    
    def extract_pdf_url_number(self, pdf_url: str) -> Optional[int]:
        """从PDF URL字段末尾提取数字"""
        if not pdf_url:
            return None
        
        match = re.search(r'(\d+)(?:\D*?)$', pdf_url)
        if match:
            try:
                return int(match.group(1))
            except ValueError:
                return None
        return None
    
    def find_paper_by_aaai_matching(self, conference: str, year: int, file_id: str) -> Optional[Dict]:
        """
        AAAI系列匹配策略：精确匹配source_url
        
        Args:
            conference: 会议名称
            year: 年份
            file_id: 文件ID
            
        Returns:
            Optional[Dict]: 匹配到的论文信息
        """
        if not self.db.cursor:
            logger.error("数据库连接未建立")
            return None
        
        query = """
        SELECT 
            p.paper_id,
            p.title,
            p.abstract,
            p.doi,
            p.pdf_url,
            p.source_url,
            p.citation_count,
            GROUP_CONCAT(a.full_name SEPARATOR '; ') as authors
        FROM 
            papers p
        JOIN 
            venues v ON p.venue_id = v.venue_id
        JOIN 
            conferences c ON v.conference_id = c.conference_id
        LEFT JOIN
            paper_authors pa ON p.paper_id = pa.paper_id
        LEFT JOIN
            authors a ON pa.author_id = a.author_id
        WHERE 
            c.name = %s 
            AND v.year = %s 
            AND p.source_url LIKE %s
        GROUP BY p.paper_id
        """
        
        try:
            # 精确匹配source_url中包含file_id的记录
            search_pattern = f'%{file_id}%'
            self.db.cursor.execute(query, (conference, year, search_pattern))
            results = self.db.cursor.fetchall()
            
            # 进一步精确匹配
            for result in results:
                if result['source_url'] and file_id in result['source_url']:
                    logger.info(f"AAAI匹配成功: {conference}-{year}-{file_id}")
                    return result
            
            logger.warning(f"AAAI未找到匹配: {conference}-{year}-{file_id}")
            return None
            
        except mysql.connector.Error as err:
            logger.error(f"AAAI数据库查询错误: {err}")
            return None
    
    def find_paper_by_2019_matching(self, conference: str, year: int, venue: str, file_id: str) -> Optional[Dict]:
        """
        2019系列匹配策略：精确匹配pdf_url
        
        Args:
            conference: 会议名称
            year: 年份
            venue: 论文类型
            file_id: 文件ID
            
        Returns:
            Optional[Dict]: 匹配到的论文信息
        """
        if not self.db.cursor:
            logger.error("数据库连接未建立")
            return None
        
        query = """
        SELECT 
            p.paper_id,
            p.title,
            p.abstract,
            p.doi,
            p.pdf_url,
            p.citation_count,
            GROUP_CONCAT(a.full_name SEPARATOR '; ') as authors
        FROM 
            papers p
        JOIN 
            venues v ON p.venue_id = v.venue_id
        JOIN 
            conferences c ON v.conference_id = c.conference_id
        LEFT JOIN
            paper_authors pa ON p.paper_id = pa.paper_id
        LEFT JOIN
            authors a ON pa.author_id = a.author_id
        WHERE 
            c.name = %s 
            AND v.year = %s 
            AND v.paper_type = %s
            AND p.pdf_url LIKE %s
        GROUP BY p.paper_id
        """
        
        try:
            # 精确匹配pdf_url中包含file_id的记录
            search_pattern = f'%{file_id}%'
            self.db.cursor.execute(query, (conference, year, venue, search_pattern))
            results = self.db.cursor.fetchall()
            
            # 进一步精确匹配
            for result in results:
                if result['pdf_url'] and file_id in result['pdf_url']:
                    logger.info(f"2019匹配成功: {conference}-{year}-{venue}-{file_id}")
                    return result
            
            logger.warning(f"2019未找到匹配: {conference}-{year}-{venue}-{file_id}")
            return None
            
        except mysql.connector.Error as err:
            logger.error(f"2019数据库查询错误: {err}")
            return None
    
    def find_paper_by_standard_matching(self, conference: str, year: int, venue: str, file_id: int) -> Optional[Dict]:
        """
        标准匹配策略：DOI + PDF URL双重匹配
        
        Args:
            conference: 会议名称
            year: 年份
            venue: 论文类型
            file_id: 文件ID（数字）
            
        Returns:
            Optional[Dict]: 匹配到的论文信息
        """
        if not self.db.cursor:
            logger.error("数据库连接未建立")
            return None
        
        # 第一步：尝试DOI匹配
        doi_query = """
        SELECT 
            p.paper_id,
            p.title,
            p.abstract,
            p.doi,
            p.pdf_url,
            p.citation_count,
            GROUP_CONCAT(a.full_name SEPARATOR '; ') as authors
        FROM 
            papers p
        JOIN 
            venues v ON p.venue_id = v.venue_id
        JOIN 
            conferences c ON v.conference_id = c.conference_id
        LEFT JOIN
            paper_authors pa ON p.paper_id = pa.paper_id
        LEFT JOIN
            authors a ON pa.author_id = a.author_id
        WHERE 
            c.name = %s 
            AND v.year = %s 
            AND v.paper_type = %s
            AND p.doi IS NOT NULL
            AND p.doi LIKE CONCAT('%.', %s)
        GROUP BY p.paper_id
        """
        
        try:
            self.db.cursor.execute(doi_query, (conference, year, venue, str(file_id)))
            result = self.db.cursor.fetchone()
            
            if result:
                logger.info(f"标准DOI匹配成功: {conference}-{year}-{venue}-{file_id}")
                return result
            
            # 第二步：DOI匹配失败，尝试PDF URL匹配
            pdf_query = """
            SELECT 
                p.paper_id,
                p.title,
                p.abstract,
                p.doi,
                p.pdf_url,
                p.citation_count,
                GROUP_CONCAT(a.full_name SEPARATOR '; ') as authors
            FROM 
                papers p
            JOIN 
                venues v ON p.venue_id = v.venue_id
            JOIN 
                conferences c ON v.conference_id = c.conference_id
            LEFT JOIN
                paper_authors pa ON p.paper_id = pa.paper_id
            LEFT JOIN
                authors a ON pa.author_id = a.author_id
            WHERE 
                c.name = %s 
                AND v.year = %s 
                AND v.paper_type = %s
                AND p.pdf_url IS NOT NULL
            GROUP BY p.paper_id
            """
            
            self.db.cursor.execute(pdf_query, (conference, year, venue))
            pdf_results = self.db.cursor.fetchall()
            
            # 遍历所有PDF URL，提取数字进行匹配
            for pdf_result in pdf_results:
                pdf_number = self.extract_pdf_url_number(pdf_result['pdf_url'])
                if pdf_number == file_id:
                    logger.info(f"标准PDF URL匹配成功: {conference}-{year}-{venue}-{file_id}")
                    return pdf_result
            
            logger.warning(f"标准未找到匹配: {conference}-{year}-{venue}-{file_id}")
            return None
            
        except mysql.connector.Error as err:
            logger.error(f"标准数据库查询错误: {err}")
            return None
    
    def process_single_csv_file(self, csv_file_path: str) -> Optional[pd.DataFrame]:
        """
        处理单个CSV文件
        
        Args:
            csv_file_path: CSV文件路径
            
        Returns:
            Optional[pd.DataFrame]: 处理后的DataFrame，如果失败则返回None
        """
        try:
            filename = Path(csv_file_path).name
            file_format = self.identify_file_format(filename)
            
            logger.info(f"开始处理文件: {filename} (格式: {file_format})")
            
            # 从文件名提取会议信息
            conference_info = self.extract_conference_info_from_filename(csv_file_path, file_format)
            if not conference_info:
                logger.error(f"无法从文件名提取会议信息: {filename}")
                return None
            
            conference = conference_info['conference']
            year = conference_info['year']
            venue = conference_info.get('venue')
            
            # 读取CSV文件
            df = pd.read_csv(csv_file_path)
            
            # 检查必要的列是否存在
            if 'file_id' not in df.columns:
                logger.error(f"CSV文件中缺少file_id列: {filename}")
                return None
            
            # 定义输出列（将file_id替换为doi）
            output_columns = ['doi', 'title', 'authors', 'year', 'conference', 'venue', 'citationcount', 'abstract']
            
            # 添加原CSV中除file_id外的其他列
            original_columns = [col for col in df.columns if col != 'file_id']
            all_output_columns = output_columns + original_columns
            
            # 创建结果列表，只保存有DOI的论文
            valid_papers = []
            
            # 处理每一行数据
            successful_matches = 0
            total_rows = len(df)
            
            for index, row in df.iterrows():
                file_id = row['file_id']
                logger.info(f"处理论文 {index + 1}/{total_rows}: file_id={file_id}")
                
                # 根据文件格式选择匹配策略
                paper_info = None
                
                if file_format == 'aaai_format':
                    paper_info = self.find_paper_by_aaai_matching(conference, year, str(file_id))
                elif file_format == '2019_format':
                    paper_info = self.find_paper_by_2019_matching(conference, year, venue, str(file_id))
                else:  # standard_format
                    try:
                        file_id_int = int(file_id)
                        paper_info = self.find_paper_by_standard_matching(conference, year, venue, file_id_int)
                    except ValueError:
                        logger.error(f"无法将file_id转换为整数: {file_id}")
                
                if paper_info:
                    # 使用新的DOI过滤和替换逻辑
                    processed_paper = self.process_matched_paper(
                        row.to_dict(), paper_info, conference, year, venue
                    )
                    
                    if processed_paper:  # 只有有DOI的论文才被保留
                        # 添加原CSV中的其他列数据
                        for col in original_columns:
                            if col not in processed_paper:
                                processed_paper[col] = row[col]
                        
                        valid_papers.append(processed_paper)
                        successful_matches += 1
                    # 如果processed_paper为None，说明没有DOI，已经被record_no_doi_paper记录
                else:
                    # 未找到匹配的论文，也记录为无DOI
                    fake_paper_info = {
                        'title': f'未匹配论文 (file_id: {file_id})',
                        'paper_id': f'unmatched_{file_id}',
                        'doi': None
                    }
                    self.record_no_doi_paper(fake_paper_info, conference, year, venue)
            
            # 创建最终的DataFrame
            if valid_papers:
                new_df = pd.DataFrame(valid_papers, columns=all_output_columns)
                # 确保所有列都存在，缺失的列填充空值
                for col in all_output_columns:
                    if col not in new_df.columns:
                        new_df[col] = ''
            else:
                # 如果没有有效论文，创建空的DataFrame
                new_df = pd.DataFrame(columns=all_output_columns)
            
            # 输出统计信息
            logger.info(f"文件处理完成: {filename}")
            logger.info(f"总论文数: {total_rows}")
            logger.info(f"成功匹配: {successful_matches}")
            logger.info(f"匹配率: {successful_matches/total_rows*100:.2f}%")
            
            # 更新全局统计
            self.total_papers += total_rows
            self.total_matches += successful_matches
            
            return new_df
            
        except Exception as e:
            logger.error(f"处理CSV文件时发生错误: {csv_file_path}, 错误: {e}")
            return None
    
    def batch_process_csv_files(self, input_dir: str, output_file: str) -> bool:
        """
        批量处理CSV文件并合并结果
        
        Args:
            input_dir: 输入目录路径
            output_file: 输出文件路径
            
        Returns:
            bool: 处理是否成功
        """
        try:
            # 连接数据库
            if not self.db.connect():
                return False
            
            # 扫描CSV文件
            csv_pattern = os.path.join(input_dir, "*.csv")
            csv_files = glob.glob(csv_pattern)
            csv_files = [f for f in csv_files if not f.endswith('_merged.csv')]  # 排除已处理的文件
            
            if not csv_files:
                logger.error(f"在目录中未找到CSV文件: {input_dir}")
                return False
            
            logger.info(f"找到 {len(csv_files)} 个CSV文件待处理")
            
            # 初始化合并文件
            all_merged_df = None
            first_file = True
            
            # 逐个处理文件
            for i, csv_file in enumerate(csv_files, 1):
                logger.info(f"处理进度: {i}/{len(csv_files)} - {Path(csv_file).name}")
                
                processed_df = self.process_single_csv_file(csv_file)
                
                if processed_df is not None:
                    if first_file:
                        # 第一个文件，直接作为基础
                        all_merged_df = processed_df.copy()
                        first_file = False
                    else:
                        # 后续文件，追加到合并DataFrame
                        all_merged_df = pd.concat([all_merged_df, processed_df], ignore_index=True)
                    
                    self.processed_files.append(Path(csv_file).name)
                    logger.info(f"文件处理成功: {Path(csv_file).name}")
                else:
                    self.failed_files.append(Path(csv_file).name)
                    logger.error(f"文件处理失败: {Path(csv_file).name}")
            
            # 保存合并结果
            if all_merged_df is not None:
                all_merged_df.to_csv(output_file, index=False, encoding='utf-8')
                logger.info(f"合并结果已保存: {output_file}")
                logger.info(f"合并文件总行数: {len(all_merged_df)}")
            else:
                logger.error("没有成功处理的文件，无法生成合并结果")
                return False
            
            # 生成处理报告
            self.generate_processing_report()
            
            # 生成无DOI论文报告
            self.generate_and_save_no_doi_report()
            
            return True
            
        except Exception as e:
            logger.error(f"批量处理过程中发生错误: {e}")
            return False
        finally:
            self.db.close()
    
    def generate_processing_report(self):
        """生成处理报告"""
        doi_filtered_count = self.total_matches - self.no_doi_stats['total_count']
        
        report = f"""
批量CSV处理报告（DOI过滤版本）
==============================
处理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

处理统计:
- 总文件数: {len(self.processed_files) + len(self.failed_files)}
- 成功处理: {len(self.processed_files)}
- 处理失败: {len(self.failed_files)}
- 总论文数: {self.total_papers}
- 成功匹配: {self.total_matches}
- 整体匹配率: {self.total_matches/self.total_papers*100:.2f}%

DOI过滤统计:
- 有DOI论文数: {doi_filtered_count}
- 无DOI论文数: {self.no_doi_stats['total_count']}
- DOI覆盖率: {doi_filtered_count/self.total_matches*100:.2f}%
- 最终输出论文数: {doi_filtered_count}

成功处理的文件:
{chr(10).join(f"- {f}" for f in self.processed_files)}

失败的文件:
{chr(10).join(f"- {f}" for f in self.failed_files) if self.failed_files else "无"}
"""
        
        logger.info(report)
        
        # 保存报告到文件
        report_file = f"batch_processing_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        logger.info(f"处理报告已保存: {report_file}")


def main():
    """主函数"""
    input_directory = r"<LOCAL_WIN_PATH>\Desktop\Fine-grained_Paper_Dataset\data\extrcated_csv"
    output_directory = r"<LOCAL_WIN_PATH>\Desktop\Fine-grained_Paper_Dataset\data\merged_csv"
    output_file = os.path.join(output_directory, "all_merged.csv")
    
    # 确保输出目录存在
    os.makedirs(output_directory, exist_ok=True)
    
    logger.info("开始批量CSV处理...")
    logger.info(f"输入目录: {input_directory}")
    logger.info(f"输出文件: {output_file}")
    
    matcher = BatchCSVMatcher()
    success = matcher.batch_process_csv_files(input_directory, output_file)
    
    if success:
        logger.info("批量CSV处理成功完成！")
    else:
        logger.error("批量CSV处理失败，请查看日志获取详细信息。")


if __name__ == "__main__":
    main()
