#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CSV数据库匹配补全脚本
用于补全CSV文件中的论文信息，通过数据库匹配获取完整的论文数据

作者：执行者
创建时间：2025-09-28
"""

import os
import re
import csv
import logging
import pandas as pd
import mysql.connector
from typing import Dict, List, Tuple, Optional
from pathlib import Path

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('csv_matcher.log', encoding='utf-8'),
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
        if self.connection:
            self.connection.close()
        logger.info("数据库连接已关闭")


class CSVMatcher:
    """CSV文件数据库匹配器"""
    
    def __init__(self):
        self.db = DatabaseConnection()
        
    def extract_conference_info_from_filename(self, csv_filename: str) -> Dict[str, str]:
        """
        从CSV文件名提取会议信息三元组
        
        Args:
            csv_filename: CSV文件名，如 "ACL-2024-short_predictions.csv"
            
        Returns:
            Dict: 包含conference, year, venue的字典
        """
        # 移除路径和扩展名，只保留文件名
        basename = Path(csv_filename).stem
        
        # 移除_predictions后缀
        if basename.endswith('_predictions'):
            basename = basename[:-12]
        
        # 解析格式：CONFERENCE-YEAR-VENUE
        parts = basename.split('-')
        if len(parts) >= 3:
            conference = parts[0].upper()
            year = int(parts[1])
            venue = parts[2].lower()  # main, short, findings等
            
            logger.info(f"从文件名提取会议信息: {conference}-{year}-{venue}")
            return {
                'conference': conference,
                'year': year, 
                'venue': venue
            }
        else:
            logger.error(f"无法解析文件名格式: {basename}")
            return {}
    
    def extract_doi_number(self, doi: str) -> Optional[int]:
        """
        从DOI字符串中提取最后的数字
        
        Args:
            doi: DOI字符串，例如 "10.18653/v1/2020.emnlp-main.4"
            
        Returns:
            Optional[int]: 提取的数字，如果无法提取则返回None
        """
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
        """
        从PDF URL字段末尾提取数字
        
        Args:
            pdf_url: PDF URL字符串，例如 "https://aclanthology.org/2022.findings-emnlp.1.pdf"
            
        Returns:
            Optional[int]: 提取的数字，如果无法提取则返回None
        """
        if not pdf_url:
            return None
        
        # 使用正则表达式提取URL末尾的数字
        match = re.search(r'(\d+)(?:\D*?)$', pdf_url)
        if match:
            try:
                return int(match.group(1))
            except ValueError:
                return None
        return None
    
    def find_paper_by_dual_matching(self, conference: str, year: int, venue: str, file_id: int) -> Optional[Dict]:
        """
        使用双重匹配策略查找论文
        
        Args:
            conference: 会议名称
            year: 年份
            venue: 论文类型
            file_id: 文件ID（对应论文编号）
            
        Returns:
            Optional[Dict]: 匹配到的论文信息，如果未找到则返回None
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
                logger.info(f"DOI匹配成功: {conference}-{year}-{venue}-{file_id}")
                return result
            
            # 第二步：DOI匹配失败，尝试PDF URL匹配
            pdf_query = """
            SELECT 
                p.paper_id,
                p.title,
                p.abstract,
                p.doi,
                p.pdf_url,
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
                    logger.info(f"PDF URL匹配成功: {conference}-{year}-{venue}-{file_id}")
                    return pdf_result
            
            logger.warning(f"未找到匹配的论文: {conference}-{year}-{venue}-{file_id}")
            return None
            
        except mysql.connector.Error as err:
            logger.error(f"数据库查询错误: {err}")
            return None
    
    def process_csv_file(self, input_csv_path: str, output_csv_path: str = None) -> bool:
        """
        处理CSV文件，补全论文信息
        
        Args:
            input_csv_path: 输入CSV文件路径
            output_csv_path: 输出CSV文件路径，如果为None则自动生成
            
        Returns:
            bool: 处理是否成功
        """
        try:
            # 连接数据库
            if not self.db.connect():
                return False
            
            # 从文件名提取会议信息
            conference_info = self.extract_conference_info_from_filename(input_csv_path)
            if not conference_info:
                logger.error("无法从文件名提取会议信息")
                return False
            
            conference = conference_info['conference']
            year = conference_info['year']
            venue = conference_info['venue']
            
            # 读取CSV文件
            logger.info(f"读取CSV文件: {input_csv_path}")
            df = pd.read_csv(input_csv_path)
            
            # 检查必要的列是否存在
            if 'file_id' not in df.columns:
                logger.error("CSV文件中缺少file_id列")
                return False
            
            # 在file_id后插入新列
            new_columns = ['title', 'authors', 'year', 'conference', 'venue', 'citationcount', 'abstract']
            
            # 找到file_id列的位置
            file_id_index = df.columns.get_loc('file_id')
            
            # 创建新的DataFrame结构
            new_df_columns = list(df.columns[:file_id_index + 1]) + new_columns + list(df.columns[file_id_index + 1:])
            new_df = pd.DataFrame(columns=new_df_columns)
            
            # 复制原有数据
            for col in df.columns:
                new_df[col] = df[col]
            
            # 初始化新列为空值
            for col in new_columns:
                new_df[col] = ''
            
            # 处理每一行数据
            successful_matches = 0
            total_rows = len(new_df)
            
            for index, row in new_df.iterrows():
                file_id = int(row['file_id'])
                logger.info(f"处理论文 {index + 1}/{total_rows}: file_id={file_id}")
                
                # 查找匹配的论文
                paper_info = self.find_paper_by_dual_matching(conference, year, venue, file_id)
                
                if paper_info:
                    # 填充论文信息
                    new_df.at[index, 'title'] = paper_info.get('title', '') or ''
                    new_df.at[index, 'authors'] = paper_info.get('authors', '') or ''
                    new_df.at[index, 'year'] = year
                    new_df.at[index, 'conference'] = conference
                    new_df.at[index, 'venue'] = venue
                    new_df.at[index, 'citationcount'] = ''  # 数据库中无此字段，保持空值
                    new_df.at[index, 'abstract'] = paper_info.get('abstract', '') or ''
                    
                    successful_matches += 1
                else:
                    # 未找到匹配，填入基本信息，其他保持空值
                    new_df.at[index, 'year'] = year
                    new_df.at[index, 'conference'] = conference
                    new_df.at[index, 'venue'] = venue
            
            # 生成输出文件名 - 固定保存到指定目录
            if output_csv_path is None:
                input_path = Path(input_csv_path)
                # 创建输出目录
                output_dir = Path("<LOCAL_WIN_PATH>/Desktop/调LLMAPI上传文件/data/project/merged_csv")
                output_dir.mkdir(parents=True, exist_ok=True)
                # 生成输出文件名：原文件名 + merged
                output_filename = f"{input_path.stem.replace('_predictions', '')}_merged.csv"
                output_csv_path = output_dir / output_filename
            
            # 保存结果
            new_df.to_csv(output_csv_path, index=False, encoding='utf-8')
            
            # 输出统计信息
            logger.info(f"处理完成！")
            logger.info(f"总论文数: {total_rows}")
            logger.info(f"成功匹配: {successful_matches}")
            logger.info(f"匹配率: {successful_matches/total_rows*100:.2f}%")
            logger.info(f"输出文件: {output_csv_path}")
            
            return True
            
        except Exception as e:
            logger.error(f"处理CSV文件时发生错误: {e}")
            return False
        finally:
            self.db.close()


def main():
    """主函数"""
    import sys
    
    if len(sys.argv) < 2:
        print("使用方法: python csv_database_matcher.py <input_csv_file> [output_csv_file]")
        print("示例: python csv_database_matcher.py ACL-2024-short_predictions.csv")
        return
    
    input_csv = sys.argv[1]
    output_csv = sys.argv[2] if len(sys.argv) > 2 else None
    
    if not os.path.exists(input_csv):
        print(f"错误: 输入文件不存在: {input_csv}")
        return
    
    matcher = CSVMatcher()
    success = matcher.process_csv_file(input_csv, output_csv)
    
    if success:
        print("CSV文件处理成功！")
    else:
        print("CSV文件处理失败，请查看日志获取详细信息。")


if __name__ == "__main__":
    main()
