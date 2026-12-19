#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
编码乱码检查工具
检查CSV文件中的编码问题和乱码字符

作者：规划者
创建时间：2025-10-11
"""

import pandas as pd
import numpy as np
import logging
import re
import unicodedata
from typing import Dict, List, Any, Tuple
from datetime import datetime
import chardet

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('encoding_corruption_check.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class EncodingCorruptionChecker:
    """编码乱码检查工具"""
    
    def __init__(self, csv_file_path: str):
        self.csv_file_path = csv_file_path
        self.df = None
        self.original_count = 0
        
        # 检查结果
        self.check_results = {
            'total_papers': 0,
            'encoding_issues': [],
            'corruption_patterns': [],
            'suspicious_characters': [],
            'field_corruption_stats': {},
            'encoding_detection': None
        }
        
        # 常见乱码模式
        self.corruption_patterns = [
            # UTF-8 BOM 乱码
            r'[\ufeff]',
            # 常见编码转换错误
            r'â€™',  # 单引号乱码
            r'â€œ',  # 左双引号乱码
            r'â€\x9d',  # 右双引号乱码
            r'Ã¡|Ã©|Ã­|Ã³|Ãº',  # 重音字符乱码
            r'â\x80\x99|â\x80\x9c|â\x80\x9d',  # 智能引号乱码
            # 中文乱码
            r'锟斤拷',
            r'烫烫烫',
            # 问号替换字符
            r'\?{2,}',  # 连续问号
            # 不可见字符
            r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]',
            # 替换字符
            r'\ufffd',  # Unicode替换字符
            # HTML实体未解码
            r'&[a-zA-Z]+;|&#\d+;',
            # 混合编码
            r'[^\x00-\x7F]+.*[^\x00-\x7F]+.*\?',
        ]
        
        # 可疑字符范围
        self.suspicious_char_ranges = [
            (0x0000, 0x001F, "控制字符"),
            (0x007F, 0x009F, "扩展控制字符"),
            (0xFFF0, 0xFFFF, "特殊用途字符"),
            (0xD800, 0xDFFF, "代理字符"),
        ]
    
    def detect_file_encoding(self) -> Dict[str, Any]:
        """检测文件编码"""
        logger.info("检测文件编码...")
        
        try:
            with open(self.csv_file_path, 'rb') as f:
                raw_data = f.read(10000)  # 读取前10KB进行检测
                
            encoding_result = chardet.detect(raw_data)
            
            self.check_results['encoding_detection'] = encoding_result
            
            logger.info(f"检测到的编码: {encoding_result['encoding']}")
            logger.info(f"置信度: {encoding_result['confidence']:.2%}")
            
            return encoding_result
            
        except Exception as e:
            logger.error(f"编码检测失败: {e}")
            return {'encoding': 'unknown', 'confidence': 0.0}
    
    def load_data_with_encoding_check(self) -> bool:
        """使用编码检查加载数据"""
        try:
            # 先检测编码
            encoding_info = self.detect_file_encoding()
            
            logger.info(f"尝试加载数据文件: {self.csv_file_path}")
            
            # 尝试多种编码方式加载
            encodings_to_try = ['utf-8', 'utf-8-sig', 'gbk', 'gb2312', 'latin1', 'cp1252']
            
            if encoding_info['encoding'] and encoding_info['encoding'] not in encodings_to_try:
                encodings_to_try.insert(0, encoding_info['encoding'])
            
            for encoding in encodings_to_try:
                try:
                    logger.info(f"尝试使用编码: {encoding}")
                    self.df = pd.read_csv(self.csv_file_path, encoding=encoding)
                    self.original_count = len(self.df)
                    
                    logger.info(f"成功使用编码 {encoding} 加载数据，总计 {self.original_count} 篇论文")
                    logger.info(f"数据列数: {len(self.df.columns)}")
                    
                    self.check_results['total_papers'] = self.original_count
                    return True
                    
                except UnicodeDecodeError as e:
                    logger.warning(f"编码 {encoding} 失败: {e}")
                    continue
                except Exception as e:
                    logger.warning(f"使用编码 {encoding} 加载失败: {e}")
                    continue
            
            logger.error("所有编码尝试都失败了")
            return False
            
        except Exception as e:
            logger.error(f"加载数据失败: {e}")
            return False
    
    def check_corruption_patterns(self, text: str) -> List[Dict[str, Any]]:
        """检查文本中的乱码模式"""
        if not isinstance(text, str) or pd.isna(text):
            return []
        
        found_patterns = []
        
        for i, pattern in enumerate(self.corruption_patterns):
            matches = re.finditer(pattern, text)
            for match in matches:
                found_patterns.append({
                    'pattern_index': i,
                    'pattern': pattern,
                    'match': match.group(),
                    'start': match.start(),
                    'end': match.end(),
                    'context': text[max(0, match.start()-20):match.end()+20]
                })
        
        return found_patterns
    
    def check_suspicious_characters(self, text: str) -> List[Dict[str, Any]]:
        """检查可疑字符"""
        if not isinstance(text, str) or pd.isna(text):
            return []
        
        suspicious_chars = []
        
        for char in text:
            char_code = ord(char)
            
            # 检查是否在可疑字符范围内
            for start, end, description in self.suspicious_char_ranges:
                if start <= char_code <= end:
                    suspicious_chars.append({
                        'character': char,
                        'unicode_code': char_code,
                        'unicode_name': unicodedata.name(char, 'UNKNOWN'),
                        'category': unicodedata.category(char),
                        'description': description
                    })
                    break
            
            # 检查不可打印字符
            if not char.isprintable() and char not in ['\n', '\r', '\t']:
                suspicious_chars.append({
                    'character': repr(char),
                    'unicode_code': char_code,
                    'unicode_name': unicodedata.name(char, 'UNKNOWN'),
                    'category': unicodedata.category(char),
                    'description': "不可打印字符"
                })
        
        return suspicious_chars
    
    def analyze_field_corruption(self) -> Dict[str, Any]:
        """分析各字段的乱码情况"""
        logger.info("分析各字段的乱码情况...")
        
        field_stats = {}
        
        # 分析文本字段
        text_columns = []
        for col in self.df.columns:
            if self.df[col].dtype == 'object':
                text_columns.append(col)
        
        logger.info(f"检查 {len(text_columns)} 个文本字段的乱码情况")
        
        for col in text_columns:
            logger.info(f"检查字段: {col}")
            
            field_corruption = {
                'total_entries': 0,
                'entries_with_corruption': 0,
                'entries_with_suspicious_chars': 0,
                'corruption_examples': [],
                'suspicious_char_examples': []
            }
            
            for idx, value in enumerate(self.df[col]):
                if pd.isna(value):
                    continue
                
                field_corruption['total_entries'] += 1
                
                # 检查乱码模式
                corruption_patterns = self.check_corruption_patterns(str(value))
                if corruption_patterns:
                    field_corruption['entries_with_corruption'] += 1
                    if len(field_corruption['corruption_examples']) < 5:  # 只保存前5个例子
                        field_corruption['corruption_examples'].append({
                            'row_index': idx,
                            'value_preview': str(value)[:200] + '...' if len(str(value)) > 200 else str(value),
                            'patterns_found': corruption_patterns
                        })
                
                # 检查可疑字符
                suspicious_chars = self.check_suspicious_characters(str(value))
                if suspicious_chars:
                    field_corruption['entries_with_suspicious_chars'] += 1
                    if len(field_corruption['suspicious_char_examples']) < 5:  # 只保存前5个例子
                        field_corruption['suspicious_char_examples'].append({
                            'row_index': idx,
                            'value_preview': str(value)[:200] + '...' if len(str(value)) > 200 else str(value),
                            'suspicious_chars': suspicious_chars[:10]  # 只保存前10个可疑字符
                        })
            
            field_stats[col] = field_corruption
        
        self.check_results['field_corruption_stats'] = field_stats
        
        logger.info("字段乱码分析完成")
        return field_stats
    
    def identify_problematic_papers(self) -> List[Dict[str, Any]]:
        """识别有乱码问题的论文"""
        logger.info("识别有乱码问题的论文...")
        
        problematic_papers = []
        
        for idx, row in self.df.iterrows():
            paper_issues = {
                'row_index': idx,
                'doi': row.get('doi', 'Unknown'),
                'title': str(row.get('title', 'Unknown'))[:100] + '...' if len(str(row.get('title', ''))) > 100 else str(row.get('title', 'Unknown')),
                'corruption_issues': [],
                'suspicious_char_issues': [],
                'total_issues': 0
            }
            
            # 检查每个文本字段
            for col in self.df.columns:
                if self.df[col].dtype == 'object' and not pd.isna(row[col]):
                    value = str(row[col])
                    
                    # 检查乱码模式
                    corruption_patterns = self.check_corruption_patterns(value)
                    if corruption_patterns:
                        paper_issues['corruption_issues'].append({
                            'field': col,
                            'patterns': corruption_patterns
                        })
                    
                    # 检查可疑字符
                    suspicious_chars = self.check_suspicious_characters(value)
                    if suspicious_chars:
                        paper_issues['suspicious_char_issues'].append({
                            'field': col,
                            'characters': suspicious_chars[:5]  # 只保存前5个
                        })
            
            paper_issues['total_issues'] = len(paper_issues['corruption_issues']) + len(paper_issues['suspicious_char_issues'])
            
            if paper_issues['total_issues'] > 0:
                problematic_papers.append(paper_issues)
        
        self.check_results['encoding_issues'] = problematic_papers
        
        logger.info(f"识别到 {len(problematic_papers)} 篇论文存在编码问题")
        return problematic_papers
    
    def generate_corruption_report(self) -> str:
        """生成乱码检查报告"""
        
        total_problematic = len(self.check_results['encoding_issues'])
        
        # 处理编码信息
        encoding_info = self.check_results['encoding_detection']
        detected_encoding = encoding_info['encoding'] if encoding_info else 'Unknown'
        confidence = f"{encoding_info['confidence']:.2%}" if encoding_info else 'Unknown'
        
        report = f"""
编码乱码检查详细报告
==================
检查时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
数据文件: {self.csv_file_path}

文件编码信息:
- 检测到的编码: {detected_encoding}
- 置信度: {confidence}

数据概况:
- 总论文数: {self.check_results['total_papers']}
- 存在编码问题的论文数: {total_problematic}
- 问题论文比例: {(total_problematic/self.check_results['total_papers'])*100:.2f}%

字段乱码统计:
"""
        
        # 字段统计
        if self.check_results['field_corruption_stats']:
            for field, stats in self.check_results['field_corruption_stats'].items():
                corruption_rate = (stats['entries_with_corruption'] / stats['total_entries']) * 100 if stats['total_entries'] > 0 else 0
                suspicious_rate = (stats['entries_with_suspicious_chars'] / stats['total_entries']) * 100 if stats['total_entries'] > 0 else 0
                
                report += f"\n{field}:\n"
                report += f"  - 总条目数: {stats['total_entries']}\n"
                report += f"  - 乱码条目数: {stats['entries_with_corruption']} ({corruption_rate:.2f}%)\n"
                report += f"  - 可疑字符条目数: {stats['entries_with_suspicious_chars']} ({suspicious_rate:.2f}%)\n"
        
        report += f"\n问题论文详情 (前20篇):\n"
        
        # 显示前20篇有问题的论文
        for i, paper in enumerate(self.check_results['encoding_issues'][:20], 1):
            report += f"{i:2d}. DOI: {paper['doi']}\n"
            report += f"    标题: {paper['title']}\n"
            report += f"    问题总数: {paper['total_issues']}\n"
            
            if paper['corruption_issues']:
                report += f"    乱码问题字段: {', '.join([issue['field'] for issue in paper['corruption_issues']])}\n"
            
            if paper['suspicious_char_issues']:
                report += f"    可疑字符字段: {', '.join([issue['field'] for issue in paper['suspicious_char_issues']])}\n"
            
            report += "\n"
        
        if len(self.check_results['encoding_issues']) > 20:
            report += f"... 还有 {len(self.check_results['encoding_issues']) - 20} 篇论文存在编码问题\n\n"
        
        # 数据质量评估
        report += f"数据质量评估:\n"
        if total_problematic == 0:
            report += f"✅ 未发现编码乱码问题，数据编码正常\n"
        elif total_problematic < self.check_results['total_papers'] * 0.01:
            report += f"⚠️ 发现少量编码问题 (<1%)，建议检查和修复\n"
        elif total_problematic < self.check_results['total_papers'] * 0.05:
            report += f"⚠️ 发现一定数量的编码问题 (<5%)，建议重点处理\n"
        else:
            report += f"❌ 发现大量编码问题 (≥5%)，需要系统性修复\n"
        
        return report
    
    def save_results(self):
        """保存检查结果"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 保存问题论文详情
        if self.check_results['encoding_issues']:
            problem_data = []
            for paper in self.check_results['encoding_issues']:
                problem_data.append({
                    'doi': paper['doi'],
                    'title': paper['title'],
                    'total_issues': paper['total_issues'],
                    'corruption_fields': ', '.join([issue['field'] for issue in paper['corruption_issues']]),
                    'suspicious_char_fields': ', '.join([issue['field'] for issue in paper['suspicious_char_issues']])
                })
            
            problem_df = pd.DataFrame(problem_data)
            problem_file = f"encoding_problems_{timestamp}.csv"
            problem_df.to_csv(problem_file, index=False, encoding='utf-8')
            logger.info(f"编码问题详情已保存: {problem_file}")
        
        # 保存综合报告
        report = self.generate_corruption_report()
        report_file = f"encoding_corruption_report_{timestamp}.txt"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        logger.info(f"编码检查报告已保存: {report_file}")
        logger.info(report)
    
    def run_full_check(self) -> bool:
        """运行完整的编码乱码检查"""
        logger.info("开始编码乱码检查...")
        
        # 分析字段乱码情况
        self.analyze_field_corruption()
        
        # 识别问题论文
        self.identify_problematic_papers()
        
        # 保存结果
        self.save_results()
        
        logger.info("编码乱码检查完成！")
        return True


def main():
    """主函数"""
    csv_file_path = r"<LOCAL_WIN_PATH>\Desktop\Fine-grained_Paper_Dataset\data\merged_csv\all_merged_cleaned.csv"
    
    logger.info("开始编码乱码检查...")
    
    checker = EncodingCorruptionChecker(csv_file_path)
    
    if not checker.load_data_with_encoding_check():
        logger.error("数据加载失败，退出程序")
        return
    
    success = checker.run_full_check()
    
    if success:
        logger.info("编码乱码检查成功完成！")
    else:
        logger.error("检查失败，请查看日志获取详细信息。")


if __name__ == "__main__":
    main()
