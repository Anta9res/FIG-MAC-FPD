#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Markdown文件内容提取到CSV的脚本
从extracted_md目录中的各个系列提取.md文件内容，转换为结构化CSV文件

作者：AI助手
创建时间：2025-09-26
"""

import os
import csv
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('extraction_log.txt', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class MarkdownToCSVExtractor:
    """Markdown文件内容提取到CSV的主类"""
    
    def __init__(self, source_dir: str, target_dir: str):
        """
        初始化提取器
        
        Args:
            source_dir: 源目录路径 (extracted_md)
            target_dir: 目标目录路径 (extrcated_csv)
        """
        self.source_dir = Path(source_dir)
        self.target_dir = Path(target_dir)
        
        # 确保目标目录存在
        self.target_dir.mkdir(parents=True, exist_ok=True)
        
        # 必需字段定义（13个字段，移除experimental_results）
        self.required_fields = {
            'file_id': None,  # 文件名，不需要关键词匹配
            'core_problem': 'Core Problem',
            'related_work': 'Related Work',
            'preliminary_innovation_analysis': 'Preliminary Innovation Analysis',
            'research_question_1': 'Research Question 1',
            'simplified_research_question_1': 'Simplified Research Question 1',
            'solution_1': 'Solution 1',
            'simplified_solution_1': 'Simplified Solution 1',
            'research_question_2': 'Research Question 2',
            'simplified_research_question_2': 'Simplified Research Question 2',
            'solution_2': 'Solution 2',
            'simplified_solution_2': 'Simplified Solution 2',
            'framework_summary': 'Framework Summary'
        }
        
        # 可选字段定义
        self.optional_fields = {
            'research_question_3': 'Research Question 3',
            'simplified_research_question_3': 'Simplified Research Question 3',
            'solution_3': 'Solution 3',
            'simplified_solution_3': 'Simplified Solution 3',
            'research_question_4': 'Research Question 4',
            'simplified_research_question_4': 'Simplified Research Question 4',
            'solution_4': 'Solution 4',
            'simplified_solution_4': 'Simplified Solution 4'
        }
        
        # 所有字段（用于CSV头部，移除experimental_results）
        self.all_fields = [
            'file_id', 'core_problem', 'related_work', 'preliminary_innovation_analysis',
            'research_question_1', 'simplified_research_question_1', 'solution_1', 'simplified_solution_1',
            'research_question_2', 'simplified_research_question_2', 'solution_2', 'simplified_solution_2',
            'research_question_3', 'simplified_research_question_3', 'solution_3', 'simplified_solution_3',
            'research_question_4', 'simplified_research_question_4', 'solution_4', 'simplified_solution_4',
            'framework_summary'
        ]
        
        
        # 统计信息
        self.stats = {
            'total_series': 0,
            'total_files': 0,
            'successful_extractions': 0,
            'failed_extractions': 0,
            'missing_fields_count': 0,
            'out_of_range_fields_count': 0,
            'quality_rejected_count': 0,
            'numbered_keyword_conflict_count': 0
        }
        
        # 错误记录
        self.errors = []
        self.out_of_range_files = []  # 记录包含超出范围字段的文件
        self.quality_rejected_files = []  # 记录质量检查失败的文件
        
        # 警告系统
        self.warnings = []  # 所有警告的汇总
        self.framework_warnings = []  # Framework Summary相关警告（已废弃，保留兼容性）
        self.framework_optional_keyword_warnings = []  # 最后必需关键词后存在##非必需关键词警告
        self.framework_non_keyword_warnings = []  # 最后必需关键词后存在##非关键词行警告
        self.invalid_keyword_warnings = []  # 无效关键词警告
        self.duplicate_keyword_warnings = []  # 重复关键词警告
        self.numbered_keyword_conflict_errors = []  # 带数字关键词冲突错误
        self.current_file_warnings = {}  # 当前文件的警告标记
        
        # 关键词标记系统
        self.extracted_flags = {}  # 当前文件的关键词提取标记
        self.framework_summary_position = -1  # Framework Summary位置（保留兼容性）
        self.inherited_position = -1  # 继承Framework Summary地位的关键词位置（保留兼容性）
        
        # 恢复简单的行号标记停止边界系统
        self.stop_boundary_line_idx = -1  # 停止边界行号
        self.final_keyword_info = None    # 最终关键词信息
    
    def clean_markdown_content(self, content: str, preserve_framework_headers: bool = False) -> str:
        """
        彻底清洗整个文档的Markdown格式内容
        
        Args:
            content: 原始文档内容
            preserve_framework_headers: 是否保留Framework Summary后的"###"/"##"标记
            
        Returns:
            清洗后的内容
        """
        if preserve_framework_headers:
            # 选择性清洗：保留Framework Summary后的"###"/"##"标记
            lines = content.split('\n')
            framework_summary_found = False
            framework_summary_line_idx = -1
            header_lines_to_preserve = set()
            
            # 查找Framework Summary位置
            for i, line in enumerate(lines):
                line_lower = line.lower().strip()
                if 'framework summary:' in line_lower:
                    framework_summary_found = True
                    framework_summary_line_idx = i
                    break
            
            # 如果找到Framework Summary，标记需要保留的标题行
            if framework_summary_found:
                for i in range(framework_summary_line_idx + 1, len(lines)):
                    line = lines[i].strip()
                    if line.startswith('###') or line.startswith('##'):
                        header_lines_to_preserve.add(i)
                        break  # 只保留第一个找到的标题行
            
            # 逐行处理
            cleaned_lines = []
            for i, line in enumerate(lines):
                if i in header_lines_to_preserve:
                    # 保留Framework Summary后的"###"/"##"行
                    cleaned_lines.append(line)
                else:
                    # 清洗其他行的md格式
                    cleaned_line = line
                    cleaned_line = re.sub(r'^#{1,6}\s*', '', cleaned_line)  # 去除标题符号
                    cleaned_line = re.sub(r'\*\*(.*?)\*\*', r'\1', cleaned_line)  # 去除粗体符号
                    cleaned_line = re.sub(r'\*(.*?)\*', r'\1', cleaned_line)  # 去除斜体符号
                    cleaned_line = re.sub(r'^---+\s*$', '', cleaned_line)  # 去除分隔线
                    cleaned_line = re.sub(r'^===+\s*$', '', cleaned_line)  # 去除另一种分隔线
                    cleaned_line = re.sub(r'`([^`]+)`', r'\1', cleaned_line)  # 去除行内代码符号
                    cleaned_lines.append(cleaned_line)
            
            return '\n'.join(cleaned_lines)
        else:
            # 彻底去除所有Markdown格式符号
            content = re.sub(r'^#{1,6}\s*', '', content, flags=re.MULTILINE)  # 去除标题符号
            content = re.sub(r'\*\*(.*?)\*\*', r'\1', content)  # 去除粗体符号，保留内容
            content = re.sub(r'\*(.*?)\*', r'\1', content)  # 去除斜体符号，保留内容
            content = re.sub(r'^---+\s*$', '', content, flags=re.MULTILINE)  # 去除分隔线
            content = re.sub(r'^===+\s*$', '', content, flags=re.MULTILINE)  # 去除另一种分隔线
            content = re.sub(r'`([^`]+)`', r'\1', content)  # 去除行内代码符号，保留内容
            
            return content
    
    def clean_markdown_content_simple(self, content: str) -> str:
        """
        简化的markdown清洗方法 - 直接清除所有markdown标记
        
        Args:
            content: 原始文档内容
            
        Returns:
            清洗后的内容
        """
        # 彻底去除所有Markdown格式符号
        content = re.sub(r'^#{1,6}\s*', '', content, flags=re.MULTILINE)  # 去除标题符号
        content = re.sub(r'\*\*(.*?)\*\*', r'\1', content)  # 去除粗体符号，保留内容
        content = re.sub(r'\*(.*?)\*', r'\1', content)  # 去除斜体符号，保留内容
        content = re.sub(r'^---+\s*$', '', content, flags=re.MULTILINE)  # 去除分隔线
        content = re.sub(r'^===+\s*$', '', content, flags=re.MULTILINE)  # 去除另一种分隔线
        content = re.sub(r'`([^`]+)`', r'\1', content)  # 去除行内代码符号，保留内容
        
        return content
    
    def skip_think_tags(self, content: str) -> str:
        """
        跳过文档开头的<think>...</think>标签内容
        
        Args:
            content: 原始文档内容
            
        Returns:
            跳过<think>标签后的内容
        """
        # 查找</think>标签的位置
        think_end_pattern = r'</think>\s*\n?'
        match = re.search(think_end_pattern, content, re.IGNORECASE)
        
        if match:
            # 跳过</think>标签及其后的空行
            start_pos = match.end()
            return content[start_pos:].lstrip('\n')
        
        # 如果没有找到</think>标签，返回原内容
        return content
    
    def _add_invalid_keyword_warning(self, md_file_path: Path, line_content: str, keyword: str) -> None:
        """
        添加无效关键词警告
        
        Args:
            md_file_path: MD文件路径
            line_content: 行内容
            keyword: 关键词
        """
        file_path_str = str(md_file_path) if md_file_path else 'unknown'
        warning_msg = f"文件 {file_path_str} 发现无效关键词（缺少冒号）: {keyword} -> {line_content}"
        
        self.invalid_keyword_warnings.append({
            'file_path': file_path_str,
            'type': 'invalid_keyword_no_colon',
            'message': warning_msg,
            'keyword': keyword,
            'line_content': line_content
        })
        
        # 不在这里输出警告，等到程序结束时统一输出
    
    def _initialize_extraction_flags(self) -> None:
        """
        初始化当前文件的关键词提取标记
        """
        self.extracted_flags = {}
        
        # 初始化必需字段标记
        for field_name in self.required_fields.keys():
            if field_name != 'file_id':  # file_id不需要提取标记
                self.extracted_flags[field_name] = False
        
        # 初始化可选字段标记
        for field_name in self.optional_fields.keys():
            self.extracted_flags[field_name] = False
        
        # 重置位置标记
        self.framework_summary_position = -1
        self.inherited_position = -1
        
        # 重置简单的停止边界标记
        self.stop_boundary_line_idx = -1
        self.final_keyword_info = None
    
    def _check_required_fields_completion(self) -> bool:
        """
        检查所有必需关键词是否都已被标记
        
        Returns:
            bool: 所有必需关键词都已标记返回True，否则返回False
        """
        for field_name in self.required_fields.keys():
            if field_name != 'file_id' and not self.extracted_flags.get(field_name, False):
                return False
        return True
    
    def _get_unmarked_required_fields(self) -> List[str]:
        """
        获取未标记的必需字段列表
        
        Returns:
            List[str]: 未标记的必需字段名列表
        """
        unmarked = []
        for field_name in self.required_fields.keys():
            if field_name != 'file_id' and not self.extracted_flags.get(field_name, False):
                unmarked.append(field_name)
        return unmarked
    
    def _is_required_field(self, field_name: str) -> bool:
        """
        判断字段是否为必需字段
        
        Args:
            field_name: 字段名
            
        Returns:
            bool: 是必需字段返回True，否则返回False
        """
        return field_name in self.required_fields
    
    def _add_duplicate_keyword_warning(self, file_path: Path, field_name: str, keyword: str, line_content: str) -> None:
        """
        添加重复关键词警告
        
        Args:
            file_path: 文件路径
            field_name: 字段名
            keyword: 关键词
            line_content: 行内容
        """
        file_path_str = str(file_path) if file_path else str(getattr(self, 'current_processing_file', 'unknown'))
        warning_msg = f"文件 {file_path_str} 发现重复关键词: {keyword} (字段: {field_name})"
        
        self.duplicate_keyword_warnings.append({
            'file_path': file_path_str,
            'type': 'duplicate_keyword',
            'message': warning_msg,
            'field_name': field_name,
            'keyword': keyword,
            'line_content': line_content
        })
        
        logger.warning(warning_msg)
    
    def _check_numbered_keywords_integrity(self, extracted_data: Dict[str, str], file_path: Path) -> bool:
        """
        检查带数字关键词的完整性
        
        对于数字X（1-4），如果出现任何一个相关关键词，则该数字的所有四个关键词必须全部存在：
        - Research Question X
        - Solution X  
        - Simplified Research Question X
        - Simplified Solution X
        
        Args:
            extracted_data: 提取的数据
            file_path: 文件路径
            
        Returns:
            bool: 完整性检查通过返回True，否则返回False
        """
        # 定义每个数字对应的四个关键词字段
        numbered_keyword_groups = {
            1: ['research_question_1', 'solution_1', 'simplified_research_question_1', 'simplified_solution_1'],
            2: ['research_question_2', 'solution_2', 'simplified_research_question_2', 'simplified_solution_2'],
            3: ['research_question_3', 'solution_3', 'simplified_research_question_3', 'simplified_solution_3'],
            4: ['research_question_4', 'solution_4', 'simplified_research_question_4', 'simplified_solution_4']
        }
        
        integrity_passed = True
        
        for number, field_group in numbered_keyword_groups.items():
            # 检查该数字组中是否有任何字段被提取
            extracted_fields = []
            missing_fields = []
            
            for field_name in field_group:
                if extracted_data.get(field_name, '').strip():
                    extracted_fields.append(field_name)
                else:
                    missing_fields.append(field_name)
            
            # 如果有字段被提取，但不是全部，则报错
            if extracted_fields and missing_fields:
                integrity_passed = False
                
                # 记录详细错误信息（包含最终关键词和停止边界信息）
                error_msg = f"文件 {file_path} 带数字关键词冲突 (数字{number}): 已提取 {extracted_fields}，但缺失 {missing_fields}"
                
                # 添加最终关键词信息
                if hasattr(self, 'final_keyword_info') and self.final_keyword_info:
                    error_msg += f" | 最终关键词: {self.final_keyword_info['keyword']} (行号: {self.final_keyword_info['line_idx']})"
                else:
                    error_msg += " | 最终关键词: 未确定"
                
                # 添加停止边界信息
                if hasattr(self, 'stop_boundary_line_idx') and self.stop_boundary_line_idx >= 0:
                    error_msg += f" | 停止边界: 行号 {self.stop_boundary_line_idx}"
                else:
                    error_msg += " | 停止边界: 未检测到"
                
                self.numbered_keyword_conflict_errors.append({
                    'file_path': str(file_path),
                    'type': 'numbered_keyword_conflict',
                    'message': error_msg,
                    'number': number,
                    'extracted_fields': extracted_fields,
                    'missing_fields': missing_fields,
                    'final_keyword_info': getattr(self, 'final_keyword_info', None),
                    'stop_boundary_line_idx': getattr(self, 'stop_boundary_line_idx', -1)
                })
                
                logger.error(error_msg)
        
        # 更新统计计数器
        if not integrity_passed:
            self.stats['numbered_keyword_conflict_count'] += 1
        
        return integrity_passed
    
    def is_field_keyword(self, line: str, md_file_path: Path = None) -> Tuple[bool, Optional[str], Optional[str]]:
        """
        检查某行是否包含字段关键词，要求精确匹配"关键词:"
        
        Args:
            line: 要检查的行
            md_file_path: MD文件路径（用于警告）
            
        Returns:
            (是否匹配, 字段名, 关键词)
        """
        line_stripped = line.strip()
        if not line_stripped:
            return False, None, None
        
        # 检查基础字段关键词（精确匹配"关键词:"，支持markdown标记前缀）
        for field_name, keyword in self.required_fields.items():
            if keyword:
                # 移除可能的markdown标记前缀
                cleaned_line = re.sub(r'^#+\s*', '', line_stripped)
                if cleaned_line.lower().startswith(keyword.lower() + ':'):
                    # 检查是否已经被标记（防止重复提取）
                    if self.extracted_flags.get(field_name, False):
                        # 记录重复关键词警告
                        self._add_duplicate_keyword_warning(md_file_path, field_name, keyword, line_stripped)
                        return False, None, None
                    return True, field_name, keyword
        
        for field_name, keyword in self.optional_fields.items():
            if keyword:
                # 移除可能的markdown标记前缀
                cleaned_line = re.sub(r'^#+\s*', '', line_stripped)
                if cleaned_line.lower().startswith(keyword.lower() + ':'):
                    # 检查是否已经被标记（防止重复提取）
                    if self.extracted_flags.get(field_name, False):
                        # 记录重复关键词警告
                        self._add_duplicate_keyword_warning(md_file_path, field_name, keyword, line_stripped)
                        return False, None, None
                    return True, field_name, keyword
        
        # 检查带数字的字段（使用正则匹配，限制范围1-4）
        numbered_patterns = {
            r'^research question (\d+):': 'research_question_{}',
            r'^simplified research question (\d+):': 'simplified_research_question_{}',
            r'^solution (\d+):': 'solution_{}',
            r'^simplified solution (\d+):': 'simplified_solution_{}'
        }
        
        for pattern, field_template in numbered_patterns.items():
            # 移除可能的markdown标记前缀后再匹配
            cleaned_line = re.sub(r'^#+\s*', '', line_stripped)
            match = re.match(pattern, cleaned_line.lower())
            if match:
                number = int(match.group(1))
                # 只接受1-4范围的数字
                if 1 <= number <= 4:
                    field_name = field_template.format(number)
                    keyword = match.group(0)[:-1]  # 去掉冒号
                    
                    # 检查是否已经被标记（防止重复提取）
                    if self.extracted_flags.get(field_name, False):
                        # 记录重复关键词警告
                        self._add_duplicate_keyword_warning(md_file_path, field_name, keyword, line_stripped)
                        return False, None, None
                    
                    return True, field_name, keyword
                else:
                    # 记录超出范围的字段，但不返回匹配
                    return False, None, None
        
        return False, None, None
    
    def is_field_keyword_raw(self, line: str, md_file_path: Path = None) -> Tuple[bool, Optional[str], Optional[str]]:
        """
        检查某行是否包含字段关键词（用于原始内容，支持markdown前缀）
        
        Args:
            line: 要检查的行（原始内容）
            md_file_path: MD文件路径（用于警告）
            
        Returns:
            (是否匹配, 字段名, 关键词)
        """
        line_stripped = line.strip()
        if not line_stripped:
            return False, None, None
        
        # 移除可能的markdown标记前缀
        cleaned_line = re.sub(r'^#+\s*', '', line_stripped)
        
        # 检查必需字段关键词
        for field_name, keyword in self.required_fields.items():
            if keyword and cleaned_line.lower().startswith(keyword.lower() + ':'):
                return True, field_name, keyword
        
        # 检查可选字段关键词
        for field_name, keyword in self.optional_fields.items():
            if keyword and cleaned_line.lower().startswith(keyword.lower() + ':'):
                return True, field_name, keyword
        
        # 检查带数字的字段
        numbered_patterns = {
            r'^research question (\d+):': 'research_question_{}',
            r'^simplified research question (\d+):': 'simplified_research_question_{}',
            r'^solution (\d+):': 'solution_{}',
            r'^simplified solution (\d+):': 'simplified_solution_{}'
        }
        
        for pattern, field_template in numbered_patterns.items():
            match = re.match(pattern, cleaned_line.lower())
            if match:
                number = int(match.group(1))
                if 1 <= number <= 4:
                    field_name = field_template.format(number)
                    keyword = match.group(0)[:-1]  # 去掉冒号
                    return True, field_name, keyword
        
        return False, None, None
    
    def extract_field_content(self, lines: List[str], start_idx: int, field_name: str, keyword: str, md_file_path: Path = None) -> str:
        """
        从指定行开始提取字段内容
        
        Args:
            lines: 文件所有行（已经清洗过Markdown格式）
            start_idx: 开始行索引
            field_name: 字段名
            keyword: 关键词
            
        Returns:
            提取的内容
        """
        # 标记该关键词已被提取
        self.extracted_flags[field_name] = True
        
        content = []
        
        # 处理第一行（去除关键词和冒号）
        first_line = lines[start_idx].strip()
        # 去除关键词和冒号，保留剩余内容
        if ':' in first_line:
            cleaned_first_line = first_line.split(':', 1)[1].strip()
            if cleaned_first_line:
                content.append(cleaned_first_line)
        
        # 处理后续行（简化版本，移除复杂的Framework Summary停止逻辑）
        for i in range(start_idx + 1, len(lines)):
            line = lines[i].strip()
            if not line:  # 跳过空行
                continue
            
            # 检查是否遇到下一个关键词
            is_keyword, _, _ = self.is_field_keyword(line, md_file_path)
            if is_keyword:
                break
            
            content.append(line)
        
        # 返回内容，去除多余空行
        result = '\n'.join(content).strip()
        # 清理多余的空行
        result = re.sub(r'\n\s*\n', '\n\n', result)
        return result
    
    
    def _jump_scan_for_required_keywords(self, lines: List[str], start_idx: int, 
                                        extracted_keywords: dict, md_file_path: Path) -> bool:
        """
        跳跃扫描机制：从指定位置向下检查是否还有必需关键词
        
        Args:
            lines: 文件所有行
            start_idx: 开始扫描的行号
            extracted_keywords: 已提取关键词标记
            md_file_path: MD文件路径
            
        Returns:
            bool: True表示还有必需关键词，应继续扫描；False表示应停止
        """
        for i in range(start_idx + 1, len(lines)):
            line = lines[i].strip()
            if not line:
                continue
            
            # 检查是否为关键词
            is_keyword, field_name, keyword = self.is_field_keyword(line, md_file_path)
            if is_keyword and field_name and self._is_required_field(field_name):
                if field_name not in extracted_keywords:
                    logger.info(f"文件 {md_file_path} 跳跃扫描发现未提取的必需关键词: {keyword} (行号: {i})")
                    return True
        
        logger.info(f"文件 {md_file_path} 跳跃扫描完成，未发现更多必需关键词")
        return False
    
    def _is_valid_stop_boundary(self, line: str, md_file_path: Path) -> tuple:
        """
        判断##行是否为有效停止边界
        
        Args:
            line: 当前行内容
            md_file_path: MD文件路径
            
        Returns:
            tuple: (is_stop_boundary, boundary_type, keyword_info)
        """
        is_keyword, field_name, keyword = self.is_field_keyword(line, md_file_path)
        
        if is_keyword and field_name:
            if self._is_required_field(field_name):
                # 必需关键词，不是停止边界
                return False, 'required_keyword', {'field_name': field_name, 'keyword': keyword}
            else:
                # 非必需关键词，是停止边界
                return True, 'optional_keyword', {'field_name': field_name, 'keyword': keyword}
        else:
            # 非关键词##行，是停止边界
            return True, 'non_keyword_header', {'content': line.strip()}
    
    def extract_field_content_integrated(self, lines: List[str], start_idx: int, 
                                        field_name: str, md_file_path: Path) -> str:
        """
        集成的内容提取方法（无需停止边界检查，由主循环控制）
        
        Args:
            lines: 文件所有行（原始内容）
            start_idx: 开始行索引
            field_name: 字段名
            md_file_path: MD文件路径
            
        Returns:
            提取的内容字符串（已清洗MD格式）
        """
        # 标记该关键词已被提取
        self.extracted_flags[field_name] = True
        
        content = []
        
        # 处理第一行（去除关键词和冒号）
        first_line = lines[start_idx].strip()
        if ':' in first_line:
            cleaned_first_line = first_line.split(':', 1)[1].strip()
            if cleaned_first_line:
                content.append(cleaned_first_line)
        
        # 处理后续行直到下一个关键词或停止边界
        for i in range(start_idx + 1, len(lines)):
            line = lines[i].strip()
            if not line:  # 跳过空行
                continue
            
            # 检查##行（潜在停止边界）
            if line.startswith('##'):
                is_stop, boundary_type, info = self._is_valid_stop_boundary(line, md_file_path)
                if is_stop:
                    # 遇到停止边界，停止提取
                    logger.info(f"文件 {md_file_path} 字段 {field_name} 内容提取遇到停止边界: {line}")
                    break
            
            # 检查关键词
            is_keyword, _, _ = self.is_field_keyword(line, md_file_path)
            if is_keyword:
                break
            
            content.append(line)
        
        # 对提取的内容进行MD清洗
        raw_content = '\n'.join(content)
        cleaned_content = self.clean_markdown_content_simple(raw_content)
        
        return cleaned_content.strip()
    
    def check_out_of_range_fields(self, md_file_path: Path, content: str) -> List[str]:
        """
        检查文件中是否包含超出范围的字段（如Research Question 5等）
        
        Args:
            md_file_path: MD文件路径
            content: 文件内容
            
        Returns:
            超出范围的字段列表
        """
        out_of_range_fields = []
        lines = content.split('\n')
        
        # 检查超出范围的数字字段
        out_of_range_patterns = [
            r'research question ([5-9]|\d{2,}):',
            r'simplified research question ([5-9]|\d{2,}):',
            r'solution ([5-9]|\d{2,}):',
            r'simplified solution ([5-9]|\d{2,}):'
        ]
        
        for line in lines:
            line_lower = line.lower().strip()
            for pattern in out_of_range_patterns:
                match = re.search(pattern, line_lower)
                if match:
                    field_info = f"{line.strip()} (数字: {match.group(1)})"
                    out_of_range_fields.append(field_info)
        
        if out_of_range_fields:
            self.out_of_range_files.append({
                'file_path': str(md_file_path),
                'out_of_range_fields': out_of_range_fields
            })
            self.stats['out_of_range_fields_count'] += 1
        
        return out_of_range_fields
    
    def extract_from_md_file(self, md_file_path: Path) -> Dict[str, str]:
        """
        从单个MD文件提取所有字段内容
        
        Args:
            md_file_path: MD文件路径
            
        Returns:
            提取的字段内容字典
        """
        try:
            # 设置当前处理文件（用于警告系统）
            self.current_processing_file = md_file_path
            
            # 初始化关键词标记系统
            self._initialize_extraction_flags()
            
            # 第一步：读取文件内容并跳过<think>标签
            with open(md_file_path, 'r', encoding='utf-8') as f:
                raw_content = f.read()
            
            content = self.skip_think_tags(raw_content)
            
            # 第二步：直接使用原始内容，保持行号一致性
            lines = content.split('\n')
            
            # 第三步：检查超出范围的字段
            out_of_range_fields = self.check_out_of_range_fields(md_file_path, content)
            if out_of_range_fields:
                logger.warning(f"文件 {md_file_path} 包含超出范围的字段: {', '.join(out_of_range_fields)}")
            
            # 初始化结果字典和集成变量
            extracted_data = {field: '' for field in self.all_fields}
            extracted_data['file_id'] = md_file_path.stem  # 文件名（不含扩展名）
            
            # 集成变量
            current_final_keyword = None  # 当前最终关键词信息
            stop_boundary_line_idx = -1  # 停止边界行号
            extracted_keywords = {}  # 已提取关键词标记（简化为布尔值）
            
            # 第四步：集成的关键词识别和停止边界检测
            for i, line in enumerate(lines):
                if not line.strip():
                    continue
                
                # 检查是否到达停止边界
                if stop_boundary_line_idx >= 0 and i >= stop_boundary_line_idx:
                    logger.info(f"文件 {md_file_path} 到达停止边界（行号 {stop_boundary_line_idx}），停止处理")
                    break
                
                # 检查##行（潜在停止边界）
                should_process_as_keyword = True  # 标记是否应该继续处理为关键词
                
                if line.strip().startswith('##'):
                    is_stop, boundary_type, info = self._is_valid_stop_boundary(line, md_file_path)
                    
                    if is_stop:
                        # 应用跳跃扫描确认
                        has_more_required = self._jump_scan_for_required_keywords(lines, i, extracted_keywords, md_file_path)
                        
                        if not has_more_required:
                            # 确定停止边界
                            stop_boundary_line_idx = i
                            logger.info(f"文件 {md_file_path} 确定停止边界: 行号 {i}, 类型: {boundary_type}")
                            logger.info(f"  - 停止边界内容: '{line.strip()}'")
                            
                            if current_final_keyword:
                                logger.info(f"  - 最终关键词: {current_final_keyword['keyword']} (行号: {current_final_keyword['line_idx']})")
                            else:
                                logger.warning(f"  - 未找到最终关键词")
                            
                            # 生成相应警告
                            if boundary_type == 'optional_keyword':
                                warning_msg = f"文件 {md_file_path} 最终关键词后存在非必需关键词: {info['keyword']}"
                                self.framework_optional_keyword_warnings.append({
                                    'file_path': str(md_file_path),
                                    'type': 'final_keyword_has_optional_keyword',
                                    'message': warning_msg,
                                    'line_content': line.strip(),
                                    'keyword': info['keyword'],
                                    'final_keyword': current_final_keyword['keyword'] if current_final_keyword else 'unknown'
                                })
                                logger.warning(warning_msg)
                                # 停止边界关键词不应该被提取，直接停止
                                should_process_as_keyword = False
                                break
                            else:
                                warning_msg = f"文件 {md_file_path} 最终关键词后存在##标记: {line.strip()}"
                                self.framework_non_keyword_warnings.append({
                                    'file_path': str(md_file_path),
                                    'type': 'final_keyword_has_headers',
                                    'message': warning_msg,
                                    'line_content': line.strip(),
                                    'final_keyword': current_final_keyword['keyword'] if current_final_keyword else 'unknown'
                                })
                                logger.warning(warning_msg)
                                # 非关键词##行，不需要提取，直接停止
                                should_process_as_keyword = False
                                break
                        else:
                            # 还有必需关键词，继续扫描
                            logger.info(f"文件 {md_file_path} 跳过##行: 行号 {i}, 内容: '{line.strip()}'，继续扫描")
                            # 如果是非必需关键词，仍需要提取
                            if boundary_type == 'optional_keyword':
                                should_process_as_keyword = True
                            else:
                                should_process_as_keyword = False
                                continue
                    else:
                        # 必需关键词，继续处理
                        should_process_as_keyword = True
                
                # 只有标记为需要处理的行才进行关键词识别和提取
                if not should_process_as_keyword:
                    continue
                
                # 关键词识别和处理
                is_keyword, field_name, keyword = self.is_field_keyword(line, md_file_path)
                if is_keyword and field_name:
                    # 提取内容
                    content_extracted = self.extract_field_content_integrated(lines, i, field_name, md_file_path)
                    extracted_data[field_name] = content_extracted
                    
                    # 迭代式最终关键词更新
                    if self._is_required_field(field_name):
                        if field_name not in extracted_keywords:
                            # 首次遇到的必需关键词，直接设为最终关键词
                            current_final_keyword = {
                                'field_name': field_name,
                                'keyword': keyword,
                                'line_idx': i
                            }
                            extracted_keywords[field_name] = True
                            logger.info(f"文件 {md_file_path} 更新最终关键词: {keyword} (行号: {i})")
                    else:
                        # 非必需关键词也需要标记
                        extracted_keywords[field_name] = True
                    
            
            # 保存最终关键词信息供错误报告使用
            self.final_keyword_info = current_final_keyword
            self.stop_boundary_line_idx = stop_boundary_line_idx
            
            # 第六步：检查必需关键词完整性
            if not self._check_required_fields_completion():
                unmarked_fields = self._get_unmarked_required_fields()
                error_msg = f"文件 {md_file_path} 缺失必需关键词: {', '.join(unmarked_fields)}"
                logger.error(error_msg)
                self.errors.append(error_msg)
                return None  # 返回None表示文件处理失败，不应保存到CSV
            
            # 第七步：检查带数字关键词完整性
            if not self._check_numbered_keywords_integrity(extracted_data, md_file_path):
                error_msg = f"文件 {md_file_path} 带数字关键词完整性检查失败"
                logger.error(error_msg)
                self.errors.append(error_msg)
                return None  # 返回None表示文件处理失败，不应保存到CSV
            
            return extracted_data
            
        except Exception as e:
            logger.error(f"处理文件 {md_file_path} 时出错: {str(e)}")
            self.errors.append(f"文件 {md_file_path}: {str(e)}")
            return None
    
    def validate_required_fields(self, data: Dict[str, str], file_path: Path) -> List[str]:
        """
        验证必需字段是否完整
        
        Args:
            data: 提取的数据
            file_path: 文件路径
            
        Returns:
            缺失的字段列表
        """
        missing_fields = []
        
        for field in self.required_fields.keys():
            if not data.get(field, '').strip():
                missing_fields.append(field)
        
        if missing_fields:
            error_msg = f"文件 {file_path} 缺失必需字段: {', '.join(missing_fields)}"
            logger.warning(error_msg)
            self.errors.append(error_msg)
            self.stats['missing_fields_count'] += 1
        
        return missing_fields
    
    def is_quality_acceptable(self, data: Dict[str, str], file_path: Path) -> bool:
        """
        检查数据质量是否可接受
        
        Args:
            data: 提取的数据
            file_path: 文件路径
            
        Returns:
            是否通过质量检查
        """
        # 检查必需字段
        missing_fields = self.validate_required_fields(data, file_path)
        
        # 如果有缺失的必需字段，质量不可接受
        if missing_fields:
            self.quality_rejected_files.append({
                'file_path': str(file_path),
                'reason': 'missing_required_fields',
                'missing_fields': missing_fields
            })
            self.stats['quality_rejected_count'] += 1
            return False
        
        return True
    
    def process_series(self, series_dir: Path) -> bool:
        """
        处理单个系列（子文件夹）
        
        Args:
            series_dir: 系列目录路径
            
        Returns:
            处理是否成功
        """
        series_name = series_dir.name
        logger.info(f"开始处理系列: {series_name}")
        
        # 创建对应的CSV文件
        csv_file_path = self.target_dir / f"{series_name}.csv"
        
        try:
            # 获取所有MD文件
            md_files = list(series_dir.glob("*.md"))
            if not md_files:
                logger.warning(f"系列 {series_name} 中没有找到MD文件")
                return False
            
            logger.info(f"找到 {len(md_files)} 个MD文件")
            
            # 创建CSV文件并写入数据
            with open(csv_file_path, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=self.all_fields)
                writer.writeheader()
                
                # 处理每个MD文件
                for md_file in md_files:
                    logger.info(f"处理文件: {md_file.name}")
                    
                    # 提取数据
                    extracted_data = self.extract_from_md_file(md_file)
                    
                    if extracted_data:
                        # 数据质量检查
                        if self.is_quality_acceptable(extracted_data, md_file):
                            # 只有通过质量检查的数据才写入CSV
                            writer.writerow(extracted_data)
                            self.stats['successful_extractions'] += 1
                            logger.info(f"✅ 文件 {md_file.name} 提取成功并写入CSV")
                        else:
                            self.stats['failed_extractions'] += 1
                            logger.warning(f"❌ 文件 {md_file.name} 质量检查失败，未写入CSV")
                    else:
                        self.stats['failed_extractions'] += 1
                        logger.error(f"❌ 文件 {md_file.name} 提取失败")
                    
                    self.stats['total_files'] += 1
            
            logger.info(f"系列 {series_name} 处理完成，结果保存到: {csv_file_path}")
            return True
            
        except Exception as e:
            logger.error(f"处理系列 {series_name} 时出错: {str(e)}")
            self.errors.append(f"系列 {series_name}: {str(e)}")
            return False
    
    def run(self) -> None:
        """
        运行主提取流程
        """
        logger.info("开始Markdown到CSV的提取流程")
        logger.info(f"源目录: {self.source_dir}")
        logger.info(f"目标目录: {self.target_dir}")
        
        # 检查源目录是否存在
        if not self.source_dir.exists():
            logger.error(f"源目录不存在: {self.source_dir}")
            return
        
        # 获取所有系列目录
        series_dirs = [d for d in self.source_dir.iterdir() if d.is_dir()]
        
        if not series_dirs:
            logger.warning("没有找到任何系列目录")
            return
        
        logger.info(f"找到 {len(series_dirs)} 个系列目录")
        self.stats['total_series'] = len(series_dirs)
        
        # 处理每个系列
        for series_dir in series_dirs:
            self.process_series(series_dir)
        
        # 生成最终报告
        self.generate_report()
    
    def generate_report(self) -> None:
        """
        生成处理报告
        """
        logger.info("\n" + "="*50)
        logger.info("处理完成！统计报告：")
        logger.info(f"总系列数: {self.stats['total_series']}")
        logger.info(f"总文件数: {self.stats['total_files']}")
        logger.info(f"成功提取并写入CSV: {self.stats['successful_extractions']}")
        logger.info(f"提取失败或质量不合格: {self.stats['failed_extractions']}")
        logger.info(f"缺失必需字段的文件数: {self.stats['missing_fields_count']}")
        logger.info(f"包含超出范围字段的文件数: {self.stats['out_of_range_fields_count']}")
        logger.info(f"质量检查被拒绝的文件数: {self.stats['quality_rejected_count']}")
        logger.info(f"带数字关键词冲突的文件数: {self.stats['numbered_keyword_conflict_count']}")
        
        if self.errors:
            logger.info(f"\n发现 {len(self.errors)} 个错误:")
            for error in self.errors[:10]:  # 只显示前10个错误
                logger.info(f"  - {error}")
            if len(self.errors) > 10:
                logger.info(f"  ... 还有 {len(self.errors) - 10} 个错误")
        
        # 汇总输出所有警告
        if self.framework_warnings:
            logger.info(f"\n发现 {len(self.framework_warnings)} 个Framework Summary相关警告（已废弃）:")
            for warning in self.framework_warnings[:5]:  # 只显示前5个警告
                logger.info(f"  - {warning['message']}")
            if len(self.framework_warnings) > 5:
                logger.info(f"  ... 还有 {len(self.framework_warnings) - 5} 个Framework Summary警告")
        
        if self.framework_optional_keyword_warnings:
            logger.info(f"\n发现 {len(self.framework_optional_keyword_warnings)} 个最后必需关键词后存在##非必需关键词警告:")
            for warning in self.framework_optional_keyword_warnings[:5]:  # 只显示前5个警告
                logger.info(f"  - {warning['message']}")
            if len(self.framework_optional_keyword_warnings) > 5:
                logger.info(f"  ... 还有 {len(self.framework_optional_keyword_warnings) - 5} 个##非必需关键词警告")
        
        if self.framework_non_keyword_warnings:
            logger.info(f"\n发现 {len(self.framework_non_keyword_warnings)} 个最后必需关键词后存在##非关键词行警告:")
            for warning in self.framework_non_keyword_warnings[:5]:  # 只显示前5个警告
                logger.info(f"  - {warning['message']}")
            if len(self.framework_non_keyword_warnings) > 5:
                logger.info(f"  ... 还有 {len(self.framework_non_keyword_warnings) - 5} 个##非关键词行警告")
        
        if self.invalid_keyword_warnings:
            logger.info(f"\n发现 {len(self.invalid_keyword_warnings)} 个无效关键词警告:")
            for warning in self.invalid_keyword_warnings[:5]:  # 只显示前5个警告
                logger.info(f"  - {warning['message']}")
            if len(self.invalid_keyword_warnings) > 5:
                logger.info(f"  ... 还有 {len(self.invalid_keyword_warnings) - 5} 个无效关键词警告")
        
        if self.duplicate_keyword_warnings:
            logger.info(f"\n发现 {len(self.duplicate_keyword_warnings)} 个重复关键词警告:")
            for warning in self.duplicate_keyword_warnings[:5]:  # 只显示前5个警告
                logger.info(f"  - {warning['message']}")
            if len(self.duplicate_keyword_warnings) > 5:
                logger.info(f"  ... 还有 {len(self.duplicate_keyword_warnings) - 5} 个重复关键词警告")
        
        if self.numbered_keyword_conflict_errors:
            logger.info(f"\n发现 {len(self.numbered_keyword_conflict_errors)} 个带数字关键词冲突错误:")
            for error in self.numbered_keyword_conflict_errors[:5]:  # 只显示前5个错误
                logger.info(f"  - {error['message']}")
            if len(self.numbered_keyword_conflict_errors) > 5:
                logger.info(f"  ... 还有 {len(self.numbered_keyword_conflict_errors) - 5} 个带数字关键词冲突错误")
        
        if self.warnings:
            logger.info(f"\n发现 {len(self.warnings)} 个其他警告:")
            for warning in self.warnings[:5]:  # 只显示前5个警告
                logger.info(f"  - {warning['message']}")
            if len(self.warnings) > 5:
                logger.info(f"  ... 还有 {len(self.warnings) - 5} 个其他警告")
        
        # 保存详细报告到文件
        report_file = self.target_dir / f"extraction_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("Markdown到CSV提取报告\n")
            f.write("="*50 + "\n")
            f.write(f"处理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"源目录: {self.source_dir}\n")
            f.write(f"目标目录: {self.target_dir}\n\n")
            
            f.write("统计信息:\n")
            f.write(f"  总系列数: {self.stats['total_series']}\n")
            f.write(f"  总文件数: {self.stats['total_files']}\n")
            f.write(f"  成功提取并写入CSV: {self.stats['successful_extractions']}\n")
            f.write(f"  提取失败或质量不合格: {self.stats['failed_extractions']}\n")
            f.write(f"  缺失必需字段的文件数: {self.stats['missing_fields_count']}\n")
            f.write(f"  包含超出范围字段的文件数: {self.stats['out_of_range_fields_count']}\n")
            f.write(f"  质量检查被拒绝的文件数: {self.stats['quality_rejected_count']}\n\n")
            
            if self.errors:
                f.write("错误详情:\n")
                for i, error in enumerate(self.errors, 1):
                    f.write(f"  {i}. {error}\n")
            
            # 添加超出范围字段的详细信息
            if self.out_of_range_files:
                f.write(f"\n包含超出范围字段的文件详情 (共{len(self.out_of_range_files)}个):\n")
                for i, file_info in enumerate(self.out_of_range_files, 1):
                    f.write(f"  {i}. 文件路径: {file_info['file_path']}\n")
                    for field in file_info['out_of_range_fields']:
                        f.write(f"     - {field}\n")
            
            # 添加质量检查被拒绝的文件详情
            if self.quality_rejected_files:
                f.write(f"\n质量检查被拒绝的文件详情 (共{len(self.quality_rejected_files)}个):\n")
                for i, file_info in enumerate(self.quality_rejected_files, 1):
                    f.write(f"  {i}. 文件路径: {file_info['file_path']}\n")
                    f.write(f"     原因: {file_info['reason']}\n")
                    if 'missing_fields' in file_info:
                        f.write(f"     缺失字段: {', '.join(file_info['missing_fields'])}\n")
            
            # 添加Framework Summary相关警告（已废弃）
            if self.framework_warnings:
                f.write(f"\nFramework Summary相关警告（已废弃） (共{len(self.framework_warnings)}个):\n")
                for i, warning in enumerate(self.framework_warnings, 1):
                    f.write(f"  {i}. 文件路径: {warning['file_path']}\n")
                    f.write(f"     类型: {warning['type']}\n")
                    f.write(f"     消息: {warning['message']}\n")
                    if 'line_content' in warning:
                        f.write(f"     行内容: {warning['line_content']}\n")
            
            # 添加最后必需关键词后存在##非必需关键词警告
            if self.framework_optional_keyword_warnings:
                f.write(f"\n最后必需关键词后存在##非必需关键词警告 (共{len(self.framework_optional_keyword_warnings)}个):\n")
                for i, warning in enumerate(self.framework_optional_keyword_warnings, 1):
                    f.write(f"  {i}. 文件路径: {warning['file_path']}\n")
                    f.write(f"     类型: {warning['type']}\n")
                    f.write(f"     关键词: {warning['keyword']}\n")
                    f.write(f"     消息: {warning['message']}\n")
                    f.write(f"     行内容: {warning['line_content']}\n")
            
            # 添加最后必需关键词后存在##非关键词行警告
            if self.framework_non_keyword_warnings:
                f.write(f"\n最后必需关键词后存在##非关键词行警告 (共{len(self.framework_non_keyword_warnings)}个):\n")
                for i, warning in enumerate(self.framework_non_keyword_warnings, 1):
                    f.write(f"  {i}. 文件路径: {warning['file_path']}\n")
                    f.write(f"     类型: {warning['type']}\n")
                    f.write(f"     消息: {warning['message']}\n")
                    f.write(f"     行内容: {warning['line_content']}\n")
            
            # 添加无效关键词警告
            if self.invalid_keyword_warnings:
                f.write(f"\n无效关键词警告 (共{len(self.invalid_keyword_warnings)}个):\n")
                for i, warning in enumerate(self.invalid_keyword_warnings, 1):
                    f.write(f"  {i}. 文件路径: {warning['file_path']}\n")
                    f.write(f"     类型: {warning['type']}\n")
                    f.write(f"     关键词: {warning['keyword']}\n")
                    f.write(f"     消息: {warning['message']}\n")
                    f.write(f"     行内容: {warning['line_content']}\n")
            
            # 添加重复关键词警告
            if self.duplicate_keyword_warnings:
                f.write(f"\n重复关键词警告 (共{len(self.duplicate_keyword_warnings)}个):\n")
                for i, warning in enumerate(self.duplicate_keyword_warnings, 1):
                    f.write(f"  {i}. 文件路径: {warning['file_path']}\n")
                    f.write(f"     类型: {warning['type']}\n")
                    f.write(f"     字段名: {warning['field_name']}\n")
                    f.write(f"     关键词: {warning['keyword']}\n")
                    f.write(f"     消息: {warning['message']}\n")
                    f.write(f"     行内容: {warning['line_content']}\n")
            
            # 添加带数字关键词冲突错误
            if self.numbered_keyword_conflict_errors:
                f.write(f"\n带数字关键词冲突错误 (共{len(self.numbered_keyword_conflict_errors)}个):\n")
                for i, error in enumerate(self.numbered_keyword_conflict_errors, 1):
                    f.write(f"  {i}. 文件路径: {error['file_path']}\n")
                    f.write(f"     类型: {error['type']}\n")
                    f.write(f"     数字: {error['number']}\n")
                    f.write(f"     已提取字段: {error['extracted_fields']}\n")
                    f.write(f"     缺失字段: {error['missing_fields']}\n")
                    f.write(f"     消息: {error['message']}\n")
            
            # 添加其他警告
            if self.warnings:
                f.write(f"\n其他警告 (共{len(self.warnings)}个):\n")
                for i, warning in enumerate(self.warnings, 1):
                    f.write(f"  {i}. 文件路径: {warning['file_path']}\n")
                    f.write(f"     类型: {warning['type']}\n")
                    f.write(f"     消息: {warning['message']}\n")
                    if 'line_content' in warning:
                        f.write(f"     行内容: {warning['line_content']}\n")
        
        logger.info(f"详细报告已保存到: {report_file}")


def main():
    """主函数"""
    # 配置路径
    source_dir = r"<LOCAL_WIN_PATH>\Desktop\Fine-grained_Paper_Dataset\data\extracted_md"
    target_dir = r"<LOCAL_WIN_PATH>\Desktop\Fine-grained_Paper_Dataset\data\extrcated_csv"
    
    # 创建提取器并运行
    extractor = MarkdownToCSVExtractor(source_dir, target_dir)
    extractor.run()


if __name__ == "__main__":
    main()
