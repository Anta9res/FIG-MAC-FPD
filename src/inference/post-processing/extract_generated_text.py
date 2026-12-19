#!/usr/bin/env python3
"""
从JSON推理结果文件中提取generated_text字段并转换为Markdown文件
支持处理包含id、instruction、input、output、generated_text、prompt字段的JSON文件
输出路径固定，从input字段提取PDF文件名作为Markdown文件名
"""

import os
import json
import logging
import argparse
import re
from datetime import datetime
from pathlib import Path

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

def load_json_file(json_file_path):
    """
    加载JSON文件
    
    Args:
        json_file_path (str): JSON文件路径
        
    Returns:
        list: JSON数据列表
    """
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        logger.info(f"成功加载JSON文件: {json_file_path}")
        logger.info(f"包含 {len(data)} 个条目")
        
        return data
    except Exception as e:
        logger.error(f"加载JSON文件失败: {json_file_path}, 错误: {str(e)}")
        return []

def restore_markdown_format(text):
    """
    恢复Markdown格式，去除转义字符
    
    Args:
        text (str): 包含转义字符的原始文本
        
    Returns:
        str: 恢复格式后的Markdown文本
    """
    if not text:
        return ""
    
    # 将 \n 转换为实际的换行符
    formatted_text = text.replace('\\n', '\n')
    
    # 处理其他常见的转义字符
    formatted_text = formatted_text.replace('\\"', '"')
    formatted_text = formatted_text.replace("\\'", "'")
    formatted_text = formatted_text.replace('\\\\', '\\')
    formatted_text = formatted_text.replace('\\t', '\t')
    
    # 清理多余的空行（超过2个连续换行符的情况）
    lines = formatted_text.split('\n')
    cleaned_lines = []
    empty_line_count = 0
    
    for line in lines:
        if line.strip() == '':
            empty_line_count += 1
            if empty_line_count <= 2:  # 最多保留2个连续空行
                cleaned_lines.append(line)
        else:
            empty_line_count = 0
            cleaned_lines.append(line)
    
    return '\n'.join(cleaned_lines)

def create_output_folder(json_file_path):
    """
    在固定输出路径下根据JSON文件名创建输出文件夹
    
    Args:
        json_file_path (str): JSON文件路径
        
    Returns:
        str: 创建的文件夹路径
    """
    json_filename = Path(json_file_path).stem
    # 固定输出路径
    base_output_dir = r"<LOCAL_WIN_PATH>\Desktop\调LLMAPI上传文件\data\project\extracted_md"
    output_folder = os.path.join(base_output_dir, json_filename)
    
    if not os.path.exists(output_folder):
        os.makedirs(output_folder, exist_ok=True)
        logger.info(f"创建输出文件夹: {output_folder}")
    else:
        logger.info(f"输出文件夹已存在: {output_folder}")
    
    return output_folder

def extract_pdf_filename(input_text):
    """
    从input字段中提取完整的PDF文件名
    
    Args:
        input_text (str): input字段的内容
        
    Returns:
        str: 提取的PDF文件名，如果未找到则返回None
    """
    if not input_text:
        return None
    
    # 精准匹配"# PDF文档: 文件名.pdf"格式
    # 支持各种PDF文件名：v33i01.330110001.pdf, P19-1002.pdf等
    # 使用更宽泛的字符集来匹配所有可能的文件名字符
    pattern = r'# PDF文档:\s*([A-Za-z0-9\-_\.]+\.pdf)'
    match = re.search(pattern, input_text, re.IGNORECASE)
    
    if match:
        return match.group(1)
    
    # 备用模式：查找"PDF文档: 文件名.pdf"（无#号）
    pattern2 = r'PDF文档:\s*([A-Za-z0-9\-_\.]+\.pdf)'
    match2 = re.search(pattern2, input_text, re.IGNORECASE)
    
    if match2:
        return match2.group(1)
    
    return None

def save_markdown_file(content, output_folder, pdf_filename):
    """
    保存单篇论文的Markdown文件
    
    Args:
        content (str): 论文内容
        output_folder (str): 输出文件夹路径
        pdf_filename (str): PDF文件名（如"v33i01.33013.pdf"、"P19-1001.pdf"等）
        
    Returns:
        str: 保存的文件路径，失败时返回None
    """
    if not pdf_filename:
        logger.error("无法提取PDF文件名，跳过保存")
        return None
    
    # 将.pdf替换为.md作为文件名
    filename = pdf_filename.replace('.pdf', '.md')
    file_path = os.path.join(output_folder, filename)
    
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        logger.info(f"保存论文 {pdf_filename}: {file_path}")
        return file_path
    except Exception as e:
        logger.error(f"保存论文 {pdf_filename} 失败: {str(e)}")
        return None

def validate_json_entry(entry, index):
    """
    验证JSON条目是否包含必要的字段
    
    Args:
        entry (dict): JSON条目
        index (int): 条目索引
        
    Returns:
        bool: 验证是否通过
    """
    required_fields = ['id', 'generated_text', 'input']
    
    for field in required_fields:
        if field not in entry:
            logger.warning(f"条目 {index} 缺少必要字段: {field}")
            return False
    
    if not entry['generated_text'] or entry['generated_text'].strip() == '':
        logger.warning(f"条目 {index} (ID: {entry.get('id', 'unknown')}) 的generated_text字段为空")
        return False
    
    if not entry['input'] or entry['input'].strip() == '':
        logger.warning(f"条目 {index} (ID: {entry.get('id', 'unknown')}) 的input字段为空")
        return False
    
    return True

def process_json_to_markdown(json_file_path):
    """
    处理单个JSON文件并生成Markdown文件
    
    Args:
        json_file_path (str): JSON文件路径
        
    Returns:
        tuple: (成功处理数量, 总条目数量)
    """
    logger.info(f"开始处理JSON文件: {json_file_path}")
    
    # 加载JSON数据
    data = load_json_file(json_file_path)
    if not data:
        logger.error("JSON文件为空或加载失败")
        return 0, 0
    
    # 创建输出文件夹
    output_folder = create_output_folder(json_file_path)
    
    # 处理每个条目
    success_count = 0
    total_count = len(data)
    for i, entry in enumerate(data):
        try:
            # 验证条目
            if not validate_json_entry(entry, i):
                continue
            
            # 提取字段
            paper_id = entry['id']
            generated_text = entry['generated_text']
            input_text = entry['input']
            
            # 从input字段提取PDF文件名
            pdf_filename = extract_pdf_filename(input_text)
            if not pdf_filename:
                logger.warning(f"条目 {i} (ID: {paper_id}) 无法从input字段提取PDF文件名")
                continue
            
            # 恢复Markdown格式
            formatted_content = restore_markdown_format(generated_text)
            
            # 保存为Markdown文件
            saved_path = save_markdown_file(formatted_content, output_folder, pdf_filename)
            if saved_path:
                success_count += 1
                
        except Exception as e:
            logger.error(f"处理条目 {i} 时出错: {str(e)}")
    
    logger.info(f"处理完成: {success_count}/{total_count} 个条目成功保存到 {output_folder}")
    return success_count, total_count

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='从JSON推理结果文件中提取generated_text字段并转换为Markdown文件')
    parser.add_argument('json_files', nargs='+', help='要处理的JSON文件路径（必须指定至少一个文件）')
    
    args = parser.parse_args()
    
    logger.info("开始JSON到Markdown转换任务")
    
    # 处理命令行指定的文件
    json_files = args.json_files
    logger.info(f"处理用户指定的 {len(json_files)} 个JSON文件")
    
    # 处理每个JSON文件
    total_success = 0
    total_files = 0
    
    for json_file in json_files:
        if not os.path.exists(json_file):
            logger.error(f"JSON文件不存在: {json_file}")
            continue
        
        logger.info(f"=" * 80)
        logger.info(f"处理文件: {json_file}")
        logger.info(f"=" * 80)
        
        # 处理文件
        success_count, total_count = process_json_to_markdown(json_file)
        
        if success_count > 0:
            logger.info(f"✓ 成功处理: {json_file} ({success_count}/{total_count})")
            total_success += success_count
        else:
            logger.error(f"✗ 处理失败: {json_file}")
        
        total_files += 1
    
    logger.info(f"=" * 80)
    logger.info(f"任务完成: 处理了 {total_files} 个文件，成功转换 {total_success} 个条目")
    logger.info(f"=" * 80)

if __name__ == "__main__":
    main()
