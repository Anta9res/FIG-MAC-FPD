#!/usr/bin/env python3
"""
JSON预测结果转Markdown格式工具
将fold_1_predictions.json和fold_7_predictions.json中的转义字符转换为实际换行符
并为每篇论文创建格式化的Markdown文件
"""

import os
import json
import logging
from datetime import datetime
from pathlib import Path

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

def load_json_predictions(json_file_path):
    """
    加载JSON预测文件
    
    Args:
        json_file_path (str): JSON文件路径
        
    Returns:
        list: 包含预测结果的字符串列表
    """
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            predictions = json.load(f)
        
        logger.info(f"成功加载JSON文件: {json_file_path}")
        logger.info(f"包含 {len(predictions)} 个预测结果")
        
        return predictions
    except Exception as e:
        logger.error(f"加载JSON文件失败: {json_file_path}, 错误: {str(e)}")
        return []

def convert_escapes_to_markdown(text):
    """
    将转义字符转换为实际的换行符和格式
    
    Args:
        text (str): 包含转义字符的原始文本
        
    Returns:
        str: 转换后的Markdown格式文本
    """
    # 将 \n 转换为实际的换行符
    formatted_text = text.replace('\\n', '\n')
    
    # 移除可能存在的多余空行（超过2个连续换行符的情况）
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
    为JSON文件创建对应的输出文件夹
    
    Args:
        json_file_path (str): JSON文件路径
        
    Returns:
        str: 创建的文件夹路径
    """
    # 对于32B.json，直接使用32B_predictions文件夹
    if "32B_BELLE.json" in json_file_path:
        output_folder = os.path.join(os.path.dirname(json_file_path), "32B_BELLE_markdown")
    else:
        json_filename = Path(json_file_path).stem
        output_folder = os.path.join(os.path.dirname(json_file_path), f"{json_filename}_markdown")
    
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        logger.info(f"创建输出文件夹: {output_folder}")
    else:
        logger.info(f"输出文件夹已存在: {output_folder}")
    
    return output_folder

def save_markdown_file(content, output_folder, paper_index):
    """
    保存单篇论文的Markdown文件
    
    Args:
        content (str): 论文内容
        output_folder (str): 输出文件夹路径
        paper_index (int): 论文索引（从1开始）
        
    Returns:
        str: 保存的文件路径
    """
    filename = f"paper_{paper_index:02d}.md"
    file_path = os.path.join(output_folder, filename)
    
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        logger.info(f"保存论文 {paper_index}: {file_path}")
        return file_path
    except Exception as e:
        logger.error(f"保存论文 {paper_index} 失败: {str(e)}")
        return None

def process_json_to_markdown(json_file_path):
    """
    处理单个JSON文件并生成Markdown文件
    
    Args:
        json_file_path (str): JSON文件路径
        
    Returns:
        bool: 处理是否成功
    """
    logger.info(f"开始处理JSON文件: {json_file_path}")
    
    # 加载JSON数据
    predictions = load_json_predictions(json_file_path)
    if not predictions:
        logger.error("JSON文件为空或加载失败")
        return False
    
    # 创建输出文件夹
    output_folder = create_output_folder(json_file_path)
    
    # 处理每篇论文
    success_count = 0
    for i, prediction_text in enumerate(predictions, 1):
        try:
            # 转换转义字符为实际格式
            formatted_content = convert_escapes_to_markdown(prediction_text)
            
            # 保存为Markdown文件
            saved_path = save_markdown_file(formatted_content, output_folder, i)
            if saved_path:
                success_count += 1
                
        except Exception as e:
            logger.error(f"处理论文 {i} 时出错: {str(e)}")
            continue
    
    logger.info(f"处理完成: {success_count}/{len(predictions)} 篇论文成功保存到 {output_folder}")
    return success_count == len(predictions)

def main():
    """主函数"""
    logger.info("开始JSON转Markdown任务")
    
    # 定义文件路径
    base_dir = os.path.dirname(os.path.abspath(__file__))
    json_files = [
        os.path.join(base_dir, "32B_BELLE.json")
    ]
    
    # 处理每个JSON文件
    total_success = 0
    for json_file in json_files:
        if not os.path.exists(json_file):
            logger.error(f"JSON文件不存在: {json_file}")
            continue
        
        logger.info(f"=" * 60)
        logger.info(f"处理文件: {json_file}")
        logger.info(f"=" * 60)
        
        # 处理文件
        success = process_json_to_markdown(json_file)
        
        if success:
            logger.info(f"✓ 成功处理: {json_file}")
            total_success += 1
        else:
            logger.error(f"✗ 处理失败: {json_file}")
    
    logger.info(f"=" * 60)
    logger.info(f"任务完成: {total_success}/{len(json_files)} 个文件处理成功")
    logger.info(f"=" * 60)

if __name__ == "__main__":
    main()
