#!/usr/bin/env python3
"""
阿里云通义千问文件上传与对话脚本（修复版）
支持上传本地文件并基于文件内容进行问答
使用OpenAI兼容接口和qwen-long模型进行文档理解

修复要点：
1. 使用OpenAI兼容的files.create接口上传文件
2. 在messages中使用fileid://格式引用文件
3. 使用qwen-long模型进行文档理解
4. 正确的消息格式和API调用方式
5. 使用Unstructured.io替代PyMuPDF优化PDF解析
6. 保存PDF解析后的中间文件供检查
"""

import argparse
import os
import sys
import shutil
from pathlib import Path
from openai import OpenAI
import tempfile
from unstructured.partition.pdf import partition_pdf  # 替换PyMuPDF为Unstructured

# API 配置
API_KEY = "<YOUR_API_KEY>"
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

def upload_file(file_path):
    """
    使用OpenAI兼容接口上传文件到 DashScope 平台
    
    Args:
        file_path (str): 本地文件路径
        
    Returns:
        str: 文件 ID，失败返回 None
    """
    if not os.path.exists(file_path):
        print(f"错误：文件不存在 - {file_path}")
        return None
    
    try:
        # 创建OpenAI客户端
        client = OpenAI(
            api_key=API_KEY,
            base_url=BASE_URL,
        )
        
        print(f"正在上传文件: {file_path}")
        
        # 使用OpenAI兼容接口上传文件
        with open(file_path, 'rb') as f:
            file_object = client.files.create(
                file=f,
                purpose="file-extract"
            )
        
        file_id = file_object.id
        print(f"文件上传成功，文件ID: {file_id}")
        print(f"文件对象详情: {file_object}")
        
        return file_id
            
    except Exception as e:
        print(f"文件上传异常: {str(e)}")
        return None

def extract_content_from_pdf(pdf_path, save_path=None):
    """
    从PDF文件中提取文本和表格（使用Unstructured.io）并保存到临时文件
    
    Args:
        pdf_path (str): PDF文件路径
        save_path (str, optional): 保存处理后文件的路径
        
    Returns:
        str: 包含提取内容的临时文件路径，失败返回 None
        str: 保存的处理后文件路径(如果指定了save_path)，否则为None
    """
    print(f"检测到PDF文件，正在使用Unstructured提取内容: {pdf_path}")
    try:
        # 使用Unstructured.io的partition_pdf提取PDF内容
        elements = partition_pdf(pdf_path, include_metadata=True)
        
        # 过滤掉PageBreak元素并将内容拼接为Markdown格式
        markdown_content = ""
        
        # 添加文件标题
        markdown_content += f"# PDF文档: {Path(pdf_path).name}\n\n"
            
        # 记录当前页码
        current_page = None
        
        # 遍历所有元素，按类型处理
        for i, el in enumerate(elements):
            # 获取元素所在页码（如果有）
            page_num = None
            if hasattr(el, "metadata"):
                metadata = el.metadata
                if hasattr(metadata, "page_number"):
                    page_num = metadata.page_number
            
            # 如果页码变化，添加页码标记
            if page_num and page_num != current_page:
                current_page = page_num
                markdown_content += f"\n## Page {current_page}\n\n"
            
            # 根据元素类型添加不同的格式
            element_type = el.__class__.__name__
            
            # 跳过PageBreak元素
            if element_type == "PageBreak" or not hasattr(el, "text") or not el.text:
                        continue
                    
            # 处理标题元素
            elif element_type == "Title":
                markdown_content += f"### {el.text.strip()}\n\n"
                
            # 处理表格元素
            elif element_type == "Table":
                markdown_content += f"**Table:**\n{el.text.strip()}\n\n"
                
            # 处理列表元素
            elif element_type == "ListItem":
                markdown_content += f"- {el.text.strip()}\n"
                
            # 处理其他文本元素
            else:
                markdown_content += f"{el.text.strip()}\n\n"
        
        if not markdown_content.strip():
            print("警告：PDF文件为空或无法提取任何内容。")
            return None, None

        # 创建一个扩展名为.md的临时文件
        temp_file = tempfile.NamedTemporaryFile(
            mode='w', delete=False, encoding='utf-8', suffix='.md', prefix='pdf_extract_'
        )
        with temp_file as f:
            f.write(markdown_content)
            temp_file_path = f.name
        
        print(f"内容已提取到临时Markdown文件: {temp_file_path}")
        
        # 如果指定了保存路径，则将内容也保存到该路径
        saved_path = None
        if save_path:
            try:
                # 确保目标目录存在
                os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
                
                # 保存处理后的内容
                with open(save_path, 'w', encoding='utf-8') as f:
                    f.write(markdown_content)
                print(f"处理后的内容已保存到: {save_path}")
                saved_path = save_path
            except Exception as e:
                print(f"保存处理后内容失败: {str(e)}")
        
        return temp_file_path, saved_path
            
    except Exception as e:
        print(f"从PDF提取内容时出错: {e}")
        print("请确保已安装 unstructured[pdf] (pip install unstructured[pdf])")
        return None, None

def chat_with_file(file_id, question):
    """
    使用OpenAI兼容接口基于上传的文件与 Qwen 进行对话
    
    Args:
        file_id (str): 文件 ID
        question (str): 用户问题
        
    Returns:
        str: 模型回答，失败返回 None
    """
    try:
        # 创建OpenAI客户端
        client = OpenAI(
            api_key=API_KEY,
            base_url=BASE_URL,
        )
        
        print("正在向 Qwen 发送问题...")
        print(f"文件ID: {file_id}")
        print(f"问题: {question}")
        
        # 使用qwen-long模型进行文档理解
        # 在system message中使用fileid://格式引用文件
        completion = client.chat.completions.create(
            model="qwen-long",  # 使用qwen-long模型进行文档理解
            messages=[
                {
                    "role": "system", 
                    "content": f"fileid://{file_id}"
                },
                {
                    "role": "user", 
                    "content": question
                }
            ]
        )
        
        print(f"API 响应成功")
        
        # 提取回答内容
        if completion.choices and len(completion.choices) > 0:
            answer = completion.choices[0].message.content
            return answer
        else:
            print("响应格式异常：没有找到choices")
            return None
            
    except Exception as e:
        print(f"对话请求异常: {str(e)}")
        return None

def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="阿里云通义千问文件上传与对话工具（修复版）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python qwen_file_chat_fixed.py --file document.txt --question "这个文档的主要内容是什么？"
  python qwen_file_chat_fixed.py -f data.csv -q "分析这个数据文件"
  python qwen_file_chat_fixed.py -f document.pdf -q "总结这份PDF的内容"
  python qwen_file_chat_fixed.py -f document.pdf -q "总结这份PDF的内容" --save-processed parsed_content.md

修复说明:
  - 使用OpenAI兼容接口上传文件
  - 使用qwen-long模型进行文档理解
  - 正确的fileid://格式引用文件
  - 使用Unstructured.io优化PDF解析
  - 可保存处理后的PDF内容供检查
        """
    )
    
    parser.add_argument(
        '--file', '-f',
        required=True,
        help='要上传的本地文件路径'
    )
    
    parser.add_argument(
        '--question', '-q',
        required=True,
        help='要向模型提问的问题'
    )
    
    parser.add_argument(
        '--save-processed', '-s',
        help='保存处理后的文件路径（仅PDF文件有效）'
    )
    
    args = parser.parse_args()
    
    # 验证文件路径
    file_path = Path(args.file)
    if not file_path.exists():
        print(f"错误：文件不存在 - {args.file}")
        sys.exit(1)
    
    if not file_path.is_file():
        print(f"错误：路径不是文件 - {args.file}")
        sys.exit(1)
    
    print("=" * 60)
    print("阿里云通义千问文件对话工具（修复版）")
    print("=" * 60)
    
    processed_file_path = str(file_path)
    temp_file_to_delete = None
    saved_processed_file = None

    try:
        # 检查文件是否为PDF
        if file_path.suffix.lower() == '.pdf':
            # 从PDF提取文本和表格到临时文件，并可选地保存到指定路径
            temp_file_path, saved_path = extract_content_from_pdf(
                str(file_path), 
                args.save_processed
            )
            
            if not temp_file_path:
                print("处理PDF文件失败，程序退出。")
                sys.exit(1)
            
            processed_file_path = temp_file_path
            temp_file_to_delete = temp_file_path
            saved_processed_file = saved_path
        
        # 步骤1：上传文件
        file_id = upload_file(processed_file_path)
        if not file_id:
            print("文件上传失败，程序退出")
            sys.exit(1)
        
        print("-" * 40)
        
        # 步骤2：基于文件进行对话
        answer = chat_with_file(file_id, args.question)
        if answer:
            print("模型回答:")
            print("-" * 40)
            print(answer)
            print("-" * 40)
            print("对话完成！")
            
            # 输出已保存的处理后文件路径
            if saved_processed_file:
                print(f"PDF处理后的文件已保存到: {saved_processed_file}")
        else:
            print("对话失败，程序退出")
            sys.exit(1)
            
    finally:
        # 清理临时文件
        if temp_file_to_delete:
            print(f"正在删除临时文件: {temp_file_to_delete}")
            try:
                os.remove(temp_file_to_delete)
                print("临时文件已删除。")
            except OSError as e:
                print(f"删除临时文件失败: {e}")

if __name__ == "__main__":
    main()
