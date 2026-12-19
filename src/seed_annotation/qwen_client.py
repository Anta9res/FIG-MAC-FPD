#!/usr/bin/env python3
"""
阿里云通义千问API客户端库
提供文件上传和基于文件对话的功能接口
"""
import os
import tempfile
from unstructured.partition.pdf import partition_pdf  # 替换PyMuPDF为Unstructured
from openai import OpenAI
from pathlib import Path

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
        
        return file_id
            
    except Exception as e:
        print(f"文件上传异常: {str(e)}")
        return None


def _partition_pdf_robust(pdf_path: str):
    """多策略鲁棒解析：避免单一路径导致 poppler/page count 错误。
    优先 fast（pdfminer，无需poppler），失败后再 hi_res（OCR）。
    """
    last_err = None
    # 1) fast 路径（更快，依赖少）
    try:
        return partition_pdf(
            pdf_path,
            include_metadata=True,
            strategy="fast",
            infer_table_structure=False,
            include_page_breaks=False,
        )
    except Exception as e:
        last_err = e
        print(f"[warn] fast解析失败: {e}")
    # 2) hi_res + OCR 路径（慢，但更强壮）
    try:
        return partition_pdf(
            pdf_path,
            include_metadata=True,
            strategy="hi_res",
            infer_table_structure=False,
            include_page_breaks=False,
            ocr_languages="eng+chi_sim",
        )
    except Exception as e:
        print(f"[error] hi_res解析失败: {e}")
        raise last_err or e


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
        # 使用多策略鲁棒解析
        elements = _partition_pdf_robust(pdf_path)
        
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
        print("已尝试 fast 与 hi_res 两种策略。请检查PDF完整性，或提供可复现样本。")
        return None, None

# 其余对话/流程函数保持不变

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
        
        # 提取答内容
        if completion.choices and len(completion.choices) > 0:
            answer = completion.choices[0].message.content
            return answer
        else:
            print("响应格式异常：没有找到choices")
            return None
            
    except Exception as e:
        print(f"对话请求异常: {str(e)}")
        return None


def process_pdf_file(file_path, question, save_path=None):
    """
    处理PDF文件并与模型进行对话的完整流程
    
    Args:
        file_path (str): PDF文件路径
        question (str): 问题
        save_path (str, optional): 保存处理后文件的路径
        
    Returns:
        tuple: (成功标志, 模型回答, 保存的处理后文件路径)
    """
    temp_file_path = None
    saved_file_path = None
    try:
        # 从PDF提取文本和表格到临时文件，可选保存到指定路径
        temp_file_path, saved_file_path = extract_content_from_pdf(file_path, save_path)
        if not temp_file_path:
            return False, "PDF处理失败", None
        
        # 上传文件
        file_id = upload_file(temp_file_path)
        if not file_id:
            return False, "文件上传失败", saved_file_path
        
        # 与模型对话
        answer = chat_with_file(file_id, question)
        if not answer:
            return False, "模型对话失败", saved_file_path
        
        return True, answer, saved_file_path
        
    finally:
        # 清理临时文件
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
            except Exception as e:
                print(f"删除临时文件失败: {e}")
    
    return False, "处理过程出现未知错误", saved_file_path 