import json
import os
import time
import logging
from datetime import datetime
from pathlib import Path
import tempfile
from unstructured.partition.pdf import partition_pdf
from transformers import AutoTokenizer

# 配置日志
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# PDF处理函数 - 直接使用Unstructured.io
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


def extract_content_from_pdf_direct(pdf_path, save_path):
    """
    从PDF文件中提取文本和表格（使用Unstructured.io）并直接保存到指定路径
    
    Args:
        pdf_path (str): PDF文件路径
        save_path (str): 保存处理后文件的路径
        
    Returns:
        str: 保存的处理后文件路径，失败返回 None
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
            return None

        # 确保目标目录存在
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        
        # 保存处理后的内容
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(markdown_content)
        print(f"处理后的内容已保存到: {save_path}")
        
        return save_path
            
    except Exception as e:
        print(f"从PDF提取内容时出错: {e}")
        print("已尝试 fast 与 hi_res 两种策略。请检查PDF完整性，或提供可复现样本。")
        return None

# 全局常量 - 移除LLM相关的prompt，直接使用Unstructured.io处理PDF

INSTRUCTION_TEMPLATE = """Based on the uploaded document and using the following definitions for each information item, please extract the relevant content. The extracted content must be complete, accurate, non-redundant, and non-repetitive. Avoid any subjective inference and answer strictly based on the original content of the paper.  ---  **Definitions and Guidelines**  **Core Problem:**   The single most important research question the entire paper focuses on. It is a highly abstract expression of the research motivation, objective, or challenge.   *Requirements:* Express the core problem concisely in 1-2 sentences using general, problem-oriented question formats such as \"How...?\", \"Is it possible to...?\", or \"In what way can...?\" Avoid technical details or implementation references.  ---  **Related Work:**   Summarize the background section that reviews the current state of research in the field, including existing methods, advantages/disadvantages, and research gaps.   *Requirements:*   - Rewrite into logically coherent paragraphs (≥200 words)   - Use third-person narration only (do not use \"this paper,\" \"we,\" etc.)   - Focus **exclusively on prior work** in the field.   - **Strictly avoid including any content that describes, implies, or references the current paper's methods, modules, or contributions.**   - Review the output carefully to ensure it does not leak or reflect any aspect of the present work.   - Emphasize major trends, limitations, or open problems in existing literature, and how they motivate continued research in the domain.  ---  **Preliminary Innovation Analysis (MANDATORY before generating Research Questions):**   Before generating research questions, you must analyze the **proposed framework or methodology** and determine: - How many **modules/components** are described   - Which of these represent **non-trivial innovations**   - Whether the **overall architectural design** or coordination logic also reflects an innovation beyond standard practices   *Output Format Requirements:*   - Begin with the heading: `Preliminary Innovation Analysis:`   - Then list each innovative module/component in the format:     `Module X: [Module Name] - [Concise description of its function or novelty]`   - If applicable, list architectural innovations as:     `Framework-level Innovation: [Brief description of overall architectural novelty]`    ---  **Research Questions (RQ):**   Translate the basic problem into **2-4 distinct research questions**, each reflecting a **key scientific or technical innovation** introduced by the paper. *Requirements:*   - Each RQ must have a **1-to-1 alignment with an identified innovative module or structural design**   - Do **not** generate 3 RQs by default   - Instead, determine the number of RQs only **after identifying** the valid innovations   - Each RQ must:     - Be phrased as a concise technical question (1 sentence)     - Represent a **clearly novel** or **difficult** challenge solved by the method     - Be distinct and **non-redundant** - **Quality control:** If a potential RQ is too generic, commonly solved in prior work, or lacks novelty, exclude it even if it was initially identified  ---  **Simplified Research Question (for Search Use Only):**   A short, keyword-rich version of the corresponding Research Question designed specifically for academic search engines (e.g., Google Scholar or Semantic Scholar).   *Requirements:*   - Should retain the **core technical terms** or identifiable keywords from the original RQ   - Can omit grammatical correctness or full question form   - Aim for maximum **searchability and uniqueness**, not completeness   - Must be derived from the full RQ, not invented independently    ---  **Solution (for Each Research Question):**   Provide a detailed, step-by-step explanation of how the paper addresses this RQ. *Requirements:*   - Focus on **how the method works**, not why it is effective.   - Clearly explain the **full procedure or architecture**, including all key components, steps, or mechanisms.   - If the solution involves **multiple stages or modules**, describe them in order and explain how they interact.   - For any **abbreviations, coined terms, or custom module names**, you must:   - Write the full name on first use     - Briefly explain what it means and how it functions in the method   - Be as **technically specific** as the paper allows—avoid vague descriptions or summaries.   - Assume the reader is unfamiliar with the method: make all logic and implementation decisions explicit.  ---  **Simplified Solution (for Search Use Only):**   A condensed, keyword-focused version of the corresponding Solution intended for use in paper search tasks. *Requirements:*   - Should include key module names, algorithm types, or technical strategies from the full solution   - May be structured as a short phrase or incomplete sentence   - Focus on retaining **high-identifiability technical phrases** that uniquely describe the method   -  Must not introduce new terms or re-interpret the full solution  ---  **Framework Summary:**   Provide a structured and comprehensive overview of the full method/framework, including:   - The overall design motivation and goals   - Main components/modules and their functional roles   - How components interact and share information   - Key strategies or mechanisms used in each module   - The unique value or innovation of the framework compared to prior approaches   *Requirements:*   - 1-2 clear, logically organized paragraphs (200-300+ words)   - Must not copy or paraphrase the \"method\" section verbatim   - Use structured expressions such as \"The framework includes three core modules...\", \"First,...\", \"Then,...\", \"This enables...\" to emphasize clarity  ---  **Extraction Task Order and Output Format Example:** ###Core Problem: ...   ###Related Work: ...   ###Preliminary Innovation Analysis:   - Module 1: ...   - Module 2: ...   - Module 3: ... (if applicable)   - Framework-level Innovation: ... (if applicable)   ###Research Question 1: ... ###Simplified Research Question 1: ... ###Solution 1: ...   ###Simplified Solution 1: ... ###Research Question 2: ... ###Simplified Research Question 2: ... ###Solution 2: ...   ###Simplified Solution 2: ... ###Research Question 3: ... (if applicable) ###Simplified Research Question 3: ... (if applicable)   ###Solution 3: ... (if applicable)   ###Simplified Solution 3: ... (if applicable) ###Research Question 4: ... (only if framework has ≥4 distinct innovations)   ###Simplified Research Question 4: ... (only if framework has ≥4 distinct innovations) ###Solution 4: ... (only if justified)   ###Simplified Solution 4: ... (only if justified)   ###Framework Summary: ...  ---  **Important Notes:** - Do not generate any research question until you have fully identified all non-trivial innovations. - Framework-level designs (e.g., coordination strategies, bi-level structures, agent collaborations) can also qualify as RQ foundations. - Support modules (retrieval, classification, etc.) are NOT valid RQs unless they contain novel mechanisms. - Quality over quantity: if a module isn't clearly novel or methodologically significant, do NOT force an RQ from it. - Framework Summary is mandatory. Do not omit it. - Never hallucinate content not explicitly supported by the paper. - **- All outputs must strictly avoid non-standard or special symbols not explicitly permitted below. Formulas, equations, or mathematical notations (including use of `$`, `$$`, LaTeX-like syntax, or symbolic variable references) are strictly prohibited across all sections (e.g., Solutions, Framework Summary)**   - **Permitted punctuation symbols include**: `. , ; : ? ! - ( ) [ ] { } / ' \" % = + < > ^ * _`   - **Prohibited symbols include**, but are not limited to: arrows like `->`, `=>`, backslashes (`\\`), emojis, or decorative Unicode characters.   - The use of double asterisks ** for emphasis is strictly prohibited.   - Use **clear academic writing** and avoid informal or symbolic shorthand notation."""

# 通用工具函数
def get_pdf_files(folder_path):
    """获取文件夹中的所有PDF文件"""
    pdf_files = []
    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith('.pdf'):
                pdf_files.append(os.path.join(root, file))
    return pdf_files

def ensure_directory_exists(directory_path):
    """确保目录存在，如果不存在则创建"""
    if not os.path.exists(directory_path):
        os.makedirs(directory_path)
        logger.info(f"创建目录: {directory_path}")
        return True
    return False

# 全局tokenizer变量
tokenizer = None

def get_qwen_tokenizer():
    """获取Qwen3 tokenizer"""
    global tokenizer
    if tokenizer is None:
        try:
            # 使用Qwen2.5的tokenizer（与Qwen3兼容）
            tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", trust_remote_code=True)
            logger.info("成功加载Qwen tokenizer")
        except Exception as e:
            logger.warning(f"加载Qwen tokenizer失败: {e}，使用默认tokenizer")
            # 如果加载失败，使用通用tokenizer
            tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium")
    return tokenizer

def calculate_sample_tokens(sample_data):
    """
    使用Qwen3的token计算方式计算样本的token数量
    
    Args:
        sample_data (dict): 包含instruction、input、output的数据条目
        
    Returns:
        int: token数量
    """
    try:
        tokenizer = get_qwen_tokenizer()
        
        # 计算所有字段的token数
        total_tokens = 0
        for key, value in sample_data.items():
            if isinstance(value, str) and value.strip():
                tokens = tokenizer.encode(value, add_special_tokens=False)
                total_tokens += len(tokens)
        
        return total_tokens
    except Exception as e:
        logger.warning(f"Token计算失败: {e}")
        return 0

def create_data_entry(md_content):
    """创建标准的数据条目"""
    return {
        "instruction": INSTRUCTION_TEMPLATE,
        "input": md_content,
        "output": ""
    }

def save_json_file(data, filename):
    """保存数据到JSON文件并返回文件信息"""
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        file_size = os.path.getsize(filename) / (1024 * 1024)  # MB
        logger.info(f"JSON文件已保存: {filename}")
        logger.info(f"文件大小: {file_size:.2f} MB")
        logger.info(f"包含样本数: {len(data)}")
        return True
    except Exception as e:
        logger.error(f"保存JSON文件失败: {e}")
        return False

def process_pdf_to_md(pdf_folder, md_output_folder, limit=0):
    """
    将PDF文件夹中的所有PDF文件转换为MD文件
    
    Args:
        pdf_folder (str): PDF文件所在文件夹路径
        md_output_folder (str): MD文件输出文件夹路径
        limit (int): 限制处理文件数量，0表示处理所有文件
    
    Returns:
        list: 成功处理的文件信息列表，包含pdf_path, md_path, file_id
    """
    logger.info(f"开始处理PDF文件夹: {pdf_folder}")
    
    # 获取所有PDF文件
    pdf_files = get_pdf_files(pdf_folder)
    
    logger.info(f"找到 {len(pdf_files)} 个PDF文件")
    
    # 限制处理数量
    if limit > 0:
        pdf_files = pdf_files[:limit]
        logger.info(f"根据限制，将处理前 {limit} 个文件")
    
    # 创建MD输出文件夹
    ensure_directory_exists(md_output_folder)
    
    # 直接使用Unstructured.io处理，不需要LLM提示词
    
    results = []
    
    for index, pdf_file in enumerate(pdf_files):
        file_id = Path(pdf_file).stem
        logger.info(f"正在处理第 {index+1}/{len(pdf_files)} 个文件: {pdf_file}")
        
        try:
            md_filename = f"{file_id}.md"  # MD文件与PDF文件同名
            md_save_path = os.path.join(md_output_folder, md_filename)
            
            # 直接使用Unstructured.io处理PDF文件
            saved_md_path = extract_content_from_pdf_direct(pdf_file, md_save_path)
            
            if saved_md_path:
                results.append({
                    'pdf_path': pdf_file,
                    'md_path': saved_md_path,
                    'file_id': file_id,
                    'pdf_filename': os.path.basename(pdf_file)
                })
                logger.info(f"成功处理文件: {pdf_file} -> {saved_md_path}")
            else:
                logger.error(f"处理文件失败: {pdf_file}")
            
            # 不再需要API延迟，因为不使用LLM API
            # time.sleep(1)  # 已移除
            
        except Exception as e:
            logger.error(f"处理文件时出错: {pdf_file}, 错误: {str(e)}")
    
    logger.info(f"PDF处理完成，共成功处理 {len(results)}/{len(pdf_files)} 个文件")
    return results

# 已移除create_dataset_from_directory函数，不再支持md输入模式

def save_mapping_file(processed_files, mapping_file_path, filtered_files=None):
    """
    保存PDF文件名与样本编号的映射关系
    
    Args:
        processed_files (list): 处理成功的文件信息列表
        mapping_file_path (str): 映射文件保存路径
        filtered_files (list): 被过滤的文件信息列表
    """
    mapping_data = {
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'total_samples': len(processed_files),
        'filtered_samples': len(filtered_files) if filtered_files else 0,
        'mappings': [],
        'filtered_mappings': []
    }
    
    # 添加成功处理的文件映射
    for index, file_info in enumerate(processed_files):
        mapping_data['mappings'].append({
            'sample_index': index,
            'pdf_filename': file_info['pdf_filename'],
            'file_id': file_info['file_id'],
            'pdf_path': file_info['pdf_path'],
            'md_path': file_info['md_path'],
            'token_count': file_info.get('token_count', 0)
        })
    
    # 添加被过滤的文件映射
    if filtered_files:
        for file_info in filtered_files:
            mapping_data['filtered_mappings'].append({
                'pdf_filename': file_info['pdf_filename'],
                'file_id': file_info['file_id'],
                'pdf_path': file_info['pdf_path'],
                'md_path': file_info['md_path'],
                'token_count': file_info.get('token_count', 0),
                'filter_reason': file_info.get('filter_reason', 'token_count > 25000')
            })
    
    try:
        with open(mapping_file_path, 'w', encoding='utf-8') as f:
            json.dump(mapping_data, f, ensure_ascii=False, indent=2)
        logger.info(f"映射文件已保存: {mapping_file_path}")
        logger.info(f"成功样本: {len(processed_files)}, 过滤样本: {len(filtered_files) if filtered_files else 0}")
        return True
    except Exception as e:
        logger.error(f"保存映射文件失败: {e}")
        return False

def process_pdf_folder_to_json(pdf_folder, limit=0):
    """
    完整的PDF文件夹到JSON数据集转换流程
    
    Args:
        pdf_folder (str): PDF文件所在文件夹路径
        limit (int): 限制处理文件数量，0表示处理所有文件
    
    Returns:
        tuple: (success, json_file_path, mapping_file_path)
    """
    logger.info(f"=== 开始完整的PDF到JSON转换流程 ===")
    
    # 1. 创建对应的MD输出文件夹 - 保存到processed_md路径
    pdf_folder_name = os.path.basename(os.path.abspath(pdf_folder))
    # 从 c:\...\data\project\pdf\ACL-2024-short 回到项目根目录
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(pdf_folder))))
    md_output_folder = os.path.join(project_root, "data", "project", "processed_md", pdf_folder_name)
    
    logger.info(f"PDF输入文件夹: {pdf_folder}")
    logger.info(f"MD输出文件夹: {md_output_folder}")
    
    # 2. 处理PDF文件转换为MD文件
    processed_files = process_pdf_to_md(pdf_folder, md_output_folder, limit)
    
    if not processed_files:
        logger.error("没有成功处理的PDF文件，流程终止")
        return False, None, None
    
    # 3. 生成JSON文件名 - 保存到samples路径
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(pdf_folder))))
    samples_dir = os.path.join(project_root, "data", "project", "samples")
    ensure_directory_exists(samples_dir)
    json_filename = os.path.join(samples_dir, f"{pdf_folder_name}.json")
    
    # 4. 从MD文件创建JSON数据集（带token过滤）
    logger.info(f"开始从MD文件创建JSON数据集（token限制: 25000）...")
    
    all_data = []
    filtered_files = []  # 被过滤的文件
    valid_processed_files = []  # 有效的处理文件
    
    for file_info in processed_files:
        try:
            with open(file_info['md_path'], 'r', encoding='utf-8') as f:
                md_content = f.read()
            
            # 创建数据条目
            data_entry = create_data_entry(md_content)
            
            # 计算token数
            token_count = calculate_sample_tokens(data_entry)
            file_info['token_count'] = token_count
            
            # 检查token数是否在合理范围内（3009-25000）
            if token_count < 3009:
                logger.warning(f"样本 {file_info['file_id']} token数 {token_count} 过低(<3009)，可能PDF损坏，已过滤")
                file_info['filter_reason'] = 'token_count < 3009 (可能PDF损坏)'
                filtered_files.append(file_info)
            elif token_count > 25000:
                logger.warning(f"样本 {file_info['file_id']} token数 {token_count} 超过25000，已过滤")
                file_info['filter_reason'] = 'token_count > 25000'
                filtered_files.append(file_info)
            else:
                all_data.append(data_entry)
                valid_processed_files.append(file_info)
                logger.info(f"样本 {file_info['file_id']} token数: {token_count}")
            
        except Exception as e:
            logger.error(f"读取MD文件失败: {file_info['md_path']}, 错误: {e}")
            filtered_files.append(file_info)  # 读取失败的也认为被过滤
    
    # 5. 保存JSON文件
    if not save_json_file(all_data, json_filename):
        return False, None, None, 0
    
    # 6. 保存映射文件到samples文件夹（包含过滤信息）
    mapping_filename = os.path.join(samples_dir, f"{pdf_folder_name}_mapping.json")
    mapping_success = save_mapping_file(valid_processed_files, mapping_filename, filtered_files)
    
    # 输出过滤统计
    logger.info(f"Token过滤统计: 原始样本 {len(processed_files)}, 有效样本 {len(valid_processed_files)}, 过滤样本 {len(filtered_files)}")
    logger.info(f"过滤范围: 3009 ≤ token ≤ 25000")
    
    if not mapping_success:
        logger.warning("映射文件保存失败，但JSON数据集已成功创建")
    
    logger.info(f"=== PDF到JSON转换流程完成 ===")
    return True, json_filename, mapping_filename if mapping_success else None, len(filtered_files)

def verify_json_structure(file_path):
    """
    验证生成的JSON文件结构是否符合要求
    """
    print(f"\n=== 验证JSON文件: {file_path} ===")
    
    if not os.path.exists(file_path):
        print(f"❌ 文件不存在")
        return

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"✓ 文件加载成功")
        print(f"✓ 样本总数: {len(data)}")
        
        # 检查第一个样本的结构
        if len(data) > 0:
            print("\n[检查第一个样本的结构]")
            sample = data[0]
            required_fields = ['instruction', 'input', 'output']
            
            all_fields_ok = True
            for field in required_fields:
                if field in sample:
                    print(f"  - 字段 '{field}': ✓ 存在")
                else:
                    print(f"  - 字段 '{field}': ❌ 缺失")
                    all_fields_ok = False
            
            if all_fields_ok:
                print("✓ 所有必需字段均存在于第一个样本中。")
        else:
            print("⚠️ 文件为空，无样本可检查。")
            
    except Exception as e:
        print(f"❌ 验证失败: {e}")

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='PDF文件夹到JSON数据集转换工具')
    parser.add_argument('--pdf_folder', type=str, default='基准论文', 
                       help='PDF文件所在文件夹路径')
    parser.add_argument('--limit', type=int, default=0, 
                       help='限制处理文件数量，0表示处理所有文件')
# 移除mode参数，只支持PDF输入
    
    args = parser.parse_args()
    
    # 完整的PDF到JSON转换流程（只支持PDF输入）
    success, json_file, mapping_file, filtered_count = process_pdf_folder_to_json(args.pdf_folder, args.limit)
    
    if success:
        verify_json_structure(json_file)
        print(f"\n🎉 完整转换流程完成！")
        print(f"生成的JSON文件: {json_file}")
        if mapping_file:
            print(f"生成的映射文件: {mapping_file}")
        print(f"Token过滤统计: 过滤了 {filtered_count} 个样本（token范围: 3009-25000）")
    else:
        print(f"\n❌ 转换流程失败")
