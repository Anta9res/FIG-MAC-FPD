#!/usr/bin/env python3
"""
批量论文信息提取系统
自动遍历指定文件夹中的PDF论文，使用通义千问API提取关键信息并保存到CSV文件中
"""

import os
import sys
import time
import pandas as pd
import logging
import re
import argparse
import io
from datetime import datetime
from pathlib import Path
import json
# 移除原来的全局函数占位符

# 配置日志记录
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = f"citation_extraction_{timestamp}.log"

# 创建日志目录
log_dir = "logs"
if not os.path.exists(log_dir):
    os.makedirs(log_dir)

log_path = os.path.join(log_dir, log_file)

# 配置UTF-8编码的日志处理
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(log_path, encoding='utf-8'),
        logging.StreamHandler(io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8'))
    ]
)
logger = logging.getLogger(__name__)

# 保存原始输出到txt
def _save_raw_output(raw_dir: str | None, file_id: str, model_name: str, content: str, tag: str = "final"):
    if not raw_dir or not content:
        return
    try:
        if not os.path.exists(raw_dir):
            os.makedirs(raw_dir)
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        safe_model = str(model_name).replace('/', '_').replace(':', '_').replace(' ', '_')
        safe_file_id = str(file_id).replace('/', '_').replace('\\', '_')
        filename = f"{safe_file_id}__{safe_model}__{tag}__{ts}.txt"
        path = os.path.join(raw_dir, filename)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)
        logger.info(f"已保存原始模型输出: {path}")
    except Exception as e:
        logger.warning(f"保存原始输出失败: {e}")

# 文本归一化与分段工具
def _normalize_text(raw: str) -> str:
    text = raw.replace('\r\n', '\n').replace('\r', '\n')
    # 去除Markdown粗体符号
    text = text.replace('**', '')
    # 清理输入片段与PDF回显等无关内容
    text = _strip_input_artifacts(text)
    return text


def _strip_input_artifacts(text: str) -> str:
    """移除模型可能回显的用户输入片段和PDF解析内容，防止被当作输出解析。
    - 删除所有 [Part i/N] ... [END OF PART i] 块
    - 若出现 "# PDF文档" 或 "# PDF Document"，从首次出现处截断其后的所有内容
    - 移除形如 "Page d+" 的纯页码行
    """
    # 去除 [Part i/N] 块
    text = re.sub(r"(?s)\[Part\s+\d+\/\d+\].*?\[END\s+OF\s+PART\s+\d+\]", "", text)
    # 从 # PDF文档 起截断
    pdf_idx = -1
    for marker in ["# PDF文档", "# PDF Document"]:
        i = text.find(marker)
        if i != -1:
            pdf_idx = i if pdf_idx == -1 else min(pdf_idx, i)
    if pdf_idx != -1:
        text = text[:pdf_idx]
    # 移除独立的 Page 行
    text = re.sub(r"(?m)^\s*Page\s+\d+\s*$", "", text)
    return text


def _segment_sections(text: str) -> list[tuple[str, int, int]]:
    """定位并切分所有章节，支持同一行标题后紧跟内容。
    返回 [(name_lower, start_idx, end_idx)]
    """
    heading_regex = re.compile(
        r"(?im)^\s*(?:###|####)?\s*"
        r"(Core\s+Problem|Related\s+Works?|Background|Prior\s+Work|Literature\s+Review|Preliminary\s+Innovation\s+Analysis|"
        r"Research\s*[-]?\s*Question\s+\d+|Research\s*[-]?\s*Questions?|Simplified\s*[-]?\s*Research\s*[-]?\s*Question(?:s)?(?:\s+\d+)?|"
        r"Solution\s+\d+|Solutions?|Simplified\s*[-]?\s*Solution(?:s)?(?:\s+\d+)?|"
        r"Basic\s+Problem|Dataset\(s\)|Datasets?|Data\s+Used|Datasets\s+Used|"
        r"Experimental\s+Results|Results|Experiments|Evaluation|Evaluation\s+Metrics|Framework\s+Summary|Framework\s+Overview|Method\s+Overview|Approach\s+Summary)"
        r"\s*(?:\:|：|—|–|-)??\s*(.*)$"
    )
    matches = list(heading_regex.finditer(text))
    sections: list[tuple[str, int, int]] = []
    for i, m in enumerate(matches):
        name = m.group(1).lower()
        inline = m.group(2) or ''
        # 起始位置兼容同一行内容
        start = m.start(2) if inline != '' else m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections.append((name, start, end))
    return sections


def _clean_block(block: str) -> str:
    value = block.strip()
    # 清理行首#与多余空行
    value = re.sub(r'^#+\s*', '', value, flags=re.MULTILINE)
    value = '\n'.join([ln.rstrip() for ln in value.splitlines() if ln.strip()])
    # 去除块首多余冒号（Markdown 定义列表等场景）
    value = re.sub(r'^\s*[:：]+\s*', '', value)
    # 若首行是字段标题本身（含同义词/编号），剥离该行
    lines = value.splitlines()
    if lines:
        heading_pat = re.compile(
            r"(?i)^\s*(?:Core\s+Problem|Related\s+Works?|Background|Prior\s+Work|Literature\s+Review|"
            r"Preliminary\s+Innovation\s+Analysis|Research\s*[-]?\s*Question\s+\d+|"
            r"Simplified\s*[-]?\s*Research\s*[-]?\s*Question(?:s)?(?:\s+\d+)?|"
            r"Solution\s+\d+|Simplified\s*[-]?\s*Solution(?:s)?(?:\s+\d+)?|"
            r"Basic\s+Problem|Dataset\(s\)|Datasets?|Data\s+Used|Datasets\s+Used|"
            r"Experimental\s+Results|Evaluation\s+Metrics|Framework\s+Summary)\s*[:：]?\s*$"
        )
        if heading_pat.match(lines[0]):
            lines = lines[1:]
            value = '\n'.join(lines).strip()
    return value

def _summarize_solution_brief(text: str, max_chars: int = 300) -> str:
    """从详细 Solution 文本中抽取首句/首条要点作为简化版本。
    规则：
    - 优先取首个列表/编号要点行
    - 否则按句号、分号、中英文标点切分取第一句
    - 截断到 max_chars
    """
    if not text:
        return ''
    # 优先列表项
    for m in re.finditer(r"(?m)^\s*(?:[-*]|\d+[\.)、])\s+(.*)$", text):
        cand = m.group(1).strip()
        if cand:
            return cand[:max_chars]
    # 去掉行内多余空白
    clean = ' '.join(text.strip().split())
    # 句子切分
    parts = re.split(r"(?<=[。！？.!?；;:])\s+|\n+", clean)
    first = parts[0].strip() if parts else clean
    return first[:max_chars]


def _generate_simplified_from_solution(solution_text: str, max_chars: int = 200) -> str:
    """改进版：从 solution 中提取高可识别的技术短语，构造成简化解法。
    优先顺序：
    1) 匹配 "Module X: Name - ..." 的 Name
    2) 首个列表项中的名词短语/专有名词
    3) 关键技术词汇 + 专有名词（Attention, Distillation, Contrastive, Graph, Transformer, Reranker, CoT 等）
    4) 回退到 _summarize_solution_brief
    """
    if not solution_text:
        return ''

    phrases: list[str] = []

    # 1) Module 名称
    for m in re.finditer(r"(?im)^\s*Module\s*\d+\s*:\s*([^\-\n:]+)", solution_text):
        name = m.group(1).strip()
        if name and name not in phrases:
            phrases.append(name)
    if phrases:
        return '; '.join(phrases)[:max_chars]

    # 2) 列表项中的关键短语（取前两条）
    bullets = []
    for m in re.finditer(r"(?m)^\s*(?:[-*]|\d+[\.)、])\s+(.*)$", solution_text):
        bullets.append(m.group(1).strip())
        if len(bullets) >= 2:
            break
    if bullets:
        # 抽取大写/驼峰/连字符技术词
        key_pat = re.compile(r"\b([A-Z][A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)\b")
        keys = []
        for b in bullets:
            for k in key_pat.findall(b):
                if k not in keys:
                    keys.append(k)
        if keys:
            return '; '.join(keys)[:max_chars]

    # 3) 关键技术词 + 专有名词
    tech_terms = [
        'Attention', 'Transformer', 'Distillation', 'Contrastive', 'Graph', 'GNN', 'Reranker',
        'Retrieval', 'Encoder', 'Decoder', 'Prompt', 'CoT', 'Chain-of-Thought', 'Knowledge',
        'Meta', 'Adapter', 'Fusion', 'Alignment', 'Reinforcement', 'Adversarial', 'Self-Supervised'
    ]
    cap_terms = []
    for term in tech_terms:
        if re.search(rf"\b{re.escape(term)}\b", solution_text):
            cap_terms.append(term)
    # 叠加专有名词（大写开头的词）
    proper = re.findall(r"\b([A-Z][A-Za-z0-9]{2,})\b", solution_text)
    merged = list(dict.fromkeys(cap_terms + proper))
    if merged:
        return '; '.join(merged[:6])[:max_chars]

    # 4) 回退
    return _summarize_solution_brief(solution_text, max_chars=max_chars)

# 英文提示词
PROMPT = """
Based on the uploaded document and using the following definitions for each information item, please extract the relevant content. The extracted content must be complete, accurate, non-redundant, and non-repetitive. Avoid any subjective inference and answer strictly based on the original content of the paper.

---

**Definitions and Guidelines**

**Core Problem:**  
The single most important research question the entire paper focuses on. It is a highly abstract expression of the research motivation, objective, or challenge.  
*Requirements:* Express the core problem concisely in 1-2 sentences using general, problem-oriented question formats such as "How...?", "Is it possible to...?", or "In what way can...?" Avoid technical details or implementation references.

---

**Related Work:**  
Summarize the background section that reviews the current state of research in the field, including existing methods, advantages/disadvantages, and research gaps.  
*Requirements:*  
- Rewrite into logically coherent paragraphs (≥200 words)  
- Use third-person narration only (do not use "this paper," "we," etc.)  
- Focus **exclusively on prior work** in the field.  
- **Strictly avoid including any content that describes, implies, or references the current paper's methods, modules, or contributions.**  
- Review the output carefully to ensure it does not leak or reflect any aspect of the present work.  
- Emphasize major trends, limitations, or open problems in existing literature, and how they motivate continued research in the domain.

---

**Preliminary Innovation Analysis (MANDATORY before generating Research Questions):**  
Before generating research questions, you must analyze the **proposed framework or methodology** and determine:
- How many **modules/components** are described  
- Which of these represent **non-trivial innovations**  
- Whether the **overall architectural design** or coordination logic also reflects an innovation beyond standard practices  
*Output Format Requirements:*  
- Begin with the heading: `Preliminary Innovation Analysis:`  
- Then list each innovative module/component in the format:  
  `Module X: [Module Name] - [Concise description of its function or novelty]`  
- If applicable, list architectural innovations as:  
  `Framework-level Innovation: [Brief description of overall architectural novelty]`  

---

**Research Questions (RQ):**  
Translate the basic problem into **2-4 distinct research questions**, each reflecting a **key scientific or technical innovation** introduced by the paper.
*Requirements:*  
- Each RQ must have a **1-to-1 alignment with an identified innovative module or structural design**  
- Do **not** generate 3 RQs by default  
- Instead, determine the number of RQs only **after identifying** the valid innovations  
- Each RQ must:  
  - Be phrased as a concise technical question (1 sentence)  
  - Represent a **clearly novel** or **difficult** challenge solved by the method  
  - Be distinct and **non-redundant**
- **Quality control:** If a potential RQ is too generic, commonly solved in prior work, or lacks novelty, exclude it even if it was initially identified

---

**Simplified Research Question (for Search Use Only):**  
A short, keyword-rich version of the corresponding Research Question designed specifically for academic search engines (e.g., Google Scholar or Semantic Scholar).  
*Requirements:*  
- Should retain the **core technical terms** or identifiable keywords from the original RQ  
- Can omit grammatical correctness or full question form  
- Aim for maximum **searchability and uniqueness**, not completeness  
- Must be derived from the full RQ, not invented independently  

---

**Solution (for Each Research Question):**  
Provide a detailed, step-by-step explanation of how the paper addresses this RQ.
*Requirements:*  
- Focus on **how the method works**, not why it is effective.  
- Clearly explain the **full procedure or architecture**, including all key components, steps, or mechanisms.  
- If the solution involves **multiple stages or modules**, describe them in order and explain how they interact.  
- For any **abbreviations, coined terms, or custom module names**, you must:
  - Write the full name on first use  
  - Briefly explain what it means and how it functions in the method  
- Be as **technically specific** as the paper allows—avoid vague descriptions or summaries.  
- Assume the reader is unfamiliar with the method: make all logic and implementation decisions explicit.

---

**Simplified Solution (for Search Use Only):**  
A condensed, keyword-focused version of the corresponding Solution intended for use in paper search tasks.
*Requirements:*  
- Should include key module names, algorithm types, or technical strategies from the full solution  
- May be structured as a short phrase or incomplete sentence  
- Focus on retaining **high-identifiability technical phrases** that uniquely describe the method  
- Must not introduce new terms or re-interpret the full solution

---

**Basic Problem (Generated AFTER RQs):**  
A coherent, narrative-style synthesis that logically integrates the core problem and all identified research questions into a more detailed and challenge-focused formulation.
*Requirements:*  
- Use a single, well-structured paragraph (50-120 words)  
- Each sentence should address a **distinct, fine-grained challenge** that corresponds to **each research question**  
- The paragraph must follow the **order of RQs** and build logical connections between them  
- Avoid repeating the core problem itself; instead, **refine and elaborate** on it by expressing its sub-dimensions  
- Do not mention general background or motivations that belong to the Related Work section  
- Do not restate or copy research questions verbatim; instead, paraphrase them into smooth, goal-oriented challenges  
- Ensure the paragraph reflects **specific, actionable difficulties** the paper seeks to resolve

---

**Dataset(s):**
Identify all datasets used in the experiments of the paper.  
*Requirements:*
- State **full official name** of each dataset (with abbreviation in parentheses)
- For each dataset, describe:
  - Data type and domain
  - Composition or source
  - Size or scale (e.g., number of examples)
  - General application or purpose

---

**Experimental Results:**  
Provide a comprehensive summary of the evaluation results for the **main method** proposed in the paper.
*Requirements:*  
- Clearly state the **name of the method or framework** being evaluated  
- Include **all key quantitative performance results** across different **datasets**, **tasks**, and **evaluation metrics**  
- Use original numbers from tables or text wherever available  
- Summarize any **author-provided textual conclusions** about performance (e.g., comparisons, strengths, limitations)  
- Do not selectively report only favorable or partial results — the summary must reflect the **full experimental scope**  
- If ablation studies or component-wise analyses are included in the paper, briefly report their findings  
- Ensure all reported outcomes are **tied back to validating the effectiveness** of the proposed method

---

**Evaluation Metrics:**
List and briefly describe evaluation metrics used to assess the method.  
*Requirements:*
- Include full name of each metric
- Briefly explain what it measures
- No formulas required (unless given in the paper)
- Group similar metrics where appropriate

---

**Framework Summary:**  
Provide a structured and comprehensive overview of the full method/framework, including:  
- The overall design motivation and goals  
- Main components/modules and their functional roles  
- How components interact and share information  
- Key strategies or mechanisms used in each module  
- The unique value or innovation of the framework compared to prior approaches  
*Requirements:*  
- 1-2 clear, logically organized paragraphs (200-300+ words)  
- Must not copy or paraphrase the "method" section verbatim  
- Use structured expressions such as "The framework includes three core modules...", "First,...", "Then,...", "This enables..." to emphasize clarity

---

**Extraction Task Order and Output Format Example:**
Core Problem: ...  
Related Work: ...  
Preliminary Innovation Analysis:  
- Module 1: ...  
- Module 2: ...  
- Module 3: ... (if applicable)  
- Framework-level Innovation: ... (if applicable)  
Research Question 1: ...
Simplified Research Question 1: ...
Solution 1: ...  
Simplified Solution 1: ...
Research Question 2: ...
Simplified Research Question 2: ...
Solution 2: ...  
Simplified Solution 2: ...
Research Question 3: ... (if applicable)
Simplified Research Question 3: ... (if applicable)  
Solution 3: ... (if applicable)  
Simplified Solution 3: ... (if applicable)
Research Question 4: ... (only if framework has ≥4 distinct innovations)  
Simplified Research Question 4: ... (only if framework has ≥4 distinct innovations)
Solution 4: ... (only if justified)  
Simplified Solution 4: ... (only if justified)
Basic Problem: ...  
Dataset(s): ...  
Experimental Results: ...  
Evaluation Metrics: ...  
Framework Summary: ...

---

**Important Notes:**
- Do not generate any research question until you have fully identified all non-trivial innovations.
- Framework-level designs (e.g., coordination strategies, bi-level structures, agent collaborations) can also qualify as RQ foundations.
- Support modules (retrieval, classification, etc.) are NOT valid RQs unless they contain novel mechanisms.
- Quality over quantity: if a module isn't clearly novel or methodologically significant, do NOT force an RQ from it.
- Framework Summary is mandatory. Do not omit it.
- Never hallucinate content not explicitly supported by the paper.
- **All outputs must strictly avoid non-standard or special symbols not explicitly permitted below.**
  - **Permitted punctuation symbols include**: `. , ; : ? ! - ( ) [ ] { } / ' " % = + < > ^ * _`
  - **Prohibited symbols include**, but are not limited to: arrows like `->`, `=>`, backslashes (`\`), triple hashes (`###`), emojis, or decorative Unicode characters.
  - Use **clear academic writing** and avoid informal or symbolic shorthand notation.

"""

# 当模型出现拒答或输出缺少关键段落时，使用更严格的修复提示
REPAIR_PROMPT_SUFFIX = "\n\nImportant Repair Instructions:\n- You MUST output all headings exactly as in the Output Format Example.\n- If any section is absent in the paper, write 'Not specified in the provided content.' after the colon.\n- Do NOT refuse; you have sufficient content in the user message.\n- Do NOT add extra sections.\n"

def _looks_like_refusal(text: str) -> bool:
    if not text:
        return True
    patterns = [
        r"\bI'm sorry\b",
        r"\bI can't assist\b",
        r"\bunable to fulfill\b",
        r"\bI cannot\b",
        r"\bas an AI\b",
        r"抱歉",
        r"无法\s*处理",
    ]
    return any(re.search(pat, text, re.IGNORECASE) for pat in patterns)

def _is_semantic_minimum(result: dict) -> bool:
    """至少包含若干核心字段的非空值，作为解析成功的最低门槛。"""
    if not isinstance(result, dict):
        return False
    keys = [
        # 移除对 title 的要求
        "core_problem", "related_work",
        "framework_summary", "question_1", "solution_1",
    ]
    non_empty = 0
    for k in keys:
        v = result.get(k)
        if isinstance(v, str) and v.strip():
            non_empty += 1
    return non_empty >= 3

def extract_framework_summary(text):
    """
    专门提取Framework Summary的函数
    使用多种策略尝试找到并提取Framework Summary
    
    Args:
        text (str): 完整的模型输出文本
        
    Returns:
        str: 提取的Framework Summary文本，如果未找到则返回空字符串
    """
    logger.info("开始专门提取Framework Summary...")
    
    # 首先检查文本中是否包含"Framework Summary:"标记
    if "Framework Summary:" not in text:
        logger.warning("文本中未找到Framework Summary标记")
        return ""
    
    # 策略1: 使用更精确的正则表达式匹配Framework Summary
    try:
        # 找到Framework Summary标记的位置
        start_pos = text.find("Framework Summary:")
        if start_pos != -1:
            # 截取从标记开始到文本结束的部分
            rest_text = text[start_pos:]
            
            # 寻找下一个主要字段标记（兼容中英文冒号、破折号等），如果没有则取到文本末尾
            next_field_pattern = r"\n(?:Core Problem|Basic Problem|Related Work|Dataset\(s\)|Datasets?|Experimental Results|Evaluation Metrics|Preliminary Innovation Analysis|Research Question \d+|Solution \d+)\s*(?:\:|：|—|–|-)"
            next_field_match = re.search(next_field_pattern, rest_text)
            
            if next_field_match:
                end_pos = next_field_match.start()
                framework_text = rest_text[:end_pos].strip()
            else:
                framework_text = rest_text.strip()
            
            # 移除标记本身
            framework_text = framework_text.replace("Framework Summary:", "", 1).strip()
            
            # 检查提取的内容是否包含冒号
            if ":" in framework_text:
                logger.info(f"提取的Framework Summary包含冒号，长度: {len(framework_text)}")
                logger.info(f"前100个字符: {framework_text[:100]}...")
                
            logger.info(f"策略1成功: 提取到Framework Summary {len(framework_text)}字符")
            return framework_text
    except Exception as e:
        logger.error(f"策略1提取Framework Summary出错: {str(e)}")
    
    # 策略2: 按行解析，更精确地处理
    try:
        lines = text.split('\n')
        for i, line in enumerate(lines):
            if "Framework Summary:" in line:
                # 从当前行提取冒号后的内容
                current_line = line[line.find(":") + 1:].strip()
                content = [current_line] if current_line else []
                
                # 收集后续行直到遇到下一个字段标记
                j = i + 1
                while j < len(lines):
                    next_line = lines[j]
                    # 检查是否为下一个主要字段标记
                    if re.match(r"^(Core Problem|Basic Problem|Related Work|Dataset\(s\)|Datasets|Experimental Results|Evaluation Metrics|Preliminary Innovation Analysis|Research Question \d+|Solution \d+):", next_line):
                        break
                    content.append(next_line)
                    j += 1
                
                framework_text = "\n".join(content).strip()
                
                # 检查提取的内容是否包含冒号
                if ":" in framework_text:
                    logger.info(f"策略2提取的Framework Summary包含冒号，长度: {len(framework_text)}")
                    logger.info(f"前100个字符: {framework_text[:100]}...")
                
                logger.info(f"策略2成功: 按行提取到Framework Summary {len(framework_text)}字符")
                return framework_text
    except Exception as e:
        logger.error(f"策略2提取Framework Summary出错: {str(e)}")
    
    # 策略3: 最简单的方法，直接分割文本
    try:
        parts = text.split("Framework Summary:")
        if len(parts) > 1:
            framework_text = parts[1].strip()
            
            # 尝试在提取的文本中找到下一个字段标记的位置
            next_field_match = re.search(r"\n(?:Core Problem|Basic Problem|Related Work|Dataset\(s\)|Datasets|Experimental Results|Evaluation Metrics|Preliminary Innovation Analysis|Research Question \d+|Solution \d+):", framework_text)
            if next_field_match:
                framework_text = framework_text[:next_field_match.start()].strip()
            
            # 检查提取的内容是否包含冒号
            if ":" in framework_text:
                logger.info(f"策略3提取的Framework Summary包含冒号，长度: {len(framework_text)}")
                logger.info(f"前100个字符: {framework_text[:100]}...")
            
            logger.info(f"策略3成功: 简单分割提取到Framework Summary {len(framework_text)}字符")
            return framework_text
    except Exception as e:
        logger.error(f"策略3提取Framework Summary出错: {str(e)}")
    
    logger.warning("所有策略均未能提取到Framework Summary")
    return ""

def _extract_by_heading(text: str, heading_alternatives: list[str]) -> str:
    """尝试以标题方式抽取某一块内容，兼容中英文冒号与同一行内容。
    若失败，返回空字符串。
    """
    if not text:
        return ""
    # 章节边界定义（与分段保持一致）
    section_boundary = (
        r"(Core\s+Problem|Related\s+Works?|Background|Prior\s+Work|Literature\s+Review|Preliminary\s+Innovation\s+Analysis|"
        r"Research\s*[-]?\s*Question\s+\d+|Simplified\s*[-]?\s*Research\s*[-]?\s*Question(?:s)?(?:\s+\d+)?|"
        r"Solution\s+\d+|Simplified\s*[-]?\s*Solution(?:s)?(?:\s+\d+)?|"
        r"Basic\s+Problem|Dataset\(s\)|Datasets?|Data\s+Used|Datasets\s+Used|"
        r"Experimental\s+Results|Evaluation\s+Metrics|Framework\s+Summary)"
    )
    # 组装标题候选
    head_union = "|".join([re.escape(h) for h in heading_alternatives])
    pattern = re.compile(
        rf"(?is)(?:^|\n)\s*(?:###|####)?\s*(?:{head_union})\s*(?:\:|：|—|–|-)?\s*(.*?)(?=\n\s*(?:###|####)?\s*{section_boundary}\b|$)"
    )
    m = pattern.search(text)
    if m:
        block = m.group(1) or ""
        block = block.strip()
        # 清理行首井号与空行
        block = re.sub(r'^#+\s*', '', block, flags=re.MULTILINE)
        block = '\n'.join([ln.rstrip() for ln in block.splitlines() if ln.strip()])
        return block
    return ""


def _heuristic_extract_datasets(text: str) -> str:
    """启发式提取数据集信息。
    1) 优先按多种标题提取
    2) 失败则基于关键词行筛选并去重
    """
    # 1) 标题方式
    block = _extract_by_heading(text, [
        "Dataset(s)", "Datasets", "Data Used", "Datasets Used", "Dataset", "Data"
    ])
    if block:
        return block

    # 2) 关键词行筛选
    dataset_tokens = [
        "dataset", "datasets", "corpus", "benchmark", "collection",
        # 常见数据集名（可持续扩充）
        "imagenet", "coco", "mscoco", "cifar", "mnist", "squad", "glue", "market-1501",
        "dukemtmc", "viper", "prid", "grid", "i-lids", "cuhk", "cuhk03", "cuhk02",
        "ljspeech", "wikitext", "msmarco", "webqsp", "squad-v2", "flickr30k"
    ]
    lines = text.splitlines()
    picked: list[str] = []
    seen = set()
    for i, ln in enumerate(lines):
        low = ln.lower()
        if any(tok in low for tok in dataset_tokens):
            # 过滤明显不是数据集列表的段落标题（例如方法/结果）
            if re.search(r"\b(metric|result|accuracy|precision|recall|f1|map)\b", low):
                pass  # 保留，部分行同时描述数据与指标
            # 清理列表标记
            clean = re.sub(r"^(?:[-*]\s+|\d+[\.)、]\s+)", '', ln.strip())
            if not clean:
                continue
            # 限制超长行，避免整段方法复制
            if len(clean) > 400:
                clean = clean[:400]
            if clean not in seen:
                picked.append(clean)
                seen.add(clean)
    # 合并并做轻量后处理
    result = '\n'.join(picked).strip()
    return result


def _heuristic_extract_metrics(text: str) -> str:
    """启发式提取评测指标。
    1) 标题提取
    2) 关键词+“名称 - 描述/含义”行
    """
    block = _extract_by_heading(text, ["Evaluation Metrics", "Metrics", "Metric"]) 
    if block:
        return block

    metric_keywords = [
        "accuracy", "precision", "recall", "f1", "f1-score", "map", "mAP", "bleu", "rouge",
        "iou", "psnr", "ssim", "auc", "auroc", "ndcg", "mse", "rmse", "perplexity",
        "cer", "wer", "fer", "badpix", "discontinuities"
    ]
    picked = []
    seen = set()
    for ln in text.splitlines():
        low = ln.lower().strip()
        if any(k in low for k in metric_keywords):
            # 优先抓取带" - "或冒号描述的行
            if ' - ' in ln or ':' in ln:
                clean = ln.strip()
                clean = re.sub(r"^(?:[-*]\s+|\d+[\.)、]\s+)", '', clean)
                if len(clean) > 400:
                    clean = clean[:400]
                if clean and clean not in seen:
                    picked.append(clean)
                    seen.add(clean)
    return '\n'.join(picked).strip()


def _heuristic_extract_results(text: str) -> str:
    """启发式提取实验结果摘要。
    1) 标题提取（Experimental Results / Results）
    2) 关键词+数字/百分号句子聚合
    """
    # 优先从与结果相关的标题中提取，避免误取 "Evaluation Metrics"
    block = _extract_by_heading(text, ["Experimental Results", "Results", "Experiments", "Experiment Results", "Evaluation Results"]) 
    if block:
        # 在块内仅保留含有数字/百分号且涉及模型或数据集的语句，剔除指标定义类语句
        sentences = re.split(r"(?<=[。.!?])\s+|\n+", block)
        keep = []
        for s in sentences:
            s_strip = s.strip()
            if not s_strip:
                continue
            low = s_strip.lower()
            has_number = re.search(r"\b\d+(?:\.\d+)?\s*%|\b\d+(?:\.\d+)?\b", s_strip)
            mentions_model = re.search(r"\b(method|framework|model|ours|baseline|ablation|significant|sota|improv)\b", low)
            mentions_dataset = re.search(r"\b(dataset|benchmark|imagenet|coco|cifar|mnist|mosei|mosi|iemocap|twitter|weibo|pheme)\b", low)
            metric_definition_like = re.search(r"\b(metric|measure|defined as|calculates|is used to measure)\b", low)
            if has_number and (mentions_model or mentions_dataset) and not metric_definition_like:
                if len(s_strip) > 600:
                    s_strip = s_strip[:600]
                keep.append(s_strip)
        if keep:
            return ' '.join(keep).strip()
 
    # 从全文中筛选包含指标/数据集词与数字百分号的句子
    sentences = re.split(r"(?<=[。.!?])\s+|\n+", text)
    keep = []
    for s in sentences:
        s_strip = s.strip()
        if not s_strip:
            continue
        low = s_strip.lower()
        has_metric = re.search(r"\b(accuracy|precision|recall|f1|map|auc|bleu|rouge|psnr|ssim|mse|rmse|ndcg)\b", low)
        has_dataset = re.search(r"\b(dataset|benchmark|imagenet|coco|cifar|mnist|market-1501|duke|viper|prid|grid|i-lids|cuhk|mosei|mosi|iemocap|twitter|weibo|pheme)\b", low)
        has_number = re.search(r"\b\d+(?:\.\d+)?\s*%|\b\d+(?:\.\d+)?\b", s_strip)
        comparative = re.search(r"\b(outperform|better|improv|state-of-the-art|sota|significant)\b", low)
        metric_definition_like = re.search(r"\b(metric|measure|defined as|calculates|is used to measure)\b", low)
        if (has_metric or has_dataset) and (has_number or comparative) and not metric_definition_like:
            if len(s_strip) > 600:
                s_strip = s_strip[:600]
            keep.append(s_strip)
    # 连接为段落
    return ' '.join(keep).strip()

def _parse_unstructured_output(text: str) -> dict:
    """处理非结构化的模型输出，尝试提取基本信息"""
    logger.info("尝试从非结构化输出中提取信息")
    result = {}
    
    # 如果是拒答或无关回答，返回空结果
    refuse_patterns = [
        "您没有提供具体的问题",
        "请告诉我您需要了解的具体信息",
        "我无法回答",
        "抱歉",
        "很抱歉"
    ]
    
    if any(pattern in text for pattern in refuse_patterns):
        logger.warning("检测到拒答模式，返回空结果")
        return {}
    
    # 如果文本过短且没有实质内容，返回空结果
    if len(text.strip()) < 50:
        logger.warning("文本过短，返回空结果")
        return {}
    
    # 尝试将整个文本作为核心问题的描述
    if len(text) > 50:
        # 清理文本
        clean_text = text.strip()
        # 移除可能的引导语
        clean_text = re.sub(r'^(这篇文章|本文|该论文|文章|论文).*?讨论了', '', clean_text)
        clean_text = re.sub(r'^(这篇文章|本文|该论文|文章|论文).*?提出了', '', clean_text)
        
        if clean_text:
            # 将文本作为相关工作或核心问题
            if len(clean_text) > 100:
                result['related_work'] = clean_text[:500]  # 限制长度
                result['core_problem'] = "基于文档内容的研究问题"
            else:
                result['core_problem'] = clean_text[:200]
    
    logger.info(f"从非结构化输出中提取了 {len(result)} 个字段")
    return result

def parse_model_output(raw_text):
    """重写的解析器：
    1) 统一清洗文本
    2) 基于标题分段，严格按提示词的章节切分
    3) 对编号小节进行聚合（1-4）
    4) 继续保留启发式与兜底逻辑
    """
    logger.info("开始解析模型输出")
    if not isinstance(raw_text, str) or not raw_text.strip():
        return {}

    text = _normalize_text(raw_text)

    # 分段
    segments = _segment_sections(text)
    result: dict[str, str] = {}
    
    # 检查是否为非结构化输出（如简短摘要或拒答）
    if len(segments) == 0 or len(text) < 200:
        logger.warning(f"检测到非结构化或过短的模型输出，长度: {len(text)}")
        # 尝试从简短文本中提取基本信息
        return _parse_unstructured_output(text)

    # 字段映射（非编号）
    single_map = {
        # 移除 title
        'core_problem': ['core problem', 'problem statement', 'research problem', 'motivation'],
        'related_work': ['related work', 'background', 'prior work', 'literature review'],
        'preliminary_innovation_analysis': ['preliminary innovation analysis', 'innovations', 'innovation analysis', 'contributions'],
        'basic_problem': ['basic problem'],
        'datasets': ['dataset(s)', 'datasets', 'data used', 'datasets used', 'benchmarks', 'data'],
        'experimental_results': ['experimental results', 'results', 'experiments'],
        'evaluation_metrics': ['evaluation metrics', 'metrics'],
        'framework_summary': ['framework summary', 'framework overview', 'method overview', 'approach summary'],
    }

    # 聚合容器（编号）
    numbered = {
        'question': {},  # num -> text
        'simplified_question': {},
        'solution': {},
        'simplified_solution': {},
    }

    # 通用简化解决方案块（无编号）
    generic_simplified_solution_block = None
    generic_research_questions_block = None
    generic_solutions_block = None

    for name_lower, start, end in segments:
        block = _clean_block(text[start:end])
        base = name_lower
        # 编号类识别
        m_num = re.search(r"(research\s+question|simplified\s+research\s+question|solution|simplified\s+solution)\s+(\d+)", name_lower)
        if m_num:
            kind = m_num.group(1).replace('  ', ' ').strip()
            num = int(m_num.group(2))
            if 'simplified research question' in kind:
                key = 'simplified_question'
            elif 'research question' in kind:
                key = 'question'
            elif 'simplified solution' in kind:
                key = 'simplified_solution'
            else:
                key = 'solution'
            if block:
                numbered[key][num] = block
            continue
        # 无编号的 Simplified Solution(s)
        if base.startswith('simplified solution'):
            if block:
                generic_simplified_solution_block = block
            continue
        # 无编号的 Research Questions/ Solutions（复数）
        if base.startswith('research questions') or base == 'research question':
            if block:
                generic_research_questions_block = block
            continue
        if base.startswith('solutions') or base == 'solution':
            if block:
                generic_solutions_block = block
            continue
        # 非编号类映射
        for out_key, aliases in single_map.items():
            if any(base.startswith(alias) for alias in aliases):
                # 第二次清洗：去冒号前缀与字段名回显
                cleaned_block = block
                cleaned_block = re.sub(r'^\s*[:：]+\s*', '', cleaned_block)
                # 剥离如 "Preliminary Innovation Analysis:" 的字段名回显
                alias_union = '|'.join([re.escape(a) for a in aliases])
                cleaned_block = re.sub(rf'(?i)^\s*(?:{alias_union})\s*[:：]\s*', '', cleaned_block)
                result[out_key] = cleaned_block
                break

    # PIA 列表清理（移除行首"- ")
    if result.get('preliminary_innovation_analysis'):
        items = []
        for ln in result['preliminary_innovation_analysis'].split('\n'):
            s = ln.strip()
            if s.startswith('- '):
                s = s[2:].strip()
            if s:
                items.append(s)
        result['preliminary_innovation_analysis'] = '\n'.join(items)

    # datasets 列表清理
    if result.get('datasets'):
        cleaned = []
        for ln in result['datasets'].split('\n'):
            s = ln.strip()
            s = re.sub(r"^(?:[-*]\s+|\d+[\.)、]\s+)", '', s)
            if s:
                cleaned.append(s)
        result['datasets'] = '\n'.join(cleaned)

    # evaluation_metrics 列表清理
    if result.get('evaluation_metrics'):
        cleaned = []
        for ln in result['evaluation_metrics'].split('\n'):
            s = ln.strip()
            s = re.sub(r"^(?:[-*]\s+|\d+[\.)、]\s+)", '', s)
            if s:
                cleaned.append(s)
        result['evaluation_metrics'] = '\n'.join(cleaned)

    # 编号字段回填到result（限制1..4）- 仅在numbered中有内容时填入
    for key in ['question', 'simplified_question', 'solution', 'simplified_solution']:
        for i in range(1, 5):
            val = numbered[key].get(i, '')
            if val:  # 只有当值非空时才填入
                result[f"{key}_{i}"] = val

    # 在每个 Solution_i 内容内查找内嵌的 "Simplified Solution:" 子行并填充对应的 simplified_solution_i
    try:
        for i in range(1, 5):
            sol = result.get(f"solution_{i}", "") or ""
            if sol:
                m = re.search(r"(?im)^\s*Simplified\s*Solution\s*[:：]\s*(.+)$", sol)
                if m:
                    cand = m.group(1).strip()
                    if cand:
                        result[f"simplified_solution_{i}"] = cand[:400]
    except Exception as e:
        logger.warning(f"在 Solution_i 中提取内嵌 Simplified Solution 失败: {e}")

    # 若存在无编号 Simplified Solution(s) 块，则按编号严格解析；不再根据问题数量自动对齐回填
    try:
        if generic_simplified_solution_block:
            # 仅接受明确编号项，如 "Simplified Solution 1: ..."
            numbered_items = {}
            for m in re.finditer(r"(?im)^\s*Simplified\s+Solution\s+(\d+)\s*[:：]\s*(.*?)(?=\n\s*(?:Simplified\s+Solution\s+\d+\s*[:：]|$))", generic_simplified_solution_block, flags=0):
                idx = int(m.group(1))
                txt = m.group(2).strip()
                if txt:
                    numbered_items[idx] = txt
            for i in range(1, 5):
                if i in numbered_items and not result.get(f"simplified_solution_{i}"):
                    result[f"simplified_solution_{i}"] = numbered_items[i]
            # 若不存在明确编号，则尝试按列表或行顺序映射
            if not numbered_items:
                # 先找项目符号行
                bullets = []
                for bm in re.finditer(r"(?m)^\s*(?:[-*]|\d+[\.)、])\s+(.*)$", generic_simplified_solution_block):
                    val = (bm.group(1) or '').strip()
                    if val:
                        bullets.append(val)
                # 若没有项目符号，则按非空行切分
                if not bullets:
                    lines = [ln.strip() for ln in generic_simplified_solution_block.splitlines() if ln.strip()]
                    bullets = lines
                # 按顺序填入 1..4（仅在对应位置仍为空时）
                if bullets:
                    for i, txt in enumerate(bullets[:4], start=1):
                        key = f"simplified_solution_{i}"
                        if not result.get(key) and txt:
                            result[key] = txt[:400]
    except Exception as e:
        logger.warning(f"无编号Simplified Solution解析失败: {e}")

    # 不再自动生成 simplified_solution_i；若模型未提供或无法解析，保持为空

    # 若 framework_summary 缺失，尝试使用旧策略提取
    if not result.get('framework_summary'):
        # 尝试再次按标题抓取多种同义词
        fs = _extract_by_heading(text, ["Framework Summary", "Framework Overview", "Method Overview", "Approach Summary", "Overall Framework", "Overall Architecture"])
        if fs:
            result['framework_summary'] = _clean_block(fs)
        # 不再使用其他字段或段落作为兜底填充

    # 启发式回退
    if not result.get('datasets'):
        hf = _heuristic_extract_datasets(text)
        if hf:
            result['datasets'] = hf
    if not result.get('experimental_results'):
        hf = _heuristic_extract_results(text)
        if hf:
            result['experimental_results'] = hf
    if not result.get('evaluation_metrics'):
        hf = _heuristic_extract_metrics(text)
        if hf:
            result['evaluation_metrics'] = hf

    # title 兜底移除
    if 'title' in result:
        result.pop('title', None)

    logger.info(
        f"提取完成：{sum(1 for i in range(1,5) if result.get('question_'+str(i)))}个研究问题，"
        f"{sum(1 for i in range(1,5) if result.get('solution_'+str(i)))}个解决方案，"
        f"{sum(1 for i in range(1,5) if result.get('simplified_question_'+str(i)))}个简化研究问题，"
        f"{sum(1 for i in range(1,5) if result.get('simplified_solution_'+str(i)))}个简化解决方案"
    )

    # 将编号聚合写入结果（避免重复覆盖）
    for i in range(1, 5):
        if i in numbered['question'] and not result.get(f"question_{i}"):
            result[f"question_{i}"] = _clean_block(numbered['question'][i])
        if i in numbered['simplified_question'] and not result.get(f"simplified_question_{i}"):
            result[f"simplified_question_{i}"] = _clean_block(numbered['simplified_question'][i])
        if i in numbered['solution'] and not result.get(f"solution_{i}"):
            result[f"solution_{i}"] = _clean_block(numbered['solution'][i])
        if i in numbered['simplified_solution'] and not result.get(f"simplified_solution_{i}"):
            result[f"simplified_solution_{i}"] = _clean_block(numbered['simplified_solution'][i])

    # Fallback 1：若 simplified_solution_i 缺失而 solution_i 存在，则基于 solution_i 生成精简版
    # 注意：这里不再自动生成，严格按照模型输出解析
    # for i in range(1, 5):
    #     if f"solution_{i}" in result and (f"simplified_solution_{i}" not in result or not result.get(f"simplified_solution_{i}", '').strip()):
    #         brief = _generate_simplified_from_solution(result.get(f"solution_{i}", ''))
    #         if brief:
    #             result[f"simplified_solution_{i}"] = brief

    # Fallback 2：framework_summary 兜底 - 仅使用模型输出解析，不使用其他字段填充
    if not result.get('framework_summary'):
        # 尝试再次按标题抓取多种同义词
        fs = _extract_by_heading(text, ["Framework Summary", "Framework Overview", "Method Overview", "Approach Summary", "Overall Framework", "Overall Architecture"])
        if fs:
            result['framework_summary'] = _clean_block(fs)
        # 不再使用其他字段或段落作为兜底填充

    return result


def process_papers(pdf_folder, limit=2, save_md_folder=None, process_pdf_func=None, model_name: str = "unknown", raw_dir: str | None = None):
    """
    批量处理PDF论文文件
    
    Args:
        pdf_folder (str): PDF文件所在文件夹路径
        limit (int): 限制处理文件数量
        save_md_folder (str, optional): 保存解析后MD文件的文件夹路径
        process_pdf_func (callable): 处理单个PDF并与模型交互的函数
    
    Returns:
        list: 包含所有成功处理的论文信息的字典列表
    """
    logger.info(f"开始处理论文文件夹: {pdf_folder}")
    
    # 获取所有PDF文件
    pdf_files = []
    for root, _, files in os.walk(pdf_folder):
        for file in files:
            if file.lower().endswith('.pdf'):
                pdf_files.append(os.path.join(root, file))
    
    logger.info(f"找到 {len(pdf_files)} 个PDF文件")
    
    # 限制处理数量
    if limit > 0:
        pdf_files = pdf_files[:limit]
        logger.info(f"根据限制，将处理前 {limit} 个文件")
    
    # 创建保存MD文件的文件夹（如果需要）
    if save_md_folder and not os.path.exists(save_md_folder):
        os.makedirs(save_md_folder)
        logger.info(f"创建MD文件保存目录: {save_md_folder}")
    
    # 默认处理函数
    if process_pdf_func is None:
        from qwen_client import process_pdf_file as default_proc
        process_pdf_func = default_proc
    
    results = []
    
    for index, pdf_file in enumerate(pdf_files):
        file_id = Path(pdf_file).stem
        logger.info(f"正在处理第 {index+1}/{len(pdf_files)} 个文件: {pdf_file}")
        
        try:
            md_save_path = None
            if save_md_folder:
                md_filename = f"{file_id}_processed.md"
                md_save_path = os.path.join(save_md_folder, md_filename)
                logger.info(f"设置MD文件保存路径: {md_save_path}")
            
            # 增加重试机制，最多重试2次
            answer = None
            saved_md_path = None
            success = False
            for attempt in range(3):
                success, answer, saved_md_path = process_pdf_func(pdf_file, PROMPT, md_save_path)
                if success and answer:
                    break
                wait_s = 1.5 * (attempt + 1)
                logger.warning(f"第 {attempt+1} 次请求失败，{wait_s:.1f}s 后重试...: {pdf_file}")
                time.sleep(wait_s)
            
            # 修复重试
            used_repair = False
            if (not success or not answer) or _looks_like_refusal(answer):
                logger.warning("检测到拒答/空输出，使用修复提示重试一次")
                success, answer, saved_md_path = process_pdf_func(pdf_file, PROMPT + REPAIR_PROMPT_SUFFIX, md_save_path)
                used_repair = True
            if not success or not answer:
                logger.error(f"处理文件失败: {pdf_file}")
                continue
            
            # 保存原始输出
            _save_raw_output(raw_dir, file_id, model_name, answer, tag=("repair" if used_repair else "final"))

            logger.debug(f"模型原始输出:\n{answer}")
            for line in answer.split('\n')[:20]:
                if line.strip() and ':' in line:
                    logger.info(f"模型输出行: {line.strip()[:100]}...")
            
            paper_info = parse_model_output(answer)
            if not _is_semantic_minimum(paper_info):
                logger.warning("解析低于最低语义门槛，尝试使用修复提示再次请求并重解析")
                success, answer, saved_md_path = process_pdf_func(pdf_file, PROMPT + REPAIR_PROMPT_SUFFIX, md_save_path)
                if success and answer:
                    _save_raw_output(raw_dir, file_id, model_name, answer, tag="repair2")
                    paper_info = parse_model_output(answer)
            if not isinstance(paper_info, dict):
                logger.warning("解析结果非字典，跳过该文件")
                continue
            paper_info["file_id"] = file_id
            
            results.append(paper_info)
            logger.info(f"成功处理文件: {pdf_file}")
            
            if saved_md_path:
                logger.info(f"已保存解析后的MD文件: {saved_md_path}")
            
            time.sleep(1)
        except Exception as e:
            logger.error(f"处理文件时出错: {pdf_file}, 错误: {str(e)}", exc_info=True)
    
    logger.info(f"文件处理完成，共成功处理 {len(results)}/{len(pdf_files)} 个文件")
    return results


def _build_dataframe_from_results(results: list[dict]) -> pd.DataFrame:
    """将结果列表规范化并构建为 DataFrame（复用保存逻辑，便于流式追加）。"""
    if not results:
        return pd.DataFrame()
    # 打印结果中每个字段的前30个字符，用于调试
    for i, result in enumerate(results):
        logger.info(f"结果 {i+1} 的字段:")
        for k, v in result.items():
            if v and isinstance(v, str):
                logger.info(f"  {k}: {v[:30]}...")
            elif isinstance(v, list):
                logger.info(f"  {k}: 列表, {len(v)} 项")
            else:
                logger.info(f"  {k}: {v}")

    required_fields = [
        "file_id",
        "core_problem", "related_work", "preliminary_innovation_analysis",
        "basic_problem", "datasets", "experimental_results", "evaluation_metrics",
        "framework_summary"
    ]

    import csv

    # 规范化每条结果
    norm_results = []
    for result in results:
        r = dict(result)
        for field in required_fields:
            if field not in r:
                if field == "framework_summary":
                    logger.warning(f"结果中缺少framework_summary字段，使用默认值")
                    r[field] = "未提供Framework Summary"
                elif field in ["datasets", "experimental_results", "evaluation_metrics"]:
                    logger.warning(f"结果中缺少{field}字段，使用空值")
                    r[field] = ""
                else:
                    r[field] = ""
        # 删除 title（如果存在）
        r.pop("title", None)

        if isinstance(r.get("preliminary_innovation_analysis"), list):
            pia_items = r["preliminary_innovation_analysis"]
            r["preliminary_innovation_analysis"] = "\n".join(pia_items)
            logger.info(f"将preliminary_innovation_analysis转换为字符串格式，共 {len(pia_items)} 项")
        elif "preliminary_innovation_analysis" not in r:
            r["preliminary_innovation_analysis"] = ""

        for i in range(1, 5):
            r.setdefault(f"question_{i}", "")
            r.setdefault(f"solution_{i}", "")
            r.setdefault(f"simplified_question_{i}", "")
            r.setdefault(f"simplified_solution_{i}", "")

        # 文本清理
        for field, value in list(r.items()):
            if isinstance(value, str):
                processed_value = value.replace('"', '""')
                if field in ["basic_problem", "datasets", "evaluation_metrics", "preliminary_innovation_analysis"]:
                    cleaned_lines = []
                    for line in processed_value.split('\n'):
                        cleaned_line = line.strip()
                        if re.match(r"^(?:[-*]\s+|\d+[\.)、]\s+)", cleaned_line):
                            cleaned_line = re.sub(r"^(?:[-*]\s+|\d+[\.)、]\s+)", '', cleaned_line)
                        if cleaned_line:
                            cleaned_lines.append(cleaned_line)
                    processed_value = '\n'.join(cleaned_lines)
                r[field] = processed_value
                if (field in ["framework_summary", "preliminary_innovation_analysis", "datasets", "experimental_results", "evaluation_metrics"]) and ':' in processed_value:
                    logger.info(f"发现{field}中包含冒号，进行特殊处理")

        norm_results.append(r)

    df = pd.DataFrame(norm_results)
    column_mapping = {
        "file_id": "file_id",
        # 移除 title
        "core_problem": "core_problem",
        "related_work": "related_work",
        "preliminary_innovation_analysis": "preliminary_innovation_analysis",
        "basic_problem": "basic_problem",
        "datasets": "datasets",
        "experimental_results": "experimental_results",
        "evaluation_metrics": "evaluation_metrics",
        "framework_summary": "framework_summary"
    }
    for i in range(1, 5):
        column_mapping[f"question_{i}"] = f"research_question_{i}"
        column_mapping[f"solution_{i}"] = f"solution_{i}"
        column_mapping[f"simplified_question_{i}"] = f"simplified_research_question_{i}"
        column_mapping[f"simplified_solution_{i}"] = f"simplified_solution_{i}"
    df = df.rename(columns={k: v for k, v in column_mapping.items() if k in df.columns})

    ordered_columns = ["file_id", "core_problem", "related_work", "preliminary_innovation_analysis"]
    for i in range(1, 5):
        if f"research_question_{i}" in df.columns:
            ordered_columns.append(f"research_question_{i}")
            if f"simplified_research_question_{i}" in df.columns:
                ordered_columns.append(f"simplified_research_question_{i}")
            if f"solution_{i}" in df.columns:
                ordered_columns.append(f"solution_{i}")
            if f"simplified_solution_{i}" in df.columns:
                ordered_columns.append(f"simplified_solution_{i}")
    ordered_columns.extend(["basic_problem", "datasets", "experimental_results", "evaluation_metrics", "framework_summary"])
    existing_columns = [col for col in ordered_columns if col in df.columns]
    df = df[existing_columns]
    return df


def _append_result_to_csv(result: dict, output_file: str):
    """将单条结果实时追加到CSV，若CSV不存在则创建并写入表头。
    添加去重机制：如果file_id已存在，则覆盖原行而不是追加新行。"""
    df_new = _build_dataframe_from_results([result])
    if df_new.empty:
        return
    
    import csv
    import pandas as pd
    
    # 检查文件是否存在
    header_exists = os.path.exists(output_file)
    
    if header_exists:
        try:
            # 读取现有数据
            df_existing = pd.read_csv(output_file)
            
            # 检查是否存在相同的file_id
            file_id = result.get('file_id')
            if file_id and 'file_id' in df_existing.columns:
                # 如果file_id已存在，删除旧行
                df_existing = df_existing[df_existing['file_id'].astype(str) != str(file_id)]
                logger.info(f"检测到重复file_id: {file_id}，已删除旧记录")
            
            # 对齐列顺序
            existing_header = list(df_existing.columns)
            for col in existing_header:
                if col not in df_new.columns:
                    df_new[col] = ""
            df_new = df_new[existing_header]
            
            # 合并数据
            df_combined = pd.concat([df_existing, df_new], ignore_index=True)
            
            # 重写整个文件
            df_combined.to_csv(output_file, index=False, encoding='utf-8-sig', quoting=csv.QUOTE_ALL)
            logger.info(f"已更新写入 1 行到 {output_file} (总行数: {len(df_combined)})")
            
        except Exception as e:
            logger.warning(f"读取现有CSV失败，使用追加模式: {e}")
            # 回退到原始追加模式
            df_new.to_csv(output_file, index=False, encoding='utf-8-sig', mode='a', header=False, quoting=csv.QUOTE_ALL)
            logger.info(f"已追加写入 1 行到 {output_file}")
    else:
        # 文件不存在，直接创建
        df_new.to_csv(output_file, index=False, encoding='utf-8-sig', quoting=csv.QUOTE_ALL)
        logger.info(f"已创建文件并写入 1 行到 {output_file}")


def save_to_csv(results, output_file="information_report.csv"):
    """
    将处理结果保存到CSV文件
    确保CSV包含所有提取到的字段
    
    Args:
        results (list): 论文信息字典列表
        output_file (str): 输出CSV文件名
    """
    if not results:
        logger.warning("没有数据可保存")
        return False
    
    try:
        for i, result in enumerate(results):
            logger.info(f"结果 {i+1} 的字段:")
            for k, v in result.items():
                if v and isinstance(v, str):
                    logger.info(f"  {k}: {v[:30]}...")
                elif isinstance(v, list):
                    logger.info(f"  {k}: 列表, {len(v)} 项")
                else:
                    logger.info(f"  {k}: {v}")
        
        required_fields = [
            "file_id",
            "core_problem", "related_work", "preliminary_innovation_analysis",
            "basic_problem", "datasets", "experimental_results", "evaluation_metrics", 
            "framework_summary"
        ]
        
        for result in results:
            for field in required_fields:
                if field not in result:
                    if field == "framework_summary":
                        logger.warning(f"结果中缺少framework_summary字段，使用默认值")
                        result[field] = "未提供Framework Summary"
                    elif field in ["datasets", "experimental_results", "evaluation_metrics"]:
                        logger.warning(f"结果中缺少{field}字段，使用空值")
                        result[field] = ""
                    else:
                        result[field] = ""

            # 删除 title 字段
            result.pop("title", None)
            
            if "preliminary_innovation_analysis" in result and isinstance(result["preliminary_innovation_analysis"], list):
                pia_items = result["preliminary_innovation_analysis"]
                result["preliminary_innovation_analysis"] = "\n".join(pia_items)
                logger.info(f"将preliminary_innovation_analysis转换为字符串格式，共 {len(pia_items)} 项")
            elif "preliminary_innovation_analysis" not in result:
                result["preliminary_innovation_analysis"] = ""
            
            for i in range(1, 5):
                if f"question_{i}" not in result:
                    result[f"question_{i}"] = ""
                if f"solution_{i}" not in result:
                    result[f"solution_{i}"] = ""
                if f"simplified_question_{i}" not in result:
                    result[f"simplified_question_{i}"] = ""
                if f"simplified_solution_{i}" not in result:
                    result[f"simplified_solution_{i}"] = ""
                    
            for field, value in result.items():
                if isinstance(value, str):
                    processed_value = value
                    
                    # 1. 处理双引号 - 在CSV中双引号需要用双引号转义
                    processed_value = processed_value.replace('"', '""')
                    
                    # 2. 移除每行开头的列表标记，这对于basic_problem和evaluation_metrics字段尤为重要
                    if field in ["basic_problem", "datasets", "evaluation_metrics", "preliminary_innovation_analysis"]:
                        cleaned_lines = []
                        for line in processed_value.split('\n'):
                            cleaned_line = line.strip()
                            if cleaned_line.startswith('- '):
                                cleaned_line = cleaned_line[2:]
                            if cleaned_line:
                                cleaned_lines.append(cleaned_line)
                        processed_value = '\n'.join(cleaned_lines)
                    
                    result[field] = processed_value
                    
                    # 特别处理framework_summary，确保它不会因冒号导致格式问题
                    if (field == "framework_summary" or field == "preliminary_innovation_analysis" or 
                        field == "datasets" or field == "experimental_results" or field == "evaluation_metrics") and ':' in processed_value:
                        logger.info(f"发现{field}中包含冒号，进行特殊处理")
        
        
        df = _build_dataframe_from_results(results)
        
        column_mapping = {
            "file_id": "file_id",
            # 不再输出 title
            "core_problem": "core_problem",
            "related_work": "related_work",
            "preliminary_innovation_analysis": "preliminary_innovation_analysis",
            "basic_problem": "basic_problem",
            "datasets": "datasets",
            "experimental_results": "experimental_results", 
            "evaluation_metrics": "evaluation_metrics",
            "framework_summary": "framework_summary"
        }
        
        for i in range(1, 5):
            column_mapping[f"question_{i}"] = f"research_question_{i}"
            column_mapping[f"solution_{i}"] = f"solution_{i}"
            column_mapping[f"simplified_question_{i}"] = f"simplified_research_question_{i}"
            column_mapping[f"simplified_solution_{i}"] = f"simplified_solution_{i}"
        
        df = df.rename(columns={k: v for k, v in column_mapping.items() if k in df.columns})
        
        ordered_columns = ["file_id", 
                           "core_problem", "related_work", "preliminary_innovation_analysis"]
        
        for i in range(1, 5):
            if f"research_question_{i}" in df.columns:
                ordered_columns.append(f"research_question_{i}")
                if f"simplified_research_question_{i}" in df.columns:
                    ordered_columns.append(f"simplified_research_question_{i}")
                if f"solution_{i}" in df.columns:
                    ordered_columns.append(f"solution_{i}")
                if f"simplified_solution_{i}" in df.columns:
                    ordered_columns.append(f"simplified_solution_{i}")
        
        ordered_columns.extend([
            "basic_problem", 
            "datasets", 
            "experimental_results", 
            "evaluation_metrics",
            "framework_summary"
        ])
        
        existing_columns = [col for col in ordered_columns if col in df.columns]
        df = df[existing_columns]
        
        if df.empty:
            logger.warning("没有数据可保存（规范化后为空）")
            return False
        
        import csv
        
        # 写入前再次检查dataframe中的内容
        logger.info(f"DataFrame包含 {len(df)} 行数据")
        
        # 在写入CSV之前，检查包含冒号的关键列
        for critical_field in ['framework_summary', 'preliminary_innovation_analysis', 
                               'datasets', 'experimental_results', 'evaluation_metrics']:
            if critical_field in df.columns:
                for i, content in enumerate(df[critical_field]):
                    if isinstance(content, str) and ':' in content:
                        logger.info(f"行 {i+1} 的{critical_field}包含冒号，长度: {len(content)}")
                        # 保存一下前50个字符，便于调试
                        logger.info(f"内容前50个字符: {content[:50]}...")
        
        # 保存到CSV，设置excel引擎以便更好地处理特殊格式
        df.to_csv(output_file, index=False, encoding='utf-8-sig', quoting=csv.QUOTE_ALL)
        logger.info(f"数据已成功保存到 {output_file}")
        return True
        
    except Exception as e:
        logger.error(f"保存CSV文件时出错: {str(e)}")
        return False


def _overwrite_csv_rows(csv_path: str, new_rows: list[dict]):
    """根据 file_id 覆盖 CSV 中的行；若不存在则追加。"""
    import csv
    import pandas as pd
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        df = pd.DataFrame()
    # 规范化新行 DataFrame
    df_new = _build_dataframe_from_results(new_rows)
    if df.empty:
        df_out = df_new
    else:
        if 'file_id' not in df.columns:
            df_out = pd.concat([df, df_new], ignore_index=True)
        else:
            # 先删除旧的同 file_id 行
            old_ids = set(df_new['file_id'].astype(str).tolist())
            df['file_id'] = df['file_id'].astype(str)
            df_kept = df[~df['file_id'].isin(old_ids)]
            # 对齐列
            for col in df_kept.columns:
                if col not in df_new.columns:
                    df_new[col] = ""
            df_new = df_new[df_kept.columns]
            df_out = pd.concat([df_kept, df_new], ignore_index=True)
    df_out.to_csv(csv_path, index=False, encoding='utf-8-sig', quoting=csv.QUOTE_ALL)
    logger.info(f"已覆盖写入 {len(df_new)} 行到 {csv_path}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="批量论文信息提取系统")
    
    parser.add_argument(
        '--folder', '-f',
        default="科学猜想/科学猜想",
        help='PDF论文所在文件夹路径'
    )
    
    parser.add_argument(
        '--output', '-o',
        default="information_report.csv",
        help='输出CSV文件名'
    )
    
    parser.add_argument(
        '--limit', '-l',
        type=int,
        default=2,
        help='限制处理的文件数量，默认为2'
    )
    parser.add_argument(
        '--start-index', '-si',
        type=int,
        default=1,
        help='从第几个文件开始处理（1-based）。用于断点续跑。默认1'
    )
    parser.add_argument(
        '--resume', '-r',
        action='store_true',
        help='开启断点续跑：若输出CSV已存在，则跳过其中已完成的file_id，并在每篇完成后实时追加写入CSV'
    )
    
    parser.add_argument(
        '--save-md', '-s',
        default=None,
        help='保存处理后的MD文件的文件夹路径'
    )
    
    parser.add_argument(
        '--save-raw',
        default='raw_outputs',
        help='保存模型原始输出(.txt)的目录，默认raw_outputs；若为空字符串则不保存'
    )
    
    parser.add_argument(
        '--single-file', '-sf',
        default=None,
        help='处理单个指定的PDF文件路径'
    )
    
    parser.add_argument(
        '--model',
        default='qwen',
        choices=['qwen', 'gemini', 'gemini-2.5-pro', 'gemini-2.5-pro-thinking', 'gemini-flash', 'gpt-4', 'gpt-3.5-turbo-16k'],
        help='选择使用的模型（qwen、gemini、gemini-2.5-pro、gemini-2.5-pro-thinking、gemini-flash、gpt-4、gpt-3.5-turbo-16k），默认qwen'
    )

    parser.add_argument(
        '--repair-json',
        default=None,
        help='启用修复模式：提供由 test4.py 生成的 JSON 文件路径（包含 file_id 与低分字段），仅重跑这些 file_id 并覆盖 CSV 对应行'
    )
    
    args = parser.parse_args()
    
    # 确保原始输出目录存在（若启用）
    raw_out_dir = None
    if getattr(args, 'save_raw', None):
        raw_out_dir = args.save_raw
        if not os.path.exists(raw_out_dir):
            os.makedirs(raw_out_dir)

    # 在此根据模型选择处理函数
    if args.model.startswith('gemini'):
        from gemini_client import process_pdf_file as gemini_process_pdf_file
        def selected_process_pdf_file(file_path, question, save_path=None):
            # 将模型名透传给 gemini 客户端（gemini-flash 归一到 gemini-2.5-flash）
            mapping = {
                'gemini-flash': 'gemini-2.5-flash',
                'gemini-2.5-pro': 'gemini-2.5-pro',
                'gemini-2.5-pro-thinking': 'gemini-2.5-pro-thinking',
            }
            m = mapping.get(args.model, args.model)
            return gemini_process_pdf_file(file_path, question, save_path, model=m)
    elif args.model in ['gpt-4', 'gpt-3.5-turbo-16k']:
        from gpt_client import process_pdf_file as gpt_process_pdf_file
        def selected_process_pdf_file(file_path, question, save_path=None):
            return gpt_process_pdf_file(file_path, question, save_path, model=args.model)
    else:
        from qwen_client import process_pdf_file as selected_process_pdf_file
    
    # 单文件模式
    if args.single_file:
        if not os.path.exists(args.single_file):
            logger.error(f"错误：文件不存在 - {args.single_file}")
            sys.exit(1)
        if not args.single_file.lower().endswith('.pdf'):
            logger.error(f"错误：指定文件不是PDF格式 - {args.single_file}")
            sys.exit(1)
        
        logger.info("=" * 60)
        logger.info("单文件论文信息提取")
        logger.info("=" * 60)
        
        if args.save_md and not os.path.exists(args.save_md):
            os.makedirs(args.save_md)
            logger.info(f"创建MD文件保存目录: {args.save_md}")
        
        file_id = Path(args.single_file).stem
        try:
            md_save_path = None
            if args.save_md:
                md_filename = f"{file_id}_processed.md"
                md_save_path = os.path.join(args.save_md, md_filename)
                logger.info(f"设置MD文件保存路径: {md_save_path}")
            
            success, answer, saved_md_path = selected_process_pdf_file(args.single_file, PROMPT, md_save_path)
            used_repair = False
            if (not success or not answer) or _looks_like_refusal(answer):
                logger.warning("检测到拒答/空输出，使用修复提示重试一次")
                success, answer, saved_md_path = selected_process_pdf_file(args.single_file, PROMPT + REPAIR_PROMPT_SUFFIX, md_save_path)
                used_repair = True
            if not success or not answer:
                logger.error(f"处理文件失败: {args.single_file}")
                sys.exit(1)
            
            # 保存原始输出
            _save_raw_output(raw_out_dir, file_id, args.model, answer, tag=("repair" if used_repair else "final"))

            paper_info = parse_model_output(answer)
            if not _is_semantic_minimum(paper_info):
                logger.warning("解析低于最低语义门槛，尝试使用修复提示再次请求并重解析")
                success, answer, saved_md_path = selected_process_pdf_file(args.single_file, PROMPT + REPAIR_PROMPT_SUFFIX, md_save_path)
                if success and answer:
                    _save_raw_output(raw_out_dir, file_id, args.model, answer, tag="repair2")
                    paper_info = parse_model_output(answer)
            if not isinstance(paper_info, dict):
                logger.warning("解析结果非字典，使用空字典占位")
                paper_info = {}
            paper_info["file_id"] = file_id
            
            save_to_csv([paper_info], args.output)
            logger.info("程序执行完成")
        except Exception as e:
            logger.error(f"处理文件时出错: {args.single_file}, 错误: {str(e)}", exc_info=True)
            sys.exit(1)
    else:
        # 批处理模式
        # 修复模式：从 JSON 中读取 file_id 集，并仅处理这些文件，覆盖写入 CSV
        if args.repair_json:
            if not os.path.exists(args.folder):
                logger.error(f"错误：文件夹不存在 - {args.folder}")
                sys.exit(1)
            try:
                with open(args.repair_json, 'r', encoding='utf-8') as jf:
                    items = json.load(jf)
                ids = [str(it.get('file_id','')).strip() for it in items if it.get('file_id')]
                ids = [i for i in ids if i]
                if not ids:
                    logger.error("repair-json 无有效 file_id")
                    sys.exit(1)
            except Exception as e:
                logger.error(f"读取 repair-json 失败: {e}")
                sys.exit(1)

            # 构建 file_id -> pdf_path 映射
            id_to_path = {}
            for root, _, files in os.walk(args.folder):
                for file in files:
                    if file.lower().endswith('.pdf'):
                        fid = Path(file).stem
                        id_to_path[fid] = os.path.join(root, file)
            missing = [i for i in ids if i not in id_to_path]
            if missing:
                logger.warning(f"以下 file_id 未在文件夹中找到PDF: {missing}")

            # 选择处理函数
            if args.model.startswith('gemini'):
                from gemini_client import process_pdf_file as gemini_process_pdf_file
                def selected_process_pdf_file(file_path, question, save_path=None):
                    mapping = {
                        'gemini-flash': 'gemini-2.5-flash',
                        'gemini-2.5-pro': 'gemini-2.5-pro',
                        'gemini-2.5-pro-thinking': 'gemini-2.5-pro-thinking',
                    }
                    m = mapping.get(args.model, args.model)
                    return gemini_process_pdf_file(file_path, question, save_path, model=m)
            elif args.model in ['gpt-4', 'gpt-3.5-turbo-16k']:
                from gpt_client import process_pdf_file as gpt_process_pdf_file
                def selected_process_pdf_file(file_path, question, save_path=None):
                    return gpt_process_pdf_file(file_path, question, save_path, model=args.model)
            else:
                from qwen_client import process_pdf_file as selected_process_pdf_file

            repaired_rows = []
            for fid in ids:
                pdf_path = id_to_path.get(fid)
                if not pdf_path:
                    logger.error(f"修复跳过：未找到PDF: {fid}")
                    continue
                md_save_path = None
                if args.save_md:
                    if not os.path.exists(args.save_md):
                        os.makedirs(args.save_md)
                    md_save_path = os.path.join(args.save_md, f"{fid}_processed.md")

                success, answer, saved_md_path = selected_process_pdf_file(pdf_path, PROMPT, md_save_path)
                used_repair = False
                if (not success or not answer) or _looks_like_refusal(answer):
                    logger.warning("检测到拒答/空输出，使用修复提示重试一次")
                    success, answer, saved_md_path = selected_process_pdf_file(pdf_path, PROMPT + REPAIR_PROMPT_SUFFIX, md_save_path)
                    used_repair = True
                if not success or not answer:
                    logger.error(f"修复失败，跳过: {pdf_path}")
                    continue
                _save_raw_output(args.save_raw, fid, args.model, answer, tag=("repair" if used_repair else "final"))
                paper_info = parse_model_output(answer)
                if not isinstance(paper_info, dict):
                    logger.warning("解析结果非字典，跳过该文件")
                    continue
                paper_info["file_id"] = fid
                repaired_rows.append(paper_info)

            if repaired_rows:
                _overwrite_csv_rows(args.output, repaired_rows)
            logger.info("修复模式处理完成")
            sys.exit(0)

        if not os.path.exists(args.folder):
            logger.error(f"错误：文件夹不存在 - {args.folder}")
            sys.exit(1)
        if not os.path.isdir(args.folder):
            logger.error(f"错误：路径不是文件夹 - {args.folder}")
            sys.exit(1)
        
        logger.info("=" * 60)
        logger.info("批量论文信息提取系统")
        logger.info("=" * 60)
        
        # 构造文件列表
        all_files = []
        for root, _, files in os.walk(args.folder):
            for file in files:
                if file.lower().endswith('.pdf'):
                    all_files.append(os.path.join(root, file))
        all_files.sort()
        logger.info(f"扫描到 {len(all_files)} 个PDF文件")

        # 应用limit与start-index
        start_idx = max(1, int(args.start_index))
        if args.limit and args.limit > 0:
            end_idx = min(len(all_files), start_idx - 1 + args.limit)
        else:
            end_idx = len(all_files)
        files_to_process = all_files[start_idx - 1:end_idx]
        logger.info(f"本次计划处理索引范围 [{start_idx}, {end_idx}] 共 {len(files_to_process)} 个文件")

        # 读取已处理集合（当resume开启且CSV存在时）
        processed_ids = set()
        if args.resume and os.path.exists(args.output):
            try:
                import pandas as pd
                df_done = pd.read_csv(args.output)
                if 'file_id' in df_done.columns:
                    processed_ids = set(str(x) for x in df_done['file_id'].astype(str).tolist())
                logger.info(f"检测到CSV中已有 {len(processed_ids)} 条记录，将跳过同名file_id")
            except Exception as e:
                logger.warning(f"读取现有CSV失败，忽略resume跳过逻辑: {e}")

        # 逐个处理并流式落盘
        total = len(files_to_process)
        success_count = 0
        for idx, pdf_path in enumerate(files_to_process, start=start_idx):
            file_id = Path(pdf_path).stem
            if args.resume and file_id in processed_ids:
                logger.info(f"[跳过] 已在CSV中存在: {file_id}")
                continue

            logger.info(f"[{idx}/{len(all_files)}] 处理: {pdf_path}")
            md_save_path = None
            if args.save_md:
                if not os.path.exists(args.save_md):
                    os.makedirs(args.save_md)
                md_save_path = os.path.join(args.save_md, f"{file_id}_processed.md")

            # 重试与修复
            success, answer, saved_md_path = selected_process_pdf_file(pdf_path, PROMPT, md_save_path)
            used_repair = False
            if (not success or not answer) or _looks_like_refusal(answer):
                logger.warning("检测到拒答/空输出，使用修复提示重试一次")
                success, answer, saved_md_path = selected_process_pdf_file(pdf_path, PROMPT + REPAIR_PROMPT_SUFFIX, md_save_path)
                used_repair = True
            if not success or not answer:
                logger.error(f"处理失败，跳过: {pdf_path}")
                continue

            # 保存原始输出
            _save_raw_output(raw_out_dir, file_id, args.model, answer, tag=("repair" if used_repair else "final"))

            paper_info = parse_model_output(answer)
            if not _is_semantic_minimum(paper_info):
                logger.warning("解析低于最低语义门槛，尝试修复提示重试")
                success, answer, saved_md_path = selected_process_pdf_file(pdf_path, PROMPT + REPAIR_PROMPT_SUFFIX, md_save_path)
                if success and answer:
                    _save_raw_output(raw_out_dir, file_id, args.model, answer, tag="repair2")
                    paper_info = parse_model_output(answer)
            if not isinstance(paper_info, dict):
                logger.warning("解析结果非字典，跳过该文件")
                continue
            paper_info["file_id"] = file_id

            # 实时追加写入CSV
            _append_result_to_csv(paper_info, args.output)
            success_count += 1

            # 节流
            time.sleep(1)

        logger.info(f"批处理完成：成功 {success_count} / 计划 {total} 个（总扫描 {len(all_files)}）")
        logger.info("程序执行完成")
        # 不再汇总一次性保存，已流式落盘

if __name__ == "__main__":
    main() 