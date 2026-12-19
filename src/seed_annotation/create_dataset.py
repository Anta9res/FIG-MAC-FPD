import os
import json

def create_llama_dataset():
    # 从用户提示中获取固定的 instruction 内容
    instruction_prompt = """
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

    # 定义输入和输出路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    input_dir = os.path.join(current_dir, 'processed_md')
    output_file = os.path.join(current_dir, 'data.json')

    # 检查输入目录是否存在
    if not os.path.isdir(input_dir):
        print(f"错误: 输入目录 '{input_dir}' 不存在.")
        return

    all_data = []

    # 遍历 processed_md 目录中的所有 .md 文件
    for filename in os.listdir(input_dir):
        if filename.endswith('.md'):
            file_path = os.path.join(input_dir, filename)
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    md_content = f.read()
                
                # 创建数据条目
                data_entry = {
                    "instruction": instruction_prompt.strip(),
                    "input": md_content,
                    "output": ""
                }
                all_data.append(data_entry)
            except Exception as e:
                print(f"读取文件 {filename} 时出错: {e}")

    # 将数据写入 data.json 文件
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(all_data, f, ensure_ascii=False, indent=4)
        print(f"成功创建 {len(all_data)} 条数据，并已保存至 {output_file}")
    except Exception as e:
        print(f"写入 JSON 文件时出错: {e}")

if __name__ == '__main__':
    create_llama_dataset()
