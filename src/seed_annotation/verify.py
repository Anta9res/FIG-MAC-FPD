import os
import json
import pandas as pd
from openai import OpenAI
import time
import re
from typing import Dict, Any
import requests

# --- 1. 配置 (Configuration) ---
# 支持三个提供方：gemini(默认，经由 OpenAI 兼容接口代理)、qwen 与 gpt
# 可以通过环境变量覆盖密钥；若未设置，使用文件内默认值。
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "<YOUR_API_KEY>")
GEMINI_BASE_URL = os.getenv("GEMINI_BASE_URL", "https://api.gpts.vin/v1/chat/completions")
GEMINI_DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

QWEN_API_KEY = os.getenv("QWEN_API_KEY", "<YOUR_API_KEY>")
QWEN_BASE_URL = os.getenv("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
QWEN_DEFAULT_MODEL = os.getenv("QWEN_MODEL", "qwen-max")

# GPT-4 配置（宇博中转站）
GPT_API_KEY = os.getenv("GPT_API_KEY", "<YOUR_API_KEY>")
GPT_BASE_URL = os.getenv("GPT_BASE_URL", "https://api.gpts.vin/v1/chat/completions")
GPT_DEFAULT_MODEL = os.getenv("GPT_MODEL", "gpt-4")

# --- 2. 全新优化的质量检查提示词 (V4 - Logical Chain Audit) ---
# 这是一个基础模板，评估指南部分将由代码动态填充。
QUALITY_CHECK_PROMPT_TEMPLATE_V4 = """
You are an expert academic reviewer with an extremely high standard for logical consistency and detail. Your primary task is to audit structured data from a research paper, focusing on the quality and coherence of its core arguments.

Your analysis must be based **solely on the provided JSON data's internal consistency, clarity, and academic rigor.** Do not assume access to the original PDF. Your feedback must be insightful, evidence-based, and actionable.

**Your output MUST be a valid JSON object.** Do not include any text before or after the JSON object. The JSON object must conform to the following schema:

{{
  "field_evaluations": [
    {{
      "field": "string (The name of the field being evaluated)",
      "score": "integer (1-5, based on the rubric below)",
      "reason": "string (A specific, insightful reason for the score. YOU MUST QUOTE OR REFERENCE a specific part of the content to justify your score.)",
      "suggestion": "string (A concrete suggestion for improvement. If suggesting a rewrite, YOU MUST PROVIDE AN EXAMPLE. If perfect, suggest 'None.')"
    }}
  ],
  "overall_critique": "string (A high-level summary of the extraction's main strengths and weaknesses, considering the logical flow between fields.)"
}}

---
### SCORING RUBRIC (Apply to EACH field):

- **5 (Excellent):** The content is clear, specific, well-written, and logically sound. It fully serves its purpose.
- **4 (Good):** The content is largely correct but could be improved in clarity, specificity, or depth.
- **3 (Deficient):":** The content has significant issues. It might be too vague, poorly formulated, logically inconsistent with other fields, or appear incomplete.
- **2 (Seriously Flawed):** The content is confusing, nonsensical, or contradicts other fields. Its value is minimal.
- **1 (Missing or Unusable):** The field is missing from the input, or the content is completely wrong.

---
### **CRITICAL INSTRUCTION: LOGICAL AUDIT FOR RQ-SOLUTION PAIRS**

For every `research_question_N` and `solution_N` pair you find, you must perform a strict logical audit. This is the most important part of your task.
1.  **Question Quality**: Is the research question a **meaningful and specific scientific inquiry**, not a generic or broad goal? For example, "How can we improve fake news detection?" is a BAD question (score <= 2). "How can a graph autoencoder with feature masking learn robust representations for unsupervised fake news detection?" is a GOOD question.
2.  **Solution Quality**: Does the solution provide a **specific mechanism, algorithm, or architecture**? It must explain **HOW** the problem is solved. Reject solutions that only state a goal (e.g., "We propose a module to solve the problem.").
3.  **Logical Coherence**: Your `reason` for the `solution_N` score **MUST** explicitly state whether it directly and convincingly answers `research_question_N`. If the link is weak, broken, or the solution does not plausibly solve the stated question, **the score for `solution_N` cannot be higher than 3.**

---
### PER-FIELD EVALUATION GUIDELINES (Apply your critical mindset):

{dynamic_guidelines}

---

**Now, proceed with the audit. Analyze the following JSON extraction and return ONLY the structured JSON object with your per-field evaluations.**

**[EXTRACTED JSON]**
{extracted_json}
"""
# "authors": "Are the author names listed in a plausible, standard academic format (e.g., 'First Last', 'Last, First')?",
# "title": "Is the title specific, descriptive, and well-formatted for a research paper? Is it a complete sentence or phrase?",
#  "publication_date": "Is the date plausible and in a recognizable format (e.g., YYYY, YYYY-MM-DD)? Is it complete?",
# 存储每个字段的评估指南，已根据用户提供的CSV列名进行了严格限定和优化。
FIELD_GUIDELINES = {
    "core_problem": "Is the problem statement a short, clear, and well-defined research challenge? It can be abstract but must be specific enough to be investigable. Reject overly generic statements like 'improving performance' or 'doing X better'.",
    "related_work": "Does this read like a proper literature review summary? Does it set the context by explaining prior art and explicitly stating their limitations or shortcomings? Does it strictly avoid including any content that describes, implies, or references the current paper's methods, modules, or contributions? Review the output carefully to ensure it does not leak or reflect any aspect of the present work.",
    "preliminary_innovation_analysis": "Are the listed modules or framework-level designs truly non-trivial innovations? Is it clear how each is innovative compared to `related_work`? The focus should be on novelty and technical distinctiveness.",
    "research_question": "Is this a meaningful, specific, and novel scientific inquiry, not a generic goal? Is it investigable? Does it logically follow from the `core_problem`? Is there a clear element of innovation, and can it be answered by an algorithm or technical method?",
    "simplified_research_question": "Is this a condensed, keyword-rich form of the research question that is highly relevant to its original RQ? It may omit grammatical correctness and completeness, but must retain core technical terms or identifiable keywords. It should be optimized for searchability, and technical terms are allowed.",
    "solution": "Does this solution provide a complete, specific, and technically detailed mechanism, algorithm, or architecture? It must explain HOW the problem is solved, step by step. Any special terms, abbreviations, or coined module names must be expanded and explained. Does it convincingly and directly answer its corresponding RQ?",
    "simplified_solution": "Is this a condensed, keyword-rich form of the full solution that is highly relevant to its original solution? It may be an incomplete sentence, but must retain key technical terms or identifiable keywords from the original solution. It should be optimized for searchability, and technical terms are allowed.",
    "basic_problem": "Is this a coherent, detailed narrative that expands the `core_problem` by integrating all `research_questions` into a logically connected paragraph? It should describe the sub-challenges in order, reflecting each RQ, rather than just restating the core problem.",
    "datasets": "Are specific dataset names listed? This is the minimum requirement. Does it provide any detail about the datasets (e.g., size, type) and are they appropriate for the research problem?",
    "experimental_results": "Does it report specific, quantitative metrics and values (e.g., 'F1 score of 82.44')? Vague statements like 'good results' or 'better performance' are a failure.",
    "evaluation_metrics": "Are specific metrics listed (e.g., F1, Accuracy)? Is there a brief, clear explanation for each metric and its relevance? Does the explanation make sense in the context of the `core_problem`?",
    "framework_summary": "Is this a coherent, well-structured technical summary that explains the overall workflow and key modules of the proposed method? Is the explanation logically sound and easy to follow?"
}



def generate_dynamic_guidelines(columns):
    """根据实际的列名动态生成评估指南字符串。"""
    guideline_parts = []
    for col in columns:
        # 使用正则表达式更准确地匹配基础字段名
        # e.g., 'simplified_research_question_1' -> 'simplified_research_question'
        match = re.search(
            r'(title|authors|publication_date|core_problem|related_work|preliminary_innovation_analysis|simplified_research_question|research_question|simplified_solution|solution|basic_problem|datasets|experimental_results|evaluation_metrics|framework_summary)',
            col)

        base_col = match.group(0) if match else "default"

        # 特殊处理：将 'research_question_1' 和 'research_question' 映射到同一个指南
        if "research_question" in col and "simplified" not in col:
            base_col = "research_question"
        if "simplified_research_question" in col:
            base_col = "simplified_research_question"
        if "solution" in col and "simplified" not in col:
            base_col = "solution"
        if "simplified_solution" in col:
            base_col = "simplified_solution"

        guideline = FIELD_GUIDELINES.get(base_col,
                                         FIELD_GUIDELINES.get("default", "Check for basic clarity and completeness."))
        guideline_parts.append(f"- **`{col}`**: {guideline}")
    return "\n".join(guideline_parts)


# --- 调用 LLM 的实现 ---

def _gemini_model_candidates(preferred: str | None) -> list[str]:
    base_list = [
        "gemini-2.5-pro-thinking",
        "google-gemini-2.5-pro-thinking",
        "gemini-2.5-pro",
        "google-gemini-2.5-pro",
        "gemini-2.5-flash",
        "google-gemini-2.5-flash",
    ]
    if preferred and preferred not in base_list:
        return [preferred] + base_list
    # 保证 preferred 优先
    if preferred:
        ordered = [preferred] + [m for m in base_list if m != preferred]
        return ordered
    return base_list


def _call_gemini_chat_completion(prompt: str, model: str) -> Dict[str, Any] | None:
    headers = {
        "Authorization": f"Bearer {GEMINI_API_KEY}",
        "Content-Type": "application/json",
        # 这两个头在部分代理上有助于正确路由
        "X-LLM-Provider": "google",
        "X-Provider": "gemini",
    }
    messages = [
        {"role": "system", "content": "You are an expert academic reviewer with an extremely high standard. Focus on logical coherence, specificity, and academic rigor."},
        {"role": "user", "content": prompt},
    ]

    for candidate in _gemini_model_candidates(model or GEMINI_DEFAULT_MODEL):
        data = {
            "model": candidate,
            "messages": messages,
            "temperature": 0.2,
            # 优先请求严格JSON；若上游不支持会忽略
            "response_format": {"type": "json_object"}
        }
        # 简单重试 2 次
        for attempt in range(2):
            try:
                resp = requests.post(GEMINI_BASE_URL, headers=headers, json=data, timeout=180)
                if resp.status_code == 200:
                    result = resp.json()
                    if "choices" in result and result["choices"]:
                        content = result["choices"][0]["message"]["content"]
                        try:
                            return json.loads(content)
                        except Exception:
                            return json.loads(content.strip().split("\n", 1)[-1]) if content.strip().startswith("{") else None
                    # 响应结构异常，直接尝试下一个候选
                    break
                else:
                    # 503 或 自定义错误，打印并重试/换候选
                    print(f"[ERROR] Gemini request failed ({candidate}) attempt {attempt+1}: {resp.status_code} {resp.reason}\n{resp.text}")
                    # 若包含无可用渠道，直接切换候选
                    if "无可用渠道" in resp.text or resp.status_code in (500, 503):
                        break
            except Exception as e:
                print(f"[ERROR] Gemini request exception ({candidate}) attempt {attempt+1}: {e}")
            time.sleep(1.2 * (attempt + 1))
        # 尝试下一个候选模型
    return None


def _call_qwen_chat_completion(client: OpenAI, prompt: str, model: str) -> Dict[str, Any] | None:
    """调用通义千问模型进行聊天完成。"""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=2048
        )
        content = response.choices[0].message.content
        return json.loads(content)
    except json.JSONDecodeError as e:
        print(f"[ERROR] Failed to parse JSON from qwen response: {e}")
        print(f"Raw response: {content}")
        return None
    except Exception as e:
        print(f"[ERROR] qwen API call failed: {e}")
        return None


def _call_gpt_chat_completion(prompt: str, model: str) -> Dict[str, Any] | None:
    """调用GPT-4模型进行聊天完成。"""
    headers = {
        "Authorization": f"Bearer {GPT_API_KEY}",
        "Content-Type": "application/json"
    }
    
    data = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 2048
    }
    
    try:
        response = requests.post(GPT_BASE_URL, headers=headers, json=data, timeout=120)
        if response.status_code != 200:
            print(f"[ERROR] GPT API request failed: {response.status_code} {response.reason}")
            print(f"Response: {response.text}")
            return None
            
        result = response.json()
        if "choices" in result and len(result["choices"]) > 0:
            content = result["choices"][0]["message"]["content"]
            return json.loads(content)
        else:
            print(f"[ERROR] Unexpected GPT API response format: {result}")
            return None
            
    except json.JSONDecodeError as e:
        print(f"[ERROR] Failed to parse JSON from GPT response: {e}")
        print(f"Raw response: {content}")
        return None
    except Exception as e:
        print(f"[ERROR] GPT API call failed: {e}")
        return None


def get_llm_evaluation(provider: str, model: str, prompt: str) -> Dict[str, Any] | None:
    """根据provider调用对应LLM，返回JSON对象。"""
    if provider == "gemini":
        return _call_gemini_chat_completion(prompt, model or GEMINI_DEFAULT_MODEL)
    elif provider == "qwen":
        client = OpenAI(api_key=QWEN_API_KEY, base_url=QWEN_BASE_URL)
        return _call_qwen_chat_completion(client, prompt, model or QWEN_DEFAULT_MODEL)
    elif provider == "gpt":
        return _call_gpt_chat_completion(prompt, model or GPT_DEFAULT_MODEL)
    else:
        print(f"[ERROR] Unsupported provider: {provider}")
        return None


def print_detailed_report(paper_title: str, excel_row_number: int, evaluation: Dict[str, Any]):
    """打印详细的、美观的质量审查报告。"""
    print("\n" + "=" * 60)
    print(f"  AUDIT REPORT for '{paper_title}' (Row {excel_row_number})")
    print("=" * 60)

    # 获取评分图标（避免控制台编码问题，不使用emoji）
    def get_score_icon(score):
        if score >= 5: return "[5]"
        if score >= 4: return "[4]"
        return "[x]"

    # 打印每个字段的评估结果
    for field_eval in evaluation.get('field_evaluations', []):
        field_name = field_eval.get('field', 'N/A')
        score = field_eval.get('score', 1)
        reason = field_eval.get('reason', 'N/A')
        suggestion = field_eval.get('suggestion', 'None.')
        icon = get_score_icon(score)

        print(f"\n{icon}  FIELD: `{field_name}` (Score: {score}/5)")
        print(f"     - Reason: {reason}")
        if isinstance(suggestion, str) and suggestion.lower() != 'none.':
            print(f"     - Suggestion: {suggestion}")

    # 打印总体评价
    overall_critique = evaluation.get('overall_critique', 'No overall critique provided.')
    print("\n--- Overall Critique ---")
    print(overall_critique)
    print("\n" + "-" * 60)


def _read_file_ids_from_json(json_path: str) -> list[str]:
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        ids = []
        for item in data:
            fid = str(item.get('file_id', '')).strip()
            if fid:
                ids.append(fid)
        return ids
    except Exception as e:
        print(f"[ERROR] Failed to read repair JSON: {e}")
        return []


def process_and_evaluate_file(file_path, provider: str, model: str, only_ids: list[str] | None = None):
    """读取文件，逐行评估，并打印详细报告。"""
    try:
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        elif file_path.endswith('.xlsx'):
            df = pd.read_excel(file_path)
        else:
            print(f"[ERROR] Unsupported file format: '{file_path}'. Please use a .csv or .xlsx file.")
            return
        print(f"Successfully loaded {len(df)} rows from '{file_path}'.")
    except Exception as e:
        print(f"[ERROR] An error occurred while reading the file: {e}")
        return

    # 仅评估指定 file_id（修复模式）
    if only_ids:
        only_set = set(str(x).strip() for x in only_ids)
        if 'file_id' not in df.columns:
            print("[ERROR] Column 'file_id' not found in the input file; cannot filter by ids.")
            return
        before = len(df)
        df = df[df['file_id'].astype(str).str.strip().isin(only_set)].copy()
        print(f"Filtered by repair ids: {len(df)}/{before} rows will be audited.")
        missing = [i for i in only_ids if i not in set(df['file_id'].astype(str).str.strip())]
        if missing:
            print(f"[WARN] file_id not found in file: {missing}")

    actual_columns = df.columns.tolist()
    dynamic_guidelines_str = generate_dynamic_guidelines(actual_columns)

    failed_papers_report = []
    low_score_json_items = []  # for JSON export: {file_id, fields}

    for index, row in df.iterrows():
        excel_row_number = index + 2
        paper_title = row.get('title', f'Row {excel_row_number} - No Title')
        file_id_val = str(row.get('file_id', '')).strip() if 'file_id' in df.columns else ''

        print(f"\n--- Starting Audit for Row {excel_row_number}: '{paper_title}' ---")

        extracted_data_dict = row.dropna().astype(str).to_dict()
        
        # 对 RQ/solution 的 3/4 号字段做四元组空值过滤：
        # 只有当同组的所有四个字段都为空时，才将这四个字段从 JSON 中移除
        def is_field_empty(field_value):
            """判断字段是否为空"""
            if not isinstance(field_value, str):
                field_value = str(field_value)
            vs = field_value.strip()
            return (
                vs == "" or
                re.fullmatch(r"(?i)(nan|null|none|n/?a)", vs) or
                re.fullmatch(r"[-–—]*", vs) or
                vs.replace('\n', '').strip() == ""
            )
        
        # 定义字段组
        field_groups = {
            3: ['research_question_3', 'simplified_research_question_3', 'solution_3', 'simplified_solution_3'],
            4: ['research_question_4', 'simplified_research_question_4', 'solution_4', 'simplified_solution_4']
        }
        
        to_remove = []
        for group_num, field_names in field_groups.items():
            # 检查该组中所有字段是否都为空
            all_empty = True
            for field_name in field_names:
                if field_name in extracted_data_dict:
                    field_value = extracted_data_dict.get(field_name, '')
                    if not is_field_empty(field_value):
                        all_empty = False
                        break
            
            # 如果该组所有字段都为空，则标记为移除
            if all_empty:
                for field_name in field_names:
                    if field_name in extracted_data_dict:
                        to_remove.append(field_name)
                print(f"    [INFO] 第{group_num}组字段全为空，已从上传JSON中移除: {field_names}")
        
        # 移除标记的字段
        for k in to_remove:
            extracted_data_dict.pop(k, None)
        extracted_json_str = json.dumps(extracted_data_dict, indent=2, ensure_ascii=False)

        final_prompt = QUALITY_CHECK_PROMPT_TEMPLATE_V4.format(
            dynamic_guidelines=dynamic_guidelines_str,
            extracted_json=extracted_json_str
        )

        evaluation = get_llm_evaluation(provider=provider, model=model, prompt=final_prompt)

        if evaluation and 'field_evaluations' in evaluation:
            print_detailed_report(paper_title, excel_row_number, evaluation)

            # 检查并记录评分 <= 3 的字段
            low_score_fields = []
            for field_eval in evaluation.get('field_evaluations', []):
                score = field_eval.get('score', 5)
                field_name = field_eval.get('field', '')
                if isinstance(score, int) and score <= 3:
                    low_score_fields.append(field_eval)
            
            if low_score_fields:
                failed_papers_report.append({
                    "row_number": excel_row_number,
                    "title": paper_title,
                    "file_id": file_id_val,
                    "failed_fields": low_score_fields
                })
                # JSON 项仅记录 file_id 与字段名列表（无分数/理由）
                field_names = []
                for f in low_score_fields:
                    name = f.get('field', '')
                    if name:
                        field_names.append(name)
                low_score_json_items.append({
                    "file_id": file_id_val or paper_title,
                    "fields": field_names
                })
        else:
            print(
                f"    [WARNING] Evaluation failed or returned in an unexpected format for row {excel_row_number}. Skipping detailed report.")

    print("\n\n" + "=" * 60)
    print("      ACADEMIC QUALITY AUDIT: ALL PAPERS PROCESSED")
    print("=" * 60 + "\n")

    # 最终问题报告
    print("\n\n" + "=" * 60)
    print("      ACADEMIC QUALITY AUDIT: FINAL PROBLEM REPORT")
    print("=" * 60 + "\n")

    if not failed_papers_report:
        print("All papers passed the quality check! No fields scored 3 or below.")
    else:
        print(f"Found {len(failed_papers_report)} papers with fields requiring attention (score <= 3):\n")
        for report in failed_papers_report:
            print(f"--- PAPER (Row {report['row_number']}): {report['title']} ---")
            for field in report['failed_fields']:
                field_name = field.get('field', 'N/A')
                score = field.get('score', 'N/A')
                reason = field.get('reason', 'N/A')
                suggestion = field.get('suggestion', 'N/A')

                print(f"\n  FIELD: `{field_name}` (Score: {score}/5)")
                print(f"     - Reason: {reason}")
                if isinstance(suggestion, str) and suggestion.lower() != 'none.':
                    print(f"     - Suggestion: {suggestion}")
            print("\n" + "-" * 60)

    # 导出 JSON 与摘要 TXT 报告
    try:
        from datetime import datetime
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        if not os.path.exists("logs"):
            os.makedirs("logs")
        json_path = os.path.join("logs", f"low_score_papers_{ts}.json")
        with open(json_path, 'w', encoding='utf-8') as jf:
            json.dump(low_score_json_items, jf, ensure_ascii=False, indent=2)
        print(f"Saved low-score JSON: {json_path}")

        summary_path = os.path.join("logs", f"low_score_report_{ts}.txt")
        with open(summary_path, 'w', encoding='utf-8') as tf:
            tf.write("LOW-SCORE PAPERS SUMMARY (score <= 3)\n")
            tf.write("="*60 + "\n\n")
            if not failed_papers_report:
                tf.write("All papers passed the quality check!\n")
            else:
                for report in failed_papers_report:
                    tf.write(f"PAPER Row {report['row_number']} | file_id: {report.get('file_id','')} | title: {report['title']}\n")
                    for field in report['failed_fields']:
                        field_name = field.get('field', 'N/A')
                        score = field.get('score', 'N/A')
                        reason = field.get('reason', 'N/A')
                        tf.write(f"  - {field_name} (score {score}): {reason}\n")
                    tf.write("-"*60 + "\n")
        print(f"Saved low-score TXT summary: {summary_path}")
    except Exception as e:
        print(f"[WARN] Failed to write JSON/TXT reports: {e}")


def _setup_logging_tee():
    """将stdout/stderr同时写入控制台与日志文件。返回(restore_fn, log_path)。"""
    import sys, os
    from datetime import datetime
    logs_dir = "logs"
    if not os.path.exists(logs_dir):
        os.makedirs(logs_dir)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(logs_dir, f"quality_audit_{ts}.log")

    class Tee:
        def __init__(self, *streams):
            self.streams = streams
        def write(self, data):
            for s in self.streams:
                try:
                    s.write(data)
                except Exception:
                    # 避免因控制台编码问题中断
                    pass
        def flush(self):
            for s in self.streams:
                try:
                    s.flush()
                except Exception:
                    pass

    logfile = open(log_path, 'w', encoding='utf-8')
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    sys.stdout = Tee(sys.stdout, logfile)
    sys.stderr = Tee(sys.stderr, logfile)

    def restore():
        try:
            sys.stdout = orig_stdout
            sys.stderr = orig_stderr
        finally:
            try:
                logfile.flush(); logfile.close()
            except Exception:
                pass
    return restore, log_path

# --- 程序入口 ---
if __name__ == "__main__":
    # 日志Tee：自动保存控制台输出
    restore_streams, log_file_path = _setup_logging_tee()
    try:
        # 请确保您的CSV/XLSX文件与此脚本位于同一目录下，或者提供完整路径。
        import argparse
        parser = argparse.ArgumentParser(description="Audit extracted paper CSV/XLSX with LLM")
        parser.add_argument("--file", "-f", dest="file", default="benchmark_gpt4.xlsx", help="Path to CSV/XLSX to audit")
        parser.add_argument("--provider", "-p", dest="provider", choices=["gemini", "qwen", "gpt"], default="gemini", help="LLM provider to use (default: gemini)")
        parser.add_argument("--model", "-m", dest="model", default=None, help="Model name override; default depends on provider")
        parser.add_argument("--repair-json", dest="repair_json", default=None, help="Path to JSON listing file_id to audit only")
        args = parser.parse_args()

        input_file_path = args.file
        provider = args.provider
        if args.model:
            model = args.model
        elif provider == "gemini":
            model = GEMINI_DEFAULT_MODEL
        elif provider == "qwen":
            model = QWEN_DEFAULT_MODEL
        elif provider == "gpt":
            model = GPT_DEFAULT_MODEL
        else:
            model = GEMINI_DEFAULT_MODEL
        print(f"Log file: {log_file_path}")
        print(f"Using provider: {provider}, model: {model}")
        only_ids = _read_file_ids_from_json(args.repair_json) if args.repair_json else None
        process_and_evaluate_file(input_file_path, provider=provider, model=model, only_ids=only_ids)
        print(f"Audit finished. Full log saved to: {log_file_path}")
    finally:
        restore_streams()
