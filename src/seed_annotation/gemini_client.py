#!/usr/bin/env python3
"""
宇博API中转站 Gemini 客户端
支持文件上传和基于文件的对话（以文本为主）
"""
import os
import requests
from pathlib import Path

API_KEY = "<YOUR_API_KEY>"
BASE_URL = "https://api.gpts.vin/v1/chat/completions"
DEFAULT_MODEL = "gemini-2.5-flash"


def _resolve_model_candidates(preferred: str | None) -> list[str]:
    """生成模型候选优先级队列，针对代理的别名做容错。"""
    candidates = []
    if preferred:
        candidates.append(preferred)
        # 常见别名尝试
        if preferred == "gemini-2.5-pro-thinking":
            candidates += [
                "google-gemini-2.5-pro-thinking",
                "gemini-2.5-pro",
                "google-gemini-2.5-pro",
                "gemini-2.5-flash",
            ]
    else:
        candidates.append(DEFAULT_MODEL)
    # 去重保持顺序
    seen = set()
    uniq = []
    for m in candidates:
        if m and m not in seen:
            seen.add(m)
            uniq.append(m)
    return uniq


def upload_file(file_path):
    if not os.path.exists(file_path):
        print(f"错误：文件不存在 - {file_path}")
        return None
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        return content
    except Exception as e:
        print(f"读取文件失败: {str(e)}")
        return None


def _looks_like_echo(answer: str, source_text: str) -> bool:
    """Heuristic: treat as echo if the answer is highly similar to the uploaded text.
    - starts with typical unstructured headers
    - or the first 200 chars of answer occur in the first 4000 chars of source
    - or vice versa
    """
    if not answer or not source_text:
        return False
    head = answer.strip()[:200]
    src_head = source_text.strip()[:4000]
    if head.startswith("# PDF文档") or head.startswith("# PDF Document"):
        return True
    if head and head in src_head:
        return True
    if src_head[:200] and src_head[:200] in answer:
        return True
    return False


def _needs_continuation(answer: str) -> tuple[bool, str]:
    """判断是否需要续写，并返回建议的起始提示。
    条件：
    - 严重缺少关键小节（如 Framework Summary）
    - 明显以未结束的列表/句子结尾
    - 仅生成了前几个段落
    """
    if not answer:
        return False, ""
    lower = answer.lower()
    required_markers = [
        "core problem:",
        "related work:",
        "preliminary innovation analysis:",
        "research question 1:",
        "solution 1:",
        "framework summary:"
    ]
    has_framework = "framework summary:" in lower
    present = sum(1 for m in required_markers if m in lower)
    tail = answer.strip()[-3:]
    looks_cut = tail in {"-", "—", "–", ":"} or answer.strip().endswith("**") or answer.strip().endswith("*")
    if (present <= 3) or (not has_framework) or looks_cut:
        # 尽量从缺失的小节提示开始续写
        if not has_framework:
            return True, "Please continue your previous answer and complete the remaining sections, starting from 'Framework Summary:'. Keep the exact headings and do not repeat already generated text."
        return True, "Please continue your previous answer to complete all remaining sections. Keep the same headings and do not repeat already generated text."
    return False, ""


def chat_with_file(file_content, question, system_prompt=None, model: str | None = None):
    last_error = None
    # 将长文分片，避免因请求体过大或被截断导致信息缺失
    def chunk_text(text: str, chunk_size: int = 6000):
        return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

    chunks = chunk_text(file_content, 6000) if file_content else []
    total_parts = len(chunks)

    for mdl in _resolve_model_candidates(model):
        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
            # 尝试提供方/路由提示（若代理支持）
            "X-LLM-Provider": "google",
            "X-Provider": "gemini",
        }
        base_messages = []
        if system_prompt:
            base_messages.append({"role": "system", "content": system_prompt})
        # Provide full content in multiple user parts
        for idx, ck in enumerate(chunks, start=1):
            base_messages.append({
                "role": "user",
                "content": f"[Part {idx}/{total_parts}] Below is a Markdown slice of the paper. Please read this part only; do not answer yet.\n{ck}\n[END OF PART {idx}]"
            })
        # Final instruction message
        base_messages.append({
            "role": "user",
            "content": (
                "All parts above constitute the complete document (if parts count is 0, the document is very short). Now respond strictly following the task requirements based on the full content:\n"
                "Important: Do NOT echo or quote any input parts, page numbers, or PDF content. Only produce the structured sections requested. Do not include '[Part x/y]' markers or any 'PDF Document' text.\n"
                f"{question}"
            )
        })
        data = {
            "model": mdl or DEFAULT_MODEL,
            "messages": base_messages,
            "temperature": 0.2,
            "max_tokens": 8192
        }
        try:
            resp = requests.post(BASE_URL, headers=headers, json=data, timeout=300)
            if resp.status_code != 200:
                try:
                    txt = resp.text
                except Exception:
                    txt = ""
                print(f"宇博API请求失败: {resp.status_code} {resp.reason}\n{txt}")
                # 若是渠道不可用/503，尝试下一个候选
                if resp.status_code in (429, 500, 502, 503) or "无可用渠道" in txt:
                    last_error = txt or resp.reason
                    continue
                return None
            result = resp.json()
            if "choices" not in result or len(result.get("choices", [])) == 0:
                last_error = str(result)
                continue
            answer = result["choices"][0]["message"]["content"]
            if not answer:
                last_error = "empty answer"
                continue
            # 回声检测
            if _looks_like_echo(answer, file_content):
                last_error = "echoed document"
                continue
            # 判断是否需要续写，最多尝试两段续写
            full_text = answer
            needs_more, cont_prompt = _needs_continuation(full_text)
            turns = 0
            while needs_more and turns < 2:
                turns += 1
                cont_messages = list(base_messages)
                # 加入上一轮 assistant 的完整回答
                cont_messages.append({"role": "assistant", "content": full_text})
                cont_messages.append({
                    "role": "user",
                    "content": cont_prompt
                })
                cont_data = {
                    "model": mdl or DEFAULT_MODEL,
                    "messages": cont_messages,
                    "temperature": 0.2,
                    "max_tokens": 8192
                }
                cont_resp = requests.post(BASE_URL, headers=headers, json=cont_data, timeout=300)
                if cont_resp.status_code != 200:
                    break
                cont_json = cont_resp.json()
                if "choices" in cont_json and cont_json["choices"]:
                    addition = cont_json["choices"][0]["message"].get("content", "")
                    if addition:
                        # 简单去重：避免模型复述开头
                        if addition.strip() in full_text:
                            pass
                        else:
                            full_text += ("\n\n" + addition)
                # 再次判断是否仍需续写
                needs_more, cont_prompt = _needs_continuation(full_text)
            return full_text
        except Exception as e:
            last_error = str(e)
            continue
    # 所有候选失败
    if last_error:
        print(f"Gemini对话失败，所有候选均不可用。最后错误: {last_error}")
    return None


def process_pdf_file(file_path, question, save_path=None, model: str | None = None):
    from qwen_client import extract_content_from_pdf
    temp_file_path = None
    saved_file_path = None
    try:
        temp_file_path, saved_file_path = extract_content_from_pdf(file_path, save_path)
        if not temp_file_path:
            return False, "PDF处理失败", None
        file_content = upload_file(temp_file_path)
        if not file_content:
            return False, "文件内容读取失败", saved_file_path
        answer = chat_with_file(file_content, question, model=model)
        if not answer:
            return False, "模型对话失败", saved_file_path
        # Detect echo and request upper layer to repair
        if _looks_like_echo(answer, file_content):
            return False, "Echoed document detected", saved_file_path
        return True, answer, saved_file_path
    finally:
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
            except Exception as e:
                print(f"删除临时文件失败: {e}")
    return False, "处理过程出现未知错误", saved_file_path 