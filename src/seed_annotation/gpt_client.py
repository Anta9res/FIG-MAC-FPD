#!/usr/bin/env python3
"""
宇博API中转站 GPT-4/GPT-3.5-turbo-16k 客户端
支持文件上传和基于文件的对话（以文本为主）
"""
import os
import requests
import json
from pathlib import Path

# 用户提供的API KEY（宇博中转站）
# <YOUR_API_KEY>
API_KEY = "<YOUR_API_KEY>"
BASE_URL = "https://api.gpts.vin/v1/chat/completions"

# 支持的模型
SUPPORTED_MODELS = ["gpt-4", "gpt-3.5-turbo-16k"]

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

def chat_with_file(file_content, question, model="gpt-4", system_prompt=None):
    if model not in SUPPORTED_MODELS:
        print(f"不支持的模型: {model}")
        return None
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": f"文件内容如下：\n{file_content[:2000]}"})
    messages.append({"role": "user", "content": f"请根据上述文件内容回答：{question}"})
    data = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 2048
    }
    try:
        resp = requests.post(BASE_URL, headers=headers, json=data, timeout=120)
        if resp.status_code != 200:
            print(f"宇博API请求失败: {resp.status_code} {resp.reason}\n{resp.text}")
            return None
        result = resp.json()
        if "choices" in result and len(result["choices"]) > 0:
            return result["choices"][0]["message"]["content"]
        else:
            return str(result)
    except Exception as e:
        print(f"宇博API请求异常: {str(e)}")
        return None

def process_pdf_file(file_path, question, save_path=None, model="gpt-4"):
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
        return True, answer, saved_file_path
    finally:
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
            except Exception as e:
                print(f"删除临时文件失败: {e}")
    return False, "处理过程出现未知错误", saved_file_path 