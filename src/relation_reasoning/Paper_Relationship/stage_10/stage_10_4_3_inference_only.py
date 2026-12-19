#!/usr/bin/env python3
"""
阶段10.4.3：仅推理（不评估指标）
"""
import json
import time
from pathlib import Path
import re
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

def load_test_data(test_data_path):
    """加载测试数据"""
    print(f"\n📂 加载测试数据: {test_data_path}")
    with open(test_data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"✅ 加载完成，共 {len(data)} 个样本")
    return data

def parse_model_output(output_text):
    """从模型输出中提取relationship_type标签"""
    try:
        text = output_text
        if '</think>' in text:
            parts = text.split('</think>')
            if len(parts) > 1:
                text = parts[-1].strip()
        
        text = text.strip()
        if text.startswith('{') and not text.endswith('}'):
            text = text + '}'
        
        json_match = re.search(r'\{[^}]*"relationship_type"[^}]*\}', text, re.DOTALL)
        if json_match:
            json_str = json_match.group()
            output_json = json.loads(json_str)
            label = output_json.get('relationship_type', 'NONE')
            return label, True
    except:
        pass
    
    output_upper = output_text.upper()
    if 'INSPIRED' in output_upper:
        return 'INSPIRED', False
    elif 'RELATED' in output_upper:
        return 'RELATED', False
    else:
        return 'NONE', False

def run_inference(llm, prompts, sampling_params, lora_request=None):
    """执行批量推理"""
    print(f"\n🚀 开始推理...")
    print(f"   样本数量: {len(prompts)}")
    
    start_time = time.time()
    
    if lora_request:
        outputs = llm.generate(prompts, sampling_params, lora_request=lora_request)
    else:
        outputs = llm.generate(prompts, sampling_params)
    
    end_time = time.time()
    inference_time = end_time - start_time
    
    predictions = []
    full_outputs = []
    json_parse_success_count = 0
    
    for i, output in enumerate(outputs):
        generated_text = output.outputs[0].text
        pred_label, is_json_parsed = parse_model_output(generated_text)
        predictions.append(pred_label)
        full_outputs.append(generated_text)
        
        if is_json_parsed:
            json_parse_success_count += 1
        
        if i < 3:
            print(f"\n  样本 {i+1} 预览:")
            print(f"    预测: {pred_label} | JSON解析: {'✅' if is_json_parsed else '❌'}")
            print(f"    输出长度: {len(generated_text)} 字符")
    
    json_parse_rate = json_parse_success_count / len(prompts) * 100
    
    print(f"\n✅ 推理完成")
    print(f"   总耗时: {inference_time:.2f}秒")
    print(f"   吞吐量: {len(prompts)/inference_time:.2f} samples/s")
    print(f"   JSON解析成功率: {json_parse_rate:.1f}% ({json_parse_success_count}/{len(prompts)})")
    
    return predictions, full_outputs, inference_time, json_parse_success_count

def main():
    print("=" * 80)
    print("阶段10.4.3：模型推理（8B+v4适配器）")
    print("=" * 80)
    
    # 配置
    base_model = '/path/to/data/data/model/Qwen3-8B'
    lora_adapter = '/path/to/data/data/apdater/lora_adapter_v4_8B'
    test_data = '/path/to/data/data/dataset/top100_sample_test_v8.json'
    output_dir = Path('/path/to/data/evaluation_results_top100_sample')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n配置:")
    print(f"  Base模型: {base_model}")
    print(f"  LoRA适配器: {lora_adapter}")
    print(f"  测试数据: {test_data}")
    print(f"  输出目录: {output_dir}")
    
    # 加载测试数据
    test_items = load_test_data(test_data)
    prompts = [item['instruction'] for item in test_items]
    
    # 采样参数
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=1024,
        top_p=1.0,
        stop=['<|im_end|>', '}']
    )
    
    print(f"\n⚙️ 采样参数:")
    print(f"   temperature: 0.0")
    print(f"   max_tokens: 1024")
    print("   stop: ['<|im_end|>', '}']")
    
    # 加载模型
    print("\n" + "=" * 80)
    print("📦 加载模型...")
    print("=" * 80)
    
    llm = LLM(
        model=base_model,
        gpu_memory_utilization=0.9,
        dtype="auto",
        trust_remote_code=True,
        max_model_len=4096,
        enable_lora=True,
        max_lora_rank=64
    )
    
    # 推理
    lora_request = LoRARequest("lora_adapter", 1, lora_adapter)
    predictions, full_outputs, inference_time, json_success = run_inference(
        llm, prompts, sampling_params, lora_request=lora_request
    )
    
    # 保存结果
    print("\n" + "=" * 80)
    print("💾 保存结果...")
    print("=" * 80)
    
    results = {
        "model": "8B+v4适配器",
        "test_data": test_data,
        "total_samples": len(test_items),
        "inference_time_seconds": inference_time,
        "json_parse_success_count": json_success,
        "json_parse_rate": json_success / len(test_items) * 100,
        "predictions": [
            {
                "sample_id": i,
                "solution_id": item['metadata']['solution_id'],
                "target_paper_id": item['metadata']['target_paper_id'],
                "similarity": item['metadata']['similarity'],
                "rank": item['metadata']['rank'],
                "prediction": pred,
                "full_output": full_out
            }
            for i, (item, pred, full_out) in enumerate(zip(test_items, predictions, full_outputs))
        ]
    }
    
    output_path = output_dir / "lora_predictions.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"✅ 预测结果已保存: {output_path}")
    
    # 简单统计
    from collections import Counter
    pred_counts = Counter(predictions)
    
    print("\n📊 预测分布:")
    for label, count in pred_counts.items():
        print(f"   {label}: {count} ({count/len(predictions)*100:.1f}%)")
    
    print("\n" + "=" * 80)
    print("✅ 推理完成！")
    print("=" * 80)

if __name__ == "__main__":
    main()
