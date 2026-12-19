#!/usr/bin/env python3
"""
LoRA 训练脚本 —— 跨论文关系三分类（SFT，Qwen3-8B + LoRA，Unsloth）
基于 unsloth 框架，支持 25k token 长序列训练；模型路径见文件末尾 __main__ 配置
"""

import os
import torch
import numpy as np
import json
from sklearn.model_selection import KFold
from unsloth import FastLanguageModel, is_bfloat16_supported
from datasets import load_from_disk, Dataset
from transformers import TrainingArguments, EarlyStoppingCallback
from trl import SFTTrainer
from datetime import datetime
import re
from collections import Counter

class LoRATrainer:
    def __init__(self, config):
        """
        初始化LoRA训练器
        
        Args:
            config: 训练配置字典
        """
        self.config = config
        self.model = None
        self.tokenizer = None
        self.trainer = None
        self.cv_results = []  # 存储交叉验证结果
        self.test_dataset = None  # 最终测试集
        
    def setup_model(self):
        """设置模型和LoRA配置"""
        print("加载模型和tokenizer...")
        
        # 加载模型
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.config['model_path'],
            max_seq_length=self.config['max_seq_length'],
            dtype=None,  # 自动选择
            load_in_4bit=True,  # 使用4bit量化节省显存
        )
        
        # 设置LoRA参数 - 小样本学习优化方案
        self.model = FastLanguageModel.get_peft_model(
            self.model,
            r=16,  # 小样本：降低到16
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # 小样本：只调整attention层
            lora_alpha=32,  # alpha = 2*r
            lora_dropout=0.2,  # 小样本：增强正则化到0.2
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=3407,
        )
        
        print("模型配置完成")
        print("可训练参数统计:")
        self.model.print_trainable_parameters()
    
    def setup_data(self):
        """加载数据并准备交叉验证"""
        print("加载训练数据...")
        full_train_dataset = load_from_disk(self.config['train_data_path'])
        print(f"原始训练样本数: {len(full_train_dataset)}")
        
        # 数据格式化函数
        def formatting_prompts_func(examples):
            texts = []
            for text in examples["text"]:
                texts.append(text)
            return {"text": texts}
        
        # 应用格式化到训练集
        full_train_dataset = full_train_dataset.map(
            formatting_prompts_func,
            batched=True,
            remove_columns=[col for col in full_train_dataset.column_names if col != "text"]
        )
        
        return full_train_dataset
    
    def setup_direct_data(self):
        """加载直接训练模式的数据"""
        print("加载直接训练数据...")
        
        # 加载训练数据集
        train_dataset = load_from_disk(self.config['train_data_path'])
        print(f"训练样本数: {len(train_dataset)}")
        
        # 加载测试数据集
        test_dataset = load_from_disk(self.config['test_data_path'])
        print(f"测试样本数: {len(test_dataset)}")
        
        # 数据格式化函数
        def formatting_prompts_func(examples):
            texts = []
            for text in examples["text"]:
                texts.append(text)
            return {"text": texts}
        
        # 应用格式化
        train_dataset = train_dataset.map(
            formatting_prompts_func,
            batched=True,
            remove_columns=[col for col in train_dataset.column_names if col != "text"]
        )
        
        test_dataset = test_dataset.map(
            formatting_prompts_func,
            batched=True,
            remove_columns=[col for col in test_dataset.column_names if col != "text"]
        )
        
        return train_dataset, test_dataset
    
    def setup_trainer(self, train_dataset, eval_dataset):
        """设置训练器"""
        print("配置训练器...")
        
        # 训练参数
        training_args = TrainingArguments(
            # 基础设置
            output_dir=self.config['output_dir'],
            per_device_train_batch_size=1,
            num_train_epochs=self.config.get('epochs', 3),  # 降低到3轮防止过拟合
            gradient_accumulation_steps=16,  # 增加到16提升稳定性
            warmup_ratio=0.05,  # 小数据集减少warmup
            max_steps=self.config.get('max_steps', -1),
            learning_rate=3e-5,  # 降低学习率更稳定
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.01,  # 轻正则化
            lr_scheduler_type="cosine",  # 保持cosine调度
            seed=3407,
            
            # 评估设置
            eval_strategy="steps",
            eval_steps=self.config.get('eval_steps', 20),
            save_steps=self.config.get('save_steps', 20),
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            # 梯度裁剪
            max_grad_norm=1.0,
            
            # Safetensors格式（避免torch.load安全问题）
            save_safetensors=True,
            
            # 报告设置
            report_to=None,
            run_name=self.config['run_name'],
            
            # 其他设置
            dataloader_num_workers=2,
            remove_unused_columns=False,
        )
        
        # 创建训练器
        self.trainer = SFTTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            dataset_text_field="text",
            max_seq_length=self.config['max_seq_length'],
            dataset_num_proc=2,
            packing=False,
            args=training_args,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        )
        
        print("训练器配置完成")
    
    def train(self):
        """执行训练"""
        print("开始训练...")
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
        
        # 开始训练
        train_result = self.trainer.train()
        
        print("训练完成")
        return train_result
    
    def evaluate_model(self):
        """评估模型性能"""
        print("\n" + "="*50)
        print("模型评估")
        print("="*50)
        
        # 在验证集上评估
        eval_result = self.trainer.evaluate()
        
        print("验证集评估结果:")
        for key, value in eval_result.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")
        
        return eval_result
    
    
    def save_model(self, fold_suffix=""):
        """保存模型"""
        print("保存LoRA适配器...")
        
        # 保存LoRA适配器
        save_dir = self.config.get('save_dir', f"{self.config['output_dir']}/lora_adapter")
        if fold_suffix:
            save_dir = f"{save_dir}_{fold_suffix}"
        print(f"保存LoRA适配器到: {save_dir}")
        self.model.save_pretrained(save_dir)
        self.tokenizer.save_pretrained(save_dir)
        
        # 可选：保存合并后的模型（需要更多显存）
        if self.config.get('save_merged', False):
            merged_dir = f"{save_dir}_merged"
            print(f"保存合并后的模型到: {merged_dir}")
            self.model.save_pretrained_merged(
                merged_dir,
                self.tokenizer,
                save_method="merged_4bit"
            )
            print(f"合并模型已保存到: {merged_dir}")
        
        return save_dir

    def cross_validation_train(self, k_folds=10):
        """执行K折交叉验证训练"""
        print(f"\n{'='*60}")
        print(f"开始{k_folds}折交叉验证训练")
        print(f"{'='*60}")
        
        # 加载完整训练数据
        full_train_dataset = self.setup_data()
        
        # 设置K折交叉验证
        kfold = KFold(n_splits=k_folds, shuffle=True, random_state=3407)
        
        # 将数据转换为索引列表
        indices = list(range(len(full_train_dataset)))
        
        fold_results = []
        
        for fold, (train_idx, val_idx) in enumerate(kfold.split(indices)):
            print(f"\n{'='*50}")
            print(f"训练第 {fold + 1}/{k_folds} 折")
            print(f"{'='*50}")
            print(f"训练样本: {len(train_idx)}, 验证样本: {len(val_idx)}")
            
            # 创建训练和验证数据集
            train_data = [full_train_dataset[int(i)] for i in train_idx]
            val_data = [full_train_dataset[int(i)] for i in val_idx]
            
            train_dataset = Dataset.from_list(train_data)
            val_dataset = Dataset.from_list(val_data)
            
            # 重新初始化模型（避免折间干扰）
            self.setup_model()
            
            # 设置训练器
            self.setup_trainer(train_dataset, val_dataset)
            
            # 训练当前折
            print(f"开始训练第 {fold + 1} 折...")
            train_result = self.train()
            
            # 评估当前折
            eval_result = self.evaluate_model()
            
            # 保存当前折的模型
            model_path = self.save_model(f"fold_{fold + 1}")
            
            # 记录结果
            fold_result = {
                'fold': fold + 1,
                'train_loss': train_result.training_loss,
                'eval_loss': eval_result.get('eval_loss', float('inf')),
                'train_samples': len(train_idx),
                'val_samples': len(val_idx),
                'model_path': model_path,
                'train_time': train_result.metrics.get('train_runtime', 0)
            }
            fold_results.append(fold_result)
            
            print(f"第 {fold + 1} 折完成:")
            print(f"  训练损失: {fold_result['train_loss']:.4f}")
            print(f"  验证损失: {fold_result['eval_loss']:.4f}")
            print(f"  训练时间: {fold_result['train_time']:.2f}秒")
            
            # 清理显存
            del self.model, self.trainer
            torch.cuda.empty_cache()
        
        # 保存交叉验证结果
        self.cv_results = fold_results
        self._save_cv_results()
        
        # 计算平均性能
        avg_train_loss = np.mean([r['train_loss'] for r in fold_results])
        avg_eval_loss = np.mean([r['eval_loss'] for r in fold_results])
        std_eval_loss = np.std([r['eval_loss'] for r in fold_results])
        
        print(f"\n{'='*60}")
        print("交叉验证结果汇总")
        print(f"{'='*60}")
        print(f"平均训练损失: {avg_train_loss:.4f}")
        print(f"平均验证损失: {avg_eval_loss:.4f} ± {std_eval_loss:.4f}")
        print(f"总训练时间: {sum(r['train_time'] for r in fold_results):.2f}秒")
        
        return fold_results
    
    def direct_train(self):
        """执行直接微调训练（不使用交叉验证）"""
        print(f"\n{'='*60}")
        print("开始直接微调训练")
        print(f"{'='*60}")
        
        # 加载训练和测试数据
        train_dataset, test_dataset = self.setup_direct_data()
        
        # 设置模型
        self.setup_model()
        
        # 设置训练器
        self.setup_trainer(train_dataset, test_dataset)
        
        # 开始训练
        print("开始直接训练...")
        train_result = self.train()
        
        # 评估模型
        eval_result = self.evaluate_model()
        
        # 保存模型
        model_path = self.save_model("direct")
        
        # 记录结果
        result = {
            'mode': 'direct_training',
            'train_loss': train_result.training_loss,
            'eval_loss': eval_result.get('eval_loss', float('inf')),
            'train_samples': len(train_dataset),
            'test_samples': len(test_dataset),
            'model_path': model_path,
            'train_time': train_result.metrics.get('train_runtime', 0)
        }
        
        print(f"\n{'='*60}")
        print("直接训练结果")
        print(f"{'='*60}")
        print(f"训练损失: {result['train_loss']:.4f}")
        print(f"测试损失: {result['eval_loss']:.4f}")
        print(f"训练时间: {result['train_time']:.2f}秒")
        print(f"模型保存路径: {result['model_path']}")
        
        # 保存结果
        self._save_direct_results(result)
        
        return result
    
    def _save_direct_results(self, result):
        """保存直接训练结果"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = f"{self.config['output_dir']}/direct_train_results_{timestamp}.json"
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        
        print(f"直接训练结果已保存到: {results_file}")
    
    def _save_cv_results(self):
        """保存交叉验证结果"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = f"{self.config['output_dir']}/cv_results_{timestamp}.json"
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(self.cv_results, f, indent=2, ensure_ascii=False)
        
        print(f"交叉验证结果已保存到: {results_file}")
    
    def _calculate_detailed_metrics(self, model_path):
        """计算详细的评估指标"""
        print("    计算详细指标...")
        
        # 生成样本用于评估
        sample_predictions = []
        sample_references = []
        generation_lengths = []
        
        # 从测试集中抽取前5个样本进行评估
        for i in range(min(5, len(self.test_dataset))):
            sample = self.test_dataset[i]
            input_text = sample['text']
            
            # 提取输入和参考答案
            if 'assistant' in input_text:
                parts = input_text.split('assistant')
                if len(parts) >= 2:
                    input_part = parts[0] + 'assistant'
                    reference = parts[1].replace('assistant', '').strip()
                    
                    # 生成预测
                    try:
                        inputs = self.tokenizer(input_part, return_tensors="pt", truncation=True, max_length=2048)
                        with torch.no_grad():
                            outputs = self.model.generate(
                                **inputs,
                                max_new_tokens=512,
                                do_sample=True,
                                temperature=0.7,
                                pad_token_id=self.tokenizer.eos_token_id
                            )
                        
                        generated_text = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
                        
                        sample_predictions.append(generated_text.strip())
                        sample_references.append(reference)
                        generation_lengths.append(len(generated_text.split()))
                        
                    except Exception as e:
                        print(f"      生成样本 {i} 时出错: {e}")
                        continue
        
        # 计算BLEU分数
        bleu_scores = []
        for pred, ref in zip(sample_predictions, sample_references):
            bleu = self._calculate_bleu(pred, ref)
            bleu_scores.append(bleu)
        
        # 计算ROUGE-L分数
        rouge_l_scores = []
        for pred, ref in zip(sample_predictions, sample_references):
            rouge_l = self._calculate_rouge_l(pred, ref)
            rouge_l_scores.append(rouge_l)
        
        return {
            'avg_bleu': np.mean(bleu_scores) if bleu_scores else 0,
            'avg_rouge_l': np.mean(rouge_l_scores) if rouge_l_scores else 0,
            'avg_generation_length': np.mean(generation_lengths) if generation_lengths else 0,
            'sample_count': len(sample_predictions)
        }
    
    
    
    

def create_config(is_test_run=False):
    """创建训练配置"""
    base_config = {
        # 路径设置（V3：纯分类，使用Qwen3-8B）
        'model_path': "/path/to/data/data/models/Qwen3-8B",  # 8B模型
        'train_data_path': "/path/to/data/data/processed/train_dataset_v3",  # V3训练集
        'test_data_path': "/path/to/data/data/processed/val_dataset_v3",  # V3验证集
        'output_dir': "/path/to/data/outputs_v3",  # V3输出目录
        
        # 模型设置（V3：降低max_seq_length）
        'max_seq_length': 10000,  # V3: 10000（降低17%）
        
        # 监控
        'use_wandb': False,
        'run_name': "qwen3-8b-paper-relation-v3"  # V3标识
    }
    
    if is_test_run:
        base_config.update({
            'epochs': 1,
            'use_wandb': False,
            'run_name': "qwen3-8b-lora-test-v3",  # V3测试
        })
    else:
        # 正式训练配置（V3：保持V2小样本学习策略，8B配置）
        base_config.update({
            'epochs': 8,  # 小样本：增加轮数，用early stopping控制
            'per_device_train_batch_size': 2,  # 8B模型：使用2
            'gradient_accumulation_steps': 4,  # 有效batch=8
            'learning_rate': 5e-5,  # 小样本：小学习率
            'warmup_ratio': 0.1,  # 小样本：更多warmup
            'weight_decay': 0.1,  # 小样本：增强正则化
            'lr_scheduler_type': 'cosine',  # cosine学习率衰减
            'evaluation_strategy': 'epoch',  # 每轮评估
            'save_strategy': 'epoch',  # 每轮保存
            'load_best_model_at_end': True,  # 加载最佳模型
            'metric_for_best_model': 'eval_loss',  # 以验证loss为标准
            'greater_is_better': False,
            'save_total_limit': 3,  # 只保留3个checkpoint
        })
    
    return base_config

def main():
    """主函数"""
    import argparse
    
    # 设置环境变量禁用WandB
    os.environ["WANDB_DISABLED"] = "true"
    
    parser = argparse.ArgumentParser(description="LoRA训练脚本")
    parser.add_argument("--test", action="store_true", help="运行测试模式(1轮)")
    parser.add_argument("--epochs", type=int, help="训练轮数")
    parser.add_argument("--k_folds", type=int, default=10, help="交叉验证折数")
    parser.add_argument("--direct", action="store_true", help="使用直接训练模式（不使用交叉验证）")
    
    args = parser.parse_args()
    
    # 创建配置
    config = create_config(is_test_run=args.test)
    
    # WandB已禁用，不需要处理
    
    if args.epochs:
        config['num_train_epochs'] = args.epochs
        # 如果指定了epochs，清除max_steps以使用epochs
        if 'max_steps' in config:
            del config['max_steps']
    
    # 创建输出目录
    os.makedirs(config['output_dir'], exist_ok=True)
    
    # WandB已禁用
    
    print("="*60)
    print("Qwen3-8B LoRA训练（V3纯分类）")
    print("="*60)
    if args.direct:
        print(f"模式: {'测试运行(直接)' if args.test else '直接训练'}")
    else:
        print(f"模式: {'测试运行(交叉验证)' if args.test else '交叉验证训练'}")
    if 'max_steps' in config:
        print(f"最大步数: {config['max_steps']}")
    if 'num_train_epochs' in config:
        print(f"训练轮数: {config['num_train_epochs']}")
    print(f"最大序列长度: {config['max_seq_length']}")
    print(f"使用WandB: {config['use_wandb']}")
    print("="*60)
    
    try:
        # 创建训练器
        trainer = LoRATrainer(config)
        
        if args.direct:
            # 直接训练模式
            print("启用直接训练模式")
            
            # 执行直接训练
            direct_result = trainer.direct_train()
            
            print("\n" + "="*60)
            print("直接训练成功完成！")
            print("="*60)
        else:
            # 交叉验证模式
            print(f"启用{args.k_folds}折交叉验证模式")
            
            # 执行交叉验证训练
            cv_results = trainer.cross_validation_train(k_folds=args.k_folds)
            
            print("\n" + "="*60)
            print("交叉验证训练成功完成！")
            print("="*60)
        
    except Exception as e:
        print(f"\n训练过程中出现错误: {e}")
        raise
    
    finally:
        pass  # WandB已禁用

if __name__ == "__main__":
    main()
