#!/usr/bin/env python3
"""
推理调控脚本 - 自动管理多个数据集的推理过程
监控vllm_inference.py的运行状态，在完成后自动切换数据集并重新运行
"""

import os
import sys
import json
import time
import logging
import subprocess
import signal
from typing import List, Dict, Any
from datetime import datetime

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('/path/to/inference_controller.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class InferenceController:
    """推理调控器"""
    
    def __init__(self):
        # 推理脚本路径
        self.inference_script = "/path/to/vllm_inference.py"
        
        # 数据集序列配置
        self.datasets = []
        self.current_dataset_index = 0
        
        # 运行状态
        self.current_process = None
        self.is_running = False
        self.start_time = None
        
        # 结果记录
        self.results_log = []
        
        # 信号处理
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """处理中断信号"""
        logger.info(f"接收到信号 {signum}，正在优雅退出...")
        self.stop()
        sys.exit(0)
    
    def set_datasets(self, datasets: List[str]):
        """设置数据集序列"""
        self.datasets = datasets
        self.current_dataset_index = 0
        logger.info(f"设置数据集序列: {len(datasets)} 个数据集")
        for i, dataset in enumerate(datasets):
            logger.info(f"  {i+1}. {dataset}")
    
    def _modify_inference_script_dataset(self, dataset_path: str):
        """修改推理脚本中的数据集路径"""
        logger.info(f"正在修改推理脚本数据集路径为: {dataset_path}")
        
        # 读取原始脚本
        with open(self.inference_script, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 查找并替换数据集路径
        lines = content.split('\n')
        modified = False
        
        for i, line in enumerate(lines):
            # 查找包含 "dataset_path" 的配置行
            if '"dataset_path":' in line and not line.strip().startswith('#'):
                # 提取缩进
                indent = len(line) - len(line.lstrip())
                # 构造新的配置行
                new_line = ' ' * indent + f'"dataset_path": "{dataset_path}",'
                lines[i] = new_line
                modified = True
                logger.info(f"已修改第 {i+1} 行: {new_line.strip()}")
                break
        
        if not modified:
            raise Exception("未找到数据集配置行，无法修改")
        
        # 写回文件
        with open(self.inference_script, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        
        logger.info("推理脚本数据集路径修改完成")
    
    def _start_inference(self, dataset_path: str) -> subprocess.Popen:
        """启动推理进程"""
        logger.info(f"正在启动推理进程，数据集: {dataset_path}")
        
        # 修改推理脚本中的数据集路径
        self._modify_inference_script_dataset(dataset_path)
        
        # 启动推理进程
        cmd = [sys.executable, self.inference_script]
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1
        )
        
        logger.info(f"推理进程已启动，PID: {process.pid}")
        return process
    
    def _monitor_process(self, process: subprocess.Popen, dataset_path: str):
        """监控推理进程"""
        logger.info(f"开始监控推理进程 (PID: {process.pid})")
        
        # 实时输出日志
        while True:
            output = process.stdout.readline()
            if output == '' and process.poll() is not None:
                break
            if output:
                # 输出到控制台和日志
                print(f"[推理] {output.strip()}")
                logger.debug(f"推理输出: {output.strip()}")
        
        # 等待进程完成
        return_code = process.wait()
        
        # 记录结果
        end_time = datetime.now()
        duration = (end_time - self.start_time).total_seconds() if self.start_time else 0
        
        result = {
            "dataset": dataset_path,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": end_time.isoformat(),
            "duration_seconds": duration,
            "return_code": return_code,
            "success": return_code == 0
        }
        
        self.results_log.append(result)
        
        if return_code == 0:
            logger.info(f"推理进程成功完成，耗时: {duration:.2f}秒")
        else:
            logger.error(f"推理进程异常退出，返回码: {return_code}")
        
        return return_code == 0
    
    def run_single_inference(self, dataset_path: str) -> bool:
        """运行单个数据集的推理"""
        logger.info(f"开始推理数据集: {dataset_path}")
        
        # 检查数据集文件是否存在
        if not os.path.exists(dataset_path):
            logger.error(f"数据集文件不存在: {dataset_path}")
            return False
        
        self.start_time = datetime.now()
        
        try:
            # 启动推理进程
            process = self._start_inference(dataset_path)
            self.current_process = process
            self.is_running = True
            
            # 监控进程
            success = self._monitor_process(process, dataset_path)
            
            return success
            
        except Exception as e:
            logger.error(f"推理过程中发生错误: {e}")
            return False
        
        finally:
            self.current_process = None
            self.is_running = False
    
    def run_all_datasets(self):
        """运行所有数据集的推理"""
        if not self.datasets:
            logger.error("未设置数据集序列")
            return
        
        logger.info(f"开始批量推理，共 {len(self.datasets)} 个数据集")
        
        success_count = 0
        
        for i, dataset_path in enumerate(self.datasets):
            self.current_dataset_index = i
            
            logger.info(f"\n{'='*60}")
            logger.info(f"正在处理数据集 {i+1}/{len(self.datasets)}: {dataset_path}")
            logger.info(f"{'='*60}")
            
            success = self.run_single_inference(dataset_path)
            
            if success:
                success_count += 1
                logger.info(f"数据集 {i+1} 推理成功")
            else:
                logger.error(f"数据集 {i+1} 推理失败")
                
                # 询问是否继续
                try:
                    response = input("推理失败，是否继续下一个数据集？(y/n): ").strip().lower()
                    if response != 'y':
                        logger.info("用户选择停止批量推理")
                        break
                except KeyboardInterrupt:
                    logger.info("用户中断批量推理")
                    break
            
            # 在数据集之间添加短暂延迟
            if i < len(self.datasets) - 1:
                logger.info("等待 5 秒后开始下一个数据集...")
                time.sleep(5)
        
        # 输出总结
        logger.info(f"\n{'='*60}")
        logger.info(f"批量推理完成")
        logger.info(f"成功: {success_count}/{len(self.datasets)}")
        logger.info(f"{'='*60}")
        
        # 保存结果日志
        self._save_results_log()
    
    def _save_results_log(self):
        """保存结果日志"""
        log_file = f"/path/to/inference_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        summary = {
            "total_datasets": len(self.datasets),
            "successful_runs": sum(1 for r in self.results_log if r["success"]),
            "failed_runs": sum(1 for r in self.results_log if not r["success"]),
            "total_duration": sum(r["duration_seconds"] for r in self.results_log),
            "results": self.results_log
        }
        
        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        logger.info(f"结果日志已保存到: {log_file}")
    
    def stop(self):
        """停止当前推理进程"""
        if self.current_process and self.is_running:
            logger.info("正在停止推理进程...")
            try:
                self.current_process.terminate()
                # 等待进程优雅退出
                try:
                    self.current_process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    logger.warning("进程未在10秒内退出，强制终止")
                    self.current_process.kill()
                    self.current_process.wait()
                
                logger.info("推理进程已停止")
            except Exception as e:
                logger.error(f"停止推理进程时发生错误: {e}")
            
            self.current_process = None
            self.is_running = False


def main():
    """主函数"""
    print("=== 推理调控脚本启动 ===")
    
    controller = InferenceController()
    
    # 检查推理脚本是否存在
    if not os.path.exists(controller.inference_script):
        logger.error(f"推理脚本不存在: {controller.inference_script}")
        return
    
    # 配置数据集序列
    # 首先使用两次BELLE数据进行测试
    test_datasets = [
        "/path/to/data/data/datasets/BELLE_data.json",
        "/path/to/data/data/datasets/BELLE_data.json"
    ]
    
    # 正式的ACL数据集序列
    production_datasets = [
        "/path/to/data/data/datasets/ACL-2019-main.json",
        "/path/to/data/data/datasets/ACL-2020-main.json", 
    ]
    
    # 询问用户选择模式
    print("\n请选择运行模式:")
    print("1. 测试模式 (使用BELLE数据集运行2次)")
    print("2. 生产模式 (使用ACL数据集序列)")
    print("3. 自定义模式")
    
    try:
        choice = input("请输入选择 (1/2/3): ").strip()
        
        if choice == "1":
            logger.info("选择测试模式")
            controller.set_datasets(test_datasets)
        elif choice == "2":
            logger.info("选择生产模式")
            controller.set_datasets(production_datasets)
        elif choice == "3":
            logger.info("选择自定义模式")
            print("请输入数据集路径，每行一个，输入空行结束:")
            custom_datasets = []
            while True:
                dataset = input("数据集路径: ").strip()
                if not dataset:
                    break
                custom_datasets.append(dataset)
            
            if custom_datasets:
                controller.set_datasets(custom_datasets)
            else:
                logger.error("未输入任何数据集")
                return
        else:
            logger.error("无效选择")
            return
        
        # 开始批量推理
        controller.run_all_datasets()
        
    except KeyboardInterrupt:
        logger.info("用户中断程序")
        controller.stop()
    except Exception as e:
        logger.error(f"程序运行出错: {e}")
        controller.stop()
    
    print("\n=== 推理调控脚本结束 ===")


if __name__ == "__main__":
    main()
