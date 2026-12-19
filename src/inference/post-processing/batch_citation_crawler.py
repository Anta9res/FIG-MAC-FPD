#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量论文引用数爬取脚本
支持断点续传、进度保存、错误恢复等功能
"""

import argparse
import json
import os
import sys
from datetime import datetime
from citation_crawler import CitationCrawler
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('batch_citation_crawler.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class BatchCitationCrawler:
    """批量引用数爬取器"""
    
    def __init__(self, api_key: str = None, progress_file: str = "crawler_progress.json", retry_mode: bool = False):
        """
        初始化批量爬取器
        
        Args:
            api_key: Semantic Scholar API密钥
            progress_file: 进度保存文件
            retry_mode: 是否为重试模式（重新处理所有citation_count为NULL的论文）
        """
        self.crawler = CitationCrawler(api_key)
        self.progress_file = progress_file
        self.retry_mode = retry_mode
        self.progress = {
            'last_processed_id': 0,
            'total_processed': 0,
            'successful_matches': 0,
            'failed_matches': 0,
            'start_time': None,
            'last_update_time': None
        }
        
        # 加载之前的进度
        self.load_progress()
    
    def load_progress(self):
        """加载之前的处理进度"""
        if os.path.exists(self.progress_file):
            try:
                with open(self.progress_file, 'r', encoding='utf-8') as f:
                    saved_progress = json.load(f)
                    self.progress.update(saved_progress)
                logger.info(f"加载进度文件: {self.progress_file}")
                logger.info(f"上次处理到ID: {self.progress['last_processed_id']}")
                logger.info(f"已处理总数: {self.progress['total_processed']}")
            except Exception as e:
                logger.warning(f"无法加载进度文件: {e}")
        else:
            logger.info("未找到进度文件，将从头开始处理")
    
    def save_progress(self):
        """保存当前处理进度"""
        self.progress['last_update_time'] = datetime.now().isoformat()
        
        try:
            with open(self.progress_file, 'w', encoding='utf-8') as f:
                json.dump(self.progress, f, ensure_ascii=False, indent=2)
            logger.debug(f"进度已保存到: {self.progress_file}")
        except Exception as e:
            logger.error(f"保存进度失败: {e}")
    
    def get_papers_to_process(self):
        """获取需要处理的论文列表"""
        conn = self.crawler.get_database_connection()
        cursor = conn.cursor()
        
        try:
            if self.retry_mode:
                # 重试模式：获取所有citation_count为NULL的论文
                query = """
                    SELECT paper_id, title 
                    FROM papers 
                    WHERE citation_count IS NULL 
                    AND title IS NOT NULL 
                    AND title != ''
                    ORDER BY paper_id
                """
                cursor.execute(query)
                results = cursor.fetchall()
                logger.info(f"重试模式：找到 {len(results)} 篇citation_count为NULL的论文")
            else:
                # 正常模式：从上次停止的地方开始
                query = """
                    SELECT paper_id, title 
                    FROM papers 
                    WHERE citation_count IS NULL 
                    AND title IS NOT NULL 
                    AND title != ''
                    AND paper_id > %s
                    ORDER BY paper_id
                """
                cursor.execute(query, (self.progress['last_processed_id'],))
                results = cursor.fetchall()
                logger.info(f"正常模式：找到 {len(results)} 篇需要处理的论文（从ID {self.progress['last_processed_id']} 开始）")
            
            return results
            
        except Exception as err:
            logger.error(f"查询数据库失败: {err}")
            raise
        finally:
            cursor.close()
            conn.close()
    
    def process_batch(self, batch_size: int = 100, save_interval: int = 10):
        """
        批量处理论文
        
        Args:
            batch_size: 每批处理的数量
            save_interval: 每处理多少篇论文保存一次进度
        """
        if not self.progress['start_time']:
            self.progress['start_time'] = datetime.now().isoformat()
        
        logger.info("开始批量处理论文引用数...")
        
        # 测试连接
        if not self.crawler.test_api_connection():
            logger.error("API连接失败，程序退出")
            return False
        
        # 获取需要处理的论文
        papers = self.get_papers_to_process()
        
        if not papers:
            logger.info("没有需要处理的论文")
            return True
        
        total_papers = len(papers)
        logger.info(f"准备处理 {total_papers} 篇论文")
        
        # 分批处理
        for i, (paper_id, title) in enumerate(papers, 1):
            try:
                logger.info(f"处理进度: {i}/{total_papers} ({i/total_papers*100:.1f}%) - ID: {paper_id}")
                logger.info(f"论文标题: {title[:100]}...")
                
                # 搜索引用数
                citation_count = self.crawler.search_paper_citation_count(title)
                
                if citation_count is not None:
                    # 更新数据库
                    if self.crawler.update_citation_count(paper_id, citation_count):
                        self.progress['successful_matches'] += 1
                        logger.info(f"✓ 成功更新: 引用数 {citation_count}")
                    else:
                        logger.error(f"✗ 数据库更新失败")
                        self.progress['failed_matches'] += 1
                else:
                    self.progress['failed_matches'] += 1
                    logger.warning(f"✗ 未找到匹配的论文")
                
                # 更新进度
                self.progress['total_processed'] += 1
                self.progress['last_processed_id'] = paper_id
                
                # 定期保存进度
                if i % save_interval == 0:
                    self.save_progress()
                    logger.info(f"已处理 {i} 篇论文，进度已保存")
                
                # 每批暂停
                if i % batch_size == 0:
                    logger.info(f"已完成一批 ({batch_size} 篇)，暂停5秒...")
                    import time
                    time.sleep(5)
                    
            except KeyboardInterrupt:
                logger.info("收到中断信号，保存进度并退出...")
                self.save_progress()
                return False
            except Exception as e:
                logger.error(f"处理论文时出错: {e}")
                self.progress['failed_matches'] += 1
                self.progress['last_processed_id'] = paper_id
                continue
        
        # 最终保存进度
        self.save_progress()
        
        # 生成最终报告
        self.generate_final_report()
        
        return True
    
    def generate_final_report(self):
        """生成最终处理报告"""
        end_time = datetime.now()
        
        if self.progress['start_time']:
            start_time = datetime.fromisoformat(self.progress['start_time'])
            duration = end_time - start_time
        else:
            duration = None
        
        report = {
            'completion_time': end_time.isoformat(),
            'start_time': self.progress['start_time'],
            'duration_seconds': duration.total_seconds() if duration else None,
            'total_processed': self.progress['total_processed'],
            'successful_matches': self.progress['successful_matches'],
            'failed_matches': self.progress['failed_matches'],
            'success_rate': self.progress['successful_matches'] / self.progress['total_processed'] * 100 if self.progress['total_processed'] > 0 else 0,
            'last_processed_id': self.progress['last_processed_id']
        }
        
        # 保存最终报告
        report_file = f'final_citation_report_{end_time.strftime("%Y%m%d_%H%M%S")}.json'
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        logger.info("=" * 80)
        logger.info("批量处理完成！最终统计:")
        logger.info(f"  总处理数: {report['total_processed']}")
        logger.info(f"  成功匹配: {report['successful_matches']}")
        logger.info(f"  失败匹配: {report['failed_matches']}")
        logger.info(f"  成功率: {report['success_rate']:.1f}%")
        logger.info(f"  最后处理ID: {report['last_processed_id']}")
        if duration:
            logger.info(f"  总处理时长: {duration}")
        logger.info(f"  最终报告: {report_file}")
        logger.info("=" * 80)
    
    def reset_progress(self):
        """重置进度（重新开始）"""
        self.progress = {
            'last_processed_id': 0,
            'total_processed': 0,
            'successful_matches': 0,
            'failed_matches': 0,
            'start_time': None,
            'last_update_time': None
        }
        
        if os.path.exists(self.progress_file):
            os.remove(self.progress_file)
        
        logger.info("进度已重置，将从头开始处理")
    
    def show_status(self):
        """显示当前状态"""
        logger.info("当前处理状态:")
        logger.info(f"  上次处理ID: {self.progress['last_processed_id']}")
        logger.info(f"  已处理总数: {self.progress['total_processed']}")
        logger.info(f"  成功匹配: {self.progress['successful_matches']}")
        logger.info(f"  失败匹配: {self.progress['failed_matches']}")
        if self.progress['total_processed'] > 0:
            success_rate = self.progress['successful_matches'] / self.progress['total_processed'] * 100
            logger.info(f"  成功率: {success_rate:.1f}%")
        logger.info(f"  开始时间: {self.progress['start_time']}")
        logger.info(f"  最后更新: {self.progress['last_update_time']}")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='批量论文引用数爬取器')
    parser.add_argument('--api-key', help='Semantic Scholar API密钥')
    parser.add_argument('--batch-size', type=int, default=100, help='批处理大小 (默认: 100)')
    parser.add_argument('--save-interval', type=int, default=10, help='保存进度间隔 (默认: 10)')
    parser.add_argument('--reset', action='store_true', help='重置进度，从头开始')
    parser.add_argument('--status', action='store_true', help='显示当前状态')
    parser.add_argument('--progress-file', default='crawler_progress.json', help='进度文件路径')
    parser.add_argument('--retry-mode', action='store_true', help='重试模式：重新处理所有citation_count为NULL的论文')
    
    args = parser.parse_args()
    
    # 创建批量爬取器
    batch_crawler = BatchCitationCrawler(
        api_key=args.api_key,
        progress_file=args.progress_file,
        retry_mode=args.retry_mode
    )
    
    if args.status:
        # 显示状态
        batch_crawler.show_status()
        return
    
    if args.reset:
        # 重置进度
        batch_crawler.reset_progress()
    
    # 开始批量处理
    logger.info("启动批量论文引用数爬取器...")
    logger.info(f"运行模式: {'重试模式' if args.retry_mode else '正常模式'}")
    if args.retry_mode:
        logger.info("重试模式：将重新处理所有citation_count为NULL的论文")
    logger.info(f"批处理大小: {args.batch_size}")
    logger.info(f"保存间隔: {args.save_interval}")
    
    try:
        success = batch_crawler.process_batch(
            batch_size=args.batch_size,
            save_interval=args.save_interval
        )
        
        if success:
            logger.info("批量处理成功完成")
        else:
            logger.warning("批量处理被中断")
            
    except Exception as e:
        logger.error(f"批量处理过程中发生错误: {e}")
        batch_crawler.save_progress()
        sys.exit(1)

if __name__ == "__main__":
    main()
