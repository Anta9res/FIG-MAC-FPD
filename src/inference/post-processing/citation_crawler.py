#!/usr/bin/env python3
import os
# -*- coding: utf-8 -*-
"""
论文引用数爬取主脚本
用于从数据库获取论文信息，通过Semantic Scholar API获取引用数，并更新数据库
"""

import mysql.connector
import logging
import time
import json
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import requests
import re
from urllib.parse import quote

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('citation_crawler.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class CitationCrawler:
    """论文引用数爬取器"""
    
    def __init__(self, api_key: Optional[str] = None):
        """
        初始化爬取器
        
        Args:
            api_key: Semantic Scholar API密钥（可选）
        """
        self.api_key = api_key
        self.base_url = "https://api.semanticscholar.org/graph/v1"
        self.rate_limit_delay = 1.1  # 1.1秒间隔以避免超过1req/s
        self.last_request_time = 0
        
        # 设置请求头
        self.headers = {
            'User-Agent': 'Citation-Crawler/1.0 (Academic Research)',
            'Accept': 'application/json'
        }
        
        if self.api_key:
            self.headers['x-api-key'] = self.api_key
            logger.info("使用API密钥进行认证")
        else:
            logger.warning("未提供API密钥，将使用公共速率限制")
        
        # 统计信息
        self.stats = {
            'total_processed': 0,
            'successful_matches': 0,
            'failed_matches': 0,
            'database_updates': 0,
            'start_time': None,
            'end_time': None
        }
    
    def get_database_connection(self):
        """创建并返回MySQL数据库连接"""
        try:
            connection = mysql.connector.connect(
                host="localhost",
                user="root",
                password=os.getenv("MYSQL_PASSWORD", "<YOUR_MYSQL_PASSWORD>"),
                database="academic_papers_db",
                port=3413,
                use_pure=True
            )
            logger.info("数据库连接成功")
            return connection
        except mysql.connector.Error as err:
            logger.error(f"数据库连接失败: {err}")
            raise
    
    def _wait_for_rate_limit(self):
        """等待以遵守速率限制"""
        current_time = time.time()
        time_since_last_request = current_time - self.last_request_time
        
        if time_since_last_request < self.rate_limit_delay:
            sleep_time = self.rate_limit_delay - time_since_last_request
            time.sleep(sleep_time)
        
        self.last_request_time = time.time()
    
    def _make_api_request(self, endpoint: str, params: Dict = None, max_retries: int = 3) -> Optional[Dict]:
        """
        发送API请求
        
        Args:
            endpoint: API端点
            params: 查询参数
            max_retries: 最大重试次数
            
        Returns:
            API响应数据或None
        """
        url = f"{self.base_url}/{endpoint}"
        
        for attempt in range(max_retries):
            try:
                self._wait_for_rate_limit()
                
                response = requests.get(url, headers=self.headers, params=params, timeout=30)
                
                if response.status_code == 200:
                    return response.json()
                elif response.status_code == 429:
                    # 速率限制，增加等待时间
                    wait_time = (attempt + 1) * 3
                    logger.warning(f"触发速率限制，等待 {wait_time} 秒后重试")
                    time.sleep(wait_time)
                    continue
                elif response.status_code == 404:
                    logger.debug(f"未找到资源: {url}")
                    return None
                else:
                    logger.error(f"请求失败，状态码: {response.status_code}")
                    return None
                    
            except requests.exceptions.RequestException as e:
                logger.error(f"请求异常 (尝试 {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    time.sleep((attempt + 1) * 2)
                    continue
                else:
                    return None
        
        return None
    
    def search_paper_citation_count(self, title: str) -> Optional[int]:
        """
        搜索论文并获取引用数
        
        Args:
            title: 论文标题
            
        Returns:
            引用数或None
        """
        if not title or not title.strip():
            return None
        
        # 清理标题
        cleaned_title = self._clean_title(title)
        
        # 使用精确搜索
        query = f'"{cleaned_title}"'
        
        params = {
            'query': query,
            'fields': 'paperId,title,citationCount',
            'limit': 5
        }
        
        response = self._make_api_request('paper/search/bulk', params)
        
        if not response or 'data' not in response:
            return None
        
        papers = response['data']
        
        if not papers:
            return None
        
        # 寻找最佳匹配
        best_match = self._find_best_title_match(title, papers)
        
        if best_match and 'citationCount' in best_match:
            citation_count = best_match['citationCount']
            logger.debug(f"找到匹配: {title[:50]}... -> 引用数: {citation_count}")
            return citation_count
        
        return None
    
    def _clean_title(self, title: str) -> str:
        """清理论文标题"""
        # 移除多余的空白字符
        title = re.sub(r'\s+', ' ', title.strip())
        
        # 移除可能影响搜索的特殊字符
        title = re.sub(r'["\']', '', title)
        
        # 移除HTML标签
        title = re.sub(r'<[^>]+>', '', title)
        
        return title
    
    def _find_best_title_match(self, target_title: str, candidates: List[Dict]) -> Optional[Dict]:
        """从候选论文中找到最佳标题匹配"""
        target_title_lower = target_title.lower().strip()
        
        # 首先尝试精确匹配
        for paper in candidates:
            paper_title = paper.get('title', '').lower().strip()
            if paper_title == target_title_lower:
                return paper
        
        # 然后尝试高相似度匹配
        best_match = None
        best_similarity = 0.0
        
        for paper in candidates:
            paper_title = paper.get('title', '').lower().strip()
            similarity = self._calculate_title_similarity(target_title_lower, paper_title)
            
            if similarity > best_similarity and similarity > 0.8:  # 80%相似度阈值
                best_similarity = similarity
                best_match = paper
        
        return best_match
    
    def _calculate_title_similarity(self, title1: str, title2: str) -> float:
        """计算两个标题的相似度"""
        words1 = set(title1.lower().split())
        words2 = set(title2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union)
    
    def get_papers_without_citations(self, limit: Optional[int] = None) -> List[Tuple[int, str]]:
        """
        获取没有引用数的论文列表
        
        Args:
            limit: 限制数量
            
        Returns:
            (paper_id, title)元组列表
        """
        conn = self.get_database_connection()
        cursor = conn.cursor()
        
        try:
            query = """
                SELECT paper_id, title 
                FROM papers 
                WHERE citation_count IS NULL 
                AND title IS NOT NULL 
                AND title != ''
                ORDER BY paper_id
            """
            
            if limit:
                query += f" LIMIT {limit}"
            
            cursor.execute(query)
            results = cursor.fetchall()
            
            logger.info(f"找到 {len(results)} 篇需要获取引用数的论文")
            return results
            
        except mysql.connector.Error as err:
            logger.error(f"查询数据库失败: {err}")
            raise
        finally:
            cursor.close()
            conn.close()
    
    def update_citation_count(self, paper_id: int, citation_count: int) -> bool:
        """
        更新论文的引用数
        
        Args:
            paper_id: 论文ID
            citation_count: 引用数
            
        Returns:
            更新是否成功
        """
        conn = self.get_database_connection()
        cursor = conn.cursor()
        
        try:
            query = """
                UPDATE papers 
                SET citation_count = %s 
                WHERE paper_id = %s
            """
            
            cursor.execute(query, (citation_count, paper_id))
            conn.commit()
            
            if cursor.rowcount > 0:
                logger.debug(f"更新成功: paper_id={paper_id}, citation_count={citation_count}")
                return True
            else:
                logger.warning(f"更新失败: paper_id={paper_id}")
                return False
                
        except mysql.connector.Error as err:
            logger.error(f"更新数据库失败: {err}")
            return False
        finally:
            cursor.close()
            conn.close()
    
    def process_papers(self, limit: Optional[int] = None, start_from: int = 0) -> Dict:
        """
        处理论文，获取引用数并更新数据库
        
        Args:
            limit: 处理数量限制
            start_from: 从第几条记录开始处理
            
        Returns:
            处理结果统计
        """
        self.stats['start_time'] = datetime.now()
        
        logger.info("开始处理论文引用数...")
        
        # 获取需要处理的论文
        papers = self.get_papers_without_citations(limit)
        
        if start_from > 0:
            papers = papers[start_from:]
            logger.info(f"从第 {start_from + 1} 条记录开始处理")
        
        total_papers = len(papers)
        
        if total_papers == 0:
            logger.info("没有需要处理的论文")
            return self.stats
        
        logger.info(f"准备处理 {total_papers} 篇论文")
        
        # 处理每篇论文
        for i, (paper_id, title) in enumerate(papers, 1):
            self.stats['total_processed'] += 1
            
            logger.info(f"处理进度: {i}/{total_papers} ({i/total_papers*100:.1f}%) - ID: {paper_id}")
            logger.info(f"论文标题: {title[:100]}...")
            
            try:
                # 搜索引用数
                citation_count = self.search_paper_citation_count(title)
                
                if citation_count is not None:
                    # 更新数据库
                    if self.update_citation_count(paper_id, citation_count):
                        self.stats['successful_matches'] += 1
                        self.stats['database_updates'] += 1
                        logger.info(f"✓ 成功更新: 引用数 {citation_count}")
                    else:
                        logger.error(f"✗ 数据库更新失败")
                else:
                    self.stats['failed_matches'] += 1
                    logger.warning(f"✗ 未找到匹配的论文")
                
                # 每处理10篇论文暂停一下
                if i % 10 == 0:
                    logger.info(f"已处理 {i} 篇论文，暂停2秒...")
                    time.sleep(2)
                    
            except Exception as e:
                logger.error(f"处理论文时出错: {e}")
                self.stats['failed_matches'] += 1
                continue
        
        self.stats['end_time'] = datetime.now()
        
        # 生成处理报告
        self._generate_report()
        
        return self.stats
    
    def _generate_report(self):
        """生成处理报告"""
        duration = self.stats['end_time'] - self.stats['start_time']
        
        report = {
            'timestamp': self.stats['end_time'].isoformat(),
            'duration_seconds': duration.total_seconds(),
            'statistics': self.stats
        }
        
        # 保存报告
        with open(f'citation_crawler_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json', 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)
        
        logger.info("=" * 60)
        logger.info("处理完成！统计信息:")
        logger.info(f"  总处理数: {self.stats['total_processed']}")
        logger.info(f"  成功匹配: {self.stats['successful_matches']}")
        logger.info(f"  失败匹配: {self.stats['failed_matches']}")
        logger.info(f"  数据库更新: {self.stats['database_updates']}")
        logger.info(f"  处理时长: {duration}")
        logger.info(f"  成功率: {self.stats['successful_matches']/self.stats['total_processed']*100:.1f}%")
        logger.info("=" * 60)
    
    def test_api_connection(self) -> bool:
        """测试API连接"""
        logger.info("测试Semantic Scholar API连接...")
        
        params = {
            'query': 'machine learning',
            'fields': 'paperId,title,citationCount',
            'limit': 1
        }
        
        response = self._make_api_request('paper/search/bulk', params)
        
        if response and 'data' in response:
            logger.info("✓ API连接测试成功")
            return True
        else:
            logger.error("✗ API连接测试失败")
            return False

def main():
    """主函数"""
    logger.info("启动论文引用数爬取器...")
    
    # 创建爬取器（不使用API密钥）
    crawler = CitationCrawler()
    
    # 测试API连接
    if not crawler.test_api_connection():
        logger.error("无法连接到Semantic Scholar API，程序退出")
        return
    
    # 测试数据库连接
    try:
        conn = crawler.get_database_connection()
        conn.close()
        logger.info("✓ 数据库连接测试成功")
    except Exception as e:
        logger.error(f"✗ 数据库连接测试失败: {e}")
        return
    
    # 开始处理（先处理少量数据进行测试）
    logger.info("开始小规模测试处理...")
    crawler.process_papers(limit=5)  # 先处理5篇论文进行测试

if __name__ == "__main__":
    main()
