#!/usr/bin/env python3
import os
# -*- coding: utf-8 -*-
"""
增强版论文引用数爬取器
支持DOI直接查询和增强的标题搜索策略
"""

import mysql.connector
import logging
import time
import json
import re
import html
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import requests
from urllib.parse import quote

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('enhanced_citation_crawler.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class EnhancedCitationCrawler:
    """增强版论文引用数爬取器"""
    
    def __init__(self, api_key: Optional[str] = None):
        """
        初始化增强爬取器
        
        Args:
            api_key: Semantic Scholar API密钥（可选）
        """
        self.api_key = api_key
        self.base_url = "https://api.semanticscholar.org/graph/v1"
        self.rate_limit_delay = 1.1  # 1.1秒间隔
        self.last_request_time = 0
        
        # 设置请求头
        self.headers = {
            'User-Agent': 'Enhanced-Citation-Crawler/2.0 (Academic Research)',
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
            'doi_queries': 0,
            'doi_successes': 0,
            'semantic_scholar_doi_successes': 0,
            'crossref_doi_successes': 0,
            'openalex_doi_successes': 0,
            'title_queries': 0,
            'title_successes': 0,
            'total_failures': 0,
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
        """发送API请求"""
        url = f"{self.base_url}/{endpoint}"
        
        for attempt in range(max_retries):
            try:
                self._wait_for_rate_limit()
                
                response = requests.get(url, headers=self.headers, params=params, timeout=30)
                
                if response.status_code == 200:
                    return response.json()
                elif response.status_code == 429:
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
    
    def search_by_doi(self, doi: str) -> Optional[int]:
        """
        通过DOI直接查询论文引用数（多数据源）
        
        Args:
            doi: DOI标识符
            
        Returns:
            引用数或None
        """
        if not doi or not doi.strip():
            return None
        
        # 清理DOI
        cleaned_doi = doi.strip()
        logger.debug(f"通过DOI查询: {cleaned_doi}")
        self.stats['doi_queries'] += 1
        
        # 方法1: Semantic Scholar DOI查询
        citation_count = self._search_semantic_scholar_doi(cleaned_doi)
        if citation_count is not None:
            return citation_count
        
        # 方法2: CrossRef API查询
        citation_count = self._search_crossref_doi(cleaned_doi)
        if citation_count is not None:
            return citation_count
        
        # 方法3: OpenAlex API查询
        citation_count = self._search_openalex_doi(cleaned_doi)
        if citation_count is not None:
            return citation_count
        
        logger.debug(f"所有DOI查询方法均失败: {cleaned_doi}")
        return None
    
    def _search_semantic_scholar_doi(self, doi: str) -> Optional[int]:
        """Semantic Scholar DOI查询"""
        params = {
            'fields': 'paperId,title,citationCount,doi'
        }
        
        response = self._make_api_request(f'paper/DOI:{doi}', params)
        
        if response and 'citationCount' in response:
            citation_count = response['citationCount']
            self.stats['doi_successes'] += 1
            self.stats['semantic_scholar_doi_successes'] += 1
            logger.info(f"✓ Semantic Scholar DOI查询成功: {doi} -> 引用数: {citation_count}")
            return citation_count
        
        return None
    
    def _search_crossref_doi(self, doi: str) -> Optional[int]:
        """CrossRef API查询"""
        try:
            # CrossRef API不直接提供引用数，但可以验证DOI有效性
            # 这里我们主要用于验证DOI，然后可能通过其他方式获取引用数
            crossref_url = f"https://api.crossref.org/works/{doi}"
            
            headers = {
                'User-Agent': 'Enhanced-Citation-Crawler/2.0 (Academic Research)',
                'Accept': 'application/json'
            }
            
            self._wait_for_rate_limit()
            response = requests.get(crossref_url, headers=headers, timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                if 'message' in data:
                    # CrossRef验证DOI有效，但不直接提供引用数
                    # 可以获取标题等信息用于后续搜索
                    title = data['message'].get('title', [])
                    if title:
                        paper_title = title[0]
                        logger.debug(f"CrossRef验证DOI有效，标题: {paper_title[:50]}...")
                        # 使用验证的标题进行Semantic Scholar搜索
                        return self._search_by_crossref_title(paper_title)
            
            return None
            
        except Exception as e:
            logger.debug(f"CrossRef查询失败: {e}")
            return None
    
    def _search_openalex_doi(self, doi: str) -> Optional[int]:
        """OpenAlex API查询"""
        try:
            # OpenAlex API支持DOI查询并提供引用数
            openalex_url = f"https://api.openalex.org/works/doi:{doi}"
            
            headers = {
                'User-Agent': 'Enhanced-Citation-Crawler/2.0 (Academic Research)',
                'Accept': 'application/json'
            }
            
            self._wait_for_rate_limit()
            response = requests.get(openalex_url, headers=headers, timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                citation_count = data.get('cited_by_count')
                
                if citation_count is not None:
                    self.stats['doi_successes'] += 1
                    self.stats['openalex_doi_successes'] += 1
                    logger.info(f"✓ OpenAlex DOI查询成功: {doi} -> 引用数: {citation_count}")
                    return citation_count
            
            return None
            
        except Exception as e:
            logger.debug(f"OpenAlex查询失败: {e}")
            return None
    
    def _search_by_crossref_title(self, title: str) -> Optional[int]:
        """使用CrossRef验证的标题进行Semantic Scholar搜索"""
        try:
            cleaned_title = self._clean_title_enhanced(title)
            query = f'"{cleaned_title}"'
            
            params = {
                'query': query,
                'fields': 'paperId,title,citationCount',
                'limit': 3
            }
            
            response = self._make_api_request('paper/search/bulk', params)
            
            if response and 'data' in response:
                best_match = self._find_best_title_match(title, response['data'], threshold=0.9)
                if best_match and 'citationCount' in best_match:
                    citation_count = best_match['citationCount']
                    self.stats['doi_successes'] += 1
                    self.stats['crossref_doi_successes'] += 1
                    logger.info(f"✓ CrossRef+Semantic Scholar组合查询成功: 引用数: {citation_count}")
                    return citation_count
            
            return None
            
        except Exception as e:
            logger.debug(f"CrossRef标题搜索失败: {e}")
            return None
    
    def enhanced_title_search(self, title: str) -> Optional[int]:
        """
        增强的标题搜索策略
        
        Args:
            title: 论文标题
            
        Returns:
            引用数或None
        """
        if not title or not title.strip():
            return None
        
        self.stats['title_queries'] += 1
        
        # 多种搜索策略（移除高风险的截断搜索）
        search_strategies = [
            self._search_exact_title,
            self._search_case_insensitive,
            self._search_cleaned_title,
            self._search_keywords_only
        ]
        
        for i, strategy in enumerate(search_strategies, 1):
            logger.debug(f"尝试搜索策略 {i}: {strategy.__name__}")
            
            try:
                citation_count = strategy(title)
                if citation_count is not None:
                    self.stats['title_successes'] += 1
                    logger.info(f"✓ 标题搜索成功 (策略{i}): {title[:50]}... -> 引用数: {citation_count}")
                    return citation_count
            except Exception as e:
                logger.debug(f"搜索策略 {i} 失败: {e}")
                continue
        
        logger.debug(f"所有标题搜索策略均失败: {title[:50]}...")
        return None
    
    def _search_exact_title(self, title: str) -> Optional[int]:
        """精确标题搜索"""
        cleaned_title = self._clean_title_basic(title)
        query = f'"{cleaned_title}"'
        
        params = {
            'query': query,
            'fields': 'paperId,title,citationCount',
            'limit': 5
        }
        
        response = self._make_api_request('paper/search/bulk', params)
        
        if response and 'data' in response:
            best_match = self._find_best_title_match(title, response['data'], threshold=0.9)
            if best_match and 'citationCount' in best_match:
                return best_match['citationCount']
        
        return None
    
    def _search_case_insensitive(self, title: str) -> Optional[int]:
        """不区分大小写搜索"""
        cleaned_title = self._clean_title_basic(title).lower()
        query = f'"{cleaned_title}"'
        
        params = {
            'query': query,
            'fields': 'paperId,title,citationCount',
            'limit': 5
        }
        
        response = self._make_api_request('paper/search/bulk', params)
        
        if response and 'data' in response:
            best_match = self._find_best_title_match(title, response['data'], threshold=0.85)
            if best_match and 'citationCount' in best_match:
                return best_match['citationCount']
        
        return None
    
    def _search_cleaned_title(self, title: str) -> Optional[int]:
        """深度清洗后搜索"""
        cleaned_title = self._clean_title_enhanced(title)
        query = f'"{cleaned_title}"'
        
        params = {
            'query': query,
            'fields': 'paperId,title,citationCount',
            'limit': 5
        }
        
        response = self._make_api_request('paper/search/bulk', params)
        
        if response and 'data' in response:
            best_match = self._find_best_title_match(title, response['data'], threshold=0.8)
            if best_match and 'citationCount' in best_match:
                return best_match['citationCount']
        
        return None
    
    def _search_keywords_only(self, title: str) -> Optional[int]:
        """关键词搜索（不带引号）"""
        cleaned_title = self._clean_title_enhanced(title)
        
        # 移除常见停用词
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        words = [word for word in cleaned_title.lower().split() if word not in stop_words and len(word) > 2]
        
        if len(words) < 3:
            return None
        
        # 取前8个关键词
        query = ' '.join(words[:8])  # 取前8个关键词
        
        params = {
            'query': query,
            'fields': 'paperId,title,citationCount',
            'limit': 10
        }
        
        response = self._make_api_request('paper/search/bulk', params)
        
        if response and 'data' in response:
            best_match = self._find_best_title_match(title, response['data'], threshold=0.75)  # 提高阈值到75%
            if best_match and 'citationCount' in best_match:
                return best_match['citationCount']
        
        return None
    
    def _clean_title_basic(self, title: str) -> str:
        """基础标题清洗"""
        if not title:
            return ""
        
        # 移除多余空白
        title = re.sub(r'\s+', ' ', title.strip())
        
        # 移除引号
        title = re.sub(r'["\']', '', title)
        
        return title
    
    def _clean_title_enhanced(self, title: str) -> str:
        """增强标题清洗"""
        if not title:
            return ""
        
        # HTML实体解码
        title = html.unescape(title)
        
        # 移除HTML标签
        title = re.sub(r'<[^>]+>', '', title)
        
        # 标准化Unicode字符
        title = title.encode('ascii', 'ignore').decode('ascii')
        
        # 移除多余的标点符号
        title = re.sub(r'[^\w\s\-\(\)\[\]:]', ' ', title)
        
        # 标准化空白字符
        title = re.sub(r'\s+', ' ', title.strip())
        
        return title
    
    def _find_best_title_match(self, target_title: str, candidates: List[Dict], threshold: float = 0.8) -> Optional[Dict]:
        """从候选论文中找到最佳标题匹配"""
        if not candidates:
            return None
        
        target_lower = self._clean_title_enhanced(target_title).lower()
        
        best_match = None
        best_similarity = 0.0
        
        for paper in candidates:
            paper_title = paper.get('title', '').lower()
            paper_title_clean = self._clean_title_enhanced(paper_title)
            
            # 精确匹配
            if target_lower == paper_title_clean.lower():
                return paper
            
            # 相似度匹配
            similarity = self._calculate_title_similarity(target_lower, paper_title_clean.lower())
            
            if similarity > best_similarity and similarity >= threshold:
                best_similarity = similarity
                best_match = paper
        
        return best_match
    
    def _calculate_title_similarity(self, title1: str, title2: str) -> float:
        """计算标题相似度"""
        words1 = set(title1.lower().split())
        words2 = set(title2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union)
    
    def get_citation_count(self, paper_id: int, title: str, doi: str = None) -> Optional[int]:
        """
        获取论文引用数（优先使用DOI，后备使用标题搜索）
        
        Args:
            paper_id: 论文ID
            title: 论文标题
            doi: DOI（可选）
            
        Returns:
            引用数或None
        """
        self.stats['total_processed'] += 1
        
        # 优先级3: DOI直接查询
        if doi and doi.strip():
            logger.info(f"尝试DOI查询: ID={paper_id}, DOI={doi}")
            citation_count = self.search_by_doi(doi)
            if citation_count is not None:
                return citation_count
        
        # 优先级1: 增强标题搜索
        logger.info(f"尝试标题搜索: ID={paper_id}, 标题={title[:50]}...")
        citation_count = self.enhanced_title_search(title)
        if citation_count is not None:
            return citation_count
        
        # 所有方法都失败
        self.stats['total_failures'] += 1
        logger.warning(f"✗ 所有查询方法均失败: ID={paper_id}")
        return None
    
    def update_citation_count(self, paper_id: int, citation_count: int) -> bool:
        """更新论文的引用数"""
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
                self.stats['database_updates'] += 1
                return True
            else:
                return False
                
        except mysql.connector.Error as err:
            logger.error(f"更新数据库失败: {err}")
            return False
        finally:
            cursor.close()
            conn.close()
    
    def get_null_papers(self, limit: Optional[int] = None) -> List[Tuple[int, str, str]]:
        """获取citation_count为NULL的论文列表"""
        conn = self.get_database_connection()
        cursor = conn.cursor()
        
        try:
            query = """
                SELECT paper_id, title, doi
                FROM papers 
                WHERE citation_count IS NULL 
                AND title IS NOT NULL 
                AND title != ''
                ORDER BY 
                    CASE WHEN doi IS NOT NULL AND doi != '' THEN 0 ELSE 1 END,
                    paper_id
            """
            
            if limit:
                query += f" LIMIT {limit}"
            
            cursor.execute(query)
            results = cursor.fetchall()
            
            logger.info(f"找到 {len(results)} 篇需要处理的论文")
            return results
            
        except mysql.connector.Error as err:
            logger.error(f"查询数据库失败: {err}")
            raise
        finally:
            cursor.close()
            conn.close()
    
    def process_papers(self, limit: Optional[int] = None) -> Dict:
        """处理论文，获取引用数并更新数据库"""
        self.stats['start_time'] = datetime.now()
        
        logger.info("开始增强版论文引用数处理...")
        
        # 获取需要处理的论文
        papers = self.get_null_papers(limit)
        
        if not papers:
            logger.info("没有需要处理的论文")
            return self.stats
        
        total_papers = len(papers)
        logger.info(f"准备处理 {total_papers} 篇论文")
        
        # 处理每篇论文
        for i, (paper_id, title, doi) in enumerate(papers, 1):
            logger.info(f"处理进度: {i}/{total_papers} ({i/total_papers*100:.1f}%) - ID: {paper_id}")
            
            try:
                # 获取引用数
                citation_count = self.get_citation_count(paper_id, title, doi)
                
                if citation_count is not None:
                    # 更新数据库
                    if self.update_citation_count(paper_id, citation_count):
                        logger.info(f"✓ 成功更新: ID={paper_id}, 引用数={citation_count}")
                    else:
                        logger.error(f"✗ 数据库更新失败: ID={paper_id}")
                
                # 每处理10篇论文暂停一下
                if i % 10 == 0:
                    logger.info(f"已处理 {i} 篇论文，暂停2秒...")
                    time.sleep(2)
                    
            except Exception as e:
                logger.error(f"处理论文时出错: ID={paper_id}, 错误={e}")
                continue
        
        self.stats['end_time'] = datetime.now()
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
        with open(f'enhanced_crawler_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json', 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)
        
        logger.info("=" * 80)
        logger.info("增强版处理完成！统计信息:")
        logger.info(f"  总处理数: {self.stats['total_processed']}")
        logger.info(f"  DOI查询次数: {self.stats['doi_queries']}")
        logger.info(f"  DOI成功次数: {self.stats['doi_successes']}")
        logger.info(f"    - Semantic Scholar DOI: {self.stats['semantic_scholar_doi_successes']}")
        logger.info(f"    - CrossRef DOI: {self.stats['crossref_doi_successes']}")
        logger.info(f"    - OpenAlex DOI: {self.stats['openalex_doi_successes']}")
        logger.info(f"  标题查询次数: {self.stats['title_queries']}")
        logger.info(f"  标题成功次数: {self.stats['title_successes']}")
        logger.info(f"  总成功次数: {self.stats['doi_successes'] + self.stats['title_successes']}")
        logger.info(f"  总失败次数: {self.stats['total_failures']}")
        logger.info(f"  数据库更新: {self.stats['database_updates']}")
        logger.info(f"  处理时长: {duration}")
        
        if self.stats['total_processed'] > 0:
            success_rate = (self.stats['doi_successes'] + self.stats['title_successes']) / self.stats['total_processed'] * 100
            logger.info(f"  总成功率: {success_rate:.1f}%")
            
            if self.stats['doi_queries'] > 0:
                doi_success_rate = self.stats['doi_successes'] / self.stats['doi_queries'] * 100
                logger.info(f"  DOI查询成功率: {doi_success_rate:.1f}%")
                
                # 各数据源成功率
                if self.stats['semantic_scholar_doi_successes'] > 0:
                    ss_rate = self.stats['semantic_scholar_doi_successes'] / self.stats['doi_queries'] * 100
                    logger.info(f"    - Semantic Scholar成功率: {ss_rate:.1f}%")
                if self.stats['crossref_doi_successes'] > 0:
                    cr_rate = self.stats['crossref_doi_successes'] / self.stats['doi_queries'] * 100
                    logger.info(f"    - CrossRef成功率: {cr_rate:.1f}%")
                if self.stats['openalex_doi_successes'] > 0:
                    oa_rate = self.stats['openalex_doi_successes'] / self.stats['doi_queries'] * 100
                    logger.info(f"    - OpenAlex成功率: {oa_rate:.1f}%")
            
            if self.stats['title_queries'] > 0:
                title_success_rate = self.stats['title_successes'] / self.stats['title_queries'] * 100
                logger.info(f"  标题查询成功率: {title_success_rate:.1f}%")
        
        logger.info("=" * 80)

def main():
    """主函数"""
    logger.info("启动增强版论文引用数爬取器...")
    
    # 创建增强爬取器
    crawler = EnhancedCitationCrawler()
    
    # 开始处理所有NULL论文（应用增强多数据源方案）
    logger.info("开始处理所有NULL论文（增强版多数据源）...")
    crawler.process_papers()  # 处理所有NULL论文

if __name__ == "__main__":
    main()
