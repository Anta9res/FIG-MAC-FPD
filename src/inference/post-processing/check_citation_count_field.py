#!/usr/bin/env python3
import os
# -*- coding: utf-8 -*-
"""
检查citation_count字段的数据情况
"""

import mysql.connector
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def get_database_connection():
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

def check_citation_count_data():
    """检查citation_count字段的数据情况"""
    conn = get_database_connection()
    cursor = conn.cursor(dictionary=True)
    
    try:
        # 检查citation_count字段的数据分布
        cursor.execute("""
            SELECT 
                COUNT(*) as total_records,
                COUNT(citation_count) as has_citation_count,
                COUNT(*) - COUNT(citation_count) as null_citation_count,
                MIN(citation_count) as min_citation,
                MAX(citation_count) as max_citation,
                AVG(citation_count) as avg_citation
            FROM papers
        """)
        stats = cursor.fetchone()
        
        logger.info("citation_count字段数据统计:")
        logger.info(f"  总记录数: {stats['total_records']}")
        logger.info(f"  有引用数的记录: {stats['has_citation_count']}")
        logger.info(f"  空值记录: {stats['null_citation_count']}")
        logger.info(f"  最小引用数: {stats['min_citation']}")
        logger.info(f"  最大引用数: {stats['max_citation']}")
        logger.info(f"  平均引用数: {stats['avg_citation']:.2f}" if stats['avg_citation'] else "  平均引用数: NULL")
        
        # 查看引用数分布
        cursor.execute("""
            SELECT 
                citation_count,
                COUNT(*) as count
            FROM papers 
            WHERE citation_count IS NOT NULL
            GROUP BY citation_count 
            ORDER BY citation_count DESC 
            LIMIT 10
        """)
        top_citations = cursor.fetchall()
        
        if top_citations:
            logger.info("\n引用数最高的前10个值:")
            for item in top_citations:
                logger.info(f"  引用数 {item['citation_count']}: {item['count']} 篇论文")
        
        # 查看有引用数的样本记录
        cursor.execute("""
            SELECT paper_id, title, citation_count 
            FROM papers 
            WHERE citation_count IS NOT NULL 
            ORDER BY citation_count DESC 
            LIMIT 5
        """)
        sample_with_citations = cursor.fetchall()
        
        if sample_with_citations:
            logger.info("\n引用数最高的5篇论文:")
            for paper in sample_with_citations:
                logger.info(f"  ID {paper['paper_id']}: {paper['citation_count']} 次引用")
                logger.info(f"    标题: {paper['title'][:100]}...")
        
        # 查看没有引用数的样本记录
        cursor.execute("""
            SELECT paper_id, title 
            FROM papers 
            WHERE citation_count IS NULL 
            LIMIT 5
        """)
        sample_without_citations = cursor.fetchall()
        
        if sample_without_citations:
            logger.info("\n没有引用数的论文样本:")
            for paper in sample_without_citations:
                logger.info(f"  ID {paper['paper_id']}: 引用数为NULL")
                logger.info(f"    标题: {paper['title'][:100]}...")
        
        return stats
        
    except mysql.connector.Error as err:
        logger.error(f"数据库操作失败: {err}")
        raise
    finally:
        cursor.close()
        conn.close()

def main():
    """主函数"""
    logger.info("开始检查citation_count字段数据...")
    
    try:
        stats = check_citation_count_data()
        
        logger.info("\n" + "="*60)
        logger.info("检查结果总结:")
        
        if stats['has_citation_count'] > 0:
            logger.info(f"✓ citation_count字段已存在且有数据")
            logger.info(f"  - 有数据的记录: {stats['has_citation_count']}/{stats['total_records']} ({stats['has_citation_count']/stats['total_records']*100:.1f}%)")
            logger.info(f"  - 需要补充的记录: {stats['null_citation_count']}")
        else:
            logger.info(f"! citation_count字段存在但所有值都为NULL")
            logger.info(f"  - 需要为所有 {stats['total_records']} 条记录获取引用数")
        
    except Exception as e:
        logger.error(f"检查过程中发生错误: {e}")
        raise

if __name__ == "__main__":
    main()
