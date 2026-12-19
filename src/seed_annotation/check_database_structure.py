#!/usr/bin/env python3
import os
# -*- coding: utf-8 -*-
"""
数据库结构检查脚本
用于检查数据库表结构，确定可用字段
"""

import mysql.connector
import logging

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def check_database_structure():
    """检查数据库表结构"""
    try:
        connection = mysql.connector.connect(
            host="localhost",
            user="root", 
            password=os.getenv("MYSQL_PASSWORD", "<YOUR_MYSQL_PASSWORD>"),
            database="academic_papers_db",
            port=3413,
            use_pure=True
        )
        cursor = connection.cursor()
        
        # 检查papers表结构
        print("=== papers表结构 ===")
        cursor.execute("DESCRIBE papers")
        papers_columns = cursor.fetchall()
        for col in papers_columns:
            print(f"{col[0]} ({col[1]})")
        
        # 检查authors表结构
        print("\n=== authors表结构 ===")
        cursor.execute("DESCRIBE authors")
        authors_columns = cursor.fetchall()
        for col in authors_columns:
            print(f"{col[0]} ({col[1]})")
        
        # 测试查询一条数据
        print("\n=== 测试查询示例数据 ===")
        test_query = """
        SELECT 
            p.paper_id,
            p.title,
            p.abstract,
            p.doi,
            p.pdf_url,
            v.year,
            v.paper_type,
            c.name as conference_name
        FROM 
            papers p
        JOIN 
            venues v ON p.venue_id = v.venue_id
        JOIN 
            conferences c ON v.conference_id = c.conference_id
        WHERE 
            c.name = 'ACL' 
            AND v.year = 2024 
            AND v.paper_type = 'short'
        LIMIT 3
        """
        
        cursor.execute(test_query)
        results = cursor.fetchall()
        for result in results:
            print(f"Paper ID: {result[0]}")
            print(f"Title: {result[1][:100] if result[1] else 'None'}...")
            print(f"DOI: {result[3]}")
            print(f"PDF URL: {result[4]}")
            print("---")
        
    except mysql.connector.Error as err:
        logger.error(f"数据库连接失败: {err}")
    finally:
        if cursor:
            cursor.close()
        if connection:
            connection.close()

if __name__ == "__main__":
    check_database_structure()
