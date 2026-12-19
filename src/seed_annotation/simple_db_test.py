#!/usr/bin/env python3
import os
# -*- coding: utf-8 -*-

import mysql.connector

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
    
    print("Authors表结构:")
    cursor.execute("DESCRIBE authors")
    for col in cursor.fetchall():
        print(f"  {col[0]} ({col[1]})")
    
    print("\nPapers表主要字段:")
    cursor.execute("SHOW COLUMNS FROM papers LIKE '%author%'")
    author_cols = cursor.fetchall()
    if author_cols:
        for col in author_cols:
            print(f"  {col[0]} ({col[1]})")
    else:
        print("  没有包含author的字段")
    
    print("\n测试简单查询:")
    cursor.execute("SELECT paper_id, title, doi FROM papers WHERE doi LIKE '%.1' LIMIT 2")
    for row in cursor.fetchall():
        print(f"  ID: {row[0]}, Title: {row[1][:50]}..., DOI: {row[2]}")

except Exception as e:
    print(f"错误: {e}")
finally:
    if 'cursor' in locals():
        cursor.close()
    if 'connection' in locals():
        connection.close()
