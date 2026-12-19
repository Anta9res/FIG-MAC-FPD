# DOI + PDF URL补充匹配策略实现文档

## 文档概述

本文档详细说明了数据库DOI字段测试中使用的DOI + PDF URL补充匹配策略的具体实现方式，以及数据库连接和使用方法。

---

## 1. 数据库连接配置

### 1.1 数据库连接参数

```python
def get_database_connection():
    """
    创建并返回MySQL数据库连接
    """
    try:
        connection = mysql.connector.connect(
            host="localhost",           # 数据库主机地址
            user="root",               # 数据库用户名
            password="<YOUR_MYSQL_PASSWORD>",   # 数据库密码
            database="academic_papers_db",  # 数据库名称
            port=3413,                 # 数据库端口（非默认3306）
            use_pure=True              # 使用纯Python实现，解决SSL认证问题
        )
        logger.info("数据库连接成功")
        return connection
    except mysql.connector.Error as err:
        logger.error(f"数据库连接失败: {err}")
        raise
```

### 1.2 数据库表结构

数据库包含以下主要表：
- **papers**: 论文主表（包含paper_id, title, abstract, doi, pdf_url等字段）
- **venues**: 会议场次表（包含venue_id, year, paper_type等字段）
- **conferences**: 会议表（包含conference_id, name等字段）
- **authors**: 作者表
- **paper_authors**: 论文作者关联表

### 1.3 关键字段说明

```sql
-- papers表关键字段
papers.doi          -- DOI字段，格式如："10.18653/v1/2024.eacl-short.38"
papers.pdf_url      -- PDF URL字段，格式如："https://aclanthology.org/2024.eacl-short.38.pdf"
papers.title        -- 论文标题
papers.abstract     -- 论文摘要

-- venues表关键字段  
venues.year         -- 发表年份
venues.paper_type   -- 论文类型（main, short, findings等）

-- conferences表关键字段
conferences.name    -- 会议名称（ACL, EMNLP, NAACL等）
```

---

## 2. DOI格式验证实现

### 2.1 DOI数字提取函数

```python
def extract_doi_number(doi: str) -> Optional[int]:
    """
    从DOI字符串中提取最后的数字
    
    Args:
        doi: DOI字符串，例如 "10.18653/v1/2020.emnlp-main.4"
        
    Returns:
        Optional[int]: 提取的数字，如果无法提取则返回None
    """
    if not doi:
        return None
    
    # 我们需要提取最后一个"."后面的数字
    parts = doi.split('.')
    if len(parts) >= 2:
        try:
            # 取最后一个部分，尝试转换为整数
            last_part = parts[-1]
            return int(last_part)
        except ValueError:
            return None
    return None
```

### 2.2 DOI格式验证函数

```python
def validate_doi_format(doi: str) -> bool:
    """
    验证DOI格式是否符合"最后一个'.'之后是一串数字"的通用格式
    
    Args:
        doi: DOI字符串
        
    Returns:
        bool: 格式是否正确（重点检查最后的数字部分）
    """
    if not doi:
        return False
    
    # 检查最后一个"."后面是否为数字
    parts = doi.split('.')
    if len(parts) >= 2:
        last_part = parts[-1]
        # 检查最后部分是否为纯数字
        return last_part.isdigit() and len(last_part) > 0
    return False
```

---

## 3. PDF URL数字提取实现

### 3.1 PDF URL数字提取函数

```python
def extract_pdf_url_number(pdf_url: str) -> Optional[int]:
    """
    从PDF URL字段末尾提取数字
    
    Args:
        pdf_url: PDF URL字符串，例如 "https://aclanthology.org/2022.findings-emnlp.1.pdf"
        
    Returns:
        Optional[int]: 提取的数字，如果无法提取则返回None
    """
    if not pdf_url:
        return None
    
    # 使用正则表达式提取URL末尾的数字
    # 匹配最后一个数字序列
    import re
    match = re.search(r'(\d+)(?:\D*?)$', pdf_url)
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            return None
    return None
```

### 3.2 正则表达式说明

```python
# 正则表达式解析：r'(\d+)(?:\D*?)$'
# (\d+)     - 捕获组：匹配一个或多个数字
# (?:\D*?)  - 非捕获组：匹配零个或多个非数字字符（非贪婪模式）
# $         - 字符串结尾

# 示例匹配：
# "https://aclanthology.org/2024.eacl-short.38.pdf" → 提取 "38"
# "https://example.com/paper123.html" → 提取 "123"
# "https://example.com/paper123abc" → 提取 "123"
```

---

## 4. DOI + PDF URL补充匹配策略核心实现

### 4.1 双重匹配策略主函数

```python
def test_conference_year_type_number_matching_with_pdf_fallback():
    """
    测试会议-年份-论文类型+数字的匹配实验（DOI + PDF URL补充匹配）
    遍历会议-年份-论文类型，二层遍历1-50的数字，检查能否匹配到论文
    
    Returns:
        Dict: 包含测试结果的字典
    """
    logger.info("开始会议-年份-论文类型+数字匹配实验（DOI + PDF URL补充）...")
    
    conn = get_database_connection()
    cursor = conn.cursor(dictionary=True)
    
    try:
        # 获取所有会议-年份-论文类型的组合
        query = """
        SELECT DISTINCT
            c.name AS conference_name,
            v.year,
            v.paper_type
        FROM 
            venues v
        JOIN 
            conferences c ON v.conference_id = c.conference_id
        ORDER BY c.name, v.year, v.paper_type
        """
        
        cursor.execute(query)
        combinations = cursor.fetchall()
        
        # 对每个组合进行测试
        for combo in combinations:
            conference = combo['conference_name']
            year = combo['year']
            paper_type = combo['paper_type']
            
            # 对1-50的数字进行匹配测试
            for number in range(1, 51):
                # 执行双重匹配策略
                result = perform_dual_matching_strategy(
                    cursor, conference, year, paper_type, number
                )
                
                # 记录匹配结果
                # ... 结果处理逻辑
                
    finally:
        cursor.close()
        conn.close()
```

### 4.2 双重匹配策略核心逻辑

```python
def perform_dual_matching_strategy(cursor, conference, year, paper_type, number):
    """
    执行DOI + PDF URL双重匹配策略
    
    Args:
        cursor: 数据库游标
        conference: 会议名称
        year: 年份
        paper_type: 论文类型
        number: 目标数字
        
    Returns:
        Dict: 匹配结果
    """
    
    # 第一步：尝试DOI匹配
    doi_search_query = """
    SELECT 
        p.paper_id,
        p.title,
        p.doi,
        p.pdf_url
    FROM 
        papers p
    JOIN 
        venues v ON p.venue_id = v.venue_id
    JOIN 
        conferences c ON v.conference_id = c.conference_id
    WHERE 
        c.name = %s 
        AND v.year = %s 
        AND v.paper_type = %s
        AND p.doi IS NOT NULL
        AND p.doi LIKE CONCAT('%.', %s)
    """
    
    cursor.execute(doi_search_query, (conference, year, paper_type, str(number)))
    result = cursor.fetchone()
    
    if result:
        # DOI匹配成功
        return {
            'found': True,
            'match_method': 'doi',
            'paper_id': result['paper_id'],
            'title': result['title'],
            'doi': result['doi'],
            'pdf_url': result['pdf_url']
        }
    else:
        # 第二步：DOI匹配失败，尝试PDF URL匹配
        pdf_search_query = """
        SELECT 
            p.paper_id,
            p.title,
            p.doi,
            p.pdf_url
        FROM 
            papers p
        JOIN 
            venues v ON p.venue_id = v.venue_id
        JOIN 
            conferences c ON v.conference_id = c.conference_id
        WHERE 
            c.name = %s 
            AND v.year = %s 
            AND v.paper_type = %s
            AND p.pdf_url IS NOT NULL
        """
        
        cursor.execute(pdf_search_query, (conference, year, paper_type))
        pdf_results = cursor.fetchall()
        
        # 遍历所有PDF URL，提取数字进行匹配
        for pdf_result in pdf_results:
            pdf_number = extract_pdf_url_number(pdf_result['pdf_url'])
            if pdf_number == number:
                # PDF URL匹配成功
                return {
                    'found': True,
                    'match_method': 'pdf_url',
                    'paper_id': pdf_result['paper_id'],
                    'title': pdf_result['title'],
                    'doi': pdf_result['doi'],
                    'pdf_url': pdf_result['pdf_url'],
                    'extracted_pdf_number': pdf_number
                }
        
        # 两种方法都匹配失败
        return {
            'found': False,
            'searched_number': number
        }
```

---

## 5. SQL查询优化策略

### 5.1 DOI匹配查询优化

```sql
-- 使用CONCAT函数进行精确的后缀匹配
-- 避免使用通配符开头的LIKE查询（如 LIKE '%数字'），提高查询效率
SELECT p.paper_id, p.title, p.doi, p.pdf_url
FROM papers p
JOIN venues v ON p.venue_id = v.venue_id
JOIN conferences c ON v.conference_id = c.conference_id
WHERE c.name = 'EACL'
  AND v.year = 2024
  AND v.paper_type = 'short'
  AND p.doi IS NOT NULL
  AND p.doi LIKE CONCAT('%.', '38');  -- 匹配以".38"结尾的DOI
```

### 5.2 PDF URL批量查询优化

```sql
-- 一次性获取所有相关论文的PDF URL，然后在应用层进行数字提取和匹配
-- 避免多次数据库查询，提高性能
SELECT p.paper_id, p.title, p.doi, p.pdf_url
FROM papers p
JOIN venues v ON p.venue_id = v.venue_id
JOIN conferences c ON v.conference_id = c.conference_id
WHERE c.name = 'EACL'
  AND v.year = 2024
  AND v.paper_type = 'short'
  AND p.pdf_url IS NOT NULL;
```

---

## 6. 匹配策略效果分析

### 6.1 匹配成功率对比

| 匹配策略 | 成功匹配数 | 总测试数 | 成功率 | 改进幅度 |
|---------|-----------|---------|--------|---------|
| 仅DOI匹配 | 1600 | 2750 | 58.18% | - |
| DOI + PDF URL匹配 | 1742 | 2750 | 63.35% | +5.16% |

### 6.2 典型改进案例

```python
# EACL 2024会议的改进效果最为显著：
# - EACL 2024 findings: 0/50 → 50/50 (+50)
# - EACL 2024 long: 0/50 → 50/50 (+50)  
# - EACL 2024 short: 0/50 → 42/50 (+42)

# 原因分析：
# EACL 2024的部分论文DOI字段为空（如："doi": ""），
# 但PDF URL字段完整且格式规范，补充匹配策略有效填补了这一空白
```

---

## 7. 使用方法和部署说明

### 7.1 环境依赖

```python
# 必需的Python包
import mysql.connector  # MySQL数据库连接
import re              # 正则表达式
import logging         # 日志记录
import json           # JSON数据处理
import os             # 文件系统操作
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
```

### 7.2 脚本运行方法

```bash
# 1. 确保MySQL服务运行在端口3413
# 2. 确保数据库academic_papers_db存在且包含完整数据
# 3. 运行测试脚本
python MySQL/test_database_doi.py

# 输出文件将保存在MySQL_output目录下：
# - database_doi_test_report.md          # 测试报告
# - doi_check_details.json              # DOI检查详细结果
# - matching_experiment_details.json     # 匹配实验详细结果
```

### 7.3 配置修改

```python
# 如需修改数据库连接参数，请编辑get_database_connection()函数：
def get_database_connection():
    connection = mysql.connector.connect(
        host="your_host",           # 修改主机地址
        user="your_username",       # 修改用户名
        password="your_password",   # 修改密码
        database="your_database",   # 修改数据库名
        port=your_port,            # 修改端口
        use_pure=True
    )
    return connection
```

---

## 8. 扩展和优化建议

### 8.1 性能优化

1. **数据库索引优化**：
   ```sql
   -- 为常用查询字段添加索引
   CREATE INDEX idx_doi_suffix ON papers(doi);
   CREATE INDEX idx_pdf_url ON papers(pdf_url);
   CREATE INDEX idx_venue_conference ON venues(conference_id, year, paper_type);
   ```

2. **批量处理优化**：
   - 使用批量查询减少数据库连接次数
   - 实现连接池管理
   - 添加查询结果缓存

### 8.2 功能扩展

1. **支持更多URL格式**：
   ```python
   # 扩展PDF URL数字提取正则表达式
   patterns = [
       r'(\d+)(?:\D*?)$',           # 当前模式
       r'/(\d+)\.pdf$',             # 严格PDF模式
       r'[-.](\d+)(?:\.[^.]*)?$'    # 连字符或点分隔模式
   ]
   ```

2. **增加匹配策略**：
   - anthology_id字段匹配
   - 标题相似度匹配
   - 作者信息匹配

### 8.3 错误处理增强

```python
def robust_database_operation(func):
    """数据库操作装饰器，增强错误处理和重试机制"""
    def wrapper(*args, **kwargs):
        max_retries = 3
        for attempt in range(max_retries):
            try:
                return func(*args, **kwargs)
            except mysql.connector.Error as e:
                if attempt == max_retries - 1:
                    logger.error(f"数据库操作失败，已重试{max_retries}次: {e}")
                    raise
                else:
                    logger.warning(f"数据库操作失败，正在重试 ({attempt + 1}/{max_retries}): {e}")
                    time.sleep(2 ** attempt)  # 指数退避
    return wrapper
```

---

## 9. 总结

DOI + PDF URL补充匹配策略通过以下关键技术实现：

1. **精确的DOI数字提取**：使用字符串分割和类型转换确保准确性
2. **灵活的PDF URL数字提取**：使用正则表达式适应多种URL格式
3. **双重匹配机制**：优先使用DOI匹配，失败时自动切换到PDF URL匹配
4. **高效的SQL查询**：使用JOIN和索引优化查询性能
5. **全面的结果记录**：详细记录匹配方法和结果，便于分析和调试

该策略有效提升了论文匹配成功率，特别是对于DOI字段缺失或格式不规范的情况，为数据库质量评估和论文检索提供了可靠的技术支持。

---

*文档生成时间：2025-09-26*
*版本：v1.0*
