# 论文引用数爬取系统使用说明

## 项目概述

本系统用于为数据库中的论文添加引用数信息，通过Semantic Scholar API搜索论文并获取真实的引用数据，严格遵循不使用占位数据的原则。

## 系统组件

### 1. 核心模块

- **`citation_crawler.py`** - 核心爬取器类，包含API客户端和数据库操作
- **`batch_citation_crawler.py`** - 批量处理脚本，支持断点续传和进度管理
- **`analyze_papers_table.py`** - 数据库表结构分析工具
- **`check_citation_count_field.py`** - 检查citation_count字段数据状况

### 2. 数据库配置

系统使用以下数据库配置：
- 主机: localhost
- 端口: 3413
- 用户: root
- 密码: <YOUR_MYSQL_PASSWORD>
- 数据库: academic_papers_db
- 表: papers (使用现有的citation_count字段)

## 使用方法

### 1. 快速测试

```bash
# 测试API连接和处理少量数据
<ANACONDA_ROOT>\python.exe 后处理\citation_crawler.py
```

### 2. 批量处理

```bash
# 基本批量处理
<ANACONDA_ROOT>\python.exe 后处理\batch_citation_crawler.py

# 使用API密钥（推荐）
<ANACONDA_ROOT>\python.exe 后处理\batch_citation_crawler.py --api-key YOUR_API_KEY

# 自定义批处理参数
<ANACONDA_ROOT>\python.exe 后处理\batch_citation_crawler.py --batch-size 10 --save-interval 5

# 查看当前处理状态
<ANACONDA_ROOT>\python.exe 后处理\batch_citation_crawler.py --status

# 重置进度，从头开始
<ANACONDA_ROOT>\python.exe 后处理\batch_citation_crawler.py --reset
```

### 3. 数据库分析

```bash
# 分析papers表结构
<ANACONDA_ROOT>\python.exe 后处理\analyze_papers_table.py

# 检查citation_count字段状况
<ANACONDA_ROOT>\python.exe 后处理\check_citation_count_field.py
```

## 功能特性

### 1. 智能论文匹配

- **标题清理**: 自动移除HTML标签、特殊字符等
- **精确搜索**: 使用引号进行精确标题搜索
- **相似度匹配**: 当精确匹配失败时，使用80%相似度阈值进行模糊匹配
- **多候选选择**: 从多个搜索结果中选择最佳匹配

### 2. 速率限制管理

- **自动延时**: 请求间隔1.1秒，避免超过API限制
- **重试机制**: 遇到429错误时自动重试，指数退避
- **API密钥支持**: 支持使用API密钥获得更好的速率限制

### 3. 断点续传

- **进度保存**: 每处理10篇论文自动保存进度
- **中断恢复**: 程序中断后可从上次停止的地方继续
- **状态查询**: 随时查看当前处理状态

### 4. 错误处理

- **网络异常**: 自动重试网络请求
- **数据库异常**: 记录错误并继续处理
- **API异常**: 处理各种API错误状态码

### 5. 数据质量保证

- **真实数据**: 严格禁止使用占位数据
- **NULL值处理**: 无法获取的引用数保持为NULL
- **匹配验证**: 多重验证确保匹配准确性

## 输出文件

### 1. 日志文件

- `citation_crawler.log` - 详细处理日志
- `batch_citation_crawler.log` - 批量处理日志

### 2. 进度文件

- `crawler_progress.json` - 处理进度保存文件

### 3. 报告文件

- `citation_crawler_report_YYYYMMDD_HHMMSS.json` - 单次处理报告
- `final_citation_report_YYYYMMDD_HHMMSS.json` - 批量处理最终报告
- `papers_table_analysis_report.json` - 数据库分析报告

## 性能参数

### 1. 默认配置

- **批处理大小**: 100篇论文/批
- **保存间隔**: 每10篇论文保存一次进度
- **请求间隔**: 1.1秒/请求
- **重试次数**: 最多3次重试

### 2. 推荐设置

对于大规模处理（>10000篇论文）：
```bash
<ANACONDA_ROOT>\python.exe 后处理\batch_citation_crawler.py \
  --api-key YOUR_API_KEY \
  --batch-size 200 \
  --save-interval 20
```

对于网络不稳定环境：
```bash
<ANACONDA_ROOT>\python.exe 后处理\batch_citation_crawler.py \
  --batch-size 50 \
  --save-interval 5
```

## API密钥获取

1. 访问 [Semantic Scholar API](https://www.semanticscholar.org/product/api)
2. 申请API密钥（免费）
3. 使用API密钥可获得更好的速率限制（1 req/s）

## 数据库影响

### 1. 表结构变更

- **无需修改**: 使用现有的`citation_count`字段（INT类型，允许NULL）
- **安全更新**: 只更新NULL值，不覆盖已有数据

### 2. 数据完整性

- **外键约束**: 保持所有外键关系不变
- **索引优化**: 建议为citation_count字段添加索引以提高查询性能

```sql
-- 可选：为citation_count字段添加索引
CREATE INDEX idx_citation_count ON papers(citation_count);
```

## 监控和维护

### 1. 处理监控

```bash
# 查看实时日志
tail -f citation_crawler.log

# 查看处理状态
<ANACONDA_ROOT>\python.exe 后处理\batch_citation_crawler.py --status
```

### 2. 数据验证

```bash
# 检查处理结果
<ANACONDA_ROOT>\python.exe 后处理\check_citation_count_field.py
```

### 3. 错误恢复

如果处理过程中遇到问题：

1. 检查日志文件确定错误原因
2. 修复问题后直接重新运行（自动从断点继续）
3. 如需重新开始，使用`--reset`参数

## 注意事项

### 1. 速率限制

- 不使用API密钥时，所有用户共享速率限制
- 建议申请并使用API密钥
- 避免同时运行多个爬取实例

### 2. 数据质量

- 系统严格遵循不使用占位数据的原则
- 无法匹配的论文引用数保持为NULL
- 建议定期检查匹配准确性

### 3. 网络环境

- 需要稳定的网络连接
- 建议在网络环境良好时进行大规模处理
- 支持断点续传，可应对网络中断

## 故障排除

### 1. 常见问题

**API连接失败**
- 检查网络连接
- 验证API密钥（如果使用）
- 查看API服务状态

**数据库连接失败**
- 检查数据库服务是否运行
- 验证连接参数
- 检查端口3413是否开放

**匹配率低**
- 检查论文标题质量
- 调整相似度阈值
- 查看API搜索结果

### 2. 日志分析

重要日志关键词：
- `✓ 成功更新` - 成功处理
- `✗ 未找到匹配` - 匹配失败
- `触发速率限制` - API限制
- `数据库连接失败` - 数据库问题

## 项目统计

基于初始测试结果：
- 数据库总论文数: 31,741篇
- 所有citation_count字段初始为NULL
- 测试匹配成功率: 100%（小样本）
- 预计全量处理时间: 约9-10小时（不使用API密钥）

---

**创建时间**: 2025-09-29
**版本**: v1.0
**作者**: Cascade AI Assistant
