# FIG-MAC-FPD：细粒度论文数据集与细粒度灵感图构建

**FIG-MAC 的数据引擎：[FIG-MAC](https://arxiv.org/abs/2611.33563) 所用的 Fine-grained Paper Dataset（FPD，26,917 篇论文 × 28 列）与从原始会议论文构建 Fine-grained Inspiration Graph（FIG，细粒度灵感图）的全链路代码。**

**链接：** **论文** — [arXiv:2611.33563](https://arxiv.org/abs/2611.33563) · [OpenReview](https://openreview.net/forum?id=asjvZRw9Ii) ｜ **课题组仓库（FIG-MAC 框架）** — [SiyuanChenToDo/FIG-MAC](https://github.com/SiyuanChenToDo/FIG-MAC-Fine-grained-Inspiration-Graph-Empowered-Multi-Agent-Collaboration-for-Automated-Scientific) ｜ **本仓库** — FPD 数据集与 FIG 构建管线

> English README: [README.md](README.md)

---

## 1. 这是什么

**FIG-MAC**（*A Fine-grained Inspiration Graph Empowered Multi-Agent Collaboration for Automated Scientific Hypothesis Generation*，NLPCC 2026）是一个面向自动化科学假设生成（ASHG）的多智能体框架。它的底座是 **Fine-grained Inspiration Graph（FIG）**：节点是细粒度学术语义单元（`PAP` 论文、`RQ` 研究问题、`SOL` 解决方案），边包括层级关系（`has_rq`、`has_sol`）与跨论文关系（`related`、`inspired`）。

本仓库是 FIG-MAC 的**数据引擎**：

- **Fine-grained Paper Dataset（FPD）**：ACL / EMNLP / NAACL / EACL / AAAI（2019–2024）共 26,917 篇论文，每篇解析为 21 个语义单元，导出为 28 列表格（`all_merged.csv`，251.6 MB）。
- **完整构建管线**：数据采集 → 种子标注 → LoRA 微调（SFT）→ vLLM 批量推理 → 后处理 → Neo4j 图谱 / FAISS 向量索引 → 跨论文关系三分类与 INSPIRED 关系解释生成。

FIG-MAC 框架本身（本体引导的混合推理、角色专业化多智能体协作、RGCN 链接预测）在[课题组仓库](https://github.com/SiyuanChenToDo/FIG-MAC-Fine-grained-Inspiration-Graph-Empowered-Multi-Agent-Collaboration-for-Automated-Scientific)中。

## 2. 论文

| | |
|---|---|
| **题目** | FIG-MAC: A Fine-grained Inspiration Graph Empowered Multi-Agent Collaboration for Automated Scientific Hypothesis Generation |
| **作者** | Siyuan Chen\*、Yuping Gao\*、**Tai Huang\***、Yuling Zhou\*、Dongyu Su、Tongguan Wang、Ying Sha（通讯作者），华中农业大学 |
| **发表** | NLPCC 2026（第 15 届 CCF 自然语言处理与中文计算国际会议），Springer |
| **预印本** | [arXiv:2611.33563](https://arxiv.org/abs/2611.33563) · [OpenReview](https://openreview.net/forum?id=asjvZRw9Ii) |

\* 共同第一作者：Siyuan Chen、Yuping Gao、Tai Huang、Yuling Zhou。

**核心结果（摘要）**：相比最优基线，FIG-MAC 把来源多样性提升 **26.9%**（$U_{src}$ 0.650）、溯源调整新颖性提升 **55.1%**（$P$ 0.535）、原始整体新颖性提升 **31.8%**（$ON_{raw}$ 0.684）。

## 3. 我的贡献（Tai Huang，共同第一作者）

独立负责 **Fine-grained Paper Dataset** 与 **Fine-grained Inspiration Graph（FIG）** 的全链路构建：

1. **数据工程与冷启动**：基于 ACL Anthology / AAAI / DBLP 采集论文元数据（Firecrawl），用 Semantic Scholar 补引用数，入库 MySQL 并下载约 3.1 万篇 PDF（共 30k+ 条记录）；调用商业大模型 API（Gemini 2.5 Pro）对约 400 篇种子论文按精细设计的提示词完成 21 类语义单元与关系类型的种子数据标注。
2. **模型微调**：基于 **Unsloth** 框架，用 LoRA 对 Qwen3 开源模型分阶段做 SFT，分别获得细粒度语义单元抽取与跨论文关系分类能力。
3. **高吞吐推理与图谱构建**：用 **vLLM** 部署微调模型，对 2 万余篇目标文献分两轮自动解析（先抽取 21 类语义单元，再抽取其关联关系），构建了支撑整个 FIG-MAC 框架的大规模细粒度科研灵感图谱。

## 4. 数据集概览

| 会议 | 论文数 | | 年份 | 论文数 |
|---|---:|---|---:|---:|
| AAAI | 10,424 | | 2019 | 2,927 |
| EMNLP | 7,539 | | 2020 | 2,810 |
| ACL | 5,877 | | 2021 | 4,897 |
| NAACL | 2,086 | | 2022 | 4,275 |
| EACL | 991 | | 2023 | 5,589 |
| **合计** | **26,917** | | 2024 | 6,419 |

- **规模**：26,917 行 × 28 列，DOI 唯一且 100% 填充。
- **RQ / SOL**：论文中 FIG 含 76,933 个 RQ 与 76,933 个 SOL 节点（CSV 中非空 RQ/SOL 各 77,909 条，见 [FAQ](docs/FAQ.md)）。
- **每篇论文**：2–4 个研究问题（2 个：6,085 篇；3 个：17,589 篇；4 个：3,243 篇），每个 RQ 配一个 solution，另有 `core_problem`、`related_work`、`preliminary_innovation_analysis`、`framework_summary`。
- **评测基准**：150 个研究问题（50 验证 / 100 测试）。
- **标注一致性**：种子集 Kappa = 0.85。
- **向量**：Qwen `text-embedding-v2`（1536 维），FAISS 覆盖 26,917 篇论文。

**下载**：Release `v1.0-dataset` — `all_merged.csv.gz`（70.9 MB）、`all_merged.xlsx`（87.8 MB）、`data/sample/sample_records.jsonl`（5 篇样例）。

## 5. 数据字段（28 列）

28 列 = **8 列文献元数据** + **12 列核心知识字段** + **8 列 `simplified_*` 检索辅助字段**（论文所称 auxiliary attributes）。

| 分组 | 列 | 说明 |
|---|---|---|
| 元数据（8） | `doi`, `title`, `authors`, `year`, `conference`, `venue`, `citationcount`, `abstract` | `authors` 以 `;` 分隔；`venue` 覆盖率 61.3%（主要为 AAAI）；`citationcount` 来自 Semantic Scholar（2025 快照） |
| 核心内容（12） | `core_problem`, `related_work`, `preliminary_innovation_analysis`, `research_question_1..4`, `solution_1..4`, `framework_summary` | `research_question_k` ↔ `solution_k` 构成 RQ→SOL 对；RQ2/SOL2 必有，RQ3/SOL3 占 77.4%，RQ4/SOL4 占 12.0% |
| 辅助（8） | `simplified_research_question_1..4`, `simplified_solution_1..4` | 关键词化的简短版本，便于检索/嵌入 |

字段完整度、长度分布、许可与局限详见 [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md)。

## 6. 管线

```mermaid
flowchart LR
    A[ACL Anthology / AAAI / DBLP + Semantic Scholar] --> B[(MySQL 元数据<br/>31,978 条)]
    B --> C[PDF 下载<br/>约 3.15 万篇]
    C --> D[种子标注<br/>约 400 篇，商业 LLM API<br/>21 个语义单元]
    D --> E[LoRA SFT<br/>Unsloth, Qwen3]
    C --> F[PDF → 文本推理样本<br/>Unstructured]
    E --> G[vLLM 推理<br/>JSON 输出]
    F --> G
    G --> H[后处理<br/>JSON → MD → CSV + MySQL 匹配]
    B --> H
    H --> I[FPD<br/>26,917 × 28 CSV]
    I --> J[Neo4j FIG<br/>PAP / RQ / SOL + has_rq / has_sol]
    I --> K[FAISS 向量索引<br/>text-embedding-v2 1536 维]
    J --> L[跨论文关系<br/>三分类 + INSPIRED 解释生成]
    K --> L
    L --> M[FIG-MAC 推理与多智能体框架<br/>课题组仓库]
```

| 阶段 | 内容 | 本仓库代码 |
|---|---|---|
| 0. 采集 | 会议元数据、引用数、PDF 下载、MySQL 存储 | 见 `docs/PIPELINE.md`（脚本在服务器上执行） |
| 1. 种子标注 | 约 400 篇 → 商业 LLM API → 21 个字段 | `src/seed_annotation/`、`prompts/entity_extraction.txt` |
| 2. SFT | Unsloth + LoRA（Qwen3，4-bit，25k token） | `src/sft/train_lora.py`、`src/relation_reasoning/train/` |
| 3. 推理 | PDF → 文本样本 → vLLM 批量生成 | `src/inference/pdf_to_json_dataset.py`、`inference_controller.py`、`vllm_inference.py` |
| 4. 后处理 | JSON → Markdown → CSV → 元数据匹配/清洗 | `src/inference/post-processing/` |
| 5. 图谱与索引 | Neo4j PAP–RQ–SOL 图谱、FAISS 索引 | `src/graph/` |
| 6. 关系与推理 | 候选对生成、三分类（`related`/`inspired`/无关）、INSPIRED 解释生成 | `src/relation_reasoning/`、`prompts/relation_classification_v*.txt`、`prompts/inspired_reasoning_v*.txt` |
| 7. 链接预测与多智能体推理 | RGCN + DistMult；角色专业化智能体 | [课题组仓库](https://github.com/SiyuanChenToDo/FIG-MAC-Fine-grained-Inspiration-Graph-Empowered-Multi-Agent-Collaboration-for-Automated-Scientific) |

详见 [`docs/PIPELINE.md`](docs/PIPELINE.md)、[`docs/RELATION_AND_REASONING.md`](docs/RELATION_AND_REASONING.md)。

## 7. 目录结构

```text
FIG-MAC-FPD/
├── README.md / README_zh.md
├── CITATION.cff · LICENSE (MIT) · LICENSE-DATA (CC BY-NC 4.0) · NOTICE
├── requirements.txt · .gitignore
├── docs/        DATASET_CARD.md · PIPELINE.md · RELATION_AND_REASONING.md · FAQ.md
├── prompts/     entity_extraction.txt · relation_classification_v1/v8/v9.txt · inspired_reasoning_v1/v3.txt
├── data/sample/ sample_records.jsonl · sample_records.csv   （5 篇样例：每个会议 1 篇，2024 年）
├── env/         environment.yml · vllm_requirements.txt · setup_conda_env.sh（仅供参考）
└── src/
    ├── seed_annotation/     商业 API 种子标注客户端与脚本
    ├── sft/                 语义单元抽取 LoRA SFT 脚本
    ├── inference/           PDF→样本、vLLM 控制器、JSON→MD→CSV 后处理
    ├── relation_reasoning/  关系候选生成、分类与解释生成管线
    └── graph/               Neo4j 图谱构建与辅助脚本（含 LightRAG 衍生导入器，见 NOTICE）
```

## 8. 快速开始

```bash
git clone https://github.com/Anta9res/FIG-MAC-FPD.git
cd FIG-MAC-FPD
pip install -r requirements.txt
# 全量数据：到 Releases → v1.0-dataset 下载 all_merged.csv.gz / all_merged.xlsx
# 或直接用样例：
python - <<'PY'
import json
for line in open("data/sample/sample_records.jsonl", encoding="utf-8"):
    r = json.loads(line); print(r["conference"], r["year"], r["title"][:80])
PY
```

> **运行说明**：仓库代码中的路径、数据库与 API Key 均已替换为占位符（`<YOUR_API_KEY>`、`<YOUR_MYSQL_PASSWORD>`、`/path/to/...`），需按你的环境配置环境变量（`MYSQL_PASSWORD`、`NEO4J_PASSWORD`、`GEMINI_API_KEY`、`QWEN_API_KEY` 等）。代码按研究环境原样开源，供方法参考与复现，不是开箱即用的工具包。

## 9. 口径说明（论文 vs 数据文件）

论文是方法与结果的权威来源；少数数字与旧版内部快照略有出入，详见 [`docs/FAQ.md`](docs/FAQ.md)：

- 论文：**76,933** RQ / **76,933** SOL 节点 → CSV：非空 RQ/SOL 各 **77,909** 条（差 976，建图时做了去重/过滤）。
- 论文：21 个语义单元 → CSV：28 列（8 元数据 + 12 核心 + 8 simplified 辅助）。
- 旧文档中的 26,916 篇 / Qwen3-14B / 77,906 节点等：最终 CSV 为 **26,917** 行，最终模型设置见 FAQ。

## 10. 引用

```bibtex
@inproceedings{chen2026figmac,
  title     = {{FIG-MAC}: A Fine-grained Inspiration Graph Empowered Multi-Agent Collaboration for Automated Scientific Hypothesis Generation},
  author    = {Chen, Siyuan and Gao, Yuping and Huang, Tai and Zhou, Yuling and Su, Dongyu and Wang, Tongguan and Sha, Ying},
  booktitle = {Proceedings of the 15th National CCF Conference on Natural Language Processing and Chinese Computing (NLPCC 2026)},
  year      = {2026},
  note      = {arXiv:2611.33563. Siyuan Chen, Yuping Gao, Tai Huang and Yuling Zhou contributed equally.}
}
```

使用 FPD 或本管线请同时链接本仓库：`https://github.com/Anta9res/FIG-MAC-FPD`（见 `CITATION.cff`）。

## 11. 许可

- **代码**（`src/`、`prompts/`、`env/`）：[MIT License](LICENSE)。
- **数据与标注**（FPD 表格、样例与 `docs/`）：[CC BY-NC 4.0](LICENSE-DATA)，限非商业研究使用并署名。
- 元数据与摘要来自公开会议论文集（ACL Anthology、AAAI、Semantic Scholar 等），版权归原作者/出版方；**不再分发论文 PDF**。

## 12. 致谢

国家自然科学基金（62272188）与中央高校基本科研业务费（2662025-XXPY006）资助。感谢 FIG-MAC 团队——完整框架见[课题组仓库](https://github.com/SiyuanChenToDo/FIG-MAC-Fine-grained-Inspiration-Graph-Empowered-Multi-Agent-Collaboration-for-Automated-Scientific)。
