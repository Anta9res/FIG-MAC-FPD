# FIG-MAC-FPD: Fine-grained Paper Dataset & Fine-grained Inspiration Graph Construction

**Data engine of [FIG-MAC](https://arxiv.org/abs/2611.33563): the Fine-grained Paper Dataset (FPD, 26,917 papers × 28 fields) and the pipeline that turns raw conference papers into the Fine-grained Inspiration Graph (FIG) that empowers multi-agent scientific hypothesis generation.**

**Links:** **Paper** — [arXiv:2611.33563](https://arxiv.org/abs/2611.33563) · [OpenReview](https://openreview.net/forum?id=asjvZRw9Ii) ｜ **Group repository (FIG-MAC framework)** — [SiyuanChenToDo/FIG-MAC](https://github.com/SiyuanChenToDo/FIG-MAC-Fine-grained-Inspiration-Graph-Empowered-Multi-Agent-Collaboration-for-Automated-Scientific) ｜ **This repository** — FPD dataset + FIG construction pipeline

> 中文说明见 [README_zh.md](README_zh.md).

---

## 1. What is this?

**FIG-MAC** (*A Fine-grained Inspiration Graph Empowered Multi-Agent Collaboration for Automated Scientific Hypothesis Generation*, NLPCC 2026) generates novel, verifiable scientific hypotheses with LLMs. Its foundation is a **Fine-grained Inspiration Graph (FIG)**: a heterogeneous knowledge graph whose nodes are fine-grained academic semantic units (`PAP` papers, `RQ` research questions, `SOL` solutions) and whose edges encode both hierarchical (`has_rq`, `has_sol`) and cross-paper (`related`, `inspired`) relations.

This repository is the **data engine** behind FIG-MAC:

- **Fine-grained Paper Dataset (FPD)** — 26,917 papers from ACL / EMNLP / NAACL / EACL / AAAI (2019–2024), each parsed into 21 semantic units and released as a 28-column table (`all_merged.csv`, 251.6 MB).
- **Full construction pipeline** — data collection → seed annotation → LoRA SFT → vLLM inference → post-processing → Neo4j graph / FAISS index → cross-paper relation classification & inspired-reasoning generation.

The FIG-MAC framework itself (ontology-guided hybrid reasoning, role-specialized multi-agent collaboration, RGCN link prediction) lives in the [group repository](https://github.com/SiyuanChenToDo/FIG-MAC-Fine-grained-Inspiration-Graph-Empowered-Multi-Agent-Collaboration-for-Automated-Scientific).

## 2. Paper

| | |
|---|---|
| **Title** | FIG-MAC: A Fine-grained Inspiration Graph Empowered Multi-Agent Collaboration for Automated Scientific Hypothesis Generation |
| **Authors** | Siyuan Chen\*, Yuping Gao\*, **Tai Huang\***, Yuling Zhou\*, Dongyu Su, Tongguan Wang, Ying Sha (corresponding) — Huazhong Agricultural University |
| **Venue** | NLPCC 2026 (15th National CCF Conference on Natural Language Processing and Chinese Computing), Springer |
| **Preprint** | [arXiv:2611.33563](https://arxiv.org/abs/2611.33563) · [OpenReview](https://openreview.net/forum?id=asjvZRw9Ii) |

\* Equal contribution: Siyuan Chen, Yuping Gao, Tai Huang and Yuling Zhou.

**Headline results (paper abstract):** compared with the best baseline, FIG-MAC improves source diversity by **26.9%** ($U_{src}$ 0.650), provenance-adjusted novelty by **55.1%** ($P$ 0.535) and overall raw novelty by **31.8%** ($ON_{raw}$ 0.684).

## 3. My contribution (Tai Huang, co-first author)

I independently built the **Fine-grained Paper Dataset** and the **Fine-grained Inspiration Graph (FIG)** end to end:

1. **Data engineering & cold start** — collected 30k+ paper records from the ACL Anthology / AAAI / DBLP (with Firecrawl), citation counts from Semantic Scholar, stored them in MySQL, and downloaded ~31.5k PDFs. Annotated ~400 seed papers with a commercial LLM API (Gemini 2.5 Pro) and a carefully engineered prompt to obtain seed data for 21 semantic units and relation types.
2. **Model fine-tuning** — using **Unsloth**, fine-tuned Qwen3 open models with LoRA (SFT) in stages, obtaining both fine-grained semantic-unit extraction and cross-paper relation-classification capabilities.
3. **High-throughput inference & graph construction** — served the fine-tuned models with **vLLM** and ran two passes over ~20k+ papers (first extracting 21 semantic units, then their relations), producing the large-scale FIG that supports the whole FIG-MAC framework.

This repository publishes that work: code, prompts, dataset card and a sample of the dataset.

## 4. Dataset at a glance

| Venue | Papers | | Year | Papers |
|---|---:|---|---:|---:|
| AAAI | 10,424 | | 2019 | 2,927 |
| EMNLP | 7,539 | | 2020 | 2,810 |
| ACL | 5,877 | | 2021 | 4,897 |
| NAACL | 2,086 | | 2022 | 4,275 |
| EACL | 991 | | 2023 | 5,589 |
| **Total** | **26,917** | | 2024 | 6,419 |

- **Rows × columns**: 26,917 × 28 (DOI is unique, 100% filled).
- **Research questions / solutions**: 76,933 RQ nodes and 76,933 SOL nodes in the paper's FIG (the CSV has 77,909 non-empty RQ/SOL pairs; see [FAQ](docs/FAQ.md)).
- **Per paper**: 2–4 research questions (2 RQs: 6,085 papers; 3: 17,589; 4: 3,243), each with a solution, plus `core_problem`, `related_work`, `preliminary_innovation_analysis` and `framework_summary`.
- **Evaluation benchmark in the paper**: 150 diverse research questions (50 validation / 100 held-out test).
- **Annotation agreement**: Kappa = 0.85 on the manually annotated/reviewed seed set.
- **Embeddings / index**: Qwen `text-embedding-v2`, 1536-d; FAISS over 26,917 papers.

**Download:** see [Release `v1.0-dataset`](../../releases/tag/v1.0-dataset) — `all_merged.csv.gz` (70.9 MB), `all_merged.xlsx` (87.8 MB) and `data/sample/sample_records.jsonl` (5 papers).

## 5. Data schema (28 columns)

28 columns = **8 bibliographic metadata** + **12 core knowledge fields** + **8 `simplified_*` search helpers** (the "auxiliary attributes" of the paper).

| Group | Columns | Notes |
|---|---|---|
| Metadata (8) | `doi`, `title`, `authors`, `year`, `conference`, `venue`, `citationcount`, `abstract` | `authors` separated by `;`; `venue` filled for 61.3% (mostly AAAI); `citationcount` from Semantic Scholar (snapshot 2025) |
| Core content (12) | `core_problem`, `related_work`, `preliminary_innovation_analysis`, `research_question_1..4`, `solution_1..4`, `framework_summary` | `research_question_k` ↔ `solution_k` form the RQ → SOL pairs; RQ2/SOL2 always present, RQ3/SOL3 in 77.4%, RQ4/SOL4 in 12.0% |
| Auxiliary (8) | `simplified_research_question_1..4`, `simplified_solution_1..4` | keyword-rich short forms for search/embedding |

Field-level completeness, lengths, licensing and limitations are documented in [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md).

```python
import pandas as pd
df = pd.read_csv("all_merged.csv")          # 26,917 × 28
print(df[["doi", "title", "conference", "year"]].head())
row = df.iloc[0]
print(row["core_problem"]); print(row["research_question_1"]); print(row["solution_1"])
```

## 6. Pipeline

```mermaid
flowchart LR
    A[ACL Anthology / AAAI / DBLP + Semantic Scholar] --> B[(MySQL metadata<br/>31,978 records)]
    B --> C[PDF download<br/>~31.5k PDFs]
    C --> D[Seed annotation<br/>~400 papers, commercial LLM API<br/>21 semantic units]
    D --> E[LoRA SFT<br/>Unsloth, Qwen3]
    C --> F[PDF → text samples<br/>Unstructured]
    E --> G[vLLM inference<br/>JSON outputs]
    F --> G
    G --> H[Post-processing<br/>JSON → MD → CSV + MySQL matching]
    B --> H
    H --> I[FPD<br/>26,917 × 28 CSV]
    I --> J[Neo4j FIG<br/>PAP / RQ / SOL + has_rq / has_sol]
    I --> K[FAISS vector index<br/>text-embedding-v2 1536-d]
    J --> L[Cross-paper relations<br/>three-class classification + inspired reasoning]
    K --> L
    L --> M[FIG-MAC reasoning & multi-agent framework<br/>group repository]
```

| Stage | What happens | Code in this repo |
|---|---|---|
| 0. Collection | Conference metadata, citations, PDF download, MySQL storage | (see `docs/PIPELINE.md`; scripts were run on the server) |
| 1. Seed annotation | ~400 papers → commercial LLM API → 21 fields | `src/seed_annotation/`, `prompts/entity_extraction.txt` |
| 2. SFT | Unsloth + LoRA on Qwen3 (4-bit, 25k tokens) | `src/sft/train_lora.py`, `src/relation_reasoning/train/` |
| 3. Inference | PDF → text samples → vLLM batch generation | `src/inference/pdf_to_json_dataset.py`, `inference_controller.py`, `vllm_inference.py` |
| 4. Post-processing | JSON → Markdown → structured CSV → metadata matching / cleaning | `src/inference/post-processing/` |
| 5. Graph & index | Neo4j PAP–RQ–SOL graph, FAISS index | `src/graph/` |
| 6. Relations & reasoning | candidate pair generation, 3-class classification (`related` / `inspired` / none), inspired-reasoning generation | `src/relation_reasoning/`, `prompts/relation_classification_v*.txt`, `prompts/inspired_reasoning_v*.txt` |
| 7. Link prediction & multi-agent reasoning | RGCN + DistMult on FIG; role-specialized agents | [group repository](https://github.com/SiyuanChenToDo/FIG-MAC-Fine-grained-Inspiration-Graph-Empowered-Multi-Agent-Collaboration-for-Automated-Scientific) |

Details: [`docs/PIPELINE.md`](docs/PIPELINE.md) · [`docs/RELATION_AND_REASONING.md`](docs/RELATION_AND_REASONING.md).

## 7. Repository layout

```text
FIG-MAC-FPD/
├── README.md / README_zh.md
├── CITATION.cff · LICENSE (MIT) · LICENSE-DATA (CC BY-NC 4.0) · NOTICE
├── requirements.txt · .gitignore
├── docs/        DATASET_CARD.md · PIPELINE.md · RELATION_AND_REASONING.md · FAQ.md
├── prompts/     entity_extraction.txt · relation_classification_v1/v8/v9.txt · inspired_reasoning_v1/v3.txt
├── data/sample/ sample_records.jsonl · sample_records.csv   (5 papers, one per venue, 2024)
├── env/         environment.yml · vllm_requirements.txt · setup_conda_env.sh  (reference only)
└── src/
    ├── seed_annotation/     commercial-API seed annotation clients & scripts
    ├── sft/                 LoRA SFT script for semantic-unit extraction
    ├── inference/           PDF→samples, vLLM controller, JSON→MD→CSV post-processing
    ├── relation_reasoning/  relation candidate generation, classification, reasoning pipeline
    └── graph/               Neo4j graph construction & helpers (LightRAG-adapted importer, see NOTICE)
```

## 8. Quick start

```bash
git clone https://github.com/Anta9res/FIG-MAC-FPD.git
cd FIG-MAC-FPD
pip install -r requirements.txt

# 1) full dataset (from the Release)
#    download all_merged.csv.gz / all_merged.xlsx from Releases → v1.0-dataset, then:
#    gunzip all_merged.csv.gz

# 2) or explore the 5-paper sample
python - <<'PY'
import json
for line in open("data/sample/sample_records.jsonl", encoding="utf-8"):
    r = json.loads(line); print(r["conference"], r["year"], r["title"][:80])
PY
```

> **Notes for running the pipeline code**: paths, database hosts and API keys are **placeholders** (`<YOUR_API_KEY>`, `<YOUR_MYSQL_PASSWORD>`, `/path/to/...`). They must be configured for your own environment (environment variables `MYSQL_PASSWORD`, `NEO4J_PASSWORD`, `GEMINI_API_KEY`, `QWEN_API_KEY`, …). The code is released as-is from our research environment for reference and reproducibility of the method; it is not a turnkey package.

## 9. Numbers: paper vs. data files

The paper is authoritative for method and results. A few figures differ slightly from older internal snapshots; they are explained in [`docs/FAQ.md`](docs/FAQ.md):

- Paper: **76,933** RQ / **76,933** SOL nodes → CSV: **77,909** non-empty RQ/SOL pairs (976 difference; graph building deduplicates/filters).
- Paper: 21 semantic units → CSV: 28 columns (8 metadata + 12 core + 8 simplified helpers).
- Older documents mention 26,916 papers / Qwen3-14B / 77,906 nodes; the final CSV has **26,917** rows, and the final setup is summarized in the FAQ.

## 10. Citation

```bibtex
@inproceedings{chen2026figmac,
  title     = {{FIG-MAC}: A Fine-grained Inspiration Graph Empowered Multi-Agent Collaboration for Automated Scientific Hypothesis Generation},
  author    = {Chen, Siyuan and Gao, Yuping and Huang, Tai and Zhou, Yuling and Su, Dongyu and Wang, Tongguan and Sha, Ying},
  booktitle = {Proceedings of the 15th National CCF Conference on Natural Language Processing and Chinese Computing (NLPCC 2026)},
  year      = {2026},
  note      = {arXiv:2611.33563. Siyuan Chen, Yuping Gao, Tai Huang and Yuling Zhou contributed equally.}
}
```

If you use the FPD dataset or this pipeline, please also cite/link this repository: `https://github.com/Anta9res/FIG-MAC-FPD` (see `CITATION.cff`).

## 11. License

- **Code** (everything under `src/`, `prompts/`, `env/`): [MIT License](LICENSE).
- **Dataset & annotations** (the FPD table, sample records and `docs/`): [CC BY-NC 4.0](LICENSE-DATA) — free for non-commercial research with attribution.
- Bibliographic metadata and abstracts are derived from public proceedings (ACL Anthology, AAAI, Semantic Scholar, etc.) and remain subject to the original publishers'/authors' terms; PDFs of the papers are **not** redistributed here.

## 12. Acknowledgements

This work is supported by the National Natural Science Foundation of China (Grant No. 62272188) and the Fundamental Research Funds for the Central Universities (Grant No. 2662025-XXPY006). Thanks to the FIG-MAC team — see the [group repository](https://github.com/SiyuanChenToDo/FIG-MAC-Fine-grained-Inspiration-Graph-Empowered-Multi-Agent-Collaboration-for-Automated-Scientific) for the full framework (hybrid reasoning, multi-agent collaboration, RGCN link prediction).
