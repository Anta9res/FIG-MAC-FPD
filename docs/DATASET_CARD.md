# Dataset Card — Fine-grained Paper Dataset (FPD) v1.0

## Overview

The **Fine-grained Paper Dataset (FPD)** is the dataset behind [FIG-MAC](https://arxiv.org/abs/2611.33563) (NLPCC 2026). It parses **26,917** papers from five top-tier NLP/AI venues (2019–2024) into **21 fine-grained semantic units** per paper, organised around a three-level **PAP → RQ → SOL** structure, and exports them as a **28-column table**.

- **Released files** (GitHub Release `v1.0-dataset`):
  - `all_merged.csv.gz` — gzip of the full table (uncompressed 251.6 MB, 26,917 rows × 28 columns)
  - `all_merged.xlsx` — same table as Excel workbook (87.8 MB)
  - `data/sample/sample_records.jsonl` / `.csv` — 5 sample papers (one per venue, 2024), in-repo
- **Integrity**: `all_merged.csv` SHA-256 `a3f67458403208b95b6a3d0588842ccff78e125a83835f38eceb8e7f642a1557`; DOI unique across all 26,917 rows.

## Sources

| Venue | Papers | Years |
|---|---:|---|
| AAAI | 10,424 | 2019–2024 |
| EMNLP | 7,539 | 2019–2024 (main / findings) |
| ACL | 5,877 | 2019–2024 (long / short / findings) |
| NAACL | 2,086 | 2019, 2021–2024 |
| EACL | 991 | 2021, 2023–2024 |
| **Total** | **26,917** | **2019–2024** |

Per-year distribution: 2019 — 2,927; 2020 — 2,810; 2021 — 4,897; 2022 — 4,275; 2023 — 5,589; 2024 — 6,419.

**Collection pipeline**: paper metadata crawled from ACL Anthology / AAAI (Firecrawl) and DBLP; citation counts from Semantic Scholar (snapshot 2025); stored in MySQL (`academic_papers_db`, 31,978 records); ~31,458 PDFs downloaded; full texts parsed with Unstructured; semantic units extracted by a fine-tuned Qwen3 model served with vLLM; outputs cleaned and matched back to the metadata by DOI / PDF URL.

## Schema (28 columns, in file order)

| # | Column | Group | Description |
|---:|---|---|---|
| 1 | `doi` | metadata | DOI; primary key (unique, 100%) |
| 2 | `title` | metadata | paper title (100%) |
| 3 | `authors` | metadata | `;`-separated authors (100%) |
| 4 | `year` | metadata | publication year 2019–2024 (100%) |
| 5 | `conference` | metadata | AAAI / ACL / EMNLP / NAACL / EACL (100%) |
| 6 | `venue` | metadata | venue track / type where recorded, e.g. AAAI issue (61.3%) |
| 7 | `citationcount` | metadata | citation count from Semantic Scholar, 2025 snapshot (100%) |
| 8 | `abstract` | metadata | paper abstract (100%) |
| 9 | `core_problem` | core | the single most important problem the paper addresses (1–2 sentences) |
| 10 | `related_work` | core | survey-style related-work summary (≥200 words) |
| 11 | `preliminary_innovation_analysis` | core | analysis of the paper's innovative modules / framework-level innovation |
| 12 | `research_question_1` | core | research question RQ1 (always present) |
| 13 | `simplified_research_question_1` | auxiliary | keyword-rich short form of RQ1 (for search/embedding) |
| 14 | `solution_1` | core | step-by-step solution to RQ1 |
| 15 | `simplified_solution_1` | auxiliary | keyword-rich short form of SOL1 |
| 16 | `research_question_2` | core | RQ2 (always present) |
| 17 | `simplified_research_question_2` | auxiliary | short form of RQ2 |
| 18 | `solution_2` | core | solution to RQ2 |
| 19 | `simplified_solution_2` | auxiliary | short form of SOL2 |
| 20 | `research_question_3` | core | RQ3 (77.4% of papers) |
| 21 | `simplified_research_question_3` | auxiliary | short form of RQ3 |
| 22 | `solution_3` | core | solution to RQ3 |
| 23 | `simplified_solution_3` | auxiliary | short form of SOL3 |
| 24 | `research_question_4` | core | RQ4 (12.0% of papers) |
| 25 | `simplified_research_question_4` | auxiliary | short form of RQ4 |
| 26 | `solution_4` | core | solution to RQ4 |
| 27 | `simplified_solution_4` | auxiliary | short form of SOL4 |
| 28 | `framework_summary` | core | structured overview (200–300+ words) of the paper's framework |

### How 21 semantic units map to 28 columns

The paper (§3.1) counts **21 semantic units** per paper: 8 metadata attributes + 12 core-content attributes (`core_problem`, `related_work`, `preliminary_innovation_analysis`, RQ1–4, SOL1–4, `framework_summary`) + 1 type of auxiliary attributes (the `simplified_*` representations, stored as 8 helper columns). 8 + 12 + 1 = 21 units; flattened to columns: 8 + 12 + 8 = 28.

### Completeness & distributions

| Field(s) | Non-empty | Coverage |
|---|---:|---:|
| All 8 metadata except `venue` | 26,917 | 100% |
| `venue` | 16,493 | 61.3% |
| `core_problem`, `related_work`, `preliminary_innovation_analysis`, `framework_summary`, RQ1–2, SOL1–2 (+ simplified) | 26,917 | 100% |
| RQ3 / SOL3 (+ simplified) | 20,832 | 77.4% |
| RQ4 / SOL4 (+ simplified) | 3,243 | 12.0% |

- RQs per paper: 2 → 6,085 papers; 3 → 17,589; 4 → 3,243; total **77,909** RQ/SOL pairs.
- Average character lengths (non-empty): `abstract` 1,136; `core_problem` 165; `related_work` 1,708; `preliminary_innovation_analysis` 781; `research_question_k` ~160; `solution_k` ~1,000–1,030; `framework_summary` 1,517.

## Intended use

- Retrieval / RAG over fine-grained scientific knowledge (paper → RQ → solution).
- Knowledge-graph construction (PAP–RQ–SOL nodes and `has_rq` / `has_sol` edges) and cross-paper relation mining (`related` / `inspired`).
- Benchmarking automated scientific hypothesis generation (the paper uses 150 diverse RQs: 50 validation / 100 held-out test).

## Quality notes & limitations

- **LLM-extracted annotations**: all core/auxiliary fields were produced by a fine-tuned Qwen3 model (seed-annotated with a commercial LLM API, Kappa = 0.85 on the reviewed seed set). Despite quality control (prompt echoing detection, continuation, field validation, dedup), errors or omissions are possible — verify before critical use.
- **Metadata & abstracts** come from public sources and may contain inconsistencies (e.g., author name formats, arXiv vs. proceedings DOIs; the `venue` field is only partially populated).
- **Citation counts** are a 2025 snapshot from Semantic Scholar and keep changing.
- **Coverage**: five NLP/AI venues, 2019–2024; other fields/venues/years are out of scope.
- **Count discrepancy**: the paper reports 76,933 RQ / 76,933 SOL nodes in the FIG; the CSV contains 77,909 non-empty RQ/SOL pairs (976 difference). Graph construction applies deduplication/filtering. See [FAQ](FAQ.md).
- **Language**: English only.

## Licensing & attribution

- The dataset and annotations are released under **CC BY-NC 4.0** (non-commercial research with attribution; see [`../LICENSE-DATA`](../LICENSE-DATA)).
- Bibliographic metadata and abstracts remain subject to the terms of the original sources (ACL Anthology, AAAI, Semantic Scholar, CrossRef). Paper PDFs are **not** redistributed.
- If you believe content should be corrected or removed, please open an issue in this repository.

## Citation

See `CITATION.cff` / README §Citation. Please cite the FIG-MAC paper (arXiv:2611.33563, NLPCC 2026) and link this repository.
