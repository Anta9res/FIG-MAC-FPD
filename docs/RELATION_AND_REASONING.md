# Cross-paper Relations & Inspired Reasoning

FIG-MAC's FIG contains **cross-paper relations** in addition to the hierarchical `has_rq` / `has_sol` edges:

- `r_related` — semantically similar entities across papers;
- `r_inspired` — `SOL_i → RQ_j`: the solution proposed in paper *P_i* serves as a conceptual or methodological precursor to the research question posed in paper *P_j* (the two papers need not share a citation link).

The paper (§3.1) describes the methodology: candidate pairs are labelled by three experts into **Related / Inspired / Irrelevant**, pruned by a similarity threshold, and classified by a **fine-tuned Qwen3-8B** model. This directory contains the corresponding implementation and prompts. The quantitative details below are taken from the project's internal report (Nov 2025) and **complement** the paper.

## Stage 1 — three-class relation classification

| Item | Value |
|---|---|
| Human annotation | 1,500 labelled pairs from three annotators: `NONE` 775 (51.7%), `RELATED` 464 (30.9%), `INSPIRED` 261 (17.4%) |
| Candidate generation | pure embedding similarity (Qwen `text-embedding-v2`, 1536-d); best weighting: 40% abstract / 60% core problem; threshold chosen on annotated data |
| Candidate pairs scored | 1,977,120 |
| Classifier | fine-tuned **Qwen3-8B** (LoRA SFT), two prompts for different similarity bands: **v8** (high similarity) / **v9** (lower similarity) |
| Valid relations kept | **1,809,779** — `RELATED` 70.16%, `INSPIRED` 29.84% |
| Coverage | all 26,916 papers of the November-2025 snapshot (avg. 116.9 relations per paper, in + out) |

## Stage 2 — INSPIRED reasoning generation

For each `INSPIRED` edge (540,005 relations), the pipeline generates a short technical explanation of *how the methods/ideas of Paper B could technically inspire or assist in solving the research problem of Paper A*:

- Model: fine-tuned **Qwen2.5-7B** (trained on English-translated reasoning data);
- Prompts: `prompts/inspired_reasoning_v1.txt` → refined `prompts/inspired_reasoning_v3.txt`;
- Output: JSON with a `reasoning` field (see `src/relation_reasoning/Reasoning/`).

## Prompts

| File | Purpose |
|---|---|
| `prompts/relation_classification_v1.txt` | early relation-evaluation prompt |
| `prompts/relation_classification_v8.txt` | three-class classification, high-similarity band |
| `prompts/relation_classification_v9.txt` | three-class classification, lower-similarity band |
| `prompts/inspired_reasoning_v1.txt` | reasoning generation, v1 |
| `prompts/inspired_reasoning_v3.txt` | reasoning generation, v3 (used in production) |

## Code map

| Path | Role |
|---|---|
| `src/relation_reasoning/Paper_Relationship/inference_dataset/` | build relation-classification inference datasets (sharded 1–14) |
| `src/relation_reasoning/Paper_Relationship/stage_10/` | embedding-weight & threshold experiments, candidate filtering (top-k), sample generation, prediction analysis |
| `src/relation_reasoning/Reasoning/reasoning/` | INSPIRED reasoning dataset construction, inference, retries, validation and merge reports (`stage_*`) |
| `src/relation_reasoning/train/` | LoRA SFT preprocessing / training for the relation classifier (`preprocess_v8_balanced.py`, `preprocess_v9_balanced.py`, `preprocess_v9_standard.py`, `train_lora.py`) |
| `src/relation_reasoning/relation_pipeline/` | end-to-end scripts recovered from the working directory: `build_cross_paper_edges.py` (query Neo4j & create cross-paper edges with LLM triage), `prepare_paper_relation_data.py`, `prepare_test_data*.py`, `prepare_balanced_test_v9.py`, `final_evaluation_agent.py`, plus the relation-count report |

## Data artifacts (not in this repository)

The large intermediate artifacts stay on the author's local archive and are not published:

- `corrected_predictions_with_reasoning_20251112_final.csv.gz` (1.18 GB) — final relation predictions with reasoning;
- `inference_results_v3_dataset_01..04/` — sharded reasoning outputs;
- LoRA adapters for relation classification (`lora_adapter_v8_*`, `lora_adapter_v9_*`, …).

They can be regenerated from the pipeline with the FPD dataset and the prompts above.
