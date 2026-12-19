# Pipeline — From Raw Papers to the Fine-grained Inspiration Graph

This document describes the data-construction pipeline behind FIG-MAC (paper §3.1 and §4.1). It complements the code under `src/`.

```text
Collection → Seed annotation → SFT → Inference samples → vLLM inference → Post-processing → FPD → FIG (Neo4j + FAISS) → Relations & reasoning
```

## 0. Metadata collection & PDF download

- **Sources**: ACL Anthology (`aclanthology.org`), AAAI (`ojs.aaai.org`), DBLP; crawling via Firecrawl; citation counts via the Semantic Scholar API (with rate limiting / backoff).
- **Storage**: MySQL database `academic_papers_db` (tables: `conferences`, `venues`, `papers`, `authors`, `paper_authors`, `awards`). 31,978 paper records were collected (AAAI, ACL, EMNLP, NAACL, EACL; 2019–2024).
- **PDFs**: multi-strategy downloader with resume support, health checks and rate control. ~31,458 PDFs downloaded (99.98% of targets), stored by venue–year–track.
- **Output**: metadata table + local PDF corpus.

## 1. Seed annotation (cold start)

- **Input**: ~400 seed PDFs (424 PDFs → 399 converted markdown files; 423 usable samples).
- **Method**: PDF content extracted, sent to a commercial LLM API (Gemini 2.5 Pro / Flash) together with the extraction prompt (`prompts/entity_extraction.txt`, `prompts/entity_extraction_v1.txt`).
- **Target schema**: 21 fine-grained fields — core problem, related work, preliminary innovation analysis, up to 4 research questions (+ simplified), up to 4 solutions (+ simplified), framework summary, plus bibliographic metadata.
- **Quality control**: echo detection, incomplete-output continuation, field validation, text chunking (6,000 chars) for long inputs.
- **Output**: ~420 high-quality seed samples used for SFT (and ~400 human-annotated/reviewed samples for relation classification; Kappa = 0.85).
- **Code**: `src/seed_annotation/` (`gemini_client.py`, `gpt_client.py`, `qwen_client.py`, `qwen_file_chat_fixed.py`, `extract_from_paper_final.py`, `create_dataset.py`, `token_filter.py`, `verify.py`, …).

## 2. Supervised fine-tuning (SFT)

- **Framework**: [Unsloth](https://github.com/unslothai/unsloth) + LoRA (4-bit), Qwen3 base models.
- **Typical configuration** (see `src/sft/train_lora.py`):
  - LoRA: `r=64`, `lora_alpha=128`, `lora_dropout=0.2`, `bias="none"`, target modules `q_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`.
  - Training: batch size 1, gradient accumulation 16, 4 epochs, lr `3e-5`, cosine schedule, weight decay 0.01, max sequence length up to 25k tokens.
- **Two model families**:
  1. **Semantic-unit extractor** — fine-tuned Qwen3 (LoRA adapter, e.g. 14B adapter in our runs) to parse a paper into the 21 units.
  2. **Relation classifier** — fine-tuned **Qwen3-8B** to classify candidate paper/entity pairs into `RELATED` / `INSPIRED` / `NONE` (see [RELATION_AND_REASONING.md](RELATION_AND_REASONING.md)).
- **Code**: `src/sft/train_lora.py`, `src/relation_reasoning/train/`.

## 3. Inference sample construction

- Every PDF is parsed into plain text with Unstructured.io (fast / hi_res OCR strategies) and wrapped into vLLM chat-format JSON samples with the extraction prompt.
- Samples are filtered by token length (3k–25k tokens); outputs beyond the context budget were excluded.
- **Code**: `src/inference/pdf_to_json_dataset.py`, `src/inference/inference_controller.py`.

## 4. High-throughput inference (vLLM)

- **Model serving**: vLLM with the base model + LoRA adapter (max model length 32,768; `gpu_memory_utilization=0.95`; bfloat16; 12 concurrent sequences).
- **Decoding**: temperature 0.0, top_p 1.0, max_tokens 4400, stop on `<|im_end|>`.
- **Throughput**: ~2 s/sample, ~12 concurrent → ~15 h for ~27.5k samples on a single GPU node.
- **Code**: `src/inference/vllm_inference.py`, `src/inference/inference_controller.py`.

## 5. Post-processing (JSON → Markdown → CSV → metadata matching)

1. **JSON → Markdown** (`extract_generated_text.py`, `json_to_markdown.py`): extract the generated text, validate, convert to structured Markdown (~27.4k files).
2. **Markdown → CSV** (`extract_md_to_csv.py`): parse the 21 fields into a structured CSV per venue (~27.1k rows).
3. **Metadata matching** (`csv_database_matcher.py`, `batch_csv_database_matcher.py`, `batch_citation_crawler.py`): match each row to the MySQL metadata by DOI first, then by PDF URL (handling AAAI and legacy formats), and backfill title, authors, year, conference, venue, citation count, abstract.
4. **Cleaning & checks** (`comprehensive_data_cleaner.py`, `data_quality_checker.py`, `encoding_corruption_checker.py`, `remove_empty_field_papers.py`, `paper_internal_duplication_analyzer.py`, `check_citation_count_field.py`): remove empty/broken rows, deduplicate papers, fix encodings, verify required fields.
5. **Final output**: `all_merged.csv` — **26,917 rows × 28 columns**, keyed by DOI.

## 6. Knowledge graph & vector index

- **Neo4j FIG** (paper §3.1): heterogeneous graph with three node types — `PAP` (papers), `RQ` (research questions), `SOL` (solutions) — and hierarchical relations `r_has_rq` (PAP → RQ), `r_has_sol` (RQ → SOL), plus cross-paper relations `r_related`, `r_inspired` (SOL → RQ).
- **Neo4j setup**: `src/graph/docker-compose.yml` (Neo4j 5.20), graph construction / conversion scripts `build_custom_kg.py`, `process_data.py`, `neo4j_to_json_converter.py`, `text_matcher.py`, Cypher snippets in `cyper_command.txt`.
- **FAISS index**: 26,917 paper embeddings (Qwen `text-embedding-v2`, 1536-d); layered indexes under `paper/`, `research_question/`, `solution/`.
- Paper-reported graph statistics: 26,917 `PAP`, 76,933 `RQ`, 76,933 `SOL` nodes.

## 7. Cross-paper relations & inspired reasoning

See [RELATION_AND_REASONING.md](RELATION_AND_REASONING.md). In short: candidate pairs by embedding similarity → fine-tuned Qwen3-8B three-class classification (`RELATED` / `INSPIRED` / `NONE`) → for `INSPIRED` edges, a fine-tuned Qwen2.5-7B generates a natural-language explanation of how a solution in one paper can inspire the research question of another.

## 8. Downstream: RGCN link prediction & multi-agent reasoning

Not part of this repository — see the [group repository](https://github.com/SiyuanChenToDo/FIG-MAC-Fine-grained-Inspiration-Graph-Empowered-Multi-Agent-Collaboration-for-Automated-Scientific): 2-layer RGCN (hidden 256) + DistMult decoder for `inspired` link prediction (validation MRR 0.4563 / test MRR 0.4599), ontology-guided hybrid reasoning and the role-specialized multi-agent framework.

## Environment notes

- `env/environment.yml` — conda environment exported from the inference workspace.
- `env/vllm_requirements.txt`, `env/setup_conda_env.sh` — vLLM dependency notes/setup script.
- All paths / credentials in the code are placeholders; configure them for your own environment.
