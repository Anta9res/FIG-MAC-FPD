# FAQ & Notes on Numbers

The paper (**arXiv:2611.33563**, NLPCC 2026) is the authoritative source for the method and results. Some numbers differ slightly from older internal documents or from the released CSV; this page explains every known difference.

## 1. RQ / SOL counts: paper 76,933 vs. CSV 77,909

- The paper reports **76,933** `RQ` nodes and **76,933** `SOL` nodes in the FIG.
- `all_merged.csv` has **77,909** non-empty RQ/SOL pairs (sum over `research_question_1..4`: 26,917 + 26,917 + 20,832 + 3,243).
- Difference: **976**. Graph construction applies deduplication/filtering (e.g. identical or near-identical RQs across papers), so the node count in Neo4j is slightly smaller than the raw CSV count. An earlier snapshot quoted 77,906 nodes / 26,916 papers.

## 2. 21 semantic units vs. 28 CSV columns

Paper §3.1 counts **21 semantic units** per paper:

- 8 metadata attributes: DOI, title, authors, year, conference, venue, citation count, abstract;
- 12 core-content attributes: core problem, related work, preliminary innovation analysis, RQ1–RQ4, SOL1–SOL4, framework summary;
- 1 type of auxiliary attribute: the `simplified_*` search helpers.

In the CSV, the auxiliary type is stored as 8 columns (`simplified_research_question_1..4`, `simplified_solution_1..4`), giving 8 + 12 + 8 = **28 columns**.

## 3. Model names: Qwen3-8B vs. Qwen3-14B vs. Qwen2.5-7B

- **Relation classification** (cross-paper `related` / `inspired` / none): fine-tuned **Qwen3-8B** (paper §3.1).
- **Semantic-unit extractor**: the paper says "a fine-tuned Qwen-based LLM". In our implementation this was a LoRA-tuned Qwen3 model (configurable; our runs used Qwen3-14B adapters — older docs and `env/` reflect that; a training config also contains a legacy Qwen3-32B path string).
- **Inspired-reasoning generation**: fine-tuned **Qwen2.5-7B**.
- **Backbone LLM for hypothesis generation / evaluation**: Qwen-Max (paper experiments).
- **Embedding model**: Qwen `text-embedding-v2`, 1536-d.

## 4. 26,916 vs. 26,917 papers

Older internal docs and the November-2025 relation snapshot quote **26,916** papers (because the relation pipeline used a 26,916-paper FAISS snapshot). The final released CSV contains **26,917** rows, all with unique DOIs. 26,917 is the number reported in the paper.

## 5. Why are PDFs / the paper PDF not included?

- The paper's copyright belongs to the publisher (NLPCC 2026 proceedings, Springer); please use the arXiv/OpenReview links.
- The ~31k source PDFs are copyrighted by their respective venues/authors and are not redistributed. Only bibliographic metadata, abstracts and model-extracted annotations are released.

## 6. Citation counts & years

- `citationcount` is a **2025 snapshot** from Semantic Scholar; values will drift.
- Year range is **2019–2024**; venues are AAAI, ACL, EMNLP, NAACL, EACL. (Some internal notes say "4 venues, 2021–2025" for a subset task; the released dataset is the full five-venue 2019–2024 corpus.)

## 7. Is the dataset human-verified?

- Seed annotations (~400 papers) were produced with a commercial LLM API and reviewed; Kappa = 0.85 is reported for the manually annotated/reviewed set; relation labels were annotated by three experts.
- The remaining corpus was annotated automatically by the fine-tuned model with automated quality checks. Treat the fields as **silver-standard** and verify before critical use.

## 8. Which license applies to what?

- Code (`src/`, `prompts/`, `env/`): **MIT**.
- Dataset and annotations (`all_merged.*`, `data/sample/`, `docs/`): **CC BY-NC 4.0** (non-commercial research with attribution).
- Metadata/abstracts: original sources' terms apply; contact us via an issue for corrections/removals.

## 9. Where is the rest of FIG-MAC?

The ontology-guided hybrid reasoning, role-specialized multi-agent framework and RGCN/DistMult link prediction live in the [group repository](https://github.com/SiyuanChenToDo/FIG-MAC-Fine-grained-Inspiration-Graph-Empowered-Multi-Agent-Collaboration-for-Automated-Scientific). This repository covers the data engine (FPD + FIG construction).
