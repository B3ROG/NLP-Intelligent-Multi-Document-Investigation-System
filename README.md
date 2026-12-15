# Intelligent Multi-Document Investigation System (financial intelligence, SEC EDGAR)

NLP examination WS2026. A system that ingests heterogeneous filings, retrieves evidence adaptively, combines
facts across documents, separates supported facts / inferences / conflicts / missing information, and verifies
every claim before answering (or abstains).

## 1. Setup
```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```
Hardware used: CPU only (no GPU). Embedding the 9.5k chunks takes ~16 min; NLI fine-tuning ~17-20 min.
Models are downloaded automatically from the Hugging Face Hub on first use
(`BAAI/bge-small-en-v1.5`, `cross-encoder/nli-deberta-v3-xsmall`, optionally `sentence-transformers/all-MiniLM-L6-v2`).

## 2. Data (acquisition, not redistributed)
Public SEC EDGAR filings of AAPL, MSFT, AMZN, NVDA, META, TSLA: 10-K/10-Q (HTML), 8-K earnings exhibits (HTML),
XBRL company facts (JSON). Provenance and limitations: `DATASET.md`. Re-create with
```
py setup_and_fetch.py --email YOUR_EMAIL        # SEC requires a contact e-mail in the User-Agent
```
(`data/raw/manifest.json` lists every downloaded document.) Uploaded files may also be PDF or TXT.

## 3. Reproduce, step by step (repo root)
| Step | Command | Output |
|---|---|---|
| Parse, chunk, classify, de-duplicate | `py src\ingest\parse_and_chunk.py build` | `data/processed/` (chunks, signatures, classifier, `doctype_eval.json`, `dedup_eval.json`) |
| Entities and relations | `py src\nlu\extract_entities.py` | `entities.jsonl`, `entity_index.json`, `eval/relations_sample.csv` |
| NLI data | `py src\nlu\make_nli_data.py` | `data/nli/*.jsonl`, `eval/real_nli_candidates.csv` (label the `label` column by hand) |
| NLI baselines + fine-tuning | `py src\nlu\train_nli.py` | `models/nli-finetuned`, `eval/nli_results.json`, `eval/nli_predictions_real.csv` |
| Evaluation queries | `py src\eval\make_eval_queries.py auto` ... fill `eval/manual_queries.csv` ... `merge` | `eval/queries.jsonl` |
| Retrieval evaluation + ablation | `py src\eval\evaluate_retrieval.py` | `eval/retrieval_results_base.json` |
| Resource experiments (~1 h) | `powershell -ExecutionPolicy Bypass -File run_experiments.ps1` | `eval/retrieval_results_{hnsw,minilm,chunk100,chunk400}.json` |
| Pipeline + verifier evaluation | `py src\eval\evaluate_pipeline.py --nli` | `eval/pipeline_results.json` |
| Failure analysis | `py src\eval\failure_report.py` | `eval/failure_analysis.md` |

All random seeds are fixed (13 for NLI data/training, 7 for queries, 11 for verifier corruptions).

## 4. Run the application
```
streamlit run src\app\app.py
```
* **Ask** - answer, supported facts with source chunk, inferences, conflicting evidence, missing information,
  uncertainty, verification status, evidence inspector, optional single-retrieval baseline.
* **Compare retrieval strategies** - BM25, dense, hybrid, temporal, auto side by side plus the router's plan.
* **Add documents** - upload HTML/PDF/TXT/JSON; only the new document is parsed, classified, de-duplicated,
  entity-extracted and indexed (no rebuild).

Questions that name a company, a metric and a period (e.g. "What was Tesla's net income for the three months ended
September 30, 2025?") are decomposed and verified. Other questions return ranked passages and no verified claim.

## 5. Layout
```
setup_and_fetch.py          data download + repo scaffold
src/ingest/parse_and_chunk.py   parsing, chunking, doc-type classifier, MinHash/LSH near-duplicates, incremental add
src/retrieval/retrieval.py      BM25 (from scratch), dense (flat/HNSW), temporal/entity filters, relation index, router, RRF
src/nlu/                        make_nli_data.py, train_nli.py, extract_entities.py
src/reasoning/pipeline.py       decomposition, evidence typing, verifier, abstention
src/eval/                       query builder, retrieval/pipeline evaluation, failure report
src/app/app.py                  Streamlit application
```

## 6. Known limitations (see the technical report)
* Verified answers cover structured questions (company + metric + period) answered from XBRL facts; the answer
  generator is extractive/template-based (no generative LLM).
* Evaluation queries share their template family with the question parser, so pipeline accuracy is optimistic.
* The fine-tuned NLI model was fully fine-tuned (not LoRA) on synthetic financial pairs and generalises poorly to real
  sentences (see `eval/nli_results.json`); numeric claims are therefore verified deterministically.
* Entity/relation extraction is rule-based with low recall; precision measured on a 40-item human sample.
* 8-K earnings exhibits could not be matched for NVDA and META; XBRL covers all six companies.

## 7. AI usage
See `AI_USAGE.md`.
