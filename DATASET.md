# Dataset documentation

## 1. Summary

| | |
|---|---|
| Domain | Financial intelligence |
| Source | U.S. Securities and Exchange Commission, EDGAR (https://www.sec.gov/edgar) |
| Companies | Apple (AAPL), Microsoft (MSFT), Amazon (AMZN), NVIDIA (NVDA), Meta (META), Tesla (TSLA) |
| Documents | 52 (46 filings + 6 XBRL files), about 1.30 million words |
| Period covered | Filings published 2024-2026; XBRL facts used from period end 2024-01-01 (training pairs for the NLI model use facts from 2020 onwards) |
| Language | English |
| Date accessed | 11 December 2026 (download with `setup_and_fetch.py`; update this line if you re-ran it later) |
| Personal / confidential data | None used (see section 5) |

## 2. Provenance and legal basis

All documents are public regulatory filings obtained from SEC EDGAR, which the SEC publishes as public information. Access followed the SEC's fair-access rules for automated downloads: a User-Agent header identifying the requester with a contact e-mail address, and fewer than 10 requests per second (the script pauses 0.2 s between requests). See https://www.sec.gov/os/accessing-edgar-data.

The raw filings are **not redistributed** with the submission. `setup_and_fetch.py` re-downloads exactly the documents listed in `data/raw/manifest.json` (ticker, form, accession number, filing date, report date, local path). The data is used for non-commercial coursework only.

## 3. Scope

| Source type | Format | Documents | Words | How selected |
|---|---|---|---|---|
| 10-K annual reports | HTML (inline XBRL) | 12 | 646,765 | the two most recent per company |
| 10-Q quarterly reports | HTML (inline XBRL) | 18 | 561,694 | the three most recent per company |
| 8-K earnings exhibits | HTML | 16 | 74,201 | up to four most recent 8-K filings per company with an exhibit named `ex99`/`ex-99` (AAPL 4, MSFT 4, AMZN 4, TSLA 4; none matched for NVDA and META) |
| XBRL company facts | JSON (SEC API `companyfacts`) | 6 | 17,184 (after verbalisation) | one per company |
| **Total** | | **52** | **1,299,844** | |

Documents per company: AAPL 10, MSFT 10, AMZN 10, TSLA 10, NVDA 6, META 6.
Extra file types (PDF, plain text) are supported by the ingestion code for uploaded documents but are not part of the development corpus.

After chunking (200 words, 40-word overlap) the corpus has **9,505 chunks**; 3,107 (32.7%) are flagged as near-duplicates of an earlier chunk.

## 4. Preprocessing

1. **HTML to text** (`src/ingest/parse_and_chunk.py`): lxml/BeautifulSoup; scripts, styles, hidden inline-XBRL header blocks and `display:none` elements removed; each table row flattened to one line (`label | value | value`); non-breaking spaces and repeated whitespace normalised; lines consisting only of a page number dropped.
2. **XBRL JSON to text**: for 11 US-GAAP concepts (revenues, revenue from contracts with customers, gross profit, operating income, net income, R&D expense, assets, liabilities, stockholders' equity, cash and cash equivalents, diluted EPS is not used) only USD values reported in 10-K/10-Q forms with period end on or after 2024-01-01 are kept. Each fact becomes one sentence containing company, concept, value, period start and end, fiscal period and filing form/date, so it can be retrieved and verified like text.
3. **Chunking**: 200 words with 40-word overlap (chunk size is an experimental variable: 100 and 400 words were also built).
4. **Metadata per chunk**: ticker, document type, source type, filing date, report date, document id, chunk index, word count, near-duplicate flag.
5. **Near-duplicate flags**: MinHash (128 permutations, 5-word shingles) with LSH banding, threshold 0.7. Flagged chunks are kept; results collapse a duplicate only when its numbers are identical to the original's (2,319 identical-number duplicates vs 788 with different numbers).
6. **Document-type classifier** (TF-IDF + logistic regression) for uploaded documents without metadata.
7. **Entities and relations**: spaCy `en_core_web_sm` on text chunks; exact fact triples from structured chunks.

## 5. Personal data

SEC filings name executives, directors and other officers in their official capacity. These names are public regulatory disclosures and no other personal data is used. No confidential data, scraped private data or personally identifying information beyond this was collected.

## 6. Derived datasets (created for this project)

| Dataset | Content | Size | Notes |
|---|---|---|---|
| NLI training / dev / test (synthetic) | premise-hypothesis pairs generated from XBRL facts with correct-by-construction labels (entailment, contradiction, neutral for period / scope / entity / metric differences) | 3,537 / 450 / 600 pairs | split by company: train AAPL, MSFT, AMZN, NVDA; dev META; test TSLA (`src/nlu/make_nli_data.py`, seed 13) |
| NLI real-text test set | real sentences from the filings with generated hypotheses | 108 pairs (11 entailment, 11 contradiction, 86 neutral) | labels assigned automatically and then audited; never used for training or tuning. [CHECK: describe the audit - who checked, how many rows, how many labels changed] |
| Evaluation queries | questions with answers and gold evidence specifications | 54 (46 answerable, 8 unanswerable); dev 20 / test 34 | 35 answers computed from XBRL, 11 written from the filings, 8 unanswerable by construction (`eval/queries.jsonl`) |
| Entity / relation extraction | entities and relation triples per chunk | 2,351 indexed entities, 215 text relations, 876 fact triples | measured relation precision 3/40 (see report) |

## 7. Known limitations

- **Coverage:** six large US technology companies, about two years of filings, English only. Findings may not transfer to other sectors, smaller issuers or other languages.
- **Missing exhibits:** automatic 8-K matching found no earnings exhibits for NVIDIA and Meta; their structured XBRL facts and 10-K/10-Q filings are present.
- **Heterogeneous exhibits:** 8-K exhibits vary (for example one Microsoft exhibit has 25,120 words and is not a press release), so the label `press_release` is approximate.
- **Company names:** filings refer to "we" and "the Company", so company names rarely occur in chunk text; company identity comes from metadata.
- **Fiscal calendars:** Apple uses 52/53-week quarters and NVIDIA a fiscal year ending in January, so period end dates differ from calendar quarter ends and cross-company comparisons are limited to companies sharing the same period end.
- **Restatements and duplicates:** XBRL facts can be repeated or restated across filings; the pipeline uses the latest filing and reports conflicting values.
- **Tables:** HTML tables are flattened to text, so some multi-column layouts lose their structure.
- **Synthetic NLI data:** templated language; models trained on it do not transfer well to real sentences (see report).
- **Evaluation relevance** is defined by answer-string matching, which can credit coincidental matches and miss paraphrased evidence.
- **XML warning:** one source file is XML parsed with an HTML parser; this only produces a harmless warning.

## 8. Reproduction

```
py setup_and_fetch.py --email YOUR_EMAIL
py src\ingest\parse_and_chunk.py build
```
The remaining steps are listed in `README.md`.
