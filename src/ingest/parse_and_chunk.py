"""
Step 2: parse -> chunk -> classify -> near-duplicate detection (requirement A).

Put this file at src/ingest/parse_and_chunk.py and run from the repo root:

    py src/ingest/parse_and_chunk.py build                      # full build
    py src/ingest/parse_and_chunk.py build --chunk-size 100 --out data/processed_c100
    py src/ingest/parse_and_chunk.py add path/to/new_file.html --ticker AAPL
    (add: incremental - only the new document is parsed/chunked/deduplicated)

Design notes (for the report / oral exam)
- Text representation: tables are flattened row-wise ("cell | cell") so numbers stay
  next to their labels; hidden iXBRL header blocks are removed (they are noise).
- Chunking: ~200 words with 40-word overlap. Chunk size is a parameter because it is
  one of the experiments in requirement G.
- XBRL JSON is verbalised into sentences (one fact per line, incl. period start/end),
  so retrieval and NLI can treat structured data like text. Year-to-date vs. quarterly
  facts for the same concept are exactly the "period difference" cases for requirement E.
- Doc classifier: TF-IDF + logistic regression. Labels come from SEC form metadata, so on
  the corpus it is a sanity check; its real purpose is classifying UPLOADED documents
  that arrive without metadata.
- Near-duplicates: MinHash (128 permutations) on 5-word shingles + LSH banding
  (32 bands x 4 rows), implemented from scratch. Est. Jaccard = fraction of equal
  signature positions (unbiased estimator of the true Jaccard similarity).
"""
import argparse
import json
import pickle
import re
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from bs4 import BeautifulSoup

RAW = Path("data/raw")
N_PERM, BANDS, P = 128, 32, 2**31 - 1
_rng = np.random.RandomState(42)
A = _rng.randint(1, P, N_PERM, dtype=np.int64)
B = _rng.randint(0, P, N_PERM, dtype=np.int64)

CONCEPTS = [
    "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "GrossProfit",
    "OperatingIncomeLoss", "NetIncomeLoss", "EarningsPerShareDiluted",
    "ResearchAndDevelopmentExpense", "Assets", "Liabilities", "StockholdersEquity",
    "CashAndCashEquivalentsAtCarryingValue",
]


# ----------------------------------------------------------------- parsing
def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for t in soup(["script", "style"]):
        t.decompose()
    for t in soup.find_all("ix:header"):          # hidden iXBRL block
        t.decompose()
    for t in soup.find_all(style=re.compile(r"display:\s*none", re.I)):
        t.decompose()
    for tr in list(soup.find_all("tr")):          # keep table rows on one line
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
        cells = [c for c in cells if c and c not in {"$", ")", "%", "("}]
        tr.replace_with(soup.new_string(" | ".join(cells) + "\n"))
    text = soup.get_text("\n").replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if ln and not re.fullmatch(r"\d{1,3}", ln)]  # page numbers
    return "\n".join(lines)


def pdf_to_text(path: Path) -> str:
    from pypdf import PdfReader  # pip install pypdf
    return "\n".join((pg.extract_text() or "") for pg in PdfReader(str(path)).pages)


def xbrl_to_text(path: Path, ticker: str):
    d = json.loads(path.read_text(encoding="utf-8"))
    gaap = d.get("facts", {}).get("us-gaap", {})
    lines, latest = [], ""
    for concept in CONCEPTS:
        for unit, rows in gaap.get(concept, {}).get("units", {}).items():
            seen = set()
            for r in sorted(rows, key=lambda r: (r["end"], r.get("start", ""))):
                if r.get("form") not in ("10-K", "10-Q") or r["end"] < "2024-01-01":
                    continue
                key = (r.get("start"), r["end"], r["val"])
                if key in seen:
                    continue
                seen.add(key)
                period = (f"for the period {r['start']} to {r['end']}" if r.get("start")
                          else f"as of {r['end']}")
                lines.append(f"{ticker} {concept} was {r['val']:,} {unit} {period} "
                             f"(fiscal year {r.get('fy')} {r.get('fp')}, reported in "
                             f"Form {r['form']} filed {r['filed']}).")
                latest = max(latest, r["filed"])
    return "\n".join(lines), latest


def chunk_text(text: str, size=200, overlap=40):
    units = []
    for line in text.split("\n"):
        w = line.split()
        for i in range(0, len(w), size):
            units.append(w[i:i + size])
    chunks, cur = [], []
    for u in units:
        if cur and len(cur) + len(u) > size:
            chunks.append(" ".join(cur))
            cur = cur[-overlap:] if overlap else []
        cur = cur + u
    if cur and (not chunks or len(cur) > overlap):
        chunks.append(" ".join(cur))
    return chunks


# ------------------------------------------------------------ near-duplicates
def minhash(text: str, k=5) -> np.ndarray:
    w = text.lower().split()
    sh = {zlib.crc32(" ".join(w[i:i + k]).encode()) % P for i in range(max(1, len(w) - k + 1))}
    x = np.fromiter(sh, dtype=np.int64)
    return ((A[:, None] * x[None, :] + B[:, None]) % P).min(axis=1)


class DupIndex:
    def __init__(self):
        self.buckets, self.sigs = defaultdict(list), []

    def _keys(self, sig):
        r = N_PERM // BANDS
        return [(b, sig[b * r:(b + 1) * r].tobytes()) for b in range(BANDS)]

    def query(self, sig, thr):
        cands = set()
        for k in self._keys(sig):
            cands.update(self.buckets.get(k, ()))
        best, bj = None, 0.0
        for c in cands:
            j = float((self.sigs[c] == sig).mean())
            if j > bj:
                best, bj = c, j
        return (best, bj) if bj >= thr else (None, bj)

    def add(self, sig):
        i = len(self.sigs)
        self.sigs.append(sig)
        for k in self._keys(sig):
            self.buckets[k].append(i)
        return i


def eval_dedup(chunks, sigs, out, n=150, seed=0):
    """Synthetic evaluation: perturbed copies (positives) vs random distinct pairs (negatives)."""
    rng = np.random.RandomState(seed)
    pool = [i for i, c in enumerate(chunks) if c["n_words"] >= 100]
    pick = rng.choice(pool, size=min(n, len(pool)), replace=False)
    thrs = [0.5, 0.6, 0.7, 0.8, 0.9]
    res = {"thresholds": thrs, "recall": {}, "false_positive_rate": None}
    for rate in (0.02, 0.05, 0.10):
        js = []
        for i in pick:
            w = [x for x in chunks[i]["text"].split() if rng.rand() > rate]
            js.append(float((minhash(" ".join(w)) == sigs[i]).mean()))
        res["recall"][str(rate)] = [float(np.mean(np.array(js) >= t)) for t in thrs]
    neg = []
    while len(neg) < n:
        a, b = rng.choice(len(chunks), 2, replace=False)
        if chunks[a]["text"] != chunks[b]["text"]:
            neg.append(float((sigs[a] == sigs[b]).mean()))
    res["false_positive_rate"] = [float(np.mean(np.array(neg) >= t)) for t in thrs]
    (out / "dedup_eval.json").write_text(json.dumps(res, indent=2))
    print("\nNear-duplicate detection (synthetic eval)  thresholds:", thrs)
    for r, v in res["recall"].items():
        print(f"  recall @ {float(r):.0%} words deleted:", [round(x, 2) for x in v])
    print("  false-positive rate on random pairs:", [round(x, 3) for x in res["false_positive_rate"]])
    return res


# --------------------------------------------------------------- classifier
def doc_label(m):
    return {"xbrl_json": "xbrl_json", "press_release": "press_release"}.get(m["type"], m.get("form"))


def train_doctype(texts, labels, out):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    X = [" ".join(t.split()[:3000]) for t in texts]
    pipe = make_pipeline(TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=30000),
                         LogisticRegression(max_iter=2000, C=5))
    k = min(5, min(labels.count(l) for l in set(labels)))
    pred = cross_val_predict(pipe, X, labels, cv=StratifiedKFold(k, shuffle=True, random_state=0))
    rep = classification_report(labels, pred, output_dict=True, zero_division=0)
    (out / "doctype_eval.json").write_text(json.dumps(
        {"cv_folds": k, "report": rep, "labels": sorted(set(labels)),
         "confusion": confusion_matrix(labels, pred, labels=sorted(set(labels))).tolist()}, indent=2))
    print(f"\nDoc-type classifier ({k}-fold CV) accuracy: {rep['accuracy']:.3f}")
    pipe.fit(X, labels)
    with open(out / "doctype_clf.pkl", "wb") as f:
        pickle.dump(pipe, f)


# ----------------------------------------------------------------- pipeline
def make_chunks(doc, text, size, overlap):
    return [{"chunk_id": f"{doc['doc_id']}::{i:04d}", "doc_id": doc["doc_id"], "chunk_idx": i,
             "ticker": doc["ticker"], "doc_type": doc["doc_type"], "source_type": doc["source_type"],
             "filing_date": doc["filing_date"], "report_date": doc["report_date"],
             "n_words": len(c.split()), "text": c, "dup_of": None, "dup_sim": None}
            for i, c in enumerate(chunk_text(text, size, overlap))]


def write_jsonl(path, rows, mode="w"):
    with open(path, mode, encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if path.exists() else []


def mark_duplicates(chunks, index, thr, sigs_out):
    for c in chunks:
        sig = minhash(c["text"])
        j, sim = index.query(sig, thr)
        if j is not None:
            c["dup_of"], c["dup_sim"] = j, round(sim, 3)   # j = global chunk row of the original
        index.add(sig)
        sigs_out.append(sig)


def build(out, size, overlap, thr):
    out = Path(out)
    (out / "texts").mkdir(parents=True, exist_ok=True)
    manifest = json.loads((RAW / "manifest.json").read_text())
    docs, chunks, texts, labels = [], [], [], []
    for m in manifest:
        p = Path(m["path"])
        if m["type"] == "xbrl_json":
            text, filed = xbrl_to_text(p, m["ticker"])
            m = {**m, "filing_date": filed or None}
        else:
            text = html_to_text(p.read_text(encoding="utf-8", errors="ignore"))
        if not text.strip():
            continue
        doc = {"doc_id": p.stem, "ticker": m["ticker"], "doc_type": doc_label(m), "source_type": m["type"],
               "filing_date": m.get("filing_date"), "report_date": m.get("report_date"),
               "path": str(p), "n_words": len(text.split())}
        (out / "texts" / f"{doc['doc_id']}.txt").write_text(text, encoding="utf-8")
        docs.append(doc), texts.append(text), labels.append(doc["doc_type"])
        chunks += make_chunks(doc, text, size, overlap)
        print(f"{doc['doc_id']:<45} {doc['n_words']:>8} words")
    index, sigs = DupIndex(), []
    mark_duplicates(chunks, index, thr, sigs)
    n_dup = sum(c["dup_of"] is not None for c in chunks)
    write_jsonl(out / "docs.jsonl", docs)
    write_jsonl(out / "chunks.jsonl", chunks)
    np.save(out / "signatures.npy", np.stack(sigs))
    (out / "config.json").write_text(json.dumps({"chunk_size": size, "overlap": overlap, "dup_thr": thr}))
    print(f"\n{len(docs)} docs, {len(chunks)} chunks, {n_dup} flagged near-duplicates (thr={thr})")
    train_doctype(texts, labels, out)
    eval_dedup(chunks, np.stack(sigs), out)


def add(out, path, ticker, doc_type, filing_date):
    """Incremental: parse/chunk/dedup ONLY the new file against the stored index."""
    out, path = Path(out), Path(path)
    cfg = json.loads((out / "config.json").read_text())
    docs = read_jsonl(out / "docs.jsonl")
    doc_id = path.stem
    if any(d["doc_id"] == doc_id for d in docs):
        print("already indexed:", doc_id)
        return {"doc_id": doc_id, "already_indexed": True}
    suffix = path.suffix.lower()
    if suffix == ".json":
        text, filed = xbrl_to_text(path, ticker)
        filing_date = filing_date or filed
        src = "xbrl_json"
    elif suffix == ".pdf":
        text, src = pdf_to_text(path), "pdf"
    elif suffix in (".htm", ".html"):
        text, src = html_to_text(path.read_text(encoding="utf-8", errors="ignore")), "filings_html"
    else:
        text, src = path.read_text(encoding="utf-8", errors="ignore"), "text"
    predicted = None
    if not doc_type:                                   # metadata missing -> classify
        with open(out / "doctype_clf.pkl", "rb") as f:
            clf = pickle.load(f)
        doc_type = predicted = clf.predict([" ".join(text.split()[:3000])])[0]
    doc = {"doc_id": doc_id, "ticker": ticker, "doc_type": doc_type, "source_type": src,
           "filing_date": filing_date, "report_date": None, "path": str(path),
           "n_words": len(text.split()), "predicted_doc_type": predicted}
    new = make_chunks(doc, text, cfg["chunk_size"], cfg["overlap"])
    sigs = list(np.load(out / "signatures.npy"))
    index = DupIndex()
    for s in sigs:
        index.add(s)
    mark_duplicates(new, index, cfg["dup_thr"], sigs)
    (out / "texts" / f"{doc_id}.txt").write_text(text, encoding="utf-8")
    write_jsonl(out / "docs.jsonl", [doc], "a")
    write_jsonl(out / "chunks.jsonl", new, "a")
    np.save(out / "signatures.npy", np.stack(sigs))
    print(f"added {doc_id}: type={doc_type}{' (predicted)' if predicted else ''}, "
          f"{len(new)} chunks, {sum(c['dup_of'] is not None for c in new)} near-duplicates")
    print("NOTE: dense/BM25 indices must also be updated for the new chunks (Retriever.sync()).")
    return {"doc_id": doc_id, "doc_type": doc_type, "predicted": predicted is not None, "n_chunks": len(new),
            "n_near_duplicates": sum(c["dup_of"] is not None for c in new), "already_indexed": False}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", default="data/processed")
    b.add_argument("--chunk-size", type=int, default=200)
    b.add_argument("--overlap", type=int, default=40)
    b.add_argument("--dup-threshold", type=float, default=0.7)
    a = sub.add_parser("add")
    a.add_argument("path")
    a.add_argument("--out", default="data/processed")
    a.add_argument("--ticker", default="UNK")
    a.add_argument("--doc-type", default=None)
    a.add_argument("--filing-date", default=None)
    args = ap.parse_args()
    if args.cmd == "build":
        build(args.out, args.chunk_size, args.overlap, args.dup_threshold)
    else:
        add(args.out, args.path, args.ticker, args.doc_type, args.filing_date)
