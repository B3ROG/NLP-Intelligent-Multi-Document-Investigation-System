"""
Step 3: adaptive retrieval engine (requirement B).

Put at src/retrieval/retrieval.py, run from the repo root:

    py src/retrieval/retrieval.py query "Why did Tesla's gross margin change in 2025?"
    py src/retrieval/retrieval.py compare "NetIncomeLoss Apple 2025"   # all strategies side by side
    py src/retrieval/retrieval.py audit-dups                             # evidence for the report

First run embeds all chunks (cached in data/processed/emb_<model>.npy). Later chunks added
with parse_and_chunk.py `add` are picked up incrementally by Retriever.sync().

APPROACHES
 1. Lexical  - BM25, implemented from scratch (maths below)
 2. Semantic - dense bi-encoder (bge-small) with exact (flat) or approximate (HNSW) index
 3. Temporal / entity-aware - metadata filters (company, year) + recency preference,
    ranked lexically. Handles "latest", "in 2025", "Apple vs Microsoft" style queries.
 +  Fusion   - weighted Reciprocal Rank Fusion. A rule-based router inspects the query
    and chooses weights/filters (exact terms -> lexical; long natural language -> semantic;
    years/"latest" -> temporal filters; several companies -> per-company retrieval).

BM25 (Robertson & Sparck Jones)
    score(q,d) = sum_{t in q} IDF(t) * tf(t,d)*(k1+1) / ( tf(t,d) + k1*(1 - b + b*|d|/avgdl) )
    IDF(t)     = ln( 1 + (N - n_t + 0.5) / (n_t + 0.5) )
  tf saturates (k1 controls how fast: repeated terms have diminishing value), b controls
  length normalisation (long chunks get no unfair advantage). IDF down-weights terms that
  occur in many chunks. Defaults k1=1.5, b=0.75.

Weighted RRF
    RRF(d) = sum_r  w_r / (60 + rank_r(d))
  Rank-based, so BM25 scores and cosine similarities (incomparable scales) can be fused
  without normalisation. 60 is the constant from Cormack et al. (2009).
"""
import argparse
import json
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STOP = set("a an the of and or to in on for with by at from is are was were be been this that "
           "these those it its as s did does do why how what which who when where".split())
TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
NUM = re.compile(r"\d[\d,]*\.?\d*")
BGE_PREFIX = "Represent this sentence for searching relevant passages: "
RRF_K = 60
ALIASES = {"apple": "AAPL", "aapl": "AAPL", "microsoft": "MSFT", "msft": "MSFT", "amazon": "AMZN",
           "aws": "AMZN", "amzn": "AMZN", "nvidia": "NVDA", "nvda": "NVDA", "meta": "META",
           "facebook": "META", "tesla": "TSLA", "tsla": "TSLA"}


def tokenize(text):
    return [w for w in TOKEN.findall(text.lower()) if w not in STOP]


# ------------------------------------------------------------------ BM25
class BM25:
    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.post = defaultdict(lambda: ([], []))
        self.dl, self._dl, self._cache = [], np.zeros(0, np.float32), {}

    def add(self, texts):                       # incremental: postings are appended
        for text in texts:
            i, toks = len(self.dl), tokenize(text)
            self.dl.append(len(toks))
            for term, tf in Counter(toks).items():
                ids, tfs = self.post[term]
                ids.append(i), tfs.append(tf)
                self._cache.pop(term, None)
        self._dl = np.array(self.dl, dtype=np.float32)

    def _arr(self, term):
        if term not in self._cache:
            ids, tfs = self.post[term]
            self._cache[term] = (np.array(ids), np.array(tfs, dtype=np.float32))
        return self._cache[term]

    def scores(self, query_tokens, mask=None):
        N, s = len(self.dl), np.zeros(len(self.dl), np.float32)
        norm = self.k1 * (1 - self.b + self.b * self._dl / self._dl.mean())
        for t in set(query_tokens):
            if t not in self.post:
                continue
            ids, tfs = self._arr(t)
            idf = np.log(1 + (N - len(ids) + 0.5) / (len(ids) + 0.5))
            s[ids] += idf * tfs * (self.k1 + 1) / (tfs + norm[ids])
        return s if mask is None else np.where(mask, s, 0.0)


def top_idx(scores, n):
    n = min(n, len(scores))
    idx = np.argpartition(-scores, n - 1)[:n]
    idx = idx[np.argsort(-scores[idx])]
    return [int(i) for i in idx if np.isfinite(scores[i])]


# ------------------------------------------------------------------ router
def analyze(q: str) -> dict:
    ql = q.lower()
    tickers = sorted({v for k, v in ALIASES.items() if re.search(rf"\b{k}\b", ql)})
    years = sorted({int(y) for y in re.findall(r"\b(20\d\d)\b", q)})
    latest = bool(re.search(r"\b(latest|most recent|recent|last quarter|currently|newest)\b", ql))
    temporal = bool(years or latest or re.search(
        r"\b(since|before|after|during|over time|trend|year[- ]over[- ]year|quarter|fiscal)\b", ql))
    exact = bool(re.search(r'"[^"]+"|\$\s?\d|\b[A-Z][a-z]+(?:[A-Z][a-z]+)+\b', q)      # quotes, $5, CamelCase concepts
                 or re.search(r"\d[\d,]*\.?\d*\s?(%|million|billion)|\b(10-k|10-q|8-k)\b|\bitem\s+\d+[a-c]?\b", ql))
    relational = len(tickers) >= 2 or bool(re.search(
        r"\b(relationship|supplier|customer|partner\w*|acqui\w+|depend\w* on|compare|versus|vs\.?|"
        r"between|both|differ\w*)\b", ql))
    semantic = bool(re.match(r"\s*(why|how|what (is|are|were|was)|explain|describe|summari[sz]e)", ql)) \
        or len(q.split()) >= 10
    if exact and not semantic:
        w, why = (0.7, 0.3), "exact terms/numbers -> lexical-heavy"
    elif semantic and not exact:
        w, why = (0.3, 0.7), "natural-language question -> semantic-heavy"
    else:
        w, why = (0.5, 0.5), "mixed signals -> balanced"
    return {"weights": w, "tickers": tickers, "years": years, "latest": latest, "temporal": temporal,
            "exact": exact, "relational": relational, "semantic": semantic,
            "per_entity": len(tickers) >= 2, "reason": why}


# --------------------------------------------------------------- retriever
@dataclass
class Hit:
    idx: int
    score: float
    ranks: dict
    chunk: dict


def chunk_years(c):
    if c["source_type"] == "xbrl_json":          # period years live in the text
        return {int(y) for y in re.findall(r"\b(20\d\d)-\d\d-\d\d\b", c["text"])}
    d = c.get("report_date") or c.get("filing_date")   # period year beats filing year
    return {int(d[:4])} if d else set()


class Retriever:
    def __init__(self, out="data/processed", model="BAAI/bge-small-en-v1.5",
                 index_kind="flat", encoder=None):
        self.out, self.model_name, self.kind, self._enc, self._model = Path(out), model, index_kind, encoder, None
        self.chunks, self.bm25, self.years, self.root, self.numsig = [], BM25(), [], [], []
        self.emb, self.faiss, self.ent = np.zeros((0, 0), np.float32), None, {}
        self.sync()

    # ---- encoding
    def _encode(self, texts, is_query=False):
        if self._enc:
            return np.asarray(self._enc(texts), dtype=np.float32)
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        if is_query and "bge" in self.model_name.lower():
            texts = [BGE_PREFIX + t for t in texts]
        return self._model.encode(texts, batch_size=64, normalize_embeddings=True,
                                  show_progress_bar=len(texts) > 200).astype(np.float32)

    # ---- (incremental) indexing
    def sync(self):
        rows = [json.loads(l) for l in open(self.out / "chunks.jsonl", encoding="utf-8")]
        start, new = len(self.chunks), rows[len(self.chunks):]
        if not new:
            return 0
        self.chunks += new
        self.bm25.add([c["text"] for c in new])
        for off, c in enumerate(new):
            self.years.append(chunk_years(c))
            self.root.append(start + off if c["dup_of"] is None else self.root[c["dup_of"]])
            self.numsig.append(frozenset(NUM.findall(c["text"])))
        total = len(self.chunks)
        slug = re.sub(r"\W+", "_", self.model_name)
        p, meta = self.out / f"emb_{slug}.npy", self.out / f"emb_{slug}.json"
        cur = self.emb
        if cur.shape[0] == 0:
            cur = np.zeros((0, 0), np.float32)
            if p.exists() and meta.exists():          # reuse the longest still-valid prefix
                stored = json.loads(meta.read_text()).get("ids", [])
                ids, emb = [c["chunk_id"] for c in self.chunks], np.load(p)
                n = 0
                while n < min(len(stored), len(ids), emb.shape[0]) and stored[n] == ids[n]:
                    n += 1
                cur = emb[:n]
        cur = cur[:total] if cur.shape[0] > total else cur
        h0 = cur.shape[0]
        if h0 < total:
            t0 = time.time()
            e = self._encode([c["text"] for c in self.chunks[h0:]])
            cur = e if h0 == 0 else np.vstack([cur, e])
            print(f"embedded {total - h0} chunks in {time.time() - t0:.0f}s")
        self.emb = cur
        np.save(p, cur)
        meta.write_text(json.dumps({"ids": [c["chunk_id"] for c in self.chunks]}))
        self._load_entities()
        if self.kind == "hnsw":
            import faiss
            self.faiss = faiss.IndexHNSWFlat(cur.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
            self.faiss.hnsw.efConstruction, self.faiss.hnsw.efSearch = 200, 64
            self.faiss.add(cur)
        return len(new)

    # ---- entity / relation index (built by extract_entities.py)
    def _load_entities(self):
        p = self.out / "entity_index.json"
        self.ent = {}
        if p.exists():
            pos = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}
            self.ent = {k: [pos[c] for c in v if c in pos] for k, v in json.loads(p.read_text()).items()}

    def query_entities(self, query):
        ql = query.lower()
        return [e for e in self.ent if e in ql and re.search(rf"\b{re.escape(e)}\b", ql)]

    def _relation_rank(self, query, qt, mask, n):
        """chunks mentioning >= 2 of the query's entities (co-occurrence = relationship evidence),
        or the single entity's chunks ranked lexically; ties broken by BM25."""
        ents = self.query_entities(query)
        if not ents:
            return []
        counts = Counter(i for e in ents for i in self.ent[e])
        need = 2 if len(ents) >= 2 else 1
        s = self.bm25.scores(qt, mask)
        cand = [i for i, c in counts.items() if c >= need and (mask is None or mask[i])]
        cand.sort(key=lambda i: (-counts[i], -s[i]))
        return cand[:n]

    # ---- single-method rankings
    def _bm25_rank(self, qt, mask, n):
        s = self.bm25.scores(qt, mask)
        return [i for i in top_idx(s, n) if s[i] > 0]

    def _dense_rank(self, qv, mask, n):
        if self.kind == "hnsw":
            fetch = n if mask is None else min(len(self.chunks), max(10 * n, 500))
            _, I = self.faiss.search(qv[None], fetch)
            ids = [int(i) for i in I[0] if i >= 0 and (mask is None or mask[i])]
            return ids[:n]
        s = self.emb @ qv
        if mask is not None:
            s = np.where(mask, s, -np.inf)
        return top_idx(s, n)

    def _mask(self, tickers, years, min_n):
        N = len(self.chunks)
        m = np.ones(N, bool)
        relaxed = False
        if tickers:
            m &= np.array([c["ticker"] in tickers for c in self.chunks])
        if years:
            my = m & np.array([bool(self.years[i] & set(years)) for i in range(N)])
            if my.sum() >= min_n:
                m = my
            else:
                relaxed = True                       # year filter would empty the pool
        return m, relaxed

    def _fuse(self, qt, qv, mask, wb, wd, depth, query="", wr=0.0):
        score, ranks = defaultdict(float), defaultdict(dict)
        if wr > 0:
            for r, i in enumerate(self._relation_rank(query, qt, mask, depth)):
                score[i] += wr / (RRF_K + r + 1)
                ranks[i]["relation"] = r + 1
        if wb > 0:
            for r, i in enumerate(self._bm25_rank(qt, mask, depth)):
                score[i] += wb / (RRF_K + r + 1)
                ranks[i]["bm25"] = r + 1
        if wd > 0:
            for r, i in enumerate(self._dense_rank(qv, mask, depth)):
                score[i] += wd / (RRF_K + r + 1)
                ranks[i]["dense"] = r + 1
        return [(i, s, ranks[i]) for i, s in sorted(score.items(), key=lambda x: -x[1])]

    # ---- public search
    def search(self, query, k=10, strategy="auto", collapse=True, depth=100):
        t0 = time.perf_counter()
        plan = analyze(query)
        wb, wd = {"auto": plan["weights"], "bm25": (1, 0), "dense": (0, 1), "hybrid": (0.5, 0.5),
                  "temporal": (1, 0), "auto_nofilter": plan["weights"], "auto_fixed": (0.5, 0.5),
                  "relation": (0, 0)}[strategy]
        ents = self.query_entities(query) if self.ent else []
        wr = 1.0 if strategy == "relation" else (0.5 if (strategy.startswith("auto") and len(ents) >= 2) else 0.0)
        if strategy == "relation" and not ents:
            wb = 1                                           # no known entity in the query -> lexical fallback
        # ablations: auto_nofilter = router weights WITHOUT metadata filters; auto_fixed = filters WITHOUT router weights
        use_filters = strategy in ("auto", "temporal", "auto_fixed")
        qt = tokenize(query)
        qv = self._encode([query], True)[0] if wd > 0 else None
        groups = [[t] for t in plan["tickers"]] if (use_filters and plan["per_entity"]) else \
                 [plan["tickers"] if use_filters else []]
        relaxed, lists = False, []
        for g in groups:
            if use_filters and (g or plan["years"]):
                mask, rx = self._mask(g, plan["years"], k)
                relaxed |= rx
            else:
                mask = None
            lists.append(self._fuse(qt, qv, mask, wb, wd, depth, query, wr))
        if len(lists) > 1:                           # round-robin across companies
            cands = [x for tup in zip(*lists) for x in tup]
        else:
            cands = lists[0]
        if use_filters and plan["latest"] and cands:  # recency preference
            c30 = cands[:30]
            top = max(s for _, s, _ in c30)
            order = sorted(range(len(c30)), key=lambda j: self.chunks[c30[j][0]]["filing_date"] or "")
            pct = {j: r / max(1, len(c30) - 1) for r, j in enumerate(order)}
            c30 = [(i, s / top + 0.5 * pct[j], r) for j, (i, s, r) in enumerate(c30)]
            cands = sorted(c30, key=lambda x: -x[1]) + cands[30:]
        hits, seen = [], set()
        for i, s, r in cands:
            key = (self.root[i], self.numsig[i])
            if collapse and key in seen:             # near-duplicate WITH identical numbers
                continue
            seen.add(key)
            hits.append(Hit(i, float(s), dict(r), self.chunks[i]))
            if len(hits) == k:
                break
        info = {"strategy": strategy, "plan": plan, "entities": ents, "year_filter_relaxed": relaxed,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
        return hits, info


# --------------------------------------------------------------------- CLI
def show(hits, info, n=5):
    p = info["plan"]
    print(f"[{info['strategy']}] {info['latency_ms']} ms | {p['reason']} | tickers={p['tickers']} "
          f"years={p['years']} latest={p['latest']} weights={p['weights']}")
    for h in hits[:n]:
        c = h.chunk
        print(f"  {h.score:.4f} {c['chunk_id']} [{c['doc_type']} {c['filing_date']}] {h.ranks}")
        print("     ", c["text"][:160].replace("\n", " "))


def audit_dups(out):
    rows = [json.loads(l) for l in open(Path(out) / "chunks.jsonl", encoding="utf-8")]
    flagged = [(i, c) for i, c in enumerate(rows) if c["dup_of"] is not None]
    same = diff = 0
    ex = []
    for i, c in flagged:
        a, b = frozenset(NUM.findall(c["text"])), frozenset(NUM.findall(rows[c["dup_of"]]["text"]))
        if a == b:
            same += 1
        else:
            diff += 1
            if len(ex) < 3:
                ex.append((c["chunk_id"], rows[c["dup_of"]]["chunk_id"], sorted(a ^ b)[:8]))
    print(f"{len(flagged)} flagged near-duplicates of {len(rows)} chunks")
    print(f"  identical number sets (true redundancy): {same}")
    print(f"  DIFFERENT numbers (would be lost if deleted): {diff}")
    for e in ex:
        print("  example:", e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["query", "compare", "audit-dups"])
    ap.add_argument("text", nargs="?")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--strategy", default="auto", choices=["auto", "bm25", "dense", "hybrid", "temporal", "auto_nofilter", "auto_fixed", "relation"])
    ap.add_argument("--index", default="flat", choices=["flat", "hnsw"])
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("-k", type=int, default=5)
    a = ap.parse_args()
    if a.cmd == "audit-dups":
        audit_dups(a.out)
    else:
        R = Retriever(a.out, a.model, a.index)
        for s in (["auto", "bm25", "dense", "hybrid", "temporal"] if a.cmd == "compare" else [a.strategy]):
            hits, info = R.search(a.text, k=a.k, strategy=s)
            show(hits, info, a.k)
            print()
