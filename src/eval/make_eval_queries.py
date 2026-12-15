"""
Step 5: evaluation set (>= 50 queries, independently verified, with gold evidence).

Put at src/eval/make_eval_queries.py; run from the repo root.

    py src/eval/make_eval_queries.py auto     # writes eval/auto_queries.jsonl + eval/manual_queries_TEMPLATE.csv
    # ... you fill eval/manual_queries_TEMPLATE.csv (copy it to eval/manual_queries.csv) ...
    py src/eval/make_eval_queries.py merge    # validates evidence against the corpus -> eval/queries.jsonl

WHY THIS IS "INDEPENDENTLY VERIFIED"
  * Auto queries: answers are computed from the SEC's structured XBRL data, which is a different
    source than the text chunks the system retrieves from. Gold evidence = chunks that contain the
    answer figure for the right company (checked by a program, not by the retrieval system).
    Unanswerable queries are unanswerable by construction (company not in corpus / future period).
  * Manual queries: YOU read the filing and write the answer + evidence phrase; `merge` rejects any
    query whose evidence phrase matches no chunk in the corpus.

RELEVANCE (used later for Recall@k / MRR / nDCG):  a chunk is relevant to a hop if it matches the
hop's spec: ticker, optional doc_types, and at least one `contains_any` pattern ("re:" prefix = regex,
otherwise case-insensitive substring). Limitation (state it in the report): answer-string matching
can mark a chunk relevant that only coincidentally contains the number, and misses paraphrased evidence.

LEAKAGE NOTE: the NLI model was trained on facts of AAPL/MSFT/AMZN/NVDA. Each query records
`nli_seen_possible`; evaluate the verifier on queries with nli_seen_possible == false (META/TSLA only).
Also tune on split == "dev" only; report final numbers on split == "test".
"""
import argparse
import csv
import json
import random
import re
from datetime import date
from pathlib import Path

NAMES = {"AAPL": "Apple", "MSFT": "Microsoft", "AMZN": "Amazon", "NVDA": "NVIDIA", "META": "Meta", "TSLA": "Tesla"}
METRICS = {
    "Revenues": "total revenue", "RevenueFromContractWithCustomerExcludingAssessedTax": "revenue",
    "GrossProfit": "gross profit", "OperatingIncomeLoss": "operating income", "NetIncomeLoss": "net income",
    "ResearchAndDevelopmentExpense": "research and development expense", "Assets": "total assets",
    "Liabilities": "total liabilities", "CashAndCashEquivalentsAtCarryingValue": "cash and cash equivalents",
}
WORD = {3: "three", 6: "six", 9: "nine", 12: "twelve"}
NLI_TRAIN = {"AAPL", "MSFT", "AMZN", "NVDA"}

UNANSWERABLE = [
    "What was Netflix's total revenue in 2025?",
    "What was Alphabet's net income for the three months ended September 30, 2025?",
    "What were Oracle's total assets as of December 31, 2025?",
    "How much did IBM spend on research and development in 2025?",
    "What was Apple's net income for fiscal 2031?",
    "What was Tesla's total revenue for the three months ended June 30, 2030?",
    "What was NVIDIA's gross profit for the three months ended April 30, 2018?",
    "What were Microsoft's total liabilities as of December 31, 2032?",
]

MANUAL_STEMS = [  # (type, query) -> YOU find the answer in the filings and fill the other columns
    ("semantic", "What reasons did Tesla give for the change in its automotive gross margin in 2025?"),
    ("semantic", "What export-control or regulatory risks does NVIDIA describe for its data center products?"),
    ("semantic", "How does Meta describe the main drivers of its capital expenditures?"),
    ("semantic", "What factors does Amazon cite for changes in AWS operating income?"),
    ("semantic", "Which products or services drove the change in Apple's net sales in its latest 10-K?"),
    ("semantic", "What does Microsoft say about the growth drivers of its cloud business in its latest 10-K?"),
    ("comparison", "Compare how Apple and Microsoft describe risks from supply chain or supplier concentration."),
    ("comparison", "How do Amazon and Microsoft each describe competition in cloud computing?"),
    ("multihop", "How did Apple's net sales in its latest 10-Q compare with the same quarter a year earlier in the prior-year 10-Q?"),
    ("multihop", "Does Tesla's latest 10-K report a higher or lower total gross margin percentage than the previous 10-K, and what reason does the filing give?"),
    ("multihop", "How did Meta's reported capital expenditures in its latest 10-K compare with its latest 10-Q?"),
    ("multihop", "Did NVIDIA's latest 10-Q report higher research and development expense than its previous 10-Q?"),
]
MANUAL_COLS = ["type", "query", "answer", "ticker", "doc_types", "contains_any",
               "hop2_ticker", "hop2_doc_types", "hop2_contains_any", "notes"]


# ------------------------------------------------------------------ relevance
def _match(pattern, text):
    if pattern.startswith("re:"):
        return re.search(pattern[3:], text) is not None
    return pattern.lower() in text.lower()


def is_relevant(chunk, spec):
    tick = spec.get("ticker")
    if tick and chunk["ticker"] not in ([tick] if isinstance(tick, str) else tick):
        return False
    if spec.get("doc_types") and chunk["doc_type"] not in spec["doc_types"]:
        return False
    anyp = spec.get("contains_any") or []
    return (not anyp) or any(_match(p, chunk["text"]) for p in anyp)


# ------------------------------------------------------------------ XBRL facts
def D(s):
    y, m, dd = map(int, s.split("-"))
    return date(y, m, dd)


def fdate(x):
    return f"{x:%B} {x.day}, {x.year}"


def load_facts(raw):
    out = []
    for p in sorted(Path(raw).glob("*_companyfacts.json")):
        t = p.name.split("_")[0]
        gaap = json.loads(p.read_text(encoding="utf-8")).get("facts", {}).get("us-gaap", {})
        for concept in METRICS:
            seen = set()
            for r in gaap.get(concept, {}).get("units", {}).get("USD", []):
                if r.get("form") not in ("10-K", "10-Q") or r["end"] < "2024-01-01" or r["val"] < 1e8:
                    continue
                key = (r.get("start"), r["end"])
                if key in seen:
                    continue
                seen.add(key)
                end, start = D(r["end"]), (D(r["start"]) if r.get("start") else None)
                months = round((end - start).days / 30.4) if start else None
                if start and months not in WORD:
                    continue
                out.append({"t": t, "concept": concept, "end": end, "start": start, "months": months,
                            "val": int(round(r["val"]))})
    return out


def period(f):
    return f"for the {WORD[f['months']]} months ended {fdate(f['end'])}" if f["months"] else f"as of {fdate(f['end'])}"


def val_spec(f):
    """evidence spec for one fact: the exact dollars or the same figure in millions (table text)."""
    pats = [f"re:(?<![\\d,.]){re.escape(f'{f['val']:,}')}(?![\\d])",
            f"re:(?<![\\d,.]){re.escape(f'{f['val'] / 1e6:,.0f}')}(?![\\d,])"]
    return {"ticker": f["t"], "contains_any": pats}


def money(v):
    return f"${v / 1e6:,.0f} million"


def mk(qid, typ, query, answer, evidence, numeric=None, answerable=True, who=()):
    return {"qid": qid, "type": typ, "query": query, "answer": answer, "answer_numeric": numeric,
            "answerable": answerable, "evidence": evidence, "verified_by": "xbrl" if answerable else "construction",
            "nli_seen_possible": bool(set(who) & NLI_TRAIN)}


def auto_queries(facts, rng):
    qs, used = [], set()

    def add(q):
        if q["query"] not in used:
            used.add(q["query"])
            qs.append(q)

    flows = [f for f in facts if f["months"]]
    # numeric, exact terminology (tests lexical retrieval / router)
    for f in rng.sample(flows, min(40, len(flows))):
        if len([q for q in qs if q["type"] == "numeric_exact"]) >= 8:
            break
        add(mk("", "numeric_exact", f"{f['t']} {f['concept']} {f['start']} to {f['end']}", money(f["val"]),
               [{"hop": 1, **val_spec(f)}], f["val"], who=[f["t"]]))
    # numeric, natural language (tests semantic / hybrid)
    for f in rng.sample(facts, min(60, len(facts))):
        if len([q for q in qs if q["type"] == "numeric_natural"]) >= 8:
            break
        add(mk("", "numeric_natural", f"What was {NAMES[f['t']]}'s {METRICS[f['concept']]} {period(f)}?",
               money(f["val"]), [{"hop": 1, **val_spec(f)}], f["val"], who=[f["t"]]))
    # temporal: same duration, one year apart -> needs TWO documents
    idx = {(f["t"], f["concept"], f["months"], f["end"]): f for f in facts}
    temporal = []
    for (t, c, m, e), f in idx.items():
        g = next((idx[(t, c, m, e2)] for (t2, c2, m2, e2) in idx if (t2, c2, m2) == (t, c, m)
                  and 355 <= (e2 - e).days <= 375), None) if m else None
        if g and f["val"] != g["val"]:
            temporal.append((f, g))
    rng.shuffle(temporal)
    for f, g in temporal[:8]:
        ans = "increase" if g["val"] > f["val"] else "decrease"
        add(mk("", "temporal", f"Did {NAMES[f['t']]}'s {METRICS[f['concept']]} increase or decrease {period(g)} "
                               f"compared with {period(f)[4:]}?",
               f"{ans} ({money(f['val'])} -> {money(g['val'])})",
               [{"hop": 1, **val_spec(f)}, {"hop": 2, **val_spec(g)}], who=[f["t"]]))
    # cross-company comparison: same metric, same period end
    comp = []
    for f in facts:
        for g in facts:
            if f["t"] < g["t"] and f["concept"] == g["concept"] and f["end"] == g["end"] and f["months"] == g["months"]:
                comp.append((f, g))
    rng.shuffle(comp)
    for f, g in comp[:6]:
        win = f if f["val"] > g["val"] else g
        add(mk("", "comparison", f"Which company reported higher {METRICS[f['concept']]} {period(f)}: "
                                 f"{NAMES[f['t']]} or {NAMES[g['t']]}?",
               f"{NAMES[win['t']]} ({money(f['val'])} vs {money(g['val'])})",
               [{"hop": 1, **val_spec(f)}, {"hop": 2, **val_spec(g)}], who=[f["t"], g["t"]]))
    # scope trap: same end date, different duration -> NOT a contradiction
    scope = []
    for f in flows:
        for g in flows:
            if f["t"] == g["t"] and f["concept"] == g["concept"] and f["end"] == g["end"] and f["months"] < g["months"]:
                scope.append((f, g))
    rng.shuffle(scope)
    for f, g in scope[:5]:
        add(mk("", "contradiction",
               f"Is {NAMES[f['t']]}'s {METRICS[f['concept']]} {period(f)} the same as {period(g)}? Do the figures contradict each other?",
               f"No - not a contradiction: different scope ({WORD[f['months']]} months {money(f['val'])} vs "
               f"{WORD[g['months']]} months {money(g['val'])}).",
               [{"hop": 1, **val_spec(f)}, {"hop": 2, **val_spec(g)}], who=[f["t"]]))
    for u in UNANSWERABLE:
        add(mk("", "unanswerable", u, "NOT ANSWERABLE from the corpus (abstain).", [], answerable=False))
    return qs


# ------------------------------------------------------------------ merge
def read_manual(path):
    out = []
    if not Path(path).exists():
        return out
    for i, r in enumerate(csv.DictReader(open(path, encoding="utf-8-sig"))):
        if not (r["answer"] or "").strip():
            continue
        split = lambda s: [x.strip() for x in (s or "").split("|") if x.strip()]
        ev = [{"hop": 1, "ticker": r["ticker"].strip() or None, "doc_types": split(r["doc_types"]) or None,
               "contains_any": split(r["contains_any"])}]
        if split(r["hop2_contains_any"]):
            ev.append({"hop": 2, "ticker": r["hop2_ticker"].strip() or None,
                       "doc_types": split(r["hop2_doc_types"]) or None, "contains_any": split(r["hop2_contains_any"])})
        tick = {e["ticker"] for e in ev if e["ticker"]}
        q = mk("", r["type"].strip(), r["query"].strip(), r["answer"].strip(), ev, who=tick)
        q["verified_by"] = "human"
        out.append(q)
    return out


def merge(corpus, rng):
    chunks = [json.loads(l) for l in open(Path(corpus) / "chunks.jsonl", encoding="utf-8")]
    qs = [json.loads(l) for l in open("eval/auto_queries.jsonl", encoding="utf-8")] + read_manual("eval/manual_queries.csv")
    keep, dropped = [], []
    for q in qs:
        if q["answerable"]:
            counts = [sum(is_relevant(c, h) for c in chunks) for h in q["evidence"]]
            q["n_relevant_chunks"] = counts
            if not counts or min(counts) == 0:
                dropped.append((q["query"], counts))
                continue
        keep.append(q)
    by_type = {}
    for q in keep:
        by_type.setdefault(q["type"], []).append(q)
    for t, items in by_type.items():                      # stratified dev/test split
        rng.shuffle(items)
        for i, q in enumerate(items):
            q["split"] = "dev" if i < max(1, round(0.35 * len(items))) else "test"
    for i, q in enumerate(sorted(keep, key=lambda q: (q["type"], q["query"])), 1):
        q["qid"] = f"q{i:03d}"
    with open("eval/queries.jsonl", "w", encoding="utf-8") as f:
        for q in sorted(keep, key=lambda q: q["qid"]):
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"{len(keep)} valid queries -> eval/queries.jsonl   ({len(dropped)} dropped: evidence not found in corpus)")
    print("by type :", {t: len(v) for t, v in sorted(by_type.items())})
    print("by split:", {s: sum(q['split'] == s for q in keep) for s in ("dev", "test")})
    print("verified:", {v: sum(q['verified_by'] == v for q in keep) for v in ("xbrl", "human", "construction")})
    print("nli_seen_possible=False (usable for verifier eval):", sum(not q["nli_seen_possible"] for q in keep))
    for qtext, c in dropped:
        print("  DROPPED:", qtext[:100], c)
    if len(keep) < 50:
        print(f"\nWARNING: only {len(keep)} queries - the brief needs at least 50. Add manual rows or rerun `auto` with another --seed.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["auto", "merge"])
    ap.add_argument("--raw", default="data/raw/xbrl_json")
    ap.add_argument("--corpus", default="data/processed")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    Path("eval").mkdir(exist_ok=True)
    if a.cmd == "auto":
        qs = auto_queries(load_facts(a.raw), rng)
        with open("eval/auto_queries.jsonl", "w", encoding="utf-8") as f:
            for q in qs:
                f.write(json.dumps(q, ensure_ascii=False) + "\n")
        with open("eval/manual_queries_TEMPLATE.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(MANUAL_COLS)
            for typ, q in MANUAL_STEMS:
                w.writerow([typ, q, "", "", "", "", "", "", "", ""])
        counts = {}
        for q in qs:
            counts[q["type"]] = counts.get(q["type"], 0) + 1
        print(f"{len(qs)} auto queries:", counts)
        print("Wrote eval/manual_queries_TEMPLATE.csv  (copy to eval/manual_queries.csv and fill it in)")
    else:
        merge(a.corpus, rng)
