"""
Step 7: multi-step investigation pipeline (requirements D, E, F).

Put at src/reasoning/pipeline.py.   Quick demo from the repo root:
    py src/reasoning/pipeline.py "Did Tesla's net income increase or decrease for the three months ended September 30, 2025 compared with the three months ended September 30, 2024?"

HOW IT WORKS
 1. PARSE / DECOMPOSE  - the question is split into sub-questions, each a precise fact to find
    (company, metric, period). Intents: single fact | temporal (A vs B) | comparison (company
    vs company) | scope (same period end, different duration) | open (not parseable -> evidence only).
 2. RETRIEVE per sub-question with the adaptive retriever. Up to 3 rounds per sub-question:
    exact-term query -> natural-language query -> wider/other strategy (k=30, hybrid).
    A round only counts if the VERIFIER accepts the fact it produced (verification-driven re-retrieval).
 3. COMBINE - facts from different documents are combined into an answer. The answer is a
    function of all sub-question facts: remove one and no answer can be produced.
 4. EVIDENCE TYPING (requirement E) - every output item is labelled: supported fact | inference |
    conflicting evidence | missing information | uncertainty. Two numbers for "the same thing" are
    classified: identical / scope difference (e.g. 3 vs 9 months) / period difference / entity
    difference / genuine conflict (same entity, metric, period, scope but different value).
 5. VERIFY (requirement F) - an independent checker re-reads the raw evidence text and checks every
    claim: company + metric + period + value must appear in a retrieved chunk. Inferences are
    recomputed from the verified numbers. Not verified -> retrieve more -> abstain.

Deliberate design choice (see NLI results): figures, periods and entities are checked
deterministically, because the fine-tuned NLI model accepted 46/86 unrelated ("neutral") real
sentences as supported. The generator is extractive/template-based, so every claim is traceable.
"""
import re
import sys
import time
from datetime import date

sys.path[:0] = ["src/retrieval"]
from retrieval import Retriever  # noqa: E402

NAMES = {"AAPL": "Apple", "MSFT": "Microsoft", "AMZN": "Amazon", "NVDA": "NVIDIA", "META": "Meta", "TSLA": "Tesla"}
ALIASES = {"apple": "AAPL", "aapl": "AAPL", "microsoft": "MSFT", "msft": "MSFT", "amazon": "AMZN", "amzn": "AMZN",
           "nvidia": "NVDA", "nvda": "NVDA", "meta": "META", "tesla": "TSLA", "tsla": "TSLA"}
WORDS = {"three": 3, "six": 6, "nine": 9, "twelve": 12}
WORDS_INV = {v: k for k, v in WORDS.items()}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
REV = ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues"]
METRICS = [  # (phrase, acceptable XBRL concepts in preference order); order matters ("total revenue" before "revenue")
    ("research and development", ["ResearchAndDevelopmentExpense"]),
    ("total revenue", ["Revenues", REV[0]]), ("total assets", ["Assets"]), ("total liabilities", ["Liabilities"]),
    ("cash and cash equivalents", ["CashAndCashEquivalentsAtCarryingValue"]), ("net income", ["NetIncomeLoss"]),
    ("gross profit", ["GrossProfit"]), ("operating income", ["OperatingIncomeLoss"]),
    ("net sales", REV), ("revenue", REV),
]
CONCEPT_PHRASE = {"Revenues": "total revenue", REV[0]: "revenue", "NetIncomeLoss": "net income",
                  "GrossProfit": "gross profit", "OperatingIncomeLoss": "operating income", "Assets": "total assets",
                  "Liabilities": "total liabilities", "ResearchAndDevelopmentExpense": "research and development expense",
                  "CashAndCashEquivalentsAtCarryingValue": "cash and cash equivalents"}
DATE_TXT = r"(January|February|March|April|May|June|July|August|September|October|November|December) (\d{1,2}), (\d{4})"
PER_RE = re.compile(r"(?:(?:for )?the (three|six|nine|twelve) months ended|as of|ended)\s+" + DATE_TXT)
EXACT_RE = re.compile(r"\b([A-Z]{2,5}) ([A-Za-z]+) (\d{4}-\d\d-\d\d) to (\d{4}-\d\d-\d\d)\b")
FACT_RE = re.compile(
    r"(?P<t>[A-Z]{2,5}) (?P<c>[A-Za-z]+) was (?P<v>[\d,]+) (?P<u>[A-Za-z/]+) "
    r"(?:for the period (?P<s>\d{4}-\d\d-\d\d) to (?P<e>\d{4}-\d\d-\d\d)|as of (?P<e2>\d{4}-\d\d-\d\d)) "
    r"\(fiscal year (?P<fy>\S+) (?P<fp>\S+), reported in Form (?P<form>\S+) filed (?P<filed>\d{4}-\d\d-\d\d)\)")


# ------------------------------------------------------------------ helpers
def iso(s):
    y, m, d = map(int, s.split("-"))
    return date(y, m, d)


def fdate(d):
    return f"{d:%B} {d.day}, {d.year}"


def months_between(s, e):
    return round((e - s).days / 30.4)


def money(v):
    return f"${v / 1e6:,.0f} million"


def period_phrase(end, months):
    return f"for the {WORDS_INV[months]} months ended {fdate(end)}" if months else f"as of {fdate(end)}"


def start_of(end, months):
    y, m = end.year, end.month - months + 1
    while m <= 0:
        m, y = m + 12, y - 1
    return date(y, m, 1)


def mentioned(query):
    ql, found = query.lower(), []
    for k, v in ALIASES.items():
        m = re.search(rf"\b{k}\b", ql)
        if m:
            found.append((m.start(), v))
    out = []
    for _, v in sorted(found):
        if v not in out:
            out.append(v)
    return out


def parse_facts(chunks):
    """structured facts from XBRL-derived chunks (chunks = list of chunk dicts)."""
    out = []
    for ch in chunks:
        for m in FACT_RE.finditer(ch["text"]):
            end = iso(m["e"] or m["e2"])
            start = iso(m["s"]) if m["s"] else None
            out.append({"ticker": m["t"], "concept": m["c"], "end": end, "months": months_between(start, end) if start else None,
                        "start": start, "val": int(m["v"].replace(",", "")), "form": m["form"], "filed": m["filed"],
                        "chunk_id": ch["chunk_id"], "doc_id": ch["doc_id"]})
    return out


# ------------------------------------------------------------------ 1. parse / decompose
def sq(i, ticker, concepts, end, months):
    return {"id": i, "ticker": ticker, "concepts": concepts, "end": end, "months": months,
            "metric": CONCEPT_PHRASE.get(concepts[0], concepts[0])}


def parse(query):
    ql = query.lower()
    ex = EXACT_RE.search(query)
    if ex and ex[1] in NAMES:
        s, e = iso(ex[3]), iso(ex[4])
        return {"intent": "single", "subqs": [sq(0, ex[1], [ex[2]], e, months_between(s, e))]}
    tickers = mentioned(query)
    metric = next((c for p, c in METRICS if p in ql), None)
    periods = [(WORDS.get(m[1]), date(int(m[4]), MONTHS.index(m[2]) + 1, int(m[3]))) for m in PER_RE.finditer(query)]
    cmp_w = re.search(r"\b(higher|larger|greater|more|bigger|highest|lower|smaller|less|lowest)\b", ql)
    trend_w = re.search(r"\b(increase|decrease|grow|grew|decline|change|rose|fell|compared)\b", ql)
    scope_w = re.search(r"\b(same|contradict|consistent|differ|match)\b", ql)
    if metric and len(tickers) >= 2 and periods and cmp_w:
        lower = re.search(r"\b(lower|smaller|less|lowest)\b", ql) is not None
        return {"intent": "comparison", "lower": lower,
                "subqs": [sq(i, t, metric, periods[0][1], periods[0][0]) for i, t in enumerate(tickers[:2])]}
    if metric and len(tickers) == 1 and len(periods) >= 2:
        (m0, e0), (m1, e1) = periods[0], periods[1]
        kind = "scope" if (scope_w and e0 == e1 and m0 != m1) else "temporal" if trend_w else "scope" if scope_w else None
        if kind:
            return {"intent": kind, "subqs": [sq(0, tickers[0], metric, e0, m0), sq(1, tickers[0], metric, e1, m1)]}
    if metric and len(tickers) == 1 and len(periods) == 1:
        return {"intent": "single", "subqs": [sq(0, tickers[0], metric, periods[0][1], periods[0][0])]}
    return {"intent": "open", "subqs": []}


def exact_query(s):
    if s["months"]:
        return f"{s['ticker']} {s['concepts'][0]} {start_of(s['end'], s['months'])} to {s['end']}"
    return f"{s['ticker']} {s['concepts'][0]} as of {s['end']}"


def text_query(s):
    return f"{NAMES[s['ticker']]} {s['metric']} {period_phrase(s['end'], s['months'])}"


# ------------------------------------------------------------------ 2. evidence typing
def resolve(s, facts):
    """pick the fact answering sub-question s; report competing values (genuine conflicts)."""
    cand = [f for f in facts if f["ticker"] == s["ticker"] and f["concept"] in s["concepts"]
            and f["end"] == s["end"] and f["months"] == s["months"]]
    if not cand:
        return None
    cand.sort(key=lambda f: (s["concepts"].index(f["concept"]), f["filed"]))
    best_concept = cand[0]["concept"]
    cand = [f for f in cand if f["concept"] == best_concept]
    chosen = max(cand, key=lambda f: f["filed"])
    others = sorted({f["val"] for f in cand if f["val"] != chosen["val"]})
    return {**chosen, "conflicting_values": others}


def classify_pair(a, b):
    """why two figures differ - requirement E (genuine contradiction vs. period/entity/scope/terminology)."""
    if a["ticker"] != b["ticker"]:
        return "entity difference"
    if a["concept"] != b["concept"] and not ({a["concept"], b["concept"]} <= set(REV)):
        return "metric difference"
    if {a["concept"], b["concept"]} <= set(REV) and a["concept"] != b["concept"]:
        return "terminology difference (different XBRL tags for revenue)"
    if a["end"] == b["end"] and a["months"] != b["months"]:
        return "scope difference (different duration, same end date)"
    if a["end"] != b["end"]:
        return "period difference"
    return "identical" if a["val"] == b["val"] else "genuine conflict"


# ------------------------------------------------------------------ 3. compose
def fact_claim(i, f, s):
    return {"id": f"F{i}", "type": "fact", "ticker": s["ticker"], "concepts": s["concepts"], "end": f["end"],
            "months": f["months"], "value": f["val"], "source": f["chunk_id"], "doc": f["doc_id"], "filed": f["filed"],
            "text": f"{NAMES[s['ticker']]}'s {s['metric']} {period_phrase(f['end'], f['months'])} was {money(f['val'])}."}


def compose(plan, res):
    """returns (answer|None, claims, inference_claims, notes). Needs EVERY sub-question's fact."""
    sqs = plan["subqs"]
    if any(res.get(s["id"]) is None for s in sqs):
        return None, [], [], {}
    fc = [fact_claim(i, res[s["id"]], s) for i, s in enumerate(sqs)]
    f = [res[s["id"]] for s in sqs]
    inf, notes = [], {}
    intent = plan["intent"]
    if intent == "single":
        return money(f[0]["val"]), fc, inf, notes
    if intent == "temporal":
        a, b = sorted(zip(f, fc), key=lambda x: x[0]["end"])
        word = "increase" if b[0]["val"] > a[0]["val"] else "decrease" if b[0]["val"] < a[0]["val"] else "no change"
        inf.append({"id": "I0", "type": "inference", "kind": "temporal", "premises": [a[1]["id"], b[1]["id"]],
                    "asserted": word, "text": f"{word}: {money(a[0]['val'])} -> {money(b[0]['val'])}"})
        return f"{word} ({money(a[0]['val'])} -> {money(b[0]['val'])})", fc, inf, notes
    if intent == "comparison":
        hi = max(zip(f, fc), key=lambda x: x[0]["val"]) if not plan["lower"] else min(zip(f, fc), key=lambda x: x[0]["val"])
        name = NAMES[hi[1]["ticker"]]
        inf.append({"id": "I0", "type": "inference", "kind": "comparison", "premises": [fc[0]["id"], fc[1]["id"]],
                    "asserted": hi[1]["ticker"], "lower": plan["lower"], "text": f"{name} is {'lower' if plan['lower'] else 'higher'}"})
        return f"{name} ({money(f[0]['val'])} vs {money(f[1]['val'])})", fc, inf, notes
    if intent == "scope":
        kind = classify_pair(f[0], f[1])
        notes["pair_type"] = kind
        verdict = "No - not a contradiction: " if kind != "genuine conflict" and f[0]["val"] != f[1]["val"] else "Yes - "
        inf.append({"id": "I0", "type": "inference", "kind": "scope", "premises": [fc[0]["id"], fc[1]["id"]],
                    "asserted": kind, "text": f"the two figures differ because of: {kind}"})
        ans = (f"{verdict}different scope ({WORDS_INV.get(f[0]['months'], '?')} months {money(f[0]['val'])} vs "
               f"{WORDS_INV.get(f[1]['months'], '?')} months {money(f[1]['val'])}).") if "scope" in kind else f"{verdict}{kind}."
        return ans, fc, inf, notes
    return None, [], [], {}


# ------------------------------------------------------------------ 4. verifier (independent of the composer)
def _val_in(text, v):
    pats = [f"{v:,}", f"{v / 1e6:,.0f}"]
    return any(re.search(rf"(?<![\d,.]){re.escape(p)}(?![\d])", text) for p in pats)


SYNONYMS = {"Revenues": ["total revenue", "revenue", "net sales"], REV[0]: ["revenue", "net sales", "total revenue"],
            "NetIncomeLoss": ["net income"], "GrossProfit": ["gross profit", "gross margin"],
            "OperatingIncomeLoss": ["operating income", "income from operations"], "Assets": ["total assets"],
            "Liabilities": ["total liabilities"], "ResearchAndDevelopmentExpense": ["research and development"],
            "CashAndCashEquivalentsAtCarryingValue": ["cash and cash equivalents"]}


def verify_fact(c, chunks):
    """re-read raw evidence: company + metric + period + value must co-occur. Returns (status, chunk_id)."""
    best, where = "unsupported", None
    for ch in chunks:
        if ch["ticker"] != c["ticker"] or not _val_in(ch["text"], c["value"]):
            continue
        structured = False
        for m in FACT_RE.finditer(ch["text"]):
            structured = True
            e = iso(m["e"] or m["e2"])
            mo = months_between(iso(m["s"]), e) if m["s"] else None
            if (m["t"] == c["ticker"] and m["c"] in c["concepts"] and e == c["end"] and mo == c["months"]
                    and int(m["v"].replace(",", "")) == c["value"]):
                return "supported", ch["chunk_id"]
        if structured:               # structured chunk with no matching fact line: decisive rejection, no text fallback
            continue
        low = ch["text"].lower()
        has_metric = any(p in low for k in c["concepts"] for p in SYNONYMS.get(k, [k.lower()]))
        if has_metric and (str(c["end"]) in ch["text"] or fdate(c["end"]) in ch["text"]):
            best, where = "partially_supported", ch["chunk_id"]      # value+company+metric+period date in unstructured text
    return best, where


def verify_inference(c, fact_claims, status):
    prem = [p for p in fact_claims if p["id"] in c["premises"]]
    if any(status.get(p["id"]) not in ("supported", "partially_supported") for p in prem):
        return "unsupported"
    v = {p["id"]: p for p in prem}
    a, b = [v[i] for i in c["premises"]]
    if c["kind"] == "temporal":
        lo, hi = sorted([a, b], key=lambda x: x["end"])
        truth = "increase" if hi["value"] > lo["value"] else "decrease" if hi["value"] < lo["value"] else "no change"
    elif c["kind"] == "comparison":
        pick = (min if c["lower"] else max)([a, b], key=lambda x: x["value"])
        truth = pick["ticker"]
    else:
        truth = classify_pair({"ticker": a["ticker"], "concept": a["concepts"][0], "end": a["end"], "months": a["months"], "val": a["value"]},
                              {"ticker": b["ticker"], "concept": b["concepts"][0], "end": b["end"], "months": b["months"], "val": b["value"]})
    return "supported" if truth == c["asserted"] else "unsupported"


def verify(fact_claims, inf_claims, chunks):
    status = {}
    for c in fact_claims:
        status[c["id"]] = verify_fact(c, chunks)[0]
    for c in inf_claims:
        status[c["id"]] = verify_inference(c, fact_claims, status)
    return status


# ------------------------------------------------------------------ pipeline
class Pipeline:
    def __init__(self, retriever: Retriever):
        self.R = retriever

    def gather(self, s):
        """verification-driven retrieval for one sub-question; returns (resolved fact, chunks seen, rounds)."""
        seen, rounds = [], 0
        for q, strat, k in ((exact_query(s), "auto", 8), (text_query(s), "auto", 8), (text_query(s), "hybrid", 30)):
            rounds += 1
            hits, _ = self.R.search(q, k=k, strategy=strat)
            chunks = [h.chunk for h in hits]
            seen += chunks
            f = resolve(s, parse_facts(chunks))
            if f and verify_fact(fact_claim(0, f, s), chunks)[0] in ("supported", "partially_supported"):
                return f, seen, rounds
        return None, seen, rounds

    def run(self, query, mode="full"):
        """mode: full | single (baseline: ONE retrieval with the original question, no decomposition)."""
        t0 = time.perf_counter()
        plan = parse(query)
        out = {"query": query, "intent": plan["intent"], "mode": mode, "answer": None, "abstain": True,
               "supported_facts": [], "inferences": [], "conflicting_evidence": [], "missing_information": [],
               "uncertainty": [], "evidence_chunks": [], "rounds": 0}
        if plan["intent"] == "open":
            hits, _ = self.R.search(query, k=5, strategy="auto")
            out["evidence_chunks"] = [h.chunk["chunk_id"] for h in hits]
            out["missing_information"].append("question could not be reduced to verifiable facts (company + metric + period); "
                                              "showing retrieved passages only")
            out["passages"] = [h.chunk for h in hits]
            out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            return out
        res, evidence, rounds = {}, [], 0
        if mode == "single":
            hits, _ = self.R.search(query, k=10, strategy="auto")
            evidence, rounds = [h.chunk for h in hits], 1
            facts = parse_facts(evidence)
            res = {s["id"]: resolve(s, facts) for s in plan["subqs"]}
        else:
            for s in plan["subqs"]:
                f, seen, r = self.gather(s)
                res[s["id"]], evidence, rounds = f, evidence + seen, rounds + r
        for s in plan["subqs"]:
            if res.get(s["id"]) is None:
                out["missing_information"].append(f"no verified evidence for: {NAMES[s['ticker']]} {s['metric']} "
                                                  f"{period_phrase(s['end'], s['months'])}")
        answer, fcl, icl, notes = compose(plan, res)
        out["rounds"], out["evidence_chunks"] = rounds, sorted({c["chunk_id"] for c in evidence})
        out["_plan"], out["_res"] = plan, res          # internal (used by the evaluation, stripped before display)
        if answer is None:
            out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            return out
        status = verify(fcl, icl, evidence)
        for c in fcl:
            out["supported_facts" if status[c["id"]] != "unsupported" else "missing_information"].append(
                {**c, "verification": status[c["id"]]} if status[c["id"]] != "unsupported" else f"unverified: {c['text']}")
        for c in icl:
            out["inferences"].append({**c, "verification": status[c["id"]], "label": "inferred from the supported facts above"})
        for s in plan["subqs"]:
            f = res[s["id"]]
            if f["conflicting_values"]:
                out["conflicting_evidence"].append({"about": f"{NAMES[s['ticker']]} {s['metric']} {period_phrase(s['end'], s['months'])}",
                                                    "chosen": f["val"], "other_values": f["conflicting_values"],
                                                    "type": "genuine conflict (same entity, metric, period, scope) - latest filing used"})
        if notes.get("pair_type"):
            out["uncertainty"].append(f"figures differ due to: {notes['pair_type']}")
        if any(v == "partially_supported" for v in status.values()):
            out["uncertainty"].append("at least one claim is supported only by unstructured text (value+company+period date)")
        ok = all(v in ("supported", "partially_supported") for v in status.values())
        out["verified"], out["abstain"], out["answer"] = ok, not ok, answer if ok else None
        out["claim_status"] = status
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return out


if __name__ == "__main__":
    import json
    q = " ".join(sys.argv[1:]) or "What was Tesla's net income for the three months ended September 30, 2025?"
    r = Pipeline(Retriever()).run(q)
    r.pop("passages", None)
    print(json.dumps(r, indent=2, default=str))
