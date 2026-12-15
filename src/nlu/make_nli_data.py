"""
Step 4a: build NLI / contradiction data (requirement C and E).

Put at src/nlu/make_nli_data.py; run from the repo root:   py src/nlu/make_nli_data.py

Three labels (standard NLI), with the financial distinctions built in:
  entailment    - hypothesis restates the premise (same figure, maybe rounded/rescaled)
  contradiction - SAME company, metric AND period, but a different figure
  neutral       - NOT a contradiction because something differs: reporting period
                  (other quarter/year), scope (quarterly vs year-to-date, same end date),
                  entity (another company) or metric. This is the "genuine contradiction
                  vs. difference in period/entity/scope" distinction of requirement E.

TRAIN / DEV / TEST-SYNTH are generated from structured XBRL facts, so labels are correct by
construction. Split BY COMPANY (train: AAPL MSFT AMZN NVDA, dev: META, test: TSLA) so the
test measures generalisation to an unseen company, not memorised templates.

Synthetic data alone proves little (templated language). So this script also writes
eval/real_nli_candidates.csv: REAL sentences from the filings (premise) with generated
hypotheses and a SUGGESTED label. YOU must read each row and fill the `label` column
(entailment / contradiction / neutral), correcting the suggestion where it is wrong.
That human-verified file is the real test set. Do not train on it.
"""
import argparse
import csv
import json
import random
import re
from datetime import date
from pathlib import Path

NAMES = {"AAPL": "Apple", "MSFT": "Microsoft", "AMZN": "Amazon", "NVDA": "NVIDIA",
         "META": "Meta", "TSLA": "Tesla"}
METRICS = {
    "Revenues": "total revenue", "RevenueFromContractWithCustomerExcludingAssessedTax": "revenue",
    "GrossProfit": "gross profit", "OperatingIncomeLoss": "operating income",
    "NetIncomeLoss": "net income", "ResearchAndDevelopmentExpense": "research and development expense",
    "Assets": "total assets", "Liabilities": "total liabilities",
    "StockholdersEquity": "stockholders' equity", "CashAndCashEquivalentsAtCarryingValue": "cash and cash equivalents",
}
WORD = {3: "three", 6: "six", 9: "nine", 12: "twelve"}
SPLIT = {"META": "dev", "TSLA": "test"}          # everything else -> train
P_TEMPL = ["{c} reported {m} of {v} {p}.", "{P}, {c}'s {m} was {v}.", "{M} totaled {v} for {c} {p}."]
H_TEMPL = ["{c} had {m} of {v} {p}.", "{P}, {c} recorded {m} of {v}.", "The {m} of {c} {p} was {v}."]


# ------------------------------------------------------------ XBRL facts
def d(s):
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
                if r.get("form") not in ("10-K", "10-Q") or r["end"] < "2020-01-01" or r["val"] < 1e7:
                    continue
                key = (r.get("start"), r["end"])
                if key in seen:
                    continue
                seen.add(key)
                end, start = d(r["end"]), (d(r["start"]) if r.get("start") else None)
                months = round((end - start).days / 30.4) if start else None
                if start and months not in WORD:
                    continue
                out.append({"t": t, "concept": concept, "end": end, "months": months, "val": float(r["val"])})
    return out


def period(f):
    return f"for the {WORD[f['months']]} months ended {fdate(f['end'])}" if f["months"] else f"as of {fdate(f['end'])}"


def fmt(v, style):
    return f"${v / 1e9:.2f} billion" if style == "b" and v >= 1e9 else f"${v / 1e6:,.0f} million"


def render(templs, f, val_str, rng):
    p, m, c = period(f), METRICS[f["concept"]], NAMES[f["t"]]
    return rng.choice(templs).format(c=c, m=m, M=m[0].upper() + m[1:], v=val_str, p=p, P=p[0].upper() + p[1:])


def alt_value(v, rng):
    for _ in range(20):
        v2 = float(f"{v * (1 + rng.choice([-1, 1]) * rng.uniform(0.05, 0.4)):.3g}")
        if abs(v2 - v) / v > 0.02:
            return v2
    return v * 1.2


def build_pairs(pool, extra, n_prem, rng):
    """premises come from `pool`; entity-neutral hypotheses may also use `extra` (other companies)."""
    facts = pool + extra
    by_t = {}
    for f in facts:
        by_t.setdefault((f["t"], f["concept"]), []).append(f)
    pairs, prem = [], rng.sample(pool, min(n_prem, len(pool)))
    for f in prem:
        s1 = rng.choice("bm")
        P = render(P_TEMPL, f, fmt(f["val"], s1), rng)
        s2 = "m" if s1 == "b" else "b"
        h_ent = fmt(f["val"], s2)
        if abs(float(re.sub(r"[^\d.]", "", h_ent)) * (1e9 if "billion" in h_ent else 1e6) - f["val"]) / f["val"] > 0.006:
            h_ent = fmt(f["val"], "m")
        pairs.append((P, render(H_TEMPL, f, h_ent, rng), "entailment", "entail"))
        pairs.append((P, render(H_TEMPL, f, fmt(alt_value(f["val"], rng), rng.choice("bm")), rng),
                      "contradiction", "contra"))
        same = by_t[(f["t"], f["concept"])]
        opts = []
        sc = [g for g in same if g["end"] == f["end"] and g["months"] != f["months"]]
        pe = [g for g in same if abs((g["end"] - f["end"]).days) >= 60 and g["months"] == f["months"]]
        en = [g for g in facts if g["t"] != f["t"] and g["concept"] == f["concept"]
              and g["months"] == f["months"] and abs((g["end"] - f["end"]).days) <= 45]
        me = [g for g in facts if g["t"] == f["t"] and g["end"] == f["end"] and g["months"] == f["months"]
              and g["concept"] != f["concept"]]
        for name, pool in (("scope", sc), ("period", pe), ("entity", en), ("metric", me)):
            if pool:
                opts.append((name, pool))
        if opts:
            name, pool = rng.choice(opts)
            g = rng.choice(pool)
            pairs.append((P, render(H_TEMPL, g, fmt(g["val"], rng.choice("bm")), rng), "neutral", "neutral_" + name))
    return pairs


# ------------------------------------------------- real-sentence candidates
AMT = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)\s?(billion|million)\b", re.I)
KEYS = ["net sales", "total net sales", "revenue", "net income", "gross margin", "gross profit",
        "operating income", "operating expenses", "research and development", "cash and cash equivalents"]


def real_candidates(proc, per_company, rng):
    docs = [json.loads(l) for l in open(Path(proc) / "docs.jsonl", encoding="utf-8")]
    out, bycomp = [], {}
    for doc in docs:
        if doc["source_type"] == "xbrl_json":
            continue
        text = (Path(proc) / "texts" / f"{doc['doc_id']}.txt").read_text(encoding="utf-8")
        for line in text.split("\n"):
            if " | " in line:
                continue
            for s in re.split(r"(?<=[.!?])\s+", line):
                n = len(s.split())
                key = next((k for k in KEYS if k in s.lower()), None)
                if 10 <= n <= 55 and key and len(AMT.findall(s)) == 1:
                    bycomp.setdefault(doc["ticker"], []).append((s.strip(), key, doc))
    for t, sents in bycomp.items():
        rng.shuffle(sents)
        for s, key, doc in sents[:per_company]:
            num, unit = AMT.search(s).groups()
            x, c = float(num.replace(",", "")), NAMES[t]
            prem = f"[{c}, {doc['doc_type']}] {s}"
            amount = f"${num} {unit.lower()}"
            dec = len(num.split(".")[1]) if "." in num else 0
            alt = x * (1 + rng.choice([-1, 1]) * rng.uniform(0.08, 0.4))
            alt_s = f"${alt:,.{dec}f} {unit.lower()}"
            other = NAMES[rng.choice([k for k in NAMES if k != t])]
            for hyp, lab in ((f"{c} reported {key} of {amount}.", "entailment"),
                             (f"{c} reported {key} of {alt_s}.", "contradiction"),
                             (f"{other} reported {key} of {amount}.", "neutral")):
                out.append({"premise": prem, "hypothesis": hyp, "suggested_label": lab, "label": "",
                            "source": doc["doc_id"]})
    rng.shuffle(out)
    return out


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/xbrl_json")
    ap.add_argument("--proc", default="data/processed")
    ap.add_argument("--out", default="data/nli")
    ap.add_argument("--n-train", type=int, default=1200, help="premises (x3 pairs each)")
    ap.add_argument("--per-company", type=int, default=6, help="real sentences per company")
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path("eval").mkdir(exist_ok=True)
    facts = load_facts(a.raw)
    print(f"{len(facts)} usable XBRL facts from {len({f['t'] for f in facts})} companies")
    for split, n in (("train", a.n_train), ("dev", 150), ("test_synth", 200)):
        key = {"train": None, "dev": "dev", "test_synth": "test"}[split]
        pool = [f for f in facts if (SPLIT.get(f["t"]) == key if key else f["t"] not in SPLIT)]
        extra = [] if split == "train" else [f for f in facts if f["t"] not in SPLIT]
        pairs = build_pairs(pool, extra, n, rng)
        rows = [{"premise": p, "hypothesis": h, "label": l, "kind": k} for p, h, l, k in pairs]
        rng.shuffle(rows)
        write_jsonl(Path(a.out) / f"{split}.jsonl", rows)
        dist = {l: sum(r["label"] == l for r in rows) for l in ("entailment", "contradiction", "neutral")}
        kinds = {k: sum(r["kind"] == k for r in rows) for k in sorted({r["kind"] for r in rows})}
        print(f"{split:<11} {len(rows):>5} pairs  {dist}\n{'':<11} kinds: {kinds}")
    cand = real_candidates(a.proc, a.per_company, rng)
    with open("eval/real_nli_candidates.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["premise", "hypothesis", "suggested_label", "label", "source"])
        w.writeheader()
        w.writerows(cand)
    print(f"\nWrote {len(cand)} real candidates -> eval/real_nli_candidates.csv  (fill the `label` column!)")
