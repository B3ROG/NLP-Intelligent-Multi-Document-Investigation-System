"""
Failure analysis helper (evaluation section: "critical failure analysis").

Put at src/eval/failure_report.py; run from the repo root AFTER the evaluations:
    py src/eval/failure_report.py
Writes eval/failure_analysis.md with counts per failure category and concrete examples taken from
YOUR result files. It sorts and counts; YOU read the examples and write the explanations.
"""
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

NAMES = ["Apple", "Microsoft", "Amazon", "NVIDIA", "Meta", "Tesla"]
out = []


def rows(path):
    p = Path(path)
    return list(csv.DictReader(open(p, encoding="utf-8-sig"))) if p.exists() else []


def h(t):
    out.append(f"\n## {t}\n")


def examples(items, fmt, n=5):
    for x in items[:n]:
        out.append("- " + fmt(x))


# ---------------------------------------------------------------- retrieval
rr = [r for r in rows("eval/retrieval_per_query_base.csv") if r["strategy"] == "auto"]
if rr:
    h("Retrieval failures (strategy = auto)")
    bad = [r for r in rr if r["all_hops@10"] in ("0", "0.0")]
    out.append(f"{len(bad)} of {len(rr)} answerable queries do not have ALL evidence hops in the top 10.\n")
    miss = [r for r in bad if not r["first_rel_rank"]]
    part = [r for r in bad if r["first_rel_rank"]]
    out.append(f"- complete miss (no relevant chunk in top 10): {len(miss)}")
    out.append(f"- partial coverage (some hop found, another missing): {len(part)}\n")
    bytype = Counter(r["type"] for r in bad)
    out.append("By query type: " + ", ".join(f"{k}={v}" for k, v in bytype.most_common()) + "\n")
    out.append("Complete misses:")
    examples(miss, lambda r: f"[{r['type']}/{r['split']}] {r['query'][:120]}  (router: {r['router']})", 8)
    out.append("\nPartial coverage:")
    examples(part, lambda r: f"[{r['type']}/{r['split']}] {r['query'][:120]}  (first relevant rank {r['first_rel_rank']})", 8)

# ---------------------------------------------------------------- pipeline
pp = rows("eval/pipeline_per_query.csv")
if pp:
    h("Pipeline failures")
    for mode in ("full", "single"):
        items = [r for r in pp if r["mode"] == mode and r["answerable"] == "True"]
        wrong = [r for r in items if r["correct"] != "True"]
        abst = [r for r in wrong if r["abstain"] == "True"]
        ans_wrong = [r for r in wrong if r["abstain"] != "True"]
        out.append(f"**{mode}**: {len(wrong)}/{len(items)} answerable queries not answered correctly "
                   f"({len(abst)} abstentions, {len(ans_wrong)} wrong answers)\n")
        out.append("  by type: " + ", ".join(f"{k}={v}" for k, v in Counter(r["type"] for r in wrong).most_common()) + "\n")
        examples(wrong, lambda r: f"[{r['type']}] {r['query'][:110]} -> {r['answer'] or 'ABSTAIN'} | gold {r['gold'][:50]} | {r['missing'][:90]}", 5)
    full = [r for r in pp if r["mode"] == "full"]
    un = [r for r in full if r["answerable"] != "True"]
    out.append(f"\nUnanswerable queries: {sum(r['abstain'] == 'True' for r in un)}/{len(un)} correctly abstained.")
    out.append(f"Re-retrieval rounds on answerable queries (full): mean "
               f"{sum(int(r['rounds']) for r in full if r['answerable'] == 'True') / max(1, sum(r['answerable'] == 'True' for r in full)):.2f}")

# ---------------------------------------------------------------- NLI on real text
nl = rows("eval/nli_predictions_real.csv")
if nl:
    h("NLI errors on the human-verified real-text set")
    systems = [c for c in nl[0] if c not in ("premise", "hypothesis", "gold")]

    def swapped(r):
        m = re.match(r"\[([^,\]]+)", r["premise"])
        prem_c = m.group(1) if m else None
        hyp_c = next((n for n in NAMES if r["hypothesis"].startswith(n)), None)
        return bool(prem_c and hyp_c and prem_c != hyp_c)

    out.append(f"Gold distribution: {dict(Counter(r['gold'] for r in nl))}\n")
    for s in systems:
        fe = [r for r in nl if r["gold"] == "neutral" and r[s] == "entailment"]
        fc = [r for r in nl if r["gold"] == "neutral" and r[s] == "contradiction"]
        out.append(f"**{s}**: neutral -> entailment: {len(fe)} (of which hypothesis names a DIFFERENT company than the premise: "
                   f"{sum(swapped(r) for r in fe)}); neutral -> contradiction: {len(fc)} "
                   f"(different company: {sum(swapped(r) for r in fc)})")
    s = systems[-1]
    CHANGE = re.compile(r"(increas|decreas|grew|growth|rose|fell|declin|\bup\b|\bdown\b|higher|lower|gain|reduc)\w*", re.I)

    def category(r):
        if swapped(r):
            return "different company"
        m = re.search(r"\$\s?([\d,.]+)", r["hypothesis"])
        prem = r["premise"]
        if m:
            i = prem.find(m.group(1))
            if i > 0 and CHANGE.search(prem[max(0, i - 70):i]):
                return "amount is a CHANGE (increase/decrease/up/down), not a level"
        if re.search(r"annuali[sz]ed|run[- ]rate", prem, re.I):
            return "annualised / run-rate figure"
        return "other (segment, scope or period - read manually)"

    fe_all = [r for r in nl if r["gold"] == "neutral" and r[s] == "entailment"]
    cats = Counter(category(r) for r in fe_all)
    out.append(f"\nHeuristic cause of the {len(fe_all)} false entailments of {s} (regex-based: VERIFY by reading):")
    for k, v in cats.most_common():
        out.append(f"- {k}: {v}")
    out.append(f"\nExamples of false entailment ({s}):")
    examples([r for r in nl if r['gold'] == 'neutral' and r[s] == 'entailment'],
             lambda r: f"premise: {r['premise'][:130]} | hypothesis: {r['hypothesis'][:80]}", 6)

Path("eval").mkdir(exist_ok=True)
Path("eval/failure_analysis.md").write_text("# Failure analysis (auto-generated counts and examples)\n" + "\n".join(out), encoding="utf-8")
print("\n".join(out))
print("\nSaved eval/failure_analysis.md")
