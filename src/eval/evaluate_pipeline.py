"""
Step 8: evaluation of the reasoning pipeline and INDEPENDENT evaluation of the verifier
(requirements D, E, F and the evaluation section).

Put at src/eval/evaluate_pipeline.py; run from the repo root:
    py src/eval/evaluate_pipeline.py            # pipeline vs single-retrieval baseline + verifier evaluation
    py src/eval/evaluate_pipeline.py --nli      # also include the fine-tuned NLI model as a verifier baseline

PART 1  Answer quality (structured queries: numeric, temporal, comparison, scope/contradiction, unanswerable)
   full   = decomposition + multi-round retrieval + verification + abstention
   single = baseline: ONE retrieval with the original question, same composer/verifier, no decomposition
   Metrics: accuracy (all answerable), answered %, selective accuracy (correct among answered),
            wrong-answer rate (answered but wrong = the harmful error), false abstention,
            abstention rate on unanswerable queries (should be 100%).
   Multi-evidence check: for queries whose answer needs 2 facts, we count how many cite >= 2 distinct
   evidence chunks and verify that removing either fact makes the answer impossible.
PART 2  Verifier evaluation: take claims the pipeline verified as correct, then CORRUPT each one
   (wrong value / wrong company / wrong period / wrong metric) and check whether the verifier rejects it.
   Compared with: a naive "is the number anywhere in the retrieved text?" verifier, and (--nli) fine-tuned NLI shown the in-distribution rendering
   of the true fact (best case for NLI). Text queries (manual) are not covered by this structured check.
Report TEST-split numbers; the verifier part also reports META/TSLA-only numbers (NLI never saw them).
"""
import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import numpy as np

sys.path[:0] = ["src/retrieval", "src/reasoning", "src/eval"]
import pipeline as P  # noqa: E402
from retrieval import Retriever, tokenize  # noqa: E402

STRUCT_TYPES = {"numeric_exact", "numeric_natural", "temporal", "comparison", "contradiction"}
MULTI = {"temporal", "comparison", "contradiction"}
CONCEPTS = list(P.CONCEPT_PHRASE)


def amounts(s):
    return sorted(int(x.replace(",", "")) for x in re.findall(r"\$([\d,]+) million", s or ""))


def correct(pred, q):
    if not pred or amounts(pred) != amounts(q["answer"]):
        return False
    g, t = q["answer"], q["type"]
    if t == "temporal":
        return pred.split()[0] == g.split()[0]
    if t == "comparison":
        return pred.split(" (")[0] == g.split(" (")[0]
    if t == "contradiction":
        return pred.startswith("No") == g.startswith("No")
    return True


def prf(pred_pos, gold_pos):
    tp = sum(p and g for p, g in zip(pred_pos, gold_pos))
    fp = sum(p and not g for p, g in zip(pred_pos, gold_pos))
    fn = sum((not p) and g for p, g in zip(pred_pos, gold_pos))
    pr, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {"precision": round(pr, 3), "recall": round(rc, 3), "f1": round(2 * pr * rc / max(1e-9, pr + rc), 3)}


def claim_text(c):
    return (f"{P.NAMES[c['ticker']]}'s {P.CONCEPT_PHRASE.get(c['concepts'][0], c['concepts'][0])} "
            f"{P.period_phrase(c['end'], c['months'])} was {P.money(c['value'])}.")


def nli_text(c):
    return (f"{P.NAMES[c['ticker']]} reported {P.CONCEPT_PHRASE.get(c['concepts'][0], c['concepts'][0])} of "
            f"{P.money(c['value'])} {P.period_phrase(c['end'], c['months'])}.")


def corrupt(c, rng):
    f = 1 + rng.choice([-1, 1]) * rng.uniform(0.05, 0.4)
    nv = int(float(f"{c['value'] * f:.3g}"))
    nv = nv if nv != c["value"] else nv + 10 ** 6
    return [("value", {**c, "value": nv}),
            ("entity", {**c, "ticker": rng.choice([t for t in P.NAMES if t != c["ticker"]])}),
            ("period", {**c, "end": c["end"] + timedelta(days=91)}),
            ("metric", {**c, "concepts": [rng.choice([x for x in CONCEPTS if x not in c["concepts"]])]})]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--queries", default="eval/queries.jsonl")
    ap.add_argument("--nli", action="store_true")
    ap.add_argument("--nli-model", default="models/nli-finetuned")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    qs = [json.loads(l) for l in open(a.queries, encoding="utf-8")]
    qs = [q for q in qs if q["type"] in STRUCT_TYPES | {"unanswerable"} and q["verified_by"] in ("xbrl", "construction")]
    R = Retriever(a.out)
    R.search("warm up", k=3, strategy="dense")
    pipe = P.Pipeline(R)
    by_id = {c["chunk_id"]: c for c in R.chunks}
    print(f"{len(qs)} structured queries ({sum(q['answerable'] for q in qs)} answerable)")

    runs, rows = {}, []
    for mode in ("full", "single"):
        for q in qs:
            r = pipe.run(q["query"], mode=mode)
            ok = (not r["abstain"]) and correct(r["answer"], q)
            runs[(mode, q["qid"])] = r
            srcs = len({c["source"] for c in r["supported_facts"]})
            rows.append({"mode": mode, "qid": q["qid"], "type": q["type"], "split": q["split"], "answerable": q["answerable"],
                         "abstain": r["abstain"], "correct": ok, "answer": r["answer"], "gold": q["answer"],
                         "intent": r["intent"], "rounds": r["rounds"], "ms": r["latency_ms"], "n_sources": srcs,
                         "nli_seen_possible": q["nli_seen_possible"], "query": q["query"],
                         "missing": "; ".join(map(str, r["missing_information"]))})

    def agg(items):
        ans = [x for x in items if x["answerable"]]
        un = [x for x in items if not x["answerable"]]
        d = {"n_answerable": len(ans), "n_unanswerable": len(un)}
        if ans:
            answered = [x for x in ans if not x["abstain"]]
            d.update(accuracy=round(np.mean([x["correct"] for x in ans]), 3), answered=round(len(answered) / len(ans), 3),
                     selective_accuracy=round(np.mean([x["correct"] for x in answered]), 3) if answered else None,
                     wrong_answer_rate=round(sum(not x["correct"] for x in answered) / len(ans), 3),
                     false_abstention=round(sum(x["abstain"] for x in ans) / len(ans), 3),
                     rounds=round(np.mean([x["rounds"] for x in ans]), 2), ms=round(np.mean([x["ms"] for x in ans]), 0))
        if un:
            d["abstention_on_unanswerable"] = round(np.mean([x["abstain"] for x in un]), 3)
        return d

    res = {"answers": {}, "verifier": {}}
    for split in ("dev", "test"):
        print(f"\n=== ANSWER QUALITY, {split.upper()} ===")
        print(f"{'mode':<8}{'type':<17}{'acc':>6}{'answered':>10}{'sel.acc':>9}{'wrong':>7}{'f.abst':>8}{'rounds':>8}{'ms':>7}{'abst@unans':>12}")
        for mode in ("full", "single"):
            for t in ["ALL"] + sorted(STRUCT_TYPES | {"unanswerable"}):
                items = [x for x in rows if x["mode"] == mode and x["split"] == split and (t == "ALL" or x["type"] == t)]
                if not items:
                    continue
                g = agg(items)
                res["answers"].setdefault(split, {}).setdefault(mode, {})[t] = g
                print(f"{mode:<8}{t:<17}{str(g.get('accuracy', '')):>6}{str(g.get('answered', '')):>10}{str(g.get('selective_accuracy', '')):>9}"
                      f"{str(g.get('wrong_answer_rate', '')):>7}{str(g.get('false_abstention', '')):>8}{str(g.get('rounds', '')):>8}"
                      f"{str(g.get('ms', '')):>7}{str(g.get('abstention_on_unanswerable', '')):>12}")

    # ---- multi-evidence dependency
    multi = [q for q in qs if q["type"] in MULTI and q["answerable"]]
    good = [q for q in multi if correct(runs[("full", q["qid"])]["answer"], q) and not runs[("full", q["qid"])]["abstain"]]
    two_src = [q for q in good if len({c["source"] for c in runs[("full", q["qid"])]["supported_facts"]}) >= 2]
    dropped = 0
    for q in good:
        r = runs[("full", q["qid"])]
        for j in list(r["_res"]):
            dropped += P.compose(r["_plan"], {k: v for k, v in r["_res"].items() if k != j})[0] is None
    n_drops = sum(len(runs[("full", q["qid"])]["_res"]) for q in good)
    res["multi_evidence"] = {"multi_queries": len(multi), "answered_correctly": len(good),
                             "use_2plus_distinct_chunks": len(two_src), "drop_one_fact_blocks_answer": f"{dropped}/{n_drops}"}
    print("\n=== MULTI-EVIDENCE DEPENDENCE (requirement D) ===")
    print(res["multi_evidence"])

    # ---- verifier evaluation
    nli = None
    if a.nli:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.nli_model)
        model = AutoModelForSequenceClassification.from_pretrained(a.nli_model).eval()
        id2l = {int(k): v.lower() for k, v in model.config.id2label.items()}

        def nli(prem, hyp):
            with torch.no_grad():
                enc = tok(prem, hyp, truncation=True, max_length=128, return_tensors="pt")
                return id2l[int(model(**enc).logits.argmax(-1))] == "entailment"

    cases = []   # (corruption, claim, original_claim, evidence_chunks, qid)
    for q in qs:
        r = runs[("full", q["qid"])]
        if not q["answerable"] or r["abstain"] or not correct(r["answer"], q):
            continue
        ev = [by_id[i] for i in r["evidence_chunks"] if i in by_id]
        for c in r["supported_facts"]:
            c0 = {k: c[k] for k in ("ticker", "concepts", "end", "months", "value")}
            cases.append(("original", c0, c0, ev, q))
            for kind, cc in corrupt(c0, rng):
                cases.append((kind, cc, c0, ev, q))

    def number_in_context(c, ev):          # naive check: is the figure anywhere in the retrieved text?
        return any(P._val_in(x["text"], c["value"]) for x in ev)

    systems = {"numeric-aware verifier": lambda c, c0, ev: P.verify_fact(c, ev)[0] in ("supported", "partially_supported"),
               "number-in-context baseline": lambda c, c0, ev: number_in_context(c, ev)}
    if nli:
        systems["fine-tuned NLI (best case)"] = lambda c, c0, ev: nli(nli_text(c0), nli_text(c))

    for subset, flt in (("all", lambda q: True), ("unseen_by_nli(META,TSLA)", lambda q: not q["nli_seen_possible"])):
        sub = [x for x in cases if flt(x[4])]
        if not sub:
            continue
        print(f"\n=== VERIFIER EVALUATION [{subset}]  ({sum(x[0] == 'original' for x in sub)} true claims, "
              f"{sum(x[0] != 'original' for x in sub)} corrupted) ===")
        print(f"{'system':<28}{'accept true':>12}{'reject value':>13}{'reject entity':>14}{'reject period':>14}{'reject metric':>14}{'reject F1':>11}")
        for name, fn in systems.items():
            acc = [(x[0], fn(x[1], x[2], x[3])) for x in sub]
            rate = lambda k: round(float(np.mean([a_ if k == "original" else (not a_) for kk, a_ in acc if kk == k])), 3)
            f1 = prf([not a_ for k, a_ in acc], [k != "original" for k, _ in acc])
            res["verifier"].setdefault(subset, {})[name] = {"accept_true": rate("original"), "reject_value": rate("value"),
                                                           "reject_entity": rate("entity"), "reject_period": rate("period"),
                                                           "reject_metric": rate("metric"), **{"reject_" + k: v for k, v in f1.items()}}
            print(f"{name:<28}{rate('original'):>12}{rate('value'):>13}{rate('entity'):>14}{rate('period'):>14}{rate('metric'):>14}{f1['f1']:>11}")

    Path("eval").mkdir(exist_ok=True)
    Path("eval/pipeline_results.json").write_text(json.dumps(res, indent=2, default=str))
    with open("eval/pipeline_per_query.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nSaved eval/pipeline_results.json and eval/pipeline_per_query.csv (failure analysis: filter mode=full, correct=False)")


if __name__ == "__main__":
    main()
