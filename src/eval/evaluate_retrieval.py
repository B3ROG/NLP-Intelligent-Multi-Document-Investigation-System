"""
Step 6: retrieval evaluation, baseline comparison, ablation and resource experiments
(requirements B, G and the evaluation section).

Put at src/eval/evaluate_retrieval.py; run from the repo root:

    py src/eval/evaluate_retrieval.py                         # all strategies, dev + test
    py src/eval/evaluate_retrieval.py --index hnsw --tag hnsw # exact (flat) vs approximate (HNSW)
    py src/eval/evaluate_retrieval.py --model sentence-transformers/all-MiniLM-L6-v2 --tag minilm
    py src/eval/evaluate_retrieval.py --out data/processed_c100 --tag chunk100   # other chunk size
        (first build it:  py src/ingest/parse_and_chunk.py build --chunk-size 100 --out data/processed_c100)

STRATEGIES
  bm25, dense, hybrid (fixed 50/50 RRF)  = baselines
  temporal  = metadata filters + BM25
  auto      = full system: router weights + metadata filters
  auto_nofilter = ABLATION: router weights, no company/year filters
  auto_fixed    = ABLATION: filters, no router (fixed 50/50 weights)

METRICS (answerable queries only; binary relevance by answer-string matching, see make_eval_queries.py)
  R@k      : fraction of evidence hops that have >=1 relevant chunk in the top k
  AllHops@k: fraction of queries where EVERY hop is covered in the top k (multi-document success)
  MRR@10   : 1/rank of the first relevant chunk (any hop)
  nDCG@10  : binary gains, log2 discount
Report TEST numbers; use DEV only for tuning decisions.
"""
import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path[:0] = ["src/retrieval", "src/eval"]
from make_eval_queries import is_relevant  # noqa: E402
from retrieval import Retriever  # noqa: E402

STRATS = ["bm25", "dense", "hybrid", "temporal", "auto_nofilter", "auto_fixed", "auto"]
KS = [1, 5, 10]


def ndcg(ranked, relset, k=10):
    dcg = sum(1 / math.log2(i + 2) for i, x in enumerate(ranked[:k]) if x in relset)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relset), k)))
    return dcg / ideal if ideal else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--index", default="flat", choices=["flat", "hnsw"])
    ap.add_argument("--queries", default="eval/queries.jsonl")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--strategies", nargs="*", default=STRATS)
    a = ap.parse_args()

    qs = [json.loads(l) for l in open(a.queries, encoding="utf-8")]
    qs = [q for q in qs if q["answerable"]]
    t0 = time.time()
    R = Retriever(a.out, a.model, a.index)
    build_s = time.time() - t0
    print(f"{len(R.chunks)} chunks, retriever ready in {build_s:.0f}s (includes embedding if not cached); "
          f"{len(qs)} answerable queries")
    R.search("warm up the encoder", k=3, strategy="dense")          # exclude model load from latency

    # relevant chunk sets per hop (corpus-dependent, so recomputed for every chunking)
    hop_rel = {q["qid"]: [{i for i, c in enumerate(R.chunks) if is_relevant(c, h)} for h in q["evidence"]] for q in qs}

    rows, per_query = defaultdict(list), []
    for strat in a.strategies:
        for q in qs:
            hits, info = R.search(q["query"], k=10, strategy=strat)
            ranked = [h.idx for h in hits]
            hops = hop_rel[q["qid"]]
            union = set().union(*hops)
            rr = next((1 / (r + 1) for r, x in enumerate(ranked) if x in union), 0.0)
            m = {"mrr": rr, "ndcg": ndcg(ranked, union), "ms": info["latency_ms"]}
            for k in KS:
                cov = [bool(set(ranked[:k]) & hr) for hr in hops]
                m[f"R@{k}"], m[f"All@{k}"] = float(np.mean(cov)), float(all(cov))
            m.update(strategy=strat, type=q["type"], split=q["split"], qid=q["qid"], hops=len(hops))
            rows[strat].append(m)
            per_query.append({"qid": q["qid"], "type": q["type"], "split": q["split"], "strategy": strat,
                              "first_rel_rank": next((r + 1 for r, x in enumerate(ranked) if x in union), None),
                              "all_hops@10": m["All@10"], "router": info["plan"]["reason"] if strat == "auto" else "",
                              "query": q["query"]})

    def agg(items):
        keys = ["R@1", "R@5", "R@10", "All@10", "mrr", "ndcg", "ms"]
        d = {k: round(float(np.mean([x[k] for x in items])), 3) for k in keys}
        d["p95_ms"] = round(float(np.percentile([x["ms"] for x in items], 95)), 1)
        d["n"] = len(items)
        return d

    results = {"config": vars(a) | {"n_chunks": len(R.chunks), "setup_seconds": round(build_s)}, "splits": {}}
    for split in ("dev", "test"):
        results["splits"][split] = {"overall": {}, "by_type": {}}
        print(f"\n=== {split.upper()} (n queries = {sum(1 for q in qs if q['split'] == split)}) ===")
        print(f"{'strategy':<15}{'R@1':>7}{'R@5':>7}{'R@10':>7}{'All@10':>8}{'MRR':>7}{'nDCG':>7}{'ms':>8}{'p95':>8}")
        for s in a.strategies:
            items = [x for x in rows[s] if x["split"] == split]
            if not items:
                continue
            g = agg(items)
            results["splits"][split]["overall"][s] = g
            print(f"{s:<15}{g['R@1']:>7}{g['R@5']:>7}{g['R@10']:>7}{g['All@10']:>8}{g['mrr']:>7}{g['ndcg']:>7}{g['ms']:>8}{g['p95_ms']:>8}")
        types = sorted({q["type"] for q in qs if q["split"] == split})
        for t in types:
            results["splits"][split]["by_type"][t] = {s: agg([x for x in rows[s] if x["split"] == split and x["type"] == t])
                                                      for s in a.strategies if any(x["split"] == split and x["type"] == t for x in rows[s])}
        print(f"\n  All@10 by query type ({split})")
        print("  " + f"{'type':<17}" + "".join(f"{s:>14}" for s in a.strategies))
        for t in types:
            print("  " + f"{t:<17}" + "".join(f"{results['splits'][split]['by_type'][t].get(s, {}).get('All@10', float('nan')):>14}" for s in a.strategies))

    Path("eval").mkdir(exist_ok=True)
    Path(f"eval/retrieval_results_{a.tag}.json").write_text(json.dumps(results, indent=2))
    with open(f"eval/retrieval_per_query_{a.tag}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(per_query[0]))
        w.writeheader()
        w.writerows(per_query)
    print(f"\nSaved eval/retrieval_results_{a.tag}.json and eval/retrieval_per_query_{a.tag}.csv")
    print("Failure analysis: open the CSV, filter strategy=auto, first_rel_rank empty or all_hops@10=0.")


if __name__ == "__main__":
    main()
