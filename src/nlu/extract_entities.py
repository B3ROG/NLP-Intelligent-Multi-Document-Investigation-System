"""
Step 3b: named-entity and relationship extraction (requirement A) + entity index for
relationship-oriented retrieval (requirement B).

Put at src/nlu/extract_entities.py; run from the repo root:
    pip install spacy
    python -m spacy download en_core_web_sm
    py src/nlu/extract_entities.py                 # all chunks (~3-6 min on CPU)
    py src/nlu/extract_entities.py --only-new      # incremental: only chunks not processed yet

OUTPUTS (data/processed/)
    entities.jsonl     per chunk: entities [(text, label)] and relation triples
    entity_index.json  entity (lower-cased) -> chunk ids   (ORG / PERSON / PRODUCT / GPE)
    eval/relations_sample.csv   40 random extracted relations for a quick HUMAN precision check
                               (fill the `correct` column with 1 or 0, report the precision)

METHOD
  * Text chunks: spaCy `en_core_web_sm` NER (ORG, PERSON, GPE, PRODUCT, LAW, EVENT, MONEY, DATE, PERCENT).
    A small CNN model was chosen on purpose: CPU-friendly, fast enough for incremental uploads.
  * Relations (text): two ORG mentions in one sentence, at most 10 words apart, with a trigger word
    between them -> (ORG1, relation, ORG2): acquires, invests_in, partners_with, supplier_of,
    customer_of, competes_with, subsidiary_of, licenses_from. Rule-based => precise but low recall;
    the human precision sample quantifies that.
  * Structured chunks (XBRL): exact triples (TICKER, reported:<concept>, value, period) from the fact lines.
"""
import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path[:0] = ["src/reasoning"]
from pipeline import FACT_RE  # noqa: E402

KEEP_INDEX = {"ORG", "PERSON", "GPE", "PRODUCT"}
KEEP_ENT = KEEP_INDEX | {"LAW", "EVENT", "MONEY", "DATE", "PERCENT"}
TRIGGERS = [(r"\bacqui\w*|\bmerge[dr]?\b|\bmerger\b", "acquires"), (r"\binvest\w*", "invests_in"),
            (r"\bpartner\w*|\bcollaborat\w*|\bjoint venture", "partners_with"),
            (r"\bsuppl\w*|\bmanufactur\w*|\bfoundr\w*", "supplier_of"), (r"\bcustomer\w*", "customer_of"),
            (r"\bcompet\w*", "competes_with"), (r"\bsubsidiar\w*", "subsidiary_of"), (r"\blicens\w*", "licenses_from")]
STOP_ENT = {"company", "the company", "board", "audit committee", "sec", "fasb", "u.s.", "us", "gaap", "inc.", "inc", "corp"}


def norm(t):
    t = re.sub(r"^(the|a|an)\s+", "", t.strip(), flags=re.I).strip(" ,.;:()\"'")
    return re.sub(r"\s+", " ", t)


def load_chunks(out):
    return [json.loads(l) for l in open(Path(out) / "chunks.jsonl", encoding="utf-8")]


def structured(ch):
    rels = [{"subj": m["t"], "rel": f"reported:{m['c']}", "obj": m["v"].replace(",", ""),
             "period": f"{m['s'] or ''}..{m['e'] or m['e2']}", "evidence": m.group(0)[:160]} for m in FACT_RE.finditer(ch["text"])]
    return [{"text": ch["ticker"], "label": "ORG"}], rels


def extract(out="data/processed", only_new=False):
    import spacy
    nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer", "attribute_ruler"])
    nlp.add_pipe("sentencizer")
    chunks = load_chunks(out)
    path = Path(out) / "entities.jsonl"
    done = {json.loads(l)["chunk_id"] for l in open(path, encoding="utf-8")} if (only_new and path.exists()) else set()
    todo = [c for c in chunks if c["chunk_id"] not in done]
    text_chunks = [c for c in todo if c["source_type"] != "xbrl_json"]
    rows = {}
    for ch in todo:
        if ch["source_type"] == "xbrl_json":
            e, r = structured(ch)
            rows[ch["chunk_id"]] = {"chunk_id": ch["chunk_id"], "entities": e, "relations": r}
    for ch, doc in zip(text_chunks, nlp.pipe([c["text"] for c in text_chunks], batch_size=64)):
        ents = {(norm(e.text), e.label_) for e in doc.ents if e.label_ in KEEP_ENT and norm(e.text).lower() not in STOP_ENT}
        rels = []
        for sent in doc.sents:
            orgs = [e for e in sent.ents if e.label_ == "ORG" and norm(e.text).lower() not in STOP_ENT]
            for a, b in zip(orgs, orgs[1:]):
                between = doc.text[a.end_char:b.start_char]
                if norm(a.text).lower() == norm(b.text).lower() or len(between.split()) > 10:
                    continue
                for pat, rel in TRIGGERS:
                    if re.search(pat, between, re.I):
                        rels.append({"subj": norm(a.text), "rel": rel, "obj": norm(b.text), "evidence": sent.text.strip()[:200]})
                        break
        rows[ch["chunk_id"]] = {"chunk_id": ch["chunk_id"], "entities": [{"text": t, "label": l} for t, l in sorted(ents)],
                                "relations": rels}
    with open(path, "a" if only_new else "w", encoding="utf-8") as f:
        for c in todo:
            f.write(json.dumps(rows[c["chunk_id"]], ensure_ascii=False) + "\n")
    # entity index (rebuilt from the full file)
    idx = defaultdict(set)
    allrows = [json.loads(l) for l in open(path, encoding="utf-8")]
    for r in allrows:
        for e in r["entities"]:
            if e["label"] in KEEP_INDEX and len(e["text"]) >= 4:
                idx[e["text"].lower()].add(r["chunk_id"])
        for rel in r["relations"]:
            if not rel["rel"].startswith("reported:"):
                for k in ("subj", "obj"):
                    idx[rel[k].lower()].add(r["chunk_id"])
    idx = {k: sorted(v) for k, v in idx.items() if len(v) >= 2}
    (Path(out) / "entity_index.json").write_text(json.dumps(idx))
    return allrows, idx, len(todo)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--only-new", action="store_true")
    a = ap.parse_args()
    rows, idx, n = extract(a.out, a.only_new)
    from collections import Counter
    lab = Counter(e["label"] for r in rows for e in r["entities"])
    rel = Counter(x["rel"].split(":")[0] for r in rows for x in r["relations"])
    print(f"processed {n} chunks -> {len(rows)} total; entity index: {len(idx)} entities")
    print("entities by label:", dict(lab.most_common()))
    print("relations by type:", dict(rel.most_common()))
    top = Counter({k: len(v) for k, v in idx.items()}).most_common(12)
    print("most frequent indexed entities:", top)
    text_rels = [(r["chunk_id"], x) for r in rows for x in r["relations"] if not x["rel"].startswith("reported:")]
    random.Random(3).shuffle(text_rels)
    Path("eval").mkdir(exist_ok=True)
    with open("eval/relations_sample.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["chunk_id", "subject", "relation", "object", "evidence_sentence", "correct"])
        for cid, x in text_rels[:40]:
            w.writerow([cid, x["subj"], x["rel"], x["obj"], x["evidence"], ""])
    print(f"wrote eval/relations_sample.csv ({min(40, len(text_rels))} text relations out of {len(text_rels)}) - fill `correct` with 1/0")
