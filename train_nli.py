"""
Step 4b: baselines, fine-tuning and evaluation of the contradiction/NLI component
(requirement C: task-specific transformer vs. appropriate baselines).

Put at src/nlu/train_nli.py; run from the repo root.

    pip install sentencepiece protobuf        # tokenizer deps for DeBERTa-v3
    py src/nlu/train_nli.py --smoke           # 1-minute sanity check FIRST
    py src/nlu/train_nli.py                   # real run (~10-30 min on CPU)
    py src/nlu/train_nli.py --baseline-only   # only the feature baseline (seconds)
    py src/nlu/train_nli.py --eval-only       # score the SAVED model on all sets, no retraining (~1-2 min)
    py src/nlu/train_nli.py --lora            # parameter-efficient variant (needs: pip install peft)

SYSTEMS COMPARED (all on the same data)
  1. feature-LR      : logistic regression on hand-built features (does the hypothesis'
                       amount match a premise amount? same company / dates / period length?).
                       Strong, cheap, but cannot read free text -> the honest "appropriate" baseline.
  2. zero-shot NLI   : cross-encoder/nli-deberta-v3-xsmall as published (trained on SNLI+MNLI).
  3. fine-tuned NLI  : the same model, fine-tuned on the synthetic financial pairs.

DATA   data/nli/{train,dev,test_synth}.jsonl  (company-disjoint, from make_nli_data.py)
       eval/real_nli_candidates.csv           (REAL sentences; YOU fill the `label` column)
Never tune anything on the real file: it is the test set.
"""
import argparse
import copy
import csv
import json
import random
import re
import time
from pathlib import Path

import numpy as np

LABELS = ["entailment", "contradiction", "neutral"]
AMT = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)\s?(billion|million)\b", re.I)
DATE = re.compile(r"(?:January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2}, \d{4}")
MON = re.compile(r"\b(three|six|nine|twelve) months\b")
COMP = ["apple", "microsoft", "amazon", "nvidia", "meta", "tesla"]
KW = ["net sales", "revenue", "net income", "gross profit", "gross margin", "operating income", "total assets",
      "total liabilities", "research and development", "cash and cash equivalents", "stockholders"]


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def load_real(p):
    if not Path(p).exists():
        return []
    rows = list(csv.DictReader(open(p, encoding="utf-8-sig")))
    rows = [{"premise": r["premise"], "hypothesis": r["hypothesis"], "label": r["label"].strip().lower()}
            for r in rows if r["label"].strip().lower() in LABELS]
    return rows


# ------------------------------------------------------------ baseline 1
def amounts(t):
    return [float(n.replace(",", "")) * (1e9 if u.lower() == "billion" else 1e6) for n, u in AMT.findall(t)]


def feats(p, h):
    ap, ah = amounts(p), amounts(h)
    rel = min((abs(a - b) / max(a, b) for a in ap for b in ah), default=1.0)
    dp, dh, mp, mh = set(DATE.findall(p)), set(DATE.findall(h)), set(MON.findall(p)), set(MON.findall(h))
    cp, ch = {c for c in COMP if c in p.lower()}, {c for c in COMP if c in h.lower()}
    kp, kh = {k for k in KW if k in p.lower()}, {k for k in KW if k in h.lower()}
    tp, th = set(re.findall(r"[a-z]+", p.lower())), set(re.findall(r"[a-z]+", h.lower()))
    return [float(rel < 0.006), min(rel, 1.0), float(bool(dp and dh)), float(dp == dh and bool(dp)),
            float(bool(mp and mh)), float(mp == mh and bool(mp)), float(cp == ch and bool(cp)),
            len(kp & kh) / max(1, len(kp | kh)), len(tp & th) / max(1, len(tp | th))]


def metrics(gold, pred):
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
    p, r, f, _ = precision_recall_fscore_support(gold, pred, labels=LABELS, zero_division=0, average=None)
    return {"n": len(gold), "accuracy": round(float(accuracy_score(gold, pred)), 4),
            "macro_f1": round(float(np.mean(f)), 4),
            "per_class": {l: {"p": round(float(a), 3), "r": round(float(b), 3), "f1": round(float(c), 3)}
                          for l, a, b, c in zip(LABELS, p, r, f)},
            "confusion[rows=gold,cols=pred,order=" + ",".join(LABELS) + "]": confusion_matrix(gold, pred, labels=LABELS).tolist()}


# ------------------------------------------------------------ transformer
def predict(model, tok, rows, device, max_len, bs=64):
    import torch
    id2l = {int(k): v.lower() for k, v in model.config.id2label.items()}
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            b = rows[i:i + bs]
            enc = tok([r["premise"] for r in b], [r["hypothesis"] for r in b], truncation=True,
                      max_length=max_len, padding=True, return_tensors="pt").to(device)
            out += [id2l[j] for j in model(**enc).logits.argmax(-1).tolist()]
    return out


def finetune(model, tok, train, dev_rows, a, device):
    import torch
    id2l = {int(k): v.lower() for k, v in model.config.id2label.items()}
    l2i = {v: k for k, v in id2l.items()}
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    steps_ep = -(-len(train) // a.batch)
    total = a.epochs * steps_ep
    warm = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
    rng, best, best_f1, t0, step = random.Random(a.seed), None, -1, time.time(), 0
    for ep in range(a.epochs):
        model.train()
        rng.shuffle(train)
        for i in range(0, len(train), a.batch):
            b = train[i:i + a.batch]
            enc = tok([r["premise"] for r in b], [r["hypothesis"] for r in b], truncation=True,
                      max_length=a.max_len, padding=True, return_tensors="pt").to(device)
            y = torch.tensor([l2i[r["label"]] for r in b], device=device)
            loss = model(**enc, labels=y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(), sched.step(), opt.zero_grad()
            step += 1
            if step % 25 == 0 or step == total:
                print(f"  epoch {ep + 1} step {step}/{total} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
        m = metrics([r["label"] for r in dev_rows], predict(model, tok, dev_rows, device, a.max_len))
        print(f"epoch {ep + 1}: dev accuracy {m['accuracy']} macro-F1 {m['macro_f1']}")
        if m["macro_f1"] > best_f1:
            best_f1, best = m["macro_f1"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best)
    return {"epochs": a.epochs, "best_dev_macro_f1": best_f1, "train_seconds": round(time.time() - t0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/nli")
    ap.add_argument("--real", default="eval/real_nli_candidates.csv")
    ap.add_argument("--model", default="cross-encoder/nli-deberta-v3-xsmall")
    ap.add_argument("--save", default="models/nli-finetuned")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--baseline-only", action="store_true")
    ap.add_argument("--eval-only", action="store_true", help="score the saved fine-tuned model; no retraining")
    a = ap.parse_args()
    random.seed(a.seed), np.random.seed(a.seed)

    train, dev = load_jsonl(f"{a.data}/train.jsonl"), load_jsonl(f"{a.data}/dev.jsonl")
    tsyn, real = load_jsonl(f"{a.data}/test_synth.jsonl"), load_real(a.real)
    if a.smoke:
        train, dev, tsyn, real, a.epochs = train[:48], dev[:48], tsyn[:48], real[:48], 1
    sets = {"dev_synth(META)": dev, "test_synth(TSLA)": tsyn}
    if real:
        sets["test_real(auto-labelled+audited)"] = real
    else:
        print("NOTE: no labelled rows in", a.real, "- real-text test skipped. Fill the `label` column!")
    print({k: len(v) for k, v in sets.items()}, "train:", len(train))
    results, preds = {}, {}

    # baseline 1
    from sklearn.linear_model import LogisticRegression
    X = np.array([feats(r["premise"], r["hypothesis"]) for r in train])
    lr = LogisticRegression(max_iter=3000).fit(X, [r["label"] for r in train])
    results["feature-LR"] = {}
    for name, rows in sets.items():
        pr = list(lr.predict(np.array([feats(r["premise"], r["hypothesis"]) for r in rows])))
        results["feature-LR"][name] = metrics([r["label"] for r in rows], pr)
        preds[("feature-LR", name)] = pr

    if not a.baseline_only:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print("device:", device)
        tok = AutoTokenizer.from_pretrained(a.model)
        model = AutoModelForSequenceClassification.from_pretrained(a.model).to(device)
        id2l = {int(k): v.lower() for k, v in model.config.id2label.items()}
        assert set(id2l.values()) == set(LABELS), f"unexpected label names {id2l}"
        results["zero-shot NLI"] = {}
        for name, rows in sets.items():
            pr = predict(model, tok, rows, device, a.max_len)
            results["zero-shot NLI"][name] = metrics([r["label"] for r in rows], pr)
            preds[("zero-shot NLI", name)] = pr
        if a.eval_only:
            model = AutoModelForSequenceClassification.from_pretrained(a.save).to(device)
            prev = Path("eval/nli_results.json")
            info = json.loads(prev.read_text()).get("_training", {}) if prev.exists() else {}
            info["note"] = "saved model evaluated without retraining"
        else:
            if a.lora:
                from peft import LoraConfig, get_peft_model
                model = get_peft_model(model, LoraConfig(task_type="SEQ_CLS", r=8, lora_alpha=16, lora_dropout=0.1,
                                                         target_modules=["query_proj", "value_proj"]))
                model.print_trainable_parameters()
            info = finetune(model, tok, list(train), dev, a, device)
        tag = "fine-tuned NLI" + (" (LoRA)" if a.lora else "")
        results[tag] = {}
        for name, rows in sets.items():
            t0 = time.time()
            pr = predict(model, tok, rows, device, a.max_len)
            results[tag][name] = {**metrics([r["label"] for r in rows], pr),
                                  "ms_per_pair": round((time.time() - t0) * 1000 / len(rows), 1)}
            preds[(tag, name)] = pr
        results["_training"] = {**info, "model": a.model, "lora": a.lora, "lr": a.lr, "batch": a.batch,
                                "n_train": len(train), "device": device}
        if not a.smoke and not a.eval_only:
            Path(a.save).mkdir(parents=True, exist_ok=True)
            model.save_pretrained(a.save), tok.save_pretrained(a.save)

    out = Path("eval")
    out.mkdir(exist_ok=True)
    (out / ("nli_results_smoke.json" if a.smoke else "nli_results.json")).write_text(json.dumps(results, indent=2))
    print("\n=== accuracy / macro-F1 ===")
    print(f"{'system':<24}" + "".join(f"{n:<30}" for n in sets))
    for sysname, res in results.items():
        if sysname.startswith("_"):
            continue
        print(f"{sysname:<24}" + "".join(f"{res[n]['accuracy']:.3f} / {res[n]['macro_f1']:.3f}".ljust(30) for n in sets))
    if real:                                     # for failure analysis
        key = "test_real(auto-labelled+audited)"
        with open(out / "nli_predictions_real.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            systems = [s for (s, n) in preds if n == key]
            w.writerow(["premise", "hypothesis", "gold"] + systems)
            for i, r in enumerate(real):
                w.writerow([r["premise"], r["hypothesis"], r["label"]] + [preds[(s, key)][i] for s in systems])
        print("per-example predictions on real set -> eval/nli_predictions_real.csv")


if __name__ == "__main__":
    main()
