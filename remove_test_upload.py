"""One-off cleanup: remove the 'test_upload' document that was appended last,
keeping every cached embedding of the remaining chunks (no re-embedding needed).
Run from the repo root:  py remove_test_upload.py"""
import json
from pathlib import Path
import numpy as np

DOC_ID = "test_upload"
out = Path("data/processed")
rows = [json.loads(l) for l in open(out / "chunks.jsonl", encoding="utf-8")]
keep = [r for r in rows if r["doc_id"] != DOC_ID]
n = len(keep)
assert keep == rows[:n], "test document was not appended last - aborting"
docs = [json.loads(l) for l in open(out / "docs.jsonl", encoding="utf-8")]
docs = [d for d in docs if d["doc_id"] != DOC_ID]
for name, data in (("chunks.jsonl", keep), ("docs.jsonl", docs)):
    with open(out / name, "w", encoding="utf-8") as f:
        for r in data:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
np.save(out / "signatures.npy", np.load(out / "signatures.npy")[:n])
for p in out.glob("emb_*.npy"):
    np.save(p, np.load(p)[:n])
    p.with_suffix(".json").write_text(json.dumps({"ids": [r["chunk_id"] for r in keep]}))
(out / "texts" / f"{DOC_ID}.txt").unlink(missing_ok=True)
print(f"removed {DOC_ID}: {len(rows)} -> {n} chunks, {len(docs)} docs")
