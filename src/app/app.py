"""
Working application for the examination (section 6 of the brief).

Put at src/app/app.py and run from the repo root:
    pip install streamlit
    streamlit run src/app/app.py

Tabs
  Ask            - submit any question; see answer, supported facts, inferences, conflicting evidence,
                   missing information, uncertainty, verification status and the evidence chunks.
  Compare        - the same query through every retrieval strategy side by side (+ the router's plan).
  Add documents  - upload a new document (HTML / PDF / TXT / XBRL JSON); only that document is
                   parsed, classified, de-duplicated and indexed (incremental, no rebuild).
"""
import json
import sys
from pathlib import Path

import streamlit as st

for p in ("src/retrieval", "src/reasoning", "src/ingest", "src/nlu"):
    sys.path.insert(0, p)
from parse_and_chunk import add as add_document  # noqa: E402
from pipeline import Pipeline  # noqa: E402
from retrieval import Retriever  # noqa: E402

st.set_page_config(page_title="Multi-Document Investigation System", layout="wide")
st.title("Multi-Document Investigation System")
st.caption("Financial intelligence over SEC filings - every claim is traceable and independently verified")

with st.sidebar:
    corpus = st.text_input("Corpus folder", "data/processed")
    model = st.text_input("Embedding model", "BAAI/bge-small-en-v1.5")
    kind = st.selectbox("Dense index", ["flat", "hnsw"], help="exact vs approximate (HNSW)")


@st.cache_resource(show_spinner="Loading indices (first start embeds missing chunks)...")
def load(corpus, model, kind):
    return Retriever(corpus, model, kind)


R = load(corpus, model, kind)
pipe = Pipeline(R)
st.sidebar.metric("Chunks indexed", len(R.chunks))
st.sidebar.metric("Documents", len({c["doc_id"] for c in R.chunks}))
st.sidebar.markdown("Example questions")
for ex in ["What was Tesla's net income for the three months ended September 30, 2025?",
           "Did Microsoft's net income increase or decrease for the three months ended September 30, 2025 compared with the three months ended September 30, 2024?",
           "Which company reported higher revenue for the three months ended September 30, 2025: Amazon or Meta?",
           "What was Netflix's total revenue in 2025?"]:
    st.sidebar.code(ex, language=None)


def chunk_by_id(cid):
    return next((c for c in R.chunks if c["chunk_id"] == cid), None)


ask, compare, upload = st.tabs(["Ask", "Compare retrieval strategies", "Add documents"])

with ask:
    q = st.text_input("Question", key="q", placeholder="Ask about companies, metrics, periods ...")
    baseline = st.checkbox("Also run the single-retrieval baseline (no decomposition)")
    if q:
        r = pipe.run(q)
        plan = r.pop("_plan", None)
        r.pop("_res", None)
        if r["abstain"]:
            st.warning("No verified answer - the system abstains instead of guessing.")
        else:
            st.success(f"**Answer:** {r['answer']}")
        st.caption(f"intent: {r['intent']} | retrieval rounds: {r['rounds']} | latency: {r['latency_ms']} ms")
        if plan and plan["subqs"]:
            with st.expander("Decomposition into sub-questions"):
                for s in plan["subqs"]:
                    st.write(f"{s['id'] + 1}. {s['ticker']} - {s['metric']} - period end {s['end']} "
                             f"({s['months']} months)" if s["months"] else f"{s['id'] + 1}. {s['ticker']} - {s['metric']} - as of {s['end']}")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Supported facts")
            for f in r["supported_facts"]:
                st.markdown(f"- {f['text']}  \n  source `{f['source']}` ({f['doc']}, filed {f['filed']}) - **{f['verification']}**")
            st.subheader("Inferences")
            for i in r["inferences"]:
                st.markdown(f"- {i['text']}  \n  _{i['label']}_ - **{i['verification']}**")
        with c2:
            st.subheader("Conflicting evidence")
            for c in r["conflicting_evidence"] or ["none found"]:
                st.write(c)
            st.subheader("Missing information")
            for m in r["missing_information"] or ["none"]:
                st.write(m)
            st.subheader("Uncertainty")
            for u in r["uncertainty"] or ["none noted"]:
                st.write(u)
        with st.expander(f"Evidence inspector ({len(r['evidence_chunks'])} retrieved chunks)"):
            ids = [f["source"] for f in r["supported_facts"]] + [i for i in r["evidence_chunks"]]
            shown = list(dict.fromkeys(ids))[:12]
            for cid in shown:
                ch = chunk_by_id(cid)
                if ch:
                    st.markdown(f"**{cid}** - {ch['doc_type']} - {ch['ticker']} - filed {ch['filing_date']}")
                    st.text(ch["text"][:900])
        for p in r.get("passages", []):
            st.markdown(f"**{p['chunk_id']}** - {p['doc_type']} - {p['ticker']}")
            st.text(p["text"][:700])
        if baseline:
            b = pipe.run(q, mode="single")
            st.info(f"Single-retrieval baseline: {'abstained' if b['abstain'] else b['answer']}  "
                    f"(missing: {b['missing_information'] or 'nothing'})")

with compare:
    cq = st.text_input("Query to compare", key="cq", placeholder="e.g. Tesla gross margin 2025")
    if cq:
        strategies = ["bm25", "dense", "hybrid", "temporal", "auto"]
        cols = st.columns(len(strategies))
        for col, s in zip(cols, strategies):
            hits, info = R.search(cq, k=5, strategy=s)
            with col:
                st.markdown(f"**{s}**  \n{info['latency_ms']} ms")
                for h in hits:
                    c = h.chunk
                    st.caption(f"{c['ticker']} {c['doc_type']} {c['filing_date']} - {h.ranks}")
                    st.text(c["text"][:230])
        st.json({k: v for k, v in info["plan"].items()})

with upload:
    st.write("Upload a new document. Only this file is processed and added to the indices.")
    f = st.file_uploader("Document", type=["html", "htm", "pdf", "txt", "json"])
    ticker = st.selectbox("Company", ["UNK", "AAPL", "MSFT", "AMZN", "NVDA", "META", "TSLA"])
    dtype = st.selectbox("Document type (leave 'auto' to let the classifier decide)", ["auto", "10-K", "10-Q", "press_release", "xbrl_json"])
    if f and st.button("Add to index"):
        dest = Path("data/raw/uploads")
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / f.name
        path.write_bytes(f.getvalue())
        info = add_document(corpus, str(path), ticker, None if dtype == "auto" else dtype, None)
        if info.get("already_indexed"):
            st.info("This document is already indexed.")
        else:
            n = R.sync()
            try:                                            # entities/relations for the new chunks only
                from extract_entities import extract
                extract(corpus, only_new=True)
                R._load_entities()
            except Exception as e:                          # spaCy model missing etc. - never block the upload
                st.caption(f"(entity extraction skipped: {e})")
            st.success(f"Added {info['doc_id']}: type = {info['doc_type']}{' (predicted by the classifier)' if info['predicted'] else ''}, "
                       f"{info['n_chunks']} chunks, {info['n_near_duplicates']} near-duplicates; {n} chunks newly indexed.")
