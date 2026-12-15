"""
Step 1: scaffold the project and download the SEC EDGAR corpus.

Usage:
    python setup_and_fetch.py --email you@uni-heidelberg.de

SEC fair-access rules: send a descriptive User-Agent with a contact email,
and stay below 10 requests/second (we sleep 0.2s between requests).

Source types produced (requirement A: >= 3):
    1. filings_html   - 10-K / 10-Q main documents (HTML)
    2. press_release  - 8-K earnings press releases (Exhibit 99.x, HTML)
    3. xbrl_json      - structured company facts (JSON)
"""
import argparse
import json
import time
from pathlib import Path

import requests

COMPANIES = {  # ticker -> CIK
    "AAPL": 320193,
    "MSFT": 789019,
    "AMZN": 1018724,
    "NVDA": 1045810,
    "META": 1326801,
    "TSLA": 1318605,
}
FORMS = {"10-K": 2, "10-Q": 3, "8-K": 4}  # form -> how many most recent to keep
ROOT = Path(".")
DIRS = [
    "data/raw/filings_html", "data/raw/press_release", "data/raw/xbrl_json",
    "data/processed", "src/ingest", "src/retrieval", "src/nlu",
    "src/reasoning", "src/verify", "src/app", "eval", "notebooks", "reports",
]


def scaffold():
    for d in DIRS:
        (ROOT / d).mkdir(parents=True, exist_ok=True)
    (ROOT / "requirements.txt").write_text(
        "requests\nbeautifulsoup4\nlxml\nnumpy\npandas\nscikit-learn\n"
        "sentence-transformers\nfaiss-cpu\ntransformers\ndatasets\npeft\n"
        "torch\nspacy\nstreamlit\ndatasketch\n"
    )
    (ROOT / "AI_USAGE.md").write_text(
        "# AI usage log\n\n| Date | Tool | Prompt (summary) | Output used | "
        "How I verified / what I changed |\n|---|---|---|---|---|\n"
    )
    (ROOT / "DATASET.md").write_text(
        "# Dataset\n\n- Source: SEC EDGAR (https://www.sec.gov), public filings\n"
        "- Terms: https://www.sec.gov/privacy.htm#security (public information; "
        "fair-access rules respected)\n- Companies: " + ", ".join(COMPANIES) +
        "\n- Date accessed: (fill in)\n- Preprocessing: (fill in)\n"
        "- Limitations: (fill in)\n"
    )


def get(session, url, as_json=False):
    time.sleep(0.2)
    r = session.get(url, timeout=60)
    r.raise_for_status()
    return r.json() if as_json else r.text


def main(email):
    scaffold()
    s = requests.Session()
    s.headers.update({"User-Agent": f"University coursework {email}"})
    manifest = []

    for ticker, cik in COMPANIES.items():
        cik10 = f"{cik:010d}"
        # structured facts
        try:
            p = ROOT / f"data/raw/xbrl_json/{ticker}_companyfacts.json"
            if not p.exists():
                facts = get(s, f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json", True)
                p.write_text(json.dumps(facts))
            manifest.append(dict(ticker=ticker, type="xbrl_json", path=str(p)))
        except Exception as e:
            print("facts failed", ticker, e)

        try:
            sub = get(s, f"https://data.sec.gov/submissions/CIK{cik10}.json", True)
        except Exception as e:
            print("submissions failed", ticker, e)
            continue
        rec = sub["filings"]["recent"]
        kept = {k: 0 for k in FORMS}
        for i, form in enumerate(rec["form"]):
            if form not in FORMS or kept[form] >= FORMS[form]:
                continue
            acc = rec["accessionNumber"][i]
            accn = acc.replace("-", "")
            base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accn}"
            meta = dict(ticker=ticker, cik=cik, form=form, accession=acc,
                        filing_date=rec["filingDate"][i],
                        report_date=rec["reportDate"][i])
            try:
                if form in ("10-K", "10-Q"):
                    p = ROOT / f"data/raw/filings_html/{ticker}_{form}_{acc}.html"
                    if not p.exists():
                        doc = rec["primaryDocument"][i]
                        p.write_text(get(s, f"{base}/{rec['primaryDocument'][i]}"), encoding="utf-8")
                    manifest.append({**meta, "type": "filings_html", "path": str(p)})
                else:  # 8-K: look for press-release exhibit
                    p = ROOT / f"data/raw/press_release/{ticker}_8K_{acc}.html"
                    if not p.exists():
                        idx = get(s, f"{base}/index.json", True)
                        names = [f["name"] for f in idx["directory"]["item"]]
                        ex = [n for n in names if "ex99" in n.lower() or "ex-99" in n.lower()]
                        if not ex:
                            continue
                        p.write_text(get(s, f"{base}/{ex[0]}"), encoding="utf-8")
                    manifest.append({**meta, "type": "press_release", "path": str(p)})
                kept[form] += 1
                print("ok", ticker, form, acc)
            except Exception as e:
                print("skip", ticker, form, acc, e)

    (ROOT / "data/raw/manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Done: {len(manifest)} documents. Manifest at data/raw/manifest.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--email", required=True, help="contact email for SEC User-Agent")
    main(ap.parse_args().email)
