"""Scores retrieval against a human-written validation sheet (CSV).

Run from the project root:
    python src/validate_retrieval.py validation_questions.csv
    python src/validate_retrieval.py validation_questions.csv --method bm25
    python src/validate_retrieval.py validation_questions.csv --split test

Methods: current (the app's retrieval), tfidf, tfidf_exp, bm25, bm25_exp
('_exp' = student wording expanded to the documents' wording first).

What is measured (retrieval only - the language model is NOT involved):
  page recall     share of the expected (document, page) pairs that were retrieved
  passage recall  share of the key passages found in the retrieved text
  refusal ok      for 'unanswerable' questions: nothing was retrieved
"""
import argparse
import csv
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from document_loader import extract_text_from_pdf
from retrieval import DocumentRetriever

DOCS = {
    "Handbook": ("data/raw/DSSB_MSc_Handbook_2025.pdf", "DSSB MSc Handbook"),
    "Policies": ("data/raw/master_policies_v8.2_vf.pdf", "General Master Policies"),
}


def squash(text):
    """Lower-case and drop all spaces, so PDF glitches like 'th e' still match."""
    return re.sub(r"\s+", "", text).lower()


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        tok = self.tokens
        self.docs = [tok(t) for t in texts]
        self.k1, self.b = k1, b
        self.avg = sum(len(d) for d in self.docs) / len(self.docs)
        df = {}
        for d in self.docs:
            for w in set(d):
                df[w] = df.get(w, 0) + 1
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + .5) / (c + .5)) for w, c in df.items()}

    @staticmethod
    def tokens(text):
        return [w for w in re.findall(r"[a-z0-9]+", text.lower())
                if w not in ENGLISH_STOP_WORDS]

    def scores(self, query):
        out = []
        for d in self.docs:
            tf = {}
            for w in d:
                tf[w] = tf.get(w, 0) + 1
            s = 0.0
            for w in set(self.tokens(query)):
                if w in tf:
                    s += self.idf[w] * tf[w] * (self.k1 + 1) / (
                        tf[w] + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
            out.append(s)
        return out


def build_searcher(method, retriever):
    if method == "current":
        return lambda q: retriever.retrieve(q)

    expand = method.endswith("_exp")
    base = method.replace("_exp", "")
    prep = (lambda q: retriever.expand_query(q)) if expand else (lambda q: q)

    if base == "tfidf":
        return lambda q: retriever.search_balanced(prep(q), 3)

    if base == "bm25":
        pages = {n: [p for p in retriever.pages if p["document"] == n]
                 for n in retriever.document_names}
        index = {n: BM25([p["text"] for p in ps]) for n, ps in pages.items()}

        def search(q):
            res = {}
            for name, ps in pages.items():
                sc = index[name].scores(prep(q))
                best = sorted(range(len(ps)), key=lambda i: -sc[i])[:3]
                res[name] = [dict(ps[i], score=sc[i]) for i in best if sc[i] > 0]
            return res
        return search

    raise SystemExit(f"Unknown method: {method}")


def parse_pages(cell):
    pairs = []
    for part in filter(None, (c.strip() for c in cell.split(";"))):
        doc, _, page = part.partition(":")
        doc, page = doc.strip(), page.strip()
        if doc not in DOCS or not page.isdigit():
            raise SystemExit(f"Cannot read expected_pages entry '{part}'. "
                             f"Use e.g. Policies:19;Handbook:20")
        pairs.append((doc, int(page)))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_file")
    ap.add_argument("--method", default="current")
    ap.add_argument("--split", default="", help="only rows with this split (dev/test)")
    args = ap.parse_args()

    pages = []
    for _, (path, name) in DOCS.items():
        pages += extract_text_from_pdf(path, name)
    retriever = DocumentRetriever(pages)
    search = build_searcher(args.method, retriever)
    name_to_key = {v[1]: k for k, v in DOCS.items()}

    with open(args.csv_file, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r.get("question", "").strip()]
    if args.split:
        rows = [r for r in rows if r.get("split", "").strip() == args.split]
    else:
        rows = [r for r in rows if r.get("split", "").strip() != "example"]
    if not rows:
        raise SystemExit("No questions to score (example rows are skipped unless "
                         "you pass --split example).")

    results, by_type = [], {}
    for r in rows:
        res = search(r["question"])
        retrieved = {(name_to_key[n], h["page"]) for n, hits in res.items() for h in hits}
        text = {name_to_key[n]: squash(" ".join(h["text"] for h in hits))
                for n, hits in res.items()}
        n_pages = len(retrieved)
        qtype = r["type"].strip() or "unknown"

        if qtype == "unanswerable":
            m = {"refusal_ok": 1.0 if n_pages == 0 else 0.0}
        else:
            exp = parse_pages(r["expected_pages"])
            passages = [p.strip() for p in r["key_passages"].split("||") if p.strip()]
            all_text = "".join(text.values())
            m = {}
            if exp:
                m["page_recall"] = sum(e in retrieved for e in exp) / len(exp)
            if passages:
                m["passage_recall"] = sum(squash(p) in all_text for p in passages) / len(passages)

        for k, v in m.items():
            by_type.setdefault(qtype, {}).setdefault(k, []).append(v)
        results.append({"id": r["id"], "type": qtype, "question": r["question"],
                        "retrieved": "; ".join(f"{d}:{p}" for d, p in sorted(retrieved)),
                        "pages_sent": n_pages, **{k: round(v, 2) for k, v in m.items()}})

    print(f"\nMethod: {args.method}   questions scored: {len(rows)}\n")
    print(f"{'type':14}{'n':>4}   page recall   passage recall   refusal ok")
    def avg(xs): return f"{sum(xs)/len(xs):.2f}" if xs else "  - "
    allv = {}
    for qtype, ms in sorted(by_type.items()):
        n = max(len(v) for v in ms.values())
        print(f"{qtype:14}{n:>4}   {avg(ms.get('page_recall', [])):>11}   "
              f"{avg(ms.get('passage_recall', [])):>14}   {avg(ms.get('refusal_ok', [])):>10}")
        for k, v in ms.items():
            allv.setdefault(k, []).extend(v)
    print(f"{'ALL':14}{len(rows):>4}   {avg(allv.get('page_recall', [])):>11}   "
          f"{avg(allv.get('passage_recall', [])):>14}   {avg(allv.get('refusal_ok', [])):>10}")
    print(f"\nAverage pages sent to the model: "
          f"{sum(x['pages_sent'] for x in results)/len(results):.1f}")

    out = Path(args.csv_file).with_name(f"results_{args.method}.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for x in results for k in x}, key=lambda k: (k not in ("id", "type", "question", "retrieved"), k)))
        w.writeheader(); w.writerows(results)
    print(f"Per-question details saved to {out}")


if __name__ == "__main__":
    main()