"""Scores retrieval against a human-written validation sheet (CSV).

Run from the project root:
    python src/validate_retrieval.py validation_questions.csv
    python src/validate_retrieval.py validation_questions.csv --method bm25
    python src/validate_retrieval.py validation_questions.csv --method dense
    python src/validate_retrieval.py validation_questions.csv --split test

Methods:
  current    the app's retrieval (TF-IDF + expansion + sub-topic search + filters)
  tfidf      plain TF-IDF, top 3 pages per document
  bm25       plain BM25, top 3 pages per document
  dense      embedding similarity (Ollama embedding model), top 3 per document
  hybrid     TF-IDF (expanded) + embeddings, merged by reciprocal rank fusion
  '_exp'     added to tfidf / bm25 / dense: student wording expanded to the
             documents' wording first (e.g. tfidf_exp, bm25_exp, dense_exp)

What is measured (retrieval only - the language model is NOT involved):
  page recall     share of the expected (document, page) pairs that were retrieved
  passage recall  share of the key passages found in the retrieved text
  refusal ok      for 'unanswerable' questions: nothing was retrieved

For dense / hybrid you need an embedding model once:  ollama pull nomic-embed-text
"""
import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from document_loader import extract_text_from_pdf
from retrieval import DocumentRetriever

DOCS = {
    "Handbook": ("data/raw/DSSB_MSc_Handbook_2025.pdf", "DSSB MSc Handbook"),
    "Policies": ("data/raw/master_policies_v8.2_vf.pdf", "General Master Policies"),
}

OLLAMA_EMBED_URL = "http://localhost:11434/api/embed"
CACHE_FILE = Path("embeddings_cache.json")   # saved so re-runs are fast
TOP_K = 3


def squash(text):
    """Lower-case and drop all spaces, so PDF glitches like 'th e' still match."""
    return re.sub(r"\s+", "", text).lower()


# ---------------------------------------------------------------- BM25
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


# ---------------------------------------------------------------- embeddings
def embed_texts(texts, model):
    """Ask Ollama for one embedding vector per text."""
    import requests
    vectors = []
    for i in range(0, len(texts), 8):
        batch = texts[i:i + 8]
        try:
            r = requests.post(OLLAMA_EMBED_URL, json={"model": model, "input": batch},
                              timeout=600)
        except requests.exceptions.RequestException:
            raise SystemExit("Cannot reach Ollama. Is it running? (try: ollama list)")
        if r.status_code == 404:
            raise SystemExit(f"Ollama does not know the model '{model}'. "
                             f"Install it once with:  ollama pull {model}")
        r.raise_for_status()
        vectors += r.json()["embeddings"]
    return vectors


def get_vectors(texts, model):
    """Embeddings with a file cache, so each text is only embedded once."""
    try:
        cache = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    keys = [hashlib.sha1((model + "\n" + t).encode("utf-8")).hexdigest() for t in texts]
    missing = [i for i, k in enumerate(keys) if k not in cache]
    if missing:
        print(f"  embedding {len(missing)} texts with {model} ...", flush=True)
        new = embed_texts([texts[i] for i in missing], model)
        for i, v in zip(missing, new):
            cache[keys[i]] = v
        CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")
    return np.array([cache[k] for k in keys], dtype=float)


def normalise(m):
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return m / norms


class Dense:
    def __init__(self, pages_by_doc, model):
        self.model = model
        # nomic models want a short task prefix; other models do not
        self.doc_prefix = "search_document: " if "nomic" in model else ""
        self.query_prefix = "search_query: " if "nomic" in model else ""
        self.pages = pages_by_doc
        self.vectors = {}
        for name, ps in pages_by_doc.items():
            texts = [self.doc_prefix + (p["text"][:6000].strip() or " ") for p in ps]
            self.vectors[name] = normalise(get_vectors(texts, model))

    def ranking(self, query, name):
        """Page indices of one document, best first, with their scores."""
        q = normalise(get_vectors([self.query_prefix + query], self.model))[0]
        scores = self.vectors[name] @ q
        order = list(np.argsort(-scores))
        return order, scores


# ---------------------------------------------------------------- searchers
def build_searcher(method, retriever, embed_model):
    if method == "current":
        return lambda q: retriever.retrieve(q)

    expand = method.endswith("_exp")
    base = method.replace("_exp", "")
    prep = (lambda q: retriever.expand_query(q)) if expand else (lambda q: q)
    pages = {n: [p for p in retriever.pages if p["document"] == n]
             for n in retriever.document_names}

    if base == "tfidf":
        return lambda q: retriever.search_balanced(prep(q), TOP_K)

    if base == "bm25":
        index = {n: BM25([p["text"] for p in ps]) for n, ps in pages.items()}

        def search(q):
            res = {}
            for name, ps in pages.items():
                sc = index[name].scores(prep(q))
                best = sorted(range(len(ps)), key=lambda i: -sc[i])[:TOP_K]
                res[name] = [dict(ps[i], score=sc[i]) for i in best if sc[i] > 0]
            return res
        return search

    if base == "dense":
        dense = Dense(pages, embed_model)

        def search(q):
            res = {}
            for name, ps in pages.items():
                order, sc = dense.ranking(prep(q), name)
                res[name] = [dict(ps[i], score=float(sc[i])) for i in order[:TOP_K]]
            return res
        return search

    if base == "hybrid":
        dense = Dense(pages, embed_model)

        def search(q):
            res = {}
            for name, ps in pages.items():
                by_page = {p["page"]: i for i, p in enumerate(ps)}
                lex = retriever.search_document(retriever.expand_query(q), name, len(ps))
                lex_rank = {by_page[h["page"]]: r for r, h in enumerate(lex)}
                order, _ = dense.ranking(q, name)
                den_rank = {i: r for r, i in enumerate(order)}
                fused = {}
                for i in range(len(ps)):
                    s = 1.0 / (60 + den_rank[i])
                    if i in lex_rank:
                        s += 1.0 / (60 + lex_rank[i])
                    fused[i] = s
                best = sorted(fused, key=lambda i: -fused[i])[:TOP_K]
                res[name] = [dict(ps[i], score=fused[i]) for i in best]
            return res
        return search

    raise SystemExit(f"Unknown method: {method}")


# ---------------------------------------------------------------- scoring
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
    ap.add_argument("--embed-model", default="nomic-embed-text",
                    help="Ollama embedding model for dense / hybrid")
    args = ap.parse_args()

    pages = []
    for _, (path, name) in DOCS.items():
        pages += extract_text_from_pdf(path, name)
    retriever = DocumentRetriever(pages)
    search = build_searcher(args.method, retriever, args.embed_model)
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
