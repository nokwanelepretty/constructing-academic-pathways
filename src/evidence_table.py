"""Word-for-word evidence for comparison questions, found WITHOUT the language
model. Each quote is a real sentence from the PDF, shown with its real page
number, so the citation cannot be wrong."""
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


COMPARISON = re.compile(
    r"\b(compar\w*|contradict\w*|conflict\w*|differ\w*|same issue)\b", re.I)
EXAM = re.compile(r"exam|assess|test", re.I)

# (topic, search words, words the sentence MUST contain)
TOPICS = [
    ("Which rules prevail in a conflict",
     "in case of conflict the general policies for master studies apply handbook regulations",
     r"conflict"),
    ("Written exam duration",
     "written examination lasts duration minutes",
     r"\bminutes\b"),
    ("Pass mark",
     "pass the module grade must be 45% or higher minimum passed 4.33",
     r"45\s?%|4\.33"),
    ("Failing and repeating",
     "failed in the first attempt repeated two times",
     r"\brepeat|\bretak|\bresit"),
]

MIN_SCORE = 0.05
MAX_CHARS = 450


def is_comparison_question(question):
    """True for exam comparison questions, the ones this table can answer."""
    return bool(COMPARISON.search(question) and EXAM.search(question))


def _sentences(text):
    text = " ".join(text.split())
    text = re.sub(r"^Policies Master Studies v[\d.]+ \d+ ", "", text)
    parts = re.split(r"(?<=[.;:!?])\s+(?=[A-Z0-9\u2022\-])", text)
    return [p for p in parts if len(p) > 25]


class EvidenceTable:

    def __init__(self, pages):
        self.documents = []
        self._index = {}

        for page in pages:
            name = page.get("document", "Unknown document")
            if name not in self.documents:
                self.documents.append(name)

        for name in self.documents:
            rows = [
                {"page": p["page"], "text": sentence}
                for p in pages if p.get("document") == name
                for sentence in _sentences(p.get("text", ""))
            ]
            if not rows:
                continue
            vectorizer = TfidfVectorizer(
                stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
            matrix = vectorizer.fit_transform([r["text"] for r in rows])
            self._index[name] = (rows, vectorizer, matrix)

        self.rows = [self._build_row(*topic) for topic in TOPICS]

    def _best(self, name, query, must):
        if name not in self._index:
            return None
        rows, vectorizer, matrix = self._index[name]
        scores = cosine_similarity(vectorizer.transform([query]), matrix).flatten()
        for i in scores.argsort()[::-1]:
            if scores[i] < MIN_SCORE:
                break
            if re.search(must, rows[i]["text"], re.I):
                text = rows[i]["text"]
                if len(text) > MAX_CHARS:
                    text = text[:MAX_CHARS].rsplit(" ", 1)[0] + " ..."
                return {"text": text, "page": rows[i]["page"]}
        return None

    def _build_row(self, topic, query, must):
        return {
            "topic": topic,
            "cells": {name: self._best(name, query, must)
                      for name in self.documents},
        }