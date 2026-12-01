import re

from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS, TfidfVectorizer)
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# 1. Student wording -> wording the university documents actually use.
#    TF-IDF only matches identical words, so "fail" never finds "not passed".
#    Each row: (pattern found in the question, words appended to the search).
# ---------------------------------------------------------------------------
QUERY_EXPANSIONS = [
    (r"\b(fail\w*|flunk\w*|did not pass|didn'?t pass|not pass\w*)\b",
     "failed passed repeated attempts examination grade"),
    (r"\b(retak\w*|re-tak\w*|resit\w*|re-sit\w*|repeat\w*|again|attempts?|retry)\b",
     "repeated attempts failed examination second"),
    (r"\b(pass\w*|minimum|score|marks?|grade\w*|gpa)\b",
     "passed grade percentage module"),
    (r"\b(sick|ill|illness|doctor|medical|hospital)\b",
     "illness sick certificate physician excused"),
    (r"\b(abroad|exchange|internship)\b",
     "studying abroad internship excused examination notify"),
    (r"\b(appeal\w*|complain\w*|objection\w*|dispute\w*)\b",
     "objections grading reconsideration examiner committee"),
    (r"\b(disab\w*|special needs|extra time|accommodation\w*)\b",
     "special needs arrangements examination"),
    (r"\b(withdraw\w*|drop\w*)\b",
     "withdrawal option written examination excused"),
    (r"\b(bonus|extra credit)\b",
     "bonus achievements grade percentage points"),
    (r"\b(conflict\w*|contradict\w*|prevail\w*|priority|precedence|inconsisten\w*)\b",
     "conflict general policies apply program-specific regulations"),
    (r"\b(exams?|tests?)\b",
     "examination assessment"),
]

# ---------------------------------------------------------------------------
# 2. Broad questions ("compare ... examination requirements") have no single
#    matching page. Instead we search several sub-topics in EACH document.
#    Each row: (search words, how many pages to keep for that sub-topic).
# ---------------------------------------------------------------------------
BROAD_QUESTION = re.compile(
    r"\b(compar\w*|contradict\w*|conflict\w*|differ\w*|requirements?|overview|summar\w*)\b", re.I)
EXAM_TOPIC = re.compile(r"exam|assess|test", re.I)
CONFLICT_TOPIC = re.compile(r"conflict|contradict|differ|compar|same issue|priority|prevail", re.I)

CONFLICT_FACETS = [
    ("conflict general policies apply program-specific regulations handbook", 1),
    ("regulations valid only in combination with the general master policies", 1),
]
EXAM_FACETS = [
    ("written examination duration minutes", 1),
    ("passed grade percentage minimum module", 1),
    ("failed repeated attempts examination", 1),
    ("excused illness absence examination", 1),
    ("withdrawal option examination", 1),
    ("assessment examination type module", 1),
]
MAX_PAGES_PER_DOCUMENT = 6   # keeps the prompt for the language model manageable

# 3. Evidence quality and size limits (new in Task 9).
#    A page must contain at least this many of the question's key words,
#    otherwise it only matched by chance (short pages score high easily).
MIN_TERM_COVERAGE = 2
#    Total characters of evidence sent to the model (about 3,000 tokens).
MAX_EVIDENCE_CHARS = 14000
IGNORED_WORDS = set(
    "the and with that this are from what how does can for must have will "
    "which when where happens please explain compare identify".split()
)


# 4. Warning for topics the documents never mention (new, Task 11).
#    Words that carry no topic, so they must never trigger the warning.
GENERIC_WORDS = set(
    "happens happen quickly long much many take takes need needs know tell "
    "exactly please explain student students university does what when "
    "where which would could should about there their they them also still "
    "more most only some such than then very work works allowed allow often "
    "really usually normally ever".split()
)


class DocumentRetriever:

    def __init__(self, pages):
        self.pages = [p for p in pages if p.get("text", "").strip()]

        if not self.pages:
            raise ValueError("No readable document pages were provided.")

        # Global index (kept so the old search() still works).
        self.page_texts = [p["text"] for p in self.pages]
        self.vectorizer = self._new_vectorizer()
        self.tfidf_matrix = self.vectorizer.fit_transform(self.page_texts)

        # One separate index per document.
        self.document_names = []
        for page in self.pages:
            name = page.get("document", "Unknown document")
            if name not in self.document_names:
                self.document_names.append(name)

        self.document_indexes = {}
        for name in self.document_names:
            doc_pages = [p for p in self.pages
                         if p.get("document", "Unknown document") == name]
            vectorizer = self._new_vectorizer()
            matrix = vectorizer.fit_transform([p["text"] for p in doc_pages])
            self.document_indexes[name] = {
                "pages": doc_pages, "vectorizer": vectorizer, "matrix": matrix}

    @staticmethod
    def _stem(word):
        return word[:5]

    def unmatched_terms(self, question):
        """Topic words in the question that appear in NEITHER document.

        Used only as a warning: the answer is still shown, but the student is
        told that the documents may not cover the topic. (A hard score cutoff
        did not work: scores of answerable and unanswerable questions overlap.)
        """
        if not hasattr(self, "_vocabulary"):
            self._vocabulary = {
                self._stem(w)
                for p in self.pages
                for w in re.findall(r"[a-z]{3,}", p["text"].lower())
            }
        missing = []
        for word in re.findall(r"[a-z]{4,}", question.lower()):
            if word in ENGLISH_STOP_WORDS or word in GENERIC_WORDS:
                continue
            singular = word[:-1] if word.endswith("s") else word
            if (self._stem(word) not in self._vocabulary
                    and self._stem(singular) not in self._vocabulary
                    and word not in missing):
                missing.append(word)
        return missing

    @staticmethod
    def _new_vectorizer():
        return TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                               sublinear_tf=True)

    @staticmethod
    def _format_result(page, score):
        return {"document": page.get("document", "Unknown document"),
                "page": page["page"], "text": page["text"],
                "score": float(score)}

    # ---------------- searching ----------------

    def search(self, question, top_k=3):
        """Original behaviour: one ranked list across all documents."""
        qv = self.vectorizer.transform([question])
        scores = cosine_similarity(qv, self.tfidf_matrix).flatten()
        best = scores.argsort()[::-1][:top_k]
        return [self._format_result(self.pages[i], scores[i])
                for i in best if scores[i] > 0]

    def search_document(self, question, document_name, top_k=3):
        """Search ONE document only, using that document's own index."""
        index = self.document_indexes[document_name]
        qv = index["vectorizer"].transform([question])
        scores = cosine_similarity(qv, index["matrix"]).flatten()
        best = scores.argsort()[::-1][:top_k]
        return [self._format_result(index["pages"][i], scores[i])
                for i in best if scores[i] > 0]

    def search_balanced(self, question, top_k_per_document=3):
        """{document_name: [results]} - every document searched independently."""
        return {name: self.search_document(question, name, top_k_per_document)
                for name in self.document_names}

    # ---------------- new in Task 2 ----------------

    @staticmethod
    def expand_query(question):
        """Append the documents' own vocabulary for words the student used."""
        extra = [terms for pattern, terms in QUERY_EXPANSIONS
                 if re.search(pattern, question, re.I)]
        return (question + " " + " ".join(extra)).strip()

    @staticmethod
    def _key_words(text):
        return {w for w in re.findall(r"[a-z]{4,}", text.lower())
                if w not in IGNORED_WORDS}

    def _covers(self, reference, page_text):
        """True if the page contains enough of the reference's key words."""
        page = page_text.lower()
        hits = sum(1 for w in self._key_words(reference) if w in page)
        return hits >= MIN_TERM_COVERAGE

    def _fit_budget(self, results):
        """Keep the best pages from each document, taking turns between
        documents, until the evidence size limit is reached."""
        kept = {name: [] for name in results}
        used = 0
        longest = max((len(hits) for hits in results.values()), default=0)
        for position in range(longest):
            for name, hits in results.items():
                if position >= len(hits):
                    continue
                size = len(hits[position]["text"])
                if used + size > MAX_EVIDENCE_CHARS and used > 0:
                    continue
                kept[name].append(hits[position])
                used += size
        return kept

    def search_faceted(self, question):
        """Broad question: search sub-topics in every document, merge, de-duplicate.
        Returns {} when the question matches none of the known sub-topics."""
        facets = []
        if CONFLICT_TOPIC.search(question):
            facets += CONFLICT_FACETS
        if EXAM_TOPIC.search(question):
            facets += EXAM_FACETS
        if not facets:
            return {}

        results = {}
        for name in self.document_names:
            seen, merged = set(), []
            for words, n in facets:
                for hit in self.search_document(words, name, n):
                    if hit["page"] not in seen:
                        seen.add(hit["page"])
                        merged.append(hit)
            results[name] = merged[:MAX_PAGES_PER_DOCUMENT]
        return results

    def retrieve(self, question, top_k=3):
        """Main entry point: {document_name: [results]}.
        Broad/comparison questions -> sub-topic search; others -> expanded query.
        Pages that only match by chance are dropped and the total evidence is
        kept small enough for the language model."""
        if BROAD_QUESTION.search(question):
            results = self.search_faceted(question)
            if any(results.values()):
                return self._fit_budget(results)

        expanded = self.expand_query(question)
        results = {
            name: [hit for hit in hits if self._covers(expanded, hit["text"])]
            for name, hits in self.search_balanced(expanded, top_k).items()
        }
        return self._fit_budget(results)
