import re

from sklearn.feature_extraction.text import TfidfVectorizer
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
    ("conflict general policies apply program-specific regulations handbook", 2),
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
        Broad/comparison questions -> sub-topic search; others -> expanded query."""
        if BROAD_QUESTION.search(question):
            results = self.search_faceted(question)
            if any(results.values()):
                return results
        return self.search_balanced(self.expand_query(question), top_k)