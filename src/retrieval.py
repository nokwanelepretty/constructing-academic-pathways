
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class DocumentRetriever:

    def __init__(self, pages):
        self.pages = pages
        self.vectorizer = TfidfVectorizer(stop_words="english")

        self.page_texts = [
            page["text"] for page in pages
        ]

        self.tfidf_matrix = self.vectorizer.fit_transform(
            self.page_texts
        )

    def search(self, question, top_k=5):

        question_vector = self.vectorizer.transform([question])

        scores = cosine_similarity(
            question_vector,
            self.tfidf_matrix
        ).flatten()

        best_indices = scores.argsort()[::-1][:top_k]

        results = []

        for index in best_indices:
            if scores[index] > 0:
                results.append({
                    "page": self.pages[index]["page"],
                    "text": self.pages[index]["text"],
                    "score": float(scores[index])
                })

        return results
