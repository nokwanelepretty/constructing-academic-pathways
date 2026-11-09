
import requests


def generate_answer(question, retrieved_passages):
    """
    Generate an academic advising answer using
    retrieved university document passages and Ollama.
    """

    if not retrieved_passages:
        return (
            "I could not find relevant information "
            "in the available university documents. "
            "Please contact the appropriate university office."
        )

    context = ""

    for passage in retrieved_passages:
        context += (
            f"\nDocument page {passage['page']}:\n"
            f"{passage['text']}\n"
        )

    prompt = f"""
You are an academic advising assistant for
Constructor University.

Answer the student's question using ONLY the
university document passages provided below.

If the documents do not contain enough information,
say so and recommend contacting university staff.

Never invent university rules or approve academic
decisions.

Include the document page numbers supporting
your answer.

DOCUMENT EXTRACTS:
{context}

STUDENT QUESTION:
{question}

ANSWER:
"""

    try:
        response = requests.post(
            "http://localhost:11434/api/chat",
            json={
                "model": "qwen3:4b",
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "stream": False
            },
            timeout=120
        )

        response.raise_for_status()

        return response.json()["message"]["content"]

    except requests.RequestException as error:
        return (
            "The AI model could not be reached. "
            f"Technical details: {error}"
        )
