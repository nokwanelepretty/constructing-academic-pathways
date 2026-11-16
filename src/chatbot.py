import re

import requests


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen3:4b"
ANSWER_START = "ANSWER:\n"


def clean_answer(text):
    """Remove the model's internal reasoning so students never see it.

    Qwen3 can "think out loud" before answering. Depending on the Ollama
    version this arrives as <think>...</think>, or as plain reasoning followed
    by a lone </think> (the opening tag was already added by the template).
    """
    text = text.strip()

    # Complete <think> ... </think> blocks.
    text = re.sub(r"<think>.*?</think>", "", text,
                  flags=re.DOTALL | re.IGNORECASE)

    # Only a closing tag: everything before the last one is reasoning.
    if re.search(r"</think>", text, re.IGNORECASE):
        text = re.split(r"</think>", text, flags=re.IGNORECASE)[-1]

    # An opening tag that never closed: the reasoning never finished.
    if re.search(r"<think>", text, re.IGNORECASE):
        return ""

    return text.strip()


def generate_answer(question, retrieved_passages):
    """
    Generate evidence-grounded academic advising answers
    using retrieved university documents and Ollama.
    """

    if not retrieved_passages:
        return (
            "I could not find relevant evidence in the "
            "available university documents.\n\n"
            "Please contact the appropriate university office "
            "for confirmation."
        )

    evidence = []

    for passage in retrieved_passages:
        evidence.append(
            f"""
SOURCE: {passage.get('document', 'University document')}
PAGE: {passage.get('page', 'Unknown')}

EXTRACT:
{passage.get('text', '')}
"""
        )

    context = "\n".join(evidence)

    prompt = f"""
You are an evidence-based academic advising assistant
for Constructor University.

Your task is to help students understand university
academic regulations and programme requirements.

STRICT EVIDENCE RULES:

1. Use only the supplied document extracts as evidence.
2. Do not invent regulations, deadlines, requirements,
   permissions or academic decisions.
3. Distinguish general university policies from
   programme-specific regulations.
4. If the supplied extracts conflict, explain the
   conflict and identify both sources.
5. If evidence is insufficient, explicitly say so.
6. Never claim that a student is eligible, approved
   or officially registered.
7. Direct students to university staff when an official
   interpretation or decision is required.

RESPONSE STRUCTURE:

ANSWER:
Give a clear, direct explanation.

DOCUMENTARY EVIDENCE:
Identify the document title and page number supporting
the explanation.

LIMITATIONS:
Explain what cannot be confirmed from the extracts.
If there are no relevant limitations, say so.

STUDENT QUESTION:
{question}

AVAILABLE UNIVERSITY DOCUMENT EXTRACTS:
{context}

Prepare your response using the structure above.
"""

    # We write the start of the model's reply ourselves: an empty reasoning
    # block, then the word "ANSWER:". The model can only continue from there,
    # so it cannot begin with "Let me analyze..." and waste minutes thinking.
    raw_prompt = (
        "<|im_start|>user\n"
        + prompt.strip()
        + "<|im_end|>\n"
        + "<|im_start|>assistant\n"
        + "<think>\n\n</think>\n\n"
        + ANSWER_START
    )

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": raw_prompt,
                "raw": True,
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "stop": ["<|im_end|>", "STUDENT QUESTION:", "</think>"]
                }
            },
            timeout=300
        )

        response.raise_for_status()

        answer = clean_answer(ANSWER_START + response.json()["response"])

        if not answer:
            return (
                "The assistant did not finish preparing an answer. "
                "Please try again, or contact the appropriate "
                "university office."
            )

        return answer

    except requests.RequestException as error:
        return (
            "The academic advising assistant could not "
            "connect to its local AI model.\n\n"
            f"Technical details: {error}"
        )