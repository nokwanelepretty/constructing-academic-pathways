"""Runs the REAL app pipeline once and prints timing details from Ollama."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import requests

import chatbot
from document_loader import extract_text_from_pdf
from retrieval import DocumentRetriever

DEMO = (
    "Compare the DSSB MSc Handbook and the General Master's Policies regarding "
    "examination requirements. Identify whether they address the same issue "
    "differently, explain each document's position, cite the document titles "
    "and page numbers, and determine whether the available evidence "
    "establishes an actual conflict."
)
# python src/test_real.py            -> default question
# python src/test_real.py demo       -> the demo comparison question
# python src/test_real.py "my own question"
if len(sys.argv) > 1:
    QUESTION = DEMO if sys.argv[1] == "demo" else sys.argv[1]
else:
    QUESTION = "What happens if I fail an examination?"

pages = (
    extract_text_from_pdf("data/raw/DSSB_MSc_Handbook_2025.pdf", "DSSB MSc Handbook")
    + extract_text_from_pdf("data/raw/master_policies_v8.2_vf.pdf", "General Master Policies")
)
retriever = DocumentRetriever(pages)
grouped = retriever.retrieve(QUESTION)
passages = [hit for hits in grouped.values() for hit in hits]
print("\nQuestion:", QUESTION[:90])
print("Pages sent:", [(p["document"].split()[0], p["page"]) for p in passages])

captured = {}
real_post = requests.post


def spy(url, **kwargs):
    kwargs["json"]["options"]["num_predict"] = 1100   # safety cap for this test
    response = real_post(url, **kwargs)
    captured["data"] = response.json()
    return response


chatbot.requests.post = spy
answer = chatbot.generate_answer(QUESTION, passages)

d = captured.get("data", {})
raw = d.get("response", "")
starts_like_reasoning = bool(
    re.match(r"\s*(okay|let me|hmm|first|i need|the user|alright)", raw, re.I)
)
numbers = [
    f"prompt tokens (prompt_eval_count): {d.get('prompt_eval_count')}",
    f"prompt processing seconds: {round(d.get('prompt_eval_duration', 0) / 1e9)}",
    f"answer tokens (eval_count): {d.get('eval_count')}",
    f"answer generation seconds: {round(d.get('eval_duration', 0) / 1e9)}",
    f"total seconds: {round(d.get('total_duration', 0) / 1e9)}",
    f"reasoning tags in raw reply: {'</think>' in raw or '<think>' in raw}",
    f"raw reply starts like reasoning: {starts_like_reasoning}",
]

report = (
    "=" * 60 + "\n" + "\n".join(numbers) + "\n" + "=" * 60
    + "\n\nRAW REPLY FROM THE MODEL (before cleaning):\n" + raw
    + "\n\n" + "=" * 60
    + "\n\nCLEANED ANSWER SHOWN TO STUDENT:\n\n" + answer + "\n"
)
print("\n" + report)
Path("test_real_output.txt").write_text(report, encoding="utf-8")
print("(Everything above was also saved to test_real_output.txt in the project folder)")