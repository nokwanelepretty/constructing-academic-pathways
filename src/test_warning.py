"""Checks the 'documents never mention this' warning. Run from the project root:
    python src/test_warning.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from document_loader import extract_text_from_pdf
from retrieval import DocumentRetriever

pages = (
    extract_text_from_pdf("data/raw/DSSB_MSc_Handbook_2025.pdf",
                          "DSSB MSc Handbook")
    + extract_text_from_pdf("data/raw/master_policies_v8.2_vf.pdf",
                            "General Master Policies")
)
retriever = DocumentRetriever(pages)

# (question, should the warning appear?)
CASES = [
    ("What are the library opening hours?", True),
    ("How much does student housing cost?", True),
    ("When is the student visa deadline?", True),
    ("What happens if I fail an examination?", False),
    ("How many times can I repeat the thesis?", False),
    ("What is the minimum IELTS score for admission?", False),
]

failed = 0
for question, expect_warning in CASES:
    missing = retriever.unmatched_terms(question)
    ok = bool(missing) == expect_warning
    failed += not ok
    print("PASS" if ok else "FAIL", "|", question, "->", missing)

print()
print("ALL PASSED" if not failed else f"{failed} FAILED")
