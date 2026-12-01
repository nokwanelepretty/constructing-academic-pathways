"""Checks the citation check with made-up answers. Run from the project root:
    python src/test_citations.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from chatbot import check_citations

PASSAGES = [
    {"document": "Handbook", "page": 20,
     "text": "The written exam lasts 120 minutes.\nThe pass mark is 45% or higher."},
    {"document": "Policies", "page": 11,
     "text": "Examinations last between 60 and 180 minutes."},
]

# (answer, number of problems expected)
CASES = [
    ("The exam is 120 minutes (Handbook, page 20).", 0),
    ("You need \u201cthe pass mark is 45% or higher\u201d (page 20).", 0),
    ("It lasts 90 minutes (Handbook, page 45).", 1),
    ("The rule says \u201cstudents may retake every exam three times\u201d (page 20).", 1),
    ("Exams last \u201cbetween 60 and 180 minutes\u201d, see pages 11 and 20.", 0),
    ("It says \u201cThe written exam lasts 120 minutes,\u201d (page 20).", 0),
    ("No page numbers and no quotations here.", 0),
]

failed = 0
for answer, expected in CASES:
    problems, checked = check_citations(answer, PASSAGES)
    ok = len(problems) == expected
    failed += not ok
    print("PASS" if ok else "FAIL", "|", answer[:60], "->",
          len(problems), "problem(s),", checked, "checked")

print()
print("ALL PASSED" if not failed else f"{failed} FAILED")
