"""Scores retrieval against rules that must appear in the retrieved pages.
Each rule is a phrase from the official PDFs. No LLM and no Streamlit needed."""
import re

from document_loader import load_documents
from retrieval import DocumentRetriever

P = "master_policies_v8.2_vf.pdf"
H = "DSSB_MSc_Handbook_2025.pdf"

# (question, rules that must appear in Policies pages, rules in Handbook pages)
QUESTIONS = {
 "01 compare exam requirements (demo question)": (
    "Compare the DSSB MSc Handbook and the General Master's Policies regarding examination requirements. Identify whether they address the same issue differently, explain each document's position, cite the document titles and page numbers, and determine whether the available evidence establishes an actual conflict.",
    [r"between 60 and 180", r"45% or higher", r"repeated two times", r"In cases of conflict, the general"],
    [r"valid only in combination", r"In case of conflict between"]),
 "02 examination requirements": ("examination requirements",
    [r"between 60 and 180", r"45% or higher", r"repeated two times"], [r"valid only in combination"]),
 "03 fail an exam": ("what happens if I fail an exam",
    [r"45% or higher", r"repeated two times", r"second time slot"], []),
 "04 retake": ("Can I take an exam again if I did not pass it?",
    [r"repeated two times", r"second time slot"], []),
 "05 passing grade": ("What grade do I need to pass a module in the DSSB program?",
    [r"45% or higher", r"4\.33"], [r"45%"]),
 "06 illness": ("What do I need to submit if I miss an exam because of illness?",
    [r"sick certificate"], []),
 "07 two exams a day": ("Can I be forced to take two exams on the same day?",
    [r"more than one examination on any given day"], []),
 "08 thesis fail": ("What happens if I fail my master thesis?",
    [r"If the Master Thesis is failed"], []),
 "09 disability": ("Can students with a disability get extra time in exams?",
    [r"prolongation of the examination"], []),
 "10 withdraw": ("Can I withdraw from an exam without penalty?",
    [r"withdraw from one written"], []),
 "11 priority": ("Which document takes priority if the handbook and the general policies conflict?",
    [r"In cases of conflict, the general"], [r"In case of conflict between"]),
 "12 exam length": ("How long can a written exam last?",
    [r"between 60 and 180"], [r"120\s+minutes"]),
 "13 attempts": ("How many attempts do I get for an exam?", [r"repeated two times"], []),
 "14 min score": ("What is the minimum score to pass?", [r"45% or higher"], [r"45%"]),
 "15 abroad": ("What if I can't attend the exam because I'm abroad on an exchange?",
    [r"studying abroad or are on internship"], []),
 "16 appeal": ("Can I appeal my grade?", [r"raise objections to the grading"], []),
 "17 fail 3x": ("What if I fail all three attempts?", [r"supplementary oral"], []),
 "18 improve grade": ("Can I improve a grade I already passed by retaking the exam?",
    [r"may not be repeated for grade improvement"], []),
 "19 bonus": ("What are the rules for bonus points?", [r"Bonus achievements may improve"], [r"0\.33"]),
}

norm = lambda text: " ".join(text.split())


def found(results, rules):
    return sum(any(re.search(r, norm(x["text"]), re.I) for x in results) for r in rules)


pages = load_documents([
    "data/raw/DSSB_MSc_Handbook_2025.pdf",
    "data/raw/master_policies_v8.2_vf.pdf",
])
retriever = DocumentRetriever(pages)

print("\n" + "=" * 78)
print(f"{'question':46} {'OLD':>14} {'NEW':>14}")
print("=" * 78)
tot = {"old": [0, 0], "new": [0, 0]}
for name, (q, pol, hand) in QUESTIONS.items():
    old = retriever.search_balanced(q, 3)
    new = retriever.retrieve(q)
    row = []
    for label, res in (("old", old), ("new", new)):
        fp, fh = found(res[P], pol), found(res[H], hand)
        tot[label][0] += fp + fh
        tot[label][1] += len(pol) + len(hand)
        row.append(f"P{fp}/{len(pol)} H{fh}/{len(hand)}")
    print(f"{name:46} {row[0]:>14} {row[1]:>14}")
print("-" * 78)
print(f"{'TOTAL rules found':46} {tot['old'][0]:>9}/{tot['old'][1]:<4} {tot['new'][0]:>9}/{tot['new'][1]:<4}")

print("\nPAGES RETRIEVED BY THE NEW METHOD (questions 01-03)")
for name in list(QUESTIONS)[:3]:
    q = QUESTIONS[name][0]
    print("\n" + name)
    for doc, res in retriever.retrieve(q).items():
        print("   ", doc, "->", [r["page"] for r in res])