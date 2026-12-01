import re

import requests


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen3:4b"
ANSWER_START = "ANSWER:\n"
MAX_TOKENS_ANSWER = 600        # ordinary questions
MAX_TOKENS_COMPARISON = 900    # comparison questions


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

    # Trailing "Note: ..." chatter after the LIMITATIONS section.
    if re.search(r"LIMITATIONS", text):
        text = re.sub(r"\n+\s*Note:.*\Z", "", text, flags=re.DOTALL)

    return text.strip()


MAX_LIMITATIONS = 3


def trim_limitations(text, max_items=MAX_LIMITATIONS):
    """The small model often pads LIMITATIONS with near-identical points.
    Keep only the first few and say so."""
    head, marker, tail = text.partition("LIMITATIONS:")
    if not marker:
        return text
    starts = [m.start() for m in re.finditer(
        r"^[ \t]*(?:\d+[.)]|[-*\u2022])[ \t]", tail, re.M)]
    if len(starts) <= max_items:
        return text
    return (head + marker + tail[:starts[max_items]].rstrip()
            + "\n\n(Limitations shortened to the first "
            + f"{max_items} points.)")


COMPARISON_QUESTION = re.compile(
    r"\b(compar\w*|contradict\w*|conflict\w*|differ\w*|same issue)\b", re.I)
EXAM_QUESTION = re.compile(r"exam|assess|test", re.I)


def group_evidence(passages):
    """Lay the evidence out document by document, pages in order."""
    documents = {}
    for passage in passages:
        name = passage.get("document", "University document")
        documents.setdefault(name, []).append(passage)

    blocks = []
    for name, pages in documents.items():
        pages = sorted(pages, key=lambda p: p.get("page", 0))
        text = "\n\n".join(
            f"[{name}, page {p.get('page', '?')}]\n{p.get('text', '').strip()}"
            for p in pages
        )
        blocks.append(f"=== DOCUMENT: {name} ===\n{text}")
    return "\n\n".join(blocks), len(documents)


def comparison_instructions(question, document_count):
    """Extra instructions that make the model compare topic by topic."""
    if document_count < 2 or not COMPARISON_QUESTION.search(question):
        return ""

    if EXAM_QUESTION.search(question):
        topics = (
            "1. Which regulations prevail if the documents differ.\n"
            "2. Format and duration of written examinations.\n"
            "3. Pass mark (minimum percentage or grade). Credit points "
            "(CP, ECTS) are not pass marks.\n"
            "4. Failing and repeating examinations.\n"
        )
    else:
        topics = "Choose the topics that both documents address.\n"

    return f"""
COMPARISON TASK:
Compare the documents topic by topic. For EVERY topic below, state what
EACH document says and cite its page number. If one document's extracts
say nothing about a topic, write "not found in the extracts".

TOPICS:
{topics}
Finish the ANSWER with a CONCLUSION. Say whether the extracts show an
actual conflict (the documents require things that cannot both be met)
or only differences in detail or scope. Do not call a difference a
conflict unless both requirements cannot be satisfied together.
"""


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

    context, document_count = group_evidence(retrieved_passages)
    comparison = comparison_instructions(question, document_count)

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
8. Quote or cite only what the extracts actually say.
9. Do not name any module, course or programme unless the
   student's question or the extracts name it.

RESPONSE STRUCTURE:

ANSWER:
Give a clear, direct explanation.

DOCUMENTARY EVIDENCE:
List each document title and page number you used.

LIMITATIONS:
Give at most three short points about what the extracts do not
say about THIS question. Never repeat a point.
If there are no relevant limitations, say so.

AVAILABLE UNIVERSITY DOCUMENT EXTRACTS:
{context}
{comparison}
STUDENT QUESTION:
{question}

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

    # Hard limit on the answer length. Without it the model can keep writing
    # for many minutes. Comparisons need more room than ordinary questions.
    max_tokens = MAX_TOKENS_COMPARISON if comparison else MAX_TOKENS_ANSWER

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": raw_prompt,
                "raw": True,
                "stream": False,
                "keep_alive": "30m",
                "options": {
                    "temperature": 0.1,
                    "num_ctx": 6144,
                    "num_predict": max_tokens,
                    "stop": ["<|im_end|>", "STUDENT QUESTION:",
                             "AVAILABLE UNIVERSITY DOCUMENT EXTRACTS:", "</think>"]
                }
            },
            timeout=900
        )

        response.raise_for_status()

        data = response.json()
        answer = trim_limitations(
            clean_answer(ANSWER_START + data["response"]))

        if not answer:
            return (
                "The assistant did not finish preparing an answer. "
                "Please try again, or contact the appropriate "
                "university office."
            )

        if data.get("done_reason") == "length":
            answer += (
                "\n\n(This answer was cut short to keep the response time "
                "reasonable. Please ask a narrower question or contact "
                "university staff.)"
            )

        return answer

    except requests.RequestException as error:
        return (
            "The academic advising assistant could not "
            "connect to its local AI model.\n\n"
            f"Technical details: {error}"
        )

# ---------------------------------------------------------------------------
# Citation check (new, Task 11): after the model answers, test every page
# number and every quoted sentence against the pages it was given.
# ---------------------------------------------------------------------------
PAGE_MENTION = re.compile(
    r"\bpages?\s+(\d+(?:\s*(?:,|and|&|-|\u2013)\s*\d+)*)|\bpp?\.\s*(\d+)",
    re.I)
QUOTE = re.compile(r"\u201c([^\u201d]+)\u201d|\"([^\"]+)\"")
MIN_QUOTE_CHARS = 20


def _squash(text):
    """Lower case, one kind of quote and dash, no spaces: so a quote still
    matches when the PDF text has odd line breaks."""
    text = (text.lower().replace("\u2019", "'").replace("\u2018", "'")
            .replace("\u2013", "-").replace("\u2014", "-"))
    return re.sub(r"\s+", "", text)


def check_citations(answer, retrieved_passages):
    """Return (problems, checked): problems is a list of plain sentences about
    page numbers or quotes that could NOT be found in the supplied pages;
    checked is how many page numbers and quotes were tested."""
    shown_pages = {int(p["page"]) for p in retrieved_passages}
    page_texts = [_squash(p["text"]) for p in retrieved_passages]
    problems, checked = [], 0

    cited = set()
    for match in PAGE_MENTION.finditer(answer):
        group = match.group(1) or match.group(2)
        cited.update(int(n) for n in re.findall(r"\d+", group))
    for page in sorted(cited):
        checked += 1
        if page not in shown_pages:
            problems.append(
                f"Page {page} is cited, but it was not among the pages "
                "the assistant was given.")

    for match in QUOTE.finditer(answer):
        quote = match.group(1) or match.group(2)
        for piece in re.split(r"\.\.\.|\u2026|\[[^\]]*\]", quote):
            # Ignore punctuation at the ends: a quote that stops at a comma
            # where the PDF has a full stop is still a correct quote.
            piece = piece.strip(" \t\n.,;:!?'\"\u2018\u2019\u201c\u201d")
            if len(piece) < MIN_QUOTE_CHARS:
                continue
            checked += 1
            if _squash(piece) not in "".join(page_texts):
                problems.append(
                    "This quotation was not found word for word in the "
                    f"pages: \u201c{piece}\u201d")
    return problems, checked
