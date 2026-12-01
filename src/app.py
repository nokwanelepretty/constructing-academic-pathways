import time
from datetime import datetime

import streamlit as st
import sys
from pathlib import Path

# Make the src folder available for imports
sys.path.insert(0, str(Path(__file__).parent))

from document_loader import extract_text_from_pdf
from retrieval import DocumentRetriever
from chatbot import generate_answer, check_citations
from evidence_table import EvidenceTable, is_comparison_question
from history import add_entry, clear_history, load_history


st.set_page_config(
    page_title="Constructing Academic Pathways",
    page_icon="🎓",
    layout="wide"
)

@st.cache_resource
def load_advisor():
    handbook = extract_text_from_pdf(
        "data/raw/DSSB_MSc_Handbook_2025.pdf",
        "DSSB MSc Handbook"
    )

    policies = extract_text_from_pdf(
        "data/raw/master_policies_v8.2_vf.pdf",
        "General Master Policies"
    )

    pages = handbook + policies

    retriever = DocumentRetriever(pages)
    return retriever, EvidenceTable(retriever.pages)


def show_evidence_table(table):
    """Quotes copied word for word from the PDFs, with their real pages."""
    st.subheader("Evidence at a glance")
    st.caption(
        "Sentences copied word for word from the documents, found without "
        "the AI model. Page numbers are exact."
    )
    for row in table.rows:
        st.markdown(f"**{row['topic']}**")
        columns = st.columns(len(table.documents))
        for column, name in zip(columns, table.documents):
            cell = row["cells"].get(name)
            with column:
                st.markdown(f"*{name}*")
                if cell:
                    st.write(f"\u201c{cell['text']}\u201d")
                    st.caption(f"Page {cell['page']}")
                else:
                    st.caption("Nothing found in this document.")


def show_result(entry, table):
    """Draw one answer. Used for a new answer and for one from the history."""
    if entry["unmatched"]:
        st.warning(
            "Check carefully: the documents never mention "
            + ", ".join(f"\u201c{w}\u201d" for w in entry["unmatched"])
            + ". The answer below may not be covered by the "
            "documents. Please confirm with the appropriate "
            "university office."
        )

    if entry["comparison"]:
        show_evidence_table(table)

    st.subheader("Academic Advising Response")
    st.write(entry["answer"])

    if entry["problems"]:
        st.warning(
            "Citation check: some references could not be "
            "verified.\n\n"
            + "\n\n".join(f"- {p}" for p in entry["problems"])
        )
    elif entry["checked"]:
        st.caption(
            f"Citation check: all {entry['checked']} page numbers and "
            "quotations were found in the supplied pages."
        )
    else:
        st.caption(
            "Citation check: the answer cites no page numbers "
            "or quotations to verify."
        )

    pages = sum(len(hits) for hits in entry["grouped"].values())
    st.caption(
        f"Answer generated in {entry['elapsed']:.0f} seconds "
        f"from {pages} document pages."
    )

    st.subheader("Supporting Evidence")
    for document_name, hits in entry["grouped"].items():
        st.markdown(f"**{document_name}**")
        if not hits:
            st.caption("No relevant passage found in this document.")
        for passage in hits:
            with st.expander(
                f"{passage['document']} \u2014 Page {passage['page']}"
            ):
                st.write(passage["text"])
                st.caption(f"Retrieval score: {passage['score']:.3f}")


if "view" not in st.session_state:
    st.session_state.view = None

history = load_history()

with st.sidebar:
    st.header("History")
    st.checkbox("Save my questions on this computer", value=True,
                key="save_history")
    if not history:
        st.caption("No saved questions yet.")
    for position in range(len(history) - 1, -1, -1):
        saved = history[position]
        label = saved["question"]
        if len(label) > 55:
            label = label[:55] + "\u2026"
        if st.button(label, key=f"history_{position}",
                     use_container_width=True):
            st.session_state.view = position
    if history and st.button("Delete all history"):
        clear_history()
        st.session_state.view = None
        st.rerun()
    st.caption(
        "History is kept only in the file data/history.json on this "
        "computer. Nothing is sent anywhere."
    )


st.title("🎓 Constructing Academic Pathways")

st.write(
    "Your AI academic advising assistant "
    "for Constructor University."
)

st.caption(
    "Ask questions about programme regulations, "
    "academic policies and examination requirements."
)

st.divider()

try:
    retriever, evidence_table = load_advisor()
    st.success("University documents loaded successfully.")

    question = st.text_area(
        "What would you like to know?",
        placeholder="Example: What happens if I fail an examination?"
    )

    ask = st.button("Ask Academic Advisor", type="primary")

    if ask:
        st.session_state.view = None
        if question.strip():

            with st.spinner("Searching university documents..."):
                # Each document is searched independently:
                # {document name: [matching pages]}
                grouped = retriever.retrieve(question)
                passages = [
                    hit for hits in grouped.values() for hit in hits
                ]

            if passages:
                with st.spinner("Generating evidence-based answer..."):
                    started = time.time()
                    answer = generate_answer(
                        question,
                        passages
                    )
                    elapsed = time.time() - started

                problems, checked = check_citations(answer, passages)
                entry = {
                    "asked_at": datetime.now().strftime("%d %b %Y, %H:%M"),
                    "question": question.strip(),
                    "answer": answer,
                    "elapsed": elapsed,
                    "grouped": grouped,
                    "unmatched": retriever.unmatched_terms(question),
                    "comparison": is_comparison_question(question),
                    "problems": problems,
                    "checked": checked,
                }
                if st.session_state.get("save_history", True):
                    # Save, then redraw the page so the sidebar shows the
                    # new question straight away.
                    st.session_state.view = len(add_entry(entry)) - 1
                    st.rerun()
                else:
                    show_result(entry, evidence_table)

            else:
                st.warning(
                    "No relevant passages were found. "
                    "Please contact the appropriate university office."
                )

        else:
            st.warning("Please enter a question first.")

    elif (st.session_state.view is not None
          and 0 <= st.session_state.view < len(history)):
        saved = history[st.session_state.view]
        st.info(
            f"Saved answer ({saved['asked_at']}) to: "
            f"\u201c{saved['question']}\u201d"
        )
        show_result(saved, evidence_table)

except Exception as error:
    st.error("The academic advising system could not load.")
    st.exception(error)

st.divider()

st.caption(
    "Prototype for academic information support. "
    "This assistant does not replace official university decisions."
)