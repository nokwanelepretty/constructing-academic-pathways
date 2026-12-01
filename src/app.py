import time

import streamlit as st
import sys
from pathlib import Path

# Make the src folder available for imports
sys.path.insert(0, str(Path(__file__).parent))

from document_loader import extract_text_from_pdf
from retrieval import DocumentRetriever
from chatbot import generate_answer, check_citations
from evidence_table import EvidenceTable, is_comparison_question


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

    if st.button("Ask Academic Advisor", type="primary"):
        if question.strip():

            with st.spinner("Searching university documents..."):
                # Each document is searched independently:
                # {document name: [matching pages]}
                grouped = retriever.retrieve(question)
                passages = [
                    hit for hits in grouped.values() for hit in hits
                ]

            unmatched = retriever.unmatched_terms(question)

            if passages:
                if unmatched:
                    st.warning(
                        "Check carefully: the documents never mention "
                        + ", ".join(f"\u201c{w}\u201d" for w in unmatched)
                        + ". The answer below may not be covered by the "
                        "documents. Please confirm with the appropriate "
                        "university office."
                    )

                if is_comparison_question(question):
                    show_evidence_table(evidence_table)

                with st.spinner("Generating evidence-based answer..."):
                    started = time.time()
                    answer = generate_answer(
                        question,
                        passages
                    )
                    elapsed = time.time() - started

                st.subheader("Academic Advising Response")
                st.write(answer)

                problems, checked = check_citations(answer, passages)
                if problems:
                    st.warning(
                        "Citation check: some references could not be "
                        "verified.\n\n" + "\n\n".join(f"- {p}" for p in problems)
                    )
                elif checked:
                    st.caption(
                        f"Citation check: all {checked} page numbers and "
                        "quotations were found in the supplied pages."
                    )
                else:
                    st.caption(
                        "Citation check: the answer cites no page numbers "
                        "or quotations to verify."
                    )

                st.caption(
                    f"Answer generated in {elapsed:.0f} seconds "
                    f"from {len(passages)} document pages."
                )

                st.subheader("Supporting Evidence")

                for document_name, hits in grouped.items():
                    st.markdown(f"**{document_name}**")

                    if not hits:
                        st.caption(
                            "No relevant passage found in this document."
                        )

                    for passage in hits:
                        with st.expander(
                            f"{passage['document']} — Page {passage['page']}"
                        ):
                            st.write(passage["text"])
                            st.caption(
                                f"Retrieval score: {passage['score']:.3f}"
                            )

            else:
                st.warning(
                    "No relevant passages were found. "
                    "Please contact the appropriate university office."
                )

        else:
            st.warning("Please enter a question first.")

except Exception as error:
    st.error("The academic advising system could not load.")
    st.exception(error)

st.divider()

st.caption(
    "Prototype for academic information support. "
    "This assistant does not replace official university decisions."
)