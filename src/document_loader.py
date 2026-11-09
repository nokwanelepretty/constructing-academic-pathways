

from pypdf import PdfReader


def extract_text_from_pdf(file_path):
    """Extract text from a PDF and preserve page numbers."""

    reader = PdfReader(file_path)
    extracted_pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        extracted_pages.append({
            "page": page_number,
            "text": text
        })

    return extracted_pages



if __name__ == "__main__":
    documents = [
        "data/raw/DSSB_Online_MSc_Handbook_2025.pdf",
        "data/raw/master_policies_v8.2_vf.pdf"
    ]

    for document in documents:
        print("\n" + "=" * 60)
        print("TESTING:", document)
        print("=" * 60)

        pages = extract_text_from_pdf(document)

        print("Total pages extracted:", len(pages))

        total_characters = sum(
            len(page["text"]) for page in pages
        )

        print("Total characters extracted:", total_characters)

        if pages:
            print("\nFirst page preview:")
            print(pages[0]["text"][:500])

