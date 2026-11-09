
from pypdf import PdfReader


def extract_text_from_pdf(file_path):
    """
    Extract text from a PDF while preserving page numbers.
    """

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
    print("Document loader is ready.")
