import pymupdf

with pymupdf.open("data/raw/ozempic.pdf") as document:
    for page_number, page in enumerate(document, start=1):
        text = page.get_text()
        print(f"\n--- Page {page_number} ---")
        print(text)