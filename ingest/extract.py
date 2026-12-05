import pymupdf

with pymupdf.open("data/raw/ozempic.pdf") as document:
    text = document[0].get_text()
    print(text)