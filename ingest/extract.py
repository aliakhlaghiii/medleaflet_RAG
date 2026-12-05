import json
from pathlib import Path

import pymupdf

pdf_path = Path("data/raw/ozempic.pdf")
output_path = Path("data/processed/ozempic.jsonl")
output_path.parent.mkdir(parents=True, exist_ok=True)

with pymupdf.open(pdf_path) as document:
    with output_path.open("w", encoding="utf-8") as output_file:
        for page_number, page in enumerate(document, start=1):
            record = {
                "page": page_number,
                "text": page.get_text().strip(),
            }
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"Saved extracted pages to {output_path}")