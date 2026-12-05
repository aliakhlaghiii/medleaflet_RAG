import json
from pathlib import Path

pages_path = Path("data/processed/ozempic.jsonl")
output_path = Path("data/processed/ozempic_chunks.jsonl")

chunk_size = 150
overlap = 30
step = chunk_size - overlap

words_with_pages = []

with pages_path.open(encoding="utf-8") as pages_file:
    for line in pages_file:
        record = json.loads(line)
        for word in record["text"].split():
            words_with_pages.append((word, record["page"]))

chunk_count = 0

with output_path.open("w", encoding="utf-8") as output_file:
    for start in range(0, len(words_with_pages), step):
        end = start + chunk_size
        chunk = words_with_pages[start:end]

        record = {
            "source": "ozempic.pdf",
            "pages": sorted({page for _, page in chunk}),
            "text": " ".join(word for word, _ in chunk),
        }
        output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        chunk_count += 1

        if end >= len(words_with_pages):
            break

print(f"Saved {chunk_count} chunks to {output_path}")