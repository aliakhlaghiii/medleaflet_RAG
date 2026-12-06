import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

chunks_path = Path("data/processed/ozempic_chunks.jsonl")
output_path = Path("data/processed/ozempic_embeddings.jsonl")
model_name = "sentence-transformers/all-MiniLM-L6-v2"

with chunks_path.open(encoding="utf-8") as chunks_file:
    chunks = [json.loads(line) for line in chunks_file]

if not chunks:
    raise ValueError(f"No chunks found in {chunks_path}")

model = SentenceTransformer(model_name)
texts = [chunk["text"] for chunk in chunks]
embeddings = model.encode(texts)

with output_path.open("w", encoding="utf-8") as output_file:
    for chunk, embedding in zip(chunks, embeddings, strict=True):
        record = {**chunk, "embedding": embedding.tolist()}
        output_file.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"Embedding matrix shape: {embeddings.shape}")
print(f"Saved {len(chunks)} embeddings to {output_path}")