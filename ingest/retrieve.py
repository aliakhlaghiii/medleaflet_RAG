import json
from math import hypot
from pathlib import Path

from sentence_transformers import SentenceTransformer

embeddings_path = Path("data/processed/ozempic_embeddings.jsonl")
model_name = "sentence-transformers/all-MiniLM-L6-v2"
question = "How should the Ozempic pre-filled syringe be stored?"

with embeddings_path.open(encoding="utf-8") as embeddings_file:
    records = [json.loads(line) for line in embeddings_file]

model = SentenceTransformer(model_name)
question_vector = model.encode(question, normalize_embeddings=True).tolist()


def similarity(record):
    vector = record["embedding"]
    dot_product = sum(
        a * b for a, b in zip(question_vector, vector, strict=True)
    )
    return dot_product / hypot(*vector)


top_results = sorted(records, key=similarity, reverse=True)[:3]

for rank, record in enumerate(top_results, start=1):
    pages = ", ".join(str(page) for page in record["pages"])
    print(f"\n{rank}. {record['source']} | Pages {pages}")
    print(record["text"])