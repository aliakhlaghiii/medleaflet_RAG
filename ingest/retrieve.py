import argparse
import json
from math import hypot
from pathlib import Path

from sentence_transformers import SentenceTransformer

embeddings_path = Path("data/processed/ozempic_embeddings.jsonl")
model_name = "sentence-transformers/all-MiniLM-L6-v2"

parser = argparse.ArgumentParser(description="Search the Ozempic PDF chunks.")
parser.add_argument("question", nargs="*", help="Question to search for")
parser.add_argument("--top-k", type=int, default=3, help="Number of results to show")
args = parser.parse_args()

if args.top_k < 1:
    parser.error("--top-k must be at least 1")

question = " ".join(args.question).strip() or "How should Ozempic be stored?"
normalized_question = question.casefold()

with embeddings_path.open(encoding="utf-8") as embeddings_file:
    records = [json.loads(line) for line in embeddings_file]

model = SentenceTransformer(model_name)
question_vector = model.encode(
    normalized_question, normalize_embeddings=True
).tolist()


def similarity(record):
    vector = record["embedding"]
    dot_product = sum(a * b for a, b in zip(question_vector, vector, strict=True))
    return dot_product / hypot(*vector)


scored_results = [(similarity(record), record) for record in records]
scored_results.sort(key=lambda result: result[0], reverse=True)

for rank, (score, record) in enumerate(scored_results[:args.top_k], start=1):
    pages = ", ".join(str(page) for page in record["pages"])
    print(f"\n{rank}. {record['source']} | Pages {pages}")
    print(f"Cosine similarity: {score:.4f}")
    print(record["text"])