import argparse
import csv
import json
import re
from difflib import SequenceMatcher
from math import hypot
from pathlib import Path

from sentence_transformers import SentenceTransformer

MEDICINES_PATH = Path("data/medicines.csv")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Each entry links a catalog medicine to its own embeddings file.
EMBEDDINGS_BY_PRODUCT = {
    "EMEA/H/C/004174": Path("data/processed/ozempic_embeddings.jsonl"),
}

MIN_NAME_SIMILARITY = 0.70
MIN_SUGGESTION_GAP = 0.05


def resolve_medicine(question, medicines):
    question_words = re.findall(r"\w+", question.casefold())
    matches = []

    for medicine in medicines:
        name_words = re.findall(r"\w+", medicine["name"].casefold())
        name = " ".join(name_words)
        phrases = [
            " ".join(question_words[start : start + len(name_words)])
            for start in range(len(question_words) - len(name_words) + 1)
        ]
        score = max(
            (SequenceMatcher(None, name, phrase).ratio() for phrase in phrases),
            default=0.0,
        )
        matches.append((score, medicine))

    matches.sort(key=lambda match: match[0], reverse=True)

    if not matches or matches[0][0] < MIN_NAME_SIMILARITY:
        print("No matching medicine found in the current catalog.")
        return None

    best_score, medicine = matches[0]
    if len(matches) > 1 and best_score - matches[1][0] < MIN_SUGGESTION_GAP:
        print("More than one medicine may match. Please enter the exact medicine name.")
        return None

    if best_score == 1.0:
        return medicine

    try:
        confirmation = input(f"Did you mean {medicine['name']}? [y/N] ")
    except EOFError:
        confirmation = ""

    if confirmation.strip().casefold() in {"y", "yes"}:
        return medicine

    print("Medicine not confirmed. Please enter the medicine name again.")
    return None


def main():
    parser = argparse.ArgumentParser(description="Search indexed medicine documents.")
    parser.add_argument("question", nargs="+", help="Question to search for")
    parser.add_argument("--top-k", type=int, default=3, help="Number of results to show")
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    question = " ".join(args.question).strip()

    with MEDICINES_PATH.open(encoding="utf-8-sig", newline="") as medicines_file:
        medicines = [row for row in csv.DictReader(medicines_file) if row["name"].strip()]

    medicine = resolve_medicine(question, medicines)
    if medicine is None:
        return

    embeddings_path = EMBEDDINGS_BY_PRODUCT.get(medicine["ema_product_number"].strip())
    if embeddings_path is None or not embeddings_path.is_file():
        print(f"No indexed document is available for {medicine['name']}.")
        return

    with embeddings_path.open(encoding="utf-8") as embeddings_file:
        records = [json.loads(line) for line in embeddings_file]

    model = SentenceTransformer(MODEL_NAME)
    search_text = f"{medicine['name']}: {question}".casefold()
    question_vector = model.encode(search_text, normalize_embeddings=True).tolist()

    scored_results = []
    for record in records:
        vector = record["embedding"]
        dot_product = sum(a * b for a, b in zip(question_vector, vector, strict=True))
        score = dot_product / hypot(*vector)
        scored_results.append((score, record))

    scored_results.sort(key=lambda result: result[0], reverse=True)

    for rank, (score, record) in enumerate(scored_results[:args.top_k], start=1):
        pages = ", ".join(str(page) for page in record["pages"])
        print(f"\n{rank}. {record['source']} | Pages {pages}")
        print(f"Cosine similarity: {score:.4f}")
        print(record["text"])


if __name__ == "__main__":
    main()