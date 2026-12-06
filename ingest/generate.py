import json
from urllib.error import URLError
from urllib.request import Request, urlopen

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL_NAME = "qwen2.5:1.5b-instruct-q4_K_M"

NO_EVIDENCE = "I couldn't find enough information in the indexed leaflet."
INVALID_RESPONSE = "I couldn't produce an answer with verified excerpts."
CLARIFICATION = "Which product form are you asking about?"

SYSTEM_PROMPT = """
Select verbatim excerpts that answer the question.
Copy complete sentences or paragraphs, along with their relevant conditions.
Preserve amounts, units, time limits, and exceptions.
Include all relevant conditions, even when they are in different paragraphs.
Keep product forms separate. Do not select text for a different product form.
Do not include unrelated text or recommend a personal dose.

Return a JSON object with status and quotes.
- answered: Include one or more objects with source_id and quote.
- clarification: Use this if the product form is unclear and changes the answer.
  Return an empty quotes list.
- insufficient_evidence: Use this if the excerpts do not answer the question.
  Return an empty quotes list.
"""


def normalize_whitespace(text):
    return " ".join(text.split())


def render_answer(answer, sources):
    if not isinstance(answer, dict):
        return INVALID_RESPONSE

    status = answer.get("status")
    quotes = answer.get("quotes")

    if status == "insufficient_evidence" and quotes == []:
        return NO_EVIDENCE
    if status == "clarification" and quotes == []:
        return CLARIFICATION
    if status != "answered" or not isinstance(quotes, list) or not quotes:
        return INVALID_RESPONSE

    lines = []
    for item in quotes:
        if not isinstance(item, dict):
            return INVALID_RESPONSE

        source_id = item.get("source_id")
        quote = item.get("quote")
        if not isinstance(source_id, str) or source_id not in sources:
            return INVALID_RESPONSE
        if not isinstance(quote, str):
            return INVALID_RESPONSE

        chunk = sources[source_id]
        quote = normalize_whitespace(quote)
        source_text = normalize_whitespace(chunk["text"])

        if not quote or quote not in source_text:
            return INVALID_RESPONSE

        pages = ", ".join(str(page) for page in chunk["pages"])
        lines.append(f"- “{quote}” ({chunk['source']}, page(s) {pages})")

    return "\n".join(dict.fromkeys(lines))


def generate_answer(question, chunks):
    if not chunks:
        return NO_EVIDENCE

    sources = {
        f"S{index}": chunk
        for index, chunk in enumerate(chunks, start=1)
    }
    excerpts = "\n\n".join(
        f"[{source_id}]\n{chunk['text']}" for source_id, chunk in sources.items()
    )

    payload = {
        "model": MODEL_NAME,
        "stream": False,
        "options": {"temperature": 0},
        "format": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "enum": ["answered", "clarification", "insufficient_evidence"],
                },
                "quotes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "source_id": {
                                "type": "string",
                                "enum": list(sources),
                            },
                            "quote": {"type": "string"},
                        },
                        "required": ["source_id", "quote"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["status", "quotes"],
            "additionalProperties": False,
        },
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Question: {question}\n\nExcerpts:\n{excerpts}",
            },
        ],
    }

    request = Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=90) as response:
            result = json.load(response)
        answer = json.loads(result["message"]["content"])
    except (URLError, TimeoutError) as error:
        raise RuntimeError(f"Ollama request failed: {error}") from error
    except (json.JSONDecodeError, KeyError, TypeError):
        return INVALID_RESPONSE

    return render_answer(answer, sources)