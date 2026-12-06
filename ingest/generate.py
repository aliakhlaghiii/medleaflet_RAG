import json
from urllib.error import URLError
from urllib.request import Request, urlopen

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL_NAME = "qwen2.5:1.5b-instruct-q4_K_M"

NO_EVIDENCE = "I couldn't find enough information in the indexed leaflet."
INVALID_RESPONSE = "I couldn't produce an answer with a valid source."

SYSTEM_PROMPT = """
Answer using only the supplied excerpts. Include only details relevant to the question.
Do not add disposal instructions to a storage answer. Do not recommend a personal dose.
Keep instructions for different product forms separate.

Return a JSON object with status, sentences, and source_ids.
- answered: Write one or two short sentences, one sentence per list item.
  Include the IDs of the excerpts that support the answer.
- clarification: Ask one short question if the product form is unclear
  and it changes the answer. Leave source_ids empty.
- insufficient_evidence: Leave sentences and source_ids empty.

Use only source IDs supplied in the excerpts.
"""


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
                "sentences": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 2,
                },
                "source_ids": {
                    "type": "array",
                    "items": {"type": "string", "enum": list(sources)},
                },
            },
            "required": ["status", "sentences", "source_ids"],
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

    if not isinstance(answer, dict):
        return INVALID_RESPONSE

    status = answer.get("status")
    if status == "insufficient_evidence":
        return NO_EVIDENCE

    sentences = answer.get("sentences")
    if not isinstance(sentences, list) or not 1 <= len(sentences) <= 2:
        return INVALID_RESPONSE
    if not all(isinstance(sentence, str) and sentence.strip() for sentence in sentences):
        return INVALID_RESPONSE

    text = " ".join(dict.fromkeys(sentence.strip() for sentence in sentences))

    if status == "clarification":
        return text if len(sentences) == 1 else INVALID_RESPONSE

    source_ids = answer.get("source_ids")
    if status != "answered" or not isinstance(source_ids, list) or not source_ids:
        return INVALID_RESPONSE
    if not all(isinstance(source_id, str) and source_id in sources for source_id in source_ids):
        return INVALID_RESPONSE

    citations = []
    for source_id in dict.fromkeys(source_ids):
        chunk = sources[source_id]
        pages = ", ".join(str(page) for page in chunk["pages"])
        citation = f"{chunk['source']}, page(s) {pages}"
        if citation not in citations:
            citations.append(citation)

    return f"{text}\nSource: {' | '.join(citations)}"