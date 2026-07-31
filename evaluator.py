"""

Rather than pulling in the full RAGAS dependency stack, this implements the
two metrics that matter most for this project directly against Gemini:

- faithfulness: does the answer stick to the retrieved context, or does it
  hallucinate claims not supported by it?
- answer_relevance: does the answer actually address the question asked?

Both are scored 1-5 by Gemini and returned alongside its short reasoning.
Latency is tracked separately in app.py using simple wall-clock timers
around each pipeline stage (embed / retrieve / generate) - no extra
service needed for that part.
"""

import json
from typing import List

from google import genai
from google.genai import errors as genai_errors

from config import GEMINI_API_KEY, GEMINI_MODEL
from errors import ServiceError, classify_gemini_exception

_client = None


def _get_client() -> "genai.Client":
    global _client
    if _client is None:
        if not GEMINI_API_KEY:
            raise ServiceError("Gemini", "No API key configured. Add GEMINI_API_KEY to your secrets or .env file.")
        try:
            _client = genai.Client(api_key=GEMINI_API_KEY)
        except genai_errors.APIError as e:
            raise classify_gemini_exception(e) from e
    return _client


JUDGE_PROMPT_TEMPLATE = """You are an evaluation judge for a retrieval-augmented
generation (RAG) system. Score the assistant's answer on two dimensions,
using only the information given below.

Question:
{question}

Retrieved context given to the assistant:
{context}

Assistant's answer:
{answer}

Score both dimensions from 1 (very poor) to 5 (excellent):
- faithfulness: does the answer's content stay grounded in the retrieved
  context, without adding unsupported claims?
- relevance: does the answer directly address the question asked?

Respond with ONLY a JSON object, no markdown fences, no extra text, in
exactly this shape:
{{"faithfulness_score": <int 1-5>, "relevance_score": <int 1-5>, "reasoning": "<one short sentence>"}}
"""


def evaluate(question: str, context_chunks: List[str], answer: str) -> dict:
    """Return {faithfulness_score, relevance_score, reasoning} from Gemini."""
    client = _get_client()

    context_block = "\n\n---\n\n".join(context_chunks) if context_chunks else "(no context retrieved)"
    prompt = JUDGE_PROMPT_TEMPLATE.format(question=question, context=context_block, answer=answer)

    try:
        response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
    except genai_errors.APIError as e:
        raise classify_gemini_exception(e) from e
    except (ConnectionError, TimeoutError) as e:
        raise classify_gemini_exception(e) from e

    raw = (response.text or "").strip()
    # Defensively strip markdown code fences if the model adds them anyway.
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()

    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        parsed = {
            "faithfulness_score": None,
            "relevance_score": None,
            "reasoning": f"Could not parse judge response: {raw[:200]}",
        }

    return parsed
