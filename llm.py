from typing import List

import groq
from groq import Groq

from config import GROQ_API_KEY, GROQ_MODEL
from errors import ServiceError, classify_groq_exception

_client = None

SYSTEM_PROMPT = """You are a careful assistant that answers questions using ONLY the
provided context excerpts from the user's uploaded documents.

Rules:
- Base your answer strictly on the given context. If the context does not
  contain enough information to answer, say so plainly instead of guessing.
- Do not use emoji or emoticons anywhere in your response, under any
  circumstances.
- Be concise and directly address the question.
- If it is useful, briefly note which part of the context supports your
  answer, without inventing sources that were not provided.
"""


def _get_client() -> Groq:
    global _client
    if _client is None:
        if not GROQ_API_KEY:
            raise ServiceError("Groq", "No API key configured. Add GROQ_API_KEY to your secrets or .env file.")
        try:
            _client = Groq(api_key=GROQ_API_KEY)
        except groq.GroqError as e:
            raise classify_groq_exception(e) from e
    return _client


def generate_answer(query: str, context_chunks: List[str]) -> str:
    context_block = "\n\n---\n\n".join(context_chunks) if context_chunks else "(no relevant context found)"

    user_prompt = f"""Context excerpts:
{context_block}

Question: {query}

Answer the question using only the context above."""

    client = _get_client()
    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
    except groq.GroqError as e:
        raise classify_groq_exception(e) from e
    except (ConnectionError, TimeoutError) as e:
        raise classify_groq_exception(e) from e

    return response.choices[0].message.content.strip()
