# RAG Assistant (Pinecone + Jina Embeddings + Groq + Gemini judge)

A fully API-based Retrieval-Augmented Generation app with dynamic document
management and a built-in evaluation dashboard. No local database, no
local embedding model - safe to deploy on Streamlit Community Cloud, Render,
Railway, or similar platforms with an ephemeral filesystem.

## Stack

| Layer | Service |
|---|---|
| Vector store | Pinecone (serverless) |
| Embeddings | Jina AI (`jina-embeddings-v3`, Matryoshka-truncatable dimensions) |
| Answer generation | Groq |
| Evaluation judge | Google Gemini |
| UI | Streamlit (session-only chat history, no local persistence) |

## Project structure

```
rag_app/
  app.py               Streamlit UI - upload/manage docs, chat, dashboard
  config.py            Loads .env / st.secrets into settings
  ingestion.py         Extract text (PDF/DOCX/TXT) + chunk with overlap
  embeddings.py        Jina AI embeddings client
  vector_store.py      Pinecone wrapper (namespace-per-document)
  llm.py               Groq answer generation
  evaluator.py         Gemini-based judge (faithfulness/relevance scoring)
  errors.py            Shared ServiceError type + exception classifiers
  requirements.txt
```

## How data flows

1. A file is uploaded and indexed from the sidebar. Text is extracted,
   split into overlapping word-based chunks, embedded via Jina, and
   upserted into its own Pinecone namespace (one namespace per document).
2. On each chat query: the query is embedded, Pinecone is searched across
   every active document namespace, the top-k chunks are merged by score,
   and Groq generates an answer grounded in those chunks.
3. Gemini scores the answer's faithfulness and relevance against the
   retrieved context in a single judge call, and latency for each pipeline
   stage is recorded. Everything is shown in the Performance Dashboard tab
   for the current session.
4. Deleting a document from the sidebar removes its entire Pinecone
   namespace - no stale chunks remain.

### Note on the evaluator

`evaluator.py` is a lightweight, single-call LLM-as-judge, not the actual
RAGAS library. It borrows RAGAS's *metric definitions* (faithfulness =
groundedness in context, relevance = does the answer address the
question) but scores both directly via one Gemini prompt asking for a 1-5
rating and short reasoning - it does not do RAGAS's claim-decomposition or
question-regeneration/embedding-similarity computation. This keeps cost
and latency down (one extra LLM call per query) at the expense of the more
rigorous, ratio-based scoring the real library provides.

## Setup

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Get API keys:
   - Pinecone: https://app.pinecone.io
   - Jina AI: https://jina.ai (new keys include free tokens for non-commercial use)
   - Groq: https://console.groq.com
   - Gemini: https://aistudio.google.com (free tier covers Flash models)

3. Copy the secrets template and fill in your keys, **or** use a `.env`
   file - both work locally (`config.py` loads `.env` automatically via
   `python-dotenv`, then falls back to `st.secrets`):
   ```
   cp .streamlit/secrets.toml.example .streamlit/secrets.toml
   ```
   Edit with real values. Never commit this file or a real `.env` file.

4. Run locally:
   ```
   streamlit run app.py
   ```

## Deploying

On Streamlit Community Cloud (or similar), **`.env` files are not
uploaded** - only files tracked by your deployment (e.g. via git) go live,
and secrets should never be committed. Instead, paste your key/value pairs
into the platform's Secrets manager for the app (Streamlit Cloud: App
settings -> Secrets, in TOML format matching `secrets.toml.example`).

Pinecone is the only durable store the app uses, so **the knowledge base
persists across redeploys and is shared between local runs and deployed
runs whenever they point at the same `PINECONE_API_KEY` +
`PINECONE_INDEX_NAME`.** If you see documents from local testing showing
up in production (or vice versa), that's expected - it's the same
Pinecone index. Either:
- delete the unwanted documents from the sidebar's Active Documents list, or
- use separate index names per environment, e.g.
  `PINECONE_INDEX_NAME=rag-knowledge-base-dev` locally and
  `rag-knowledge-base-prod` in your deployment secrets. No code change
  needed - `get_index()` auto-creates whichever index name is configured.

## Error handling

Every external API call (Jina, Pinecone, Groq, Gemini) is wrapped and
classified in `errors.py` into a single `ServiceError` type with a clear,
user-facing message, covering:
- no internet / can't reach the service
- invalid or missing API key
- no credits / quota exhausted
- rate limited
- the service is down
- unexpected/unclassified errors

`app.py` catches `ServiceError` (and falls back to a generic `Exception`
catch) at every action - uploading, deleting, and chatting - so a failure
in any one service shows a clear inline message instead of crashing the
app. Evaluation failures specifically never block the answer from
displaying; they're just logged as "not evaluated" with the reason.

### Troubleshooting: Gemini "client error (code 404)"

This means the model name in `GEMINI_MODEL` isn't available for your API
key (different from a 401/403 auth error or 429 quota error, which are
reported separately). Newer model names (e.g. `gemini-3.6-flash`) aren't
always enabled for every key yet. Fix: set a more broadly available model
in your secrets/`.env`, e.g.:
```
GEMINI_MODEL=gemini-2.5-flash-lite
```
To see exactly which models your key can access, run once locally:
```python
from google import genai
client = genai.Client(api_key="YOUR_GEMINI_API_KEY")
for m in client.models.list():
    print(m.name, "-", getattr(m, "supported_actions", None))
```

## Data privacy note

This architecture sends document content to multiple third-party APIs in
plaintext as part of normal operation - there is no local inference
anywhere, by design (matches the "no local DB/embedders" deployment
constraint). Concretely, per query:

| Service | What it sees |
|---|---|
| Jina AI | Raw chunk text (to compute embeddings) |
| Pinecone | Raw chunk text stored in vector metadata, plus embeddings |
| Groq | Raw chunk text (as generation context) |
| Gemini | Raw chunk text again, plus the question and generated answer (as judge input) |

If you're indexing sensitive or confidential documents, treat them as
visible to all four vendors' infrastructure, and check each vendor's
data-retention/training-use policy before uploading anything sensitive.

## Notes on the "compare dimensions" experiment

`EMBEDDING_DIMENSIONS` in `config.py` (or the `EMBEDDING_DIMENSIONS`
secret) controls the Jina Matryoshka output size (32-1024 for v3). To
compare retrieval quality at different dimensions, create a separate
Pinecone index per dimension you want to test (e.g.
`rag-knowledge-base-256`, `rag-knowledge-base-1024`), point
`PINECONE_INDEX_NAME` + `EMBEDDING_DIMENSIONS` at each in turn, re-index
the same documents, and compare the Performance Dashboard's latency and
judge scores across runs.

## Notes on chunking

Chunking is word-based with a small overlap (default: 300-word chunks,
30-word / ~10% overlap) - see `ingestion.chunk_text`. This keeps
embedding cost low while preserving enough context continuity across
chunk boundaries. Both values are configurable via `config.py` or secrets.
