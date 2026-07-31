import time

import streamlit as st

from ingestion import extract_text, chunk_text
from embeddings import embed_documents, embed_query
from vector_store import upsert_document, delete_document, list_active_documents, query as vector_query
from llm import generate_answer
from evaluator import evaluate
from errors import ServiceError
from config import TOP_K

st.set_page_config(page_title="RAG Assistant", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "eval_logs" not in st.session_state:
    st.session_state.eval_logs = []


# ---------------------------------------------------------------------------
# Sidebar: Data Source Manager
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Knowledge Base")

    uploaded_files = st.file_uploader(
        "Add documents",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        for f in uploaded_files:
            if st.button(f"Index '{f.name}'", key=f"index_{f.name}"):
                with st.spinner(f"Processing {f.name}..."):
                    try:
                        text = extract_text(f.getvalue(), f.name)
                        chunks = chunk_text(text)
                        if not chunks:
                            st.warning(f"No extractable text found in {f.name}.")
                        else:
                            vectors = embed_documents(chunks)
                            upsert_document(f.name, chunks, vectors)
                            st.success(f"Indexed {f.name} ({len(chunks)} chunks).")
                    except ServiceError as e:
                        st.error(f"{e.service} error: {e.friendly_message}")
                    except Exception as e:
                        st.error(f"Unexpected error while indexing {f.name}: {e}")

    st.divider()
    st.subheader("Active Documents")

    try:
        active_docs = list_active_documents()
    except ServiceError as e:
        active_docs = {}
        st.error(f"Could not reach the vector store ({e.service}): {e.friendly_message}")
    except Exception as e:
        active_docs = {}
        st.error(f"Unexpected error reading the vector store: {e}")

    if not active_docs:
        st.caption("No documents indexed yet.")
    else:
        for filename, chunk_count in active_docs.items():
            col1, col2 = st.columns([3, 1])
            with col1:
                st.write(f"{filename}")
                st.caption(f"{chunk_count} chunks")
            with col2:
                if st.button("Delete", key=f"delete_{filename}"):
                    try:
                        delete_document(filename)
                        st.rerun()
                    except ServiceError as e:
                        st.error(f"{e.service} error: {e.friendly_message}")
                    except Exception as e:
                        st.error(f"Unexpected error deleting {filename}: {e}")


# ---------------------------------------------------------------------------
# Main area: tabs for Chat and Performance Dashboard
# ---------------------------------------------------------------------------
chat_tab, dashboard_tab = st.tabs(["Chat", "Performance Dashboard"])

with chat_tab:
    st.title("RAG Assistant")
    st.caption("Ask questions about the documents in your knowledge base.")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    user_query = st.chat_input("Ask a question about your documents")

    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.write(user_query)

        with st.chat_message("assistant"):
            try:
                has_docs = bool(list_active_documents())
            except ServiceError as e:
                st.error(f"Could not reach the vector store ({e.service}): {e.friendly_message}")
                has_docs = None  # unknown - don't proceed either way
            except Exception as e:
                st.error(f"Unexpected error reading the vector store: {e}")
                has_docs = None

            if has_docs is None:
                st.session_state.messages.append(
                    {"role": "assistant", "content": "(Could not answer - the vector store was unreachable.)"}
                )
            elif not has_docs:
                answer = "There are no documents in the knowledge base yet. Please add one from the sidebar first."
                st.write(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            else:
                try:
                    with st.spinner("Thinking..."):
                        t0 = time.perf_counter()
                        query_vector = embed_query(user_query)
                        t1 = time.perf_counter()

                        matches = vector_query(query_vector, top_k=TOP_K)
                        t2 = time.perf_counter()

                        context_chunks = [m["metadata"]["text"] for m in matches]
                        answer = generate_answer(user_query, context_chunks)
                        t3 = time.perf_counter()

                        st.write(answer)

                        with st.expander("Sources"):
                            if not matches:
                                st.caption("No relevant chunks were retrieved.")
                            for m in matches:
                                meta = m["metadata"]
                                st.caption(f"{meta['filename']} (chunk {meta['chunk_index']}, score {m['score']:.3f})")
                                st.text(meta["text"][:400] + ("..." if len(meta["text"]) > 400 else ""))

                        # Evaluate in the background of this turn; failures here
                        # should never block the answer from being shown.
                        eval_result = {"faithfulness_score": None, "relevance_score": None, "reasoning": "not evaluated"}
                        try:
                            eval_result = evaluate(user_query, context_chunks, answer)
                        except ServiceError as e:
                            eval_result["reasoning"] = f"Evaluation skipped - {e.service} error: {e.friendly_message}"
                        except Exception as e:
                            eval_result["reasoning"] = f"Evaluation skipped - unexpected error: {e}"

                        st.session_state.eval_logs.append(
                            {
                                "query": user_query,
                                "num_chunks_retrieved": len(matches),
                                "top_score": matches[0]["score"] if matches else None,
                                "embed_latency_s": round(t1 - t0, 3),
                                "retrieve_latency_s": round(t2 - t1, 3),
                                "generate_latency_s": round(t3 - t2, 3),
                                "total_latency_s": round(t3 - t0, 3),
                                "faithfulness_score": eval_result.get("faithfulness_score"),
                                "relevance_score": eval_result.get("relevance_score"),
                                "judge_reasoning": eval_result.get("reasoning"),
                            }
                        )

                    st.session_state.messages.append({"role": "assistant", "content": answer})

                except ServiceError as e:
                    st.error(f"{e.service} error: {e.friendly_message}")
                    st.session_state.messages.append(
                        {"role": "assistant", "content": f"(Could not answer - {e.service} error: {e.friendly_message})"}
                    )
                except Exception as e:
                    st.error(f"Unexpected error while answering: {e}")
                    st.session_state.messages.append(
                        {"role": "assistant", "content": f"(Could not answer due to an unexpected error: {e})"}
                    )


with dashboard_tab:
    st.title("Performance Dashboard")
    st.caption("Metrics for this session only. Resets when the tab is closed.")

    logs = st.session_state.eval_logs

    if not logs:
        st.caption("No queries yet in this session.")
    else:
        avg_total = sum(l["total_latency_s"] for l in logs) / len(logs)
        avg_faith = [l["faithfulness_score"] for l in logs if l["faithfulness_score"] is not None]
        avg_rel = [l["relevance_score"] for l in logs if l["relevance_score"] is not None]

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Queries this session", len(logs))
        col2.metric("Avg. total latency (s)", f"{avg_total:.2f}")
        col3.metric("Avg. faithfulness (1-5)", f"{sum(avg_faith)/len(avg_faith):.1f}" if avg_faith else "n/a")
        col4.metric("Avg. relevance (1-5)", f"{sum(avg_rel)/len(avg_rel):.1f}" if avg_rel else "n/a")

        st.divider()
        st.subheader("Query log")
        st.dataframe(logs, use_container_width=True)
