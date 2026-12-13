"""Streamlit application for Chat With Your Documents (RAG, Embeddings & Vector DB).

Author: Sai Siddharth N
"""

from pathlib import Path
import streamlit as st

from config import Config
from src.document_loader import DocumentLoadError, load_document, load_document_from_path
from src.embeddings import EmbeddingModel
from src.rag_pipeline import RAGPipeline
from src.retriever import RetrievedChunk, Retriever
from src.text_chunker import chunk_text
from src.utils import format_file_size
from src.vector_store import VectorStore


st.set_page_config(
    page_title="Chat With Your Documents | CodoMax RAG",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .metric-card {
        background: linear-gradient(135deg, #f8fafc 0%, #eef2ff 100%);
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.5rem;
    }
    .metric-label { font-size: 0.78rem; color: #475569; font-weight: 600; text-transform: uppercase; }
    .metric-value { font-size: 1.35rem; color: #1e293b; font-weight: 700; margin-top: 0.15rem; }
    .source-badge {
        display: inline-block;
        background-color: #e0e7ff;
        color: #3730a3;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.35rem;
        margin-bottom: 0.25rem;
    }
    .chunk-box {
        background-color: #f8fafc;
        border-left: 3px solid #6366f1;
        padding: 0.65rem 0.9rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 0.6rem;
        font-size: 0.9rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedding_model() -> EmbeddingModel:
    """Initialize and cache the SentenceTransformer embedding model."""
    return EmbeddingModel(model_name=Config.EMBEDDING_MODEL_NAME)


@st.cache_resource
def get_vector_store() -> VectorStore:
    """Initialize and cache the persistent ChromaDB vector store."""
    return VectorStore(
        persist_dir=Config.CHROMA_PERSIST_DIR,
        collection_name=Config.CHROMA_COLLECTION_NAME,
    )


def init_session_state() -> None:
    """Initialize Streamlit session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "upload_status" not in st.session_state:
        st.session_state.upload_status = []


def index_loaded_document(
    loaded_doc,
    embedding_model: EmbeddingModel,
    vector_store: VectorStore,
    chunk_size: int,
    chunk_overlap: int,
    replace_existing: bool,
) -> tuple[bool, str]:
    """Chunk, embed, and store a LoadedDocument into ChromaDB."""
    if vector_store.has_document(
        file_hash=loaded_doc.file_hash, filename=loaded_doc.filename
    ) and not replace_existing:
        return (
            False,
            f"Skipped '{loaded_doc.filename}': already indexed. Enable 'Replace duplicate documents' to re-index.",
        )

    extra_meta = {
        "file_type": loaded_doc.file_type,
        "page_count": loaded_doc.page_count if loaded_doc.page_count is not None else 0,
        "word_count": loaded_doc.word_count,
    }
    chunks = chunk_text(
        text=loaded_doc.content,
        filename=loaded_doc.filename,
        file_hash=loaded_doc.file_hash,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        extra_metadata=extra_meta,
    )
    if not chunks:
        return False, f"No chunks could be generated from '{loaded_doc.filename}'."

    embeddings = embedding_model.embed_texts([c.text for c in chunks])
    added = vector_store.add_document_chunks(
        chunks=chunks,
        embeddings=embeddings,
        replace_existing=replace_existing,
    )
    pages_info = f", {loaded_doc.page_count} pages" if loaded_doc.page_count else ""
    return (
        True,
        f"Indexed '{loaded_doc.filename}' ({added} chunks, {loaded_doc.word_count} words{pages_info}, {format_file_size(loaded_doc.size_bytes)}).",
    )


def render_retrieved_context(chunks: list[RetrievedChunk]) -> None:
    """Render retrieved chunks and similarity metadata inside an expander."""
    if not chunks:
        return
    with st.expander(f"Retrieved Context & Sources ({len(chunks)} chunks)", expanded=False):
        for idx, chunk in enumerate(chunks, start=1):
            st.markdown(
                f"<div class='chunk-box'>"
                f"<strong>#{idx} &bull; {chunk.source}</strong> (Chunk {chunk.chunk_index}) "
                f"&mdash; Similarity: <code>{chunk.similarity_score:.3f}</code><br><br>"
                f"{chunk.text}"
                f"</div>",
                unsafe_allow_html=True,
            )


def main() -> None:
    init_session_state()
    embedding_model = get_embedding_model()
    vector_store = get_vector_store()

    # Sidebar Navigation & Controls
    with st.sidebar:
        st.title("📚 Document RAG")
        st.caption(f"CodoMax Module 04 • {Config.AUTHOR}")

        if Config.GEMINI_API_KEY:
            st.success(f"Gemini Ready (`{Config.GEMINI_MODEL}`)", icon="✅")
        else:
            st.warning("`GEMINI_API_KEY` not set in `.env`. Retrieval works; LLM generation disabled.", icon="⚠️")

        st.divider()
        st.subheader("1. Upload Documents")
        uploaded_files = st.file_uploader(
            "Upload PDF or TXT files",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            help="Supported formats: .pdf and .txt (max 25 MB each).",
        )
        replace_existing = st.checkbox(
            "Replace duplicate documents",
            value=False,
            help="If checked, re-uploading an existing document replaces its indexed chunks.",
        )

        col_proc, col_sample = st.columns(2)
        with col_proc:
            process_clicked = st.button(
                "Process & Index",
                type="primary",
                use_container_width=True,
                disabled=not uploaded_files,
            )
        with col_sample:
            load_samples_clicked = st.button(
                "Load Samples",
                use_container_width=True,
                help="Index sample_document.txt and sample_faq.txt from data/.",
            )

        st.divider()
        st.subheader("2. Chunking & Retrieval")
        chunk_size = st.slider("Chunk Size (chars)", min_value=150, max_value=1500, value=Config.DEFAULT_CHUNK_SIZE, step=50)
        max_overlap = max(0, chunk_size - 50)
        chunk_overlap = st.slider(
            "Chunk Overlap (chars)",
            min_value=0,
            max_value=min(400, max_overlap),
            value=min(Config.DEFAULT_CHUNK_OVERLAP, max_overlap),
            step=25,
        )
        top_k = st.slider("Top-K Chunks", min_value=1, max_value=10, value=Config.DEFAULT_TOP_K)
        min_similarity = st.slider(
            "Minimum Similarity",
            min_value=0.0,
            max_value=0.9,
            value=0.15,
            step=0.05,
        )

        # Handle uploads
        if process_clicked and uploaded_files:
            st.session_state.upload_status = []
            with st.status("Processing uploaded documents...", expanded=True) as status:
                for uf in uploaded_files:
                    try:
                        loaded = load_document(uf.getvalue(), uf.name)
                        ok, msg = index_loaded_document(
                            loaded,
                            embedding_model,
                            vector_store,
                            chunk_size,
                            chunk_overlap,
                            replace_existing,
                        )
                        st.session_state.upload_status.append((ok, msg))
                        st.write(msg)
                    except DocumentLoadError as exc:
                        err_msg = f"Error in '{uf.name}': {exc}"
                        st.session_state.upload_status.append((False, err_msg))
                        st.error(err_msg)
                status.update(label="Document processing complete", state="complete")

        # Handle sample loading
        if load_samples_clicked:
            sample_paths = [
                Config.DATA_DIR / "sample_document.txt",
                Config.DATA_DIR / "sample_faq.txt",
            ]
            with st.status("Indexing sample datasets...", expanded=True) as status:
                for path in sample_paths:
                    if not Path(path).exists():
                        st.error(f"Sample file not found: {path.name}")
                        continue
                    try:
                        loaded = load_document_from_path(path)
                        ok, msg = index_loaded_document(
                            loaded,
                            embedding_model,
                            vector_store,
                            chunk_size,
                            chunk_overlap,
                            replace_existing=True,
                        )
                        st.write(msg)
                    except Exception as exc:
                        st.error(f"Failed to load {path.name}: {exc}")
                status.update(label="Sample datasets ready", state="complete")

        st.divider()
        st.subheader("3. Indexed Documents")
        indexed_docs = vector_store.list_indexed_documents()
        if not indexed_docs:
            st.info("No documents indexed yet. Upload files or click 'Load Samples'.")
        else:
            for doc in indexed_docs:
                c1, c2 = st.columns([4, 1])
                with c1:
                    st.markdown(f"**{doc['filename']}**")
                    st.caption(f"{doc['file_type'].upper()} • {doc['chunk_count']} chunks")
                with c2:
                    if st.button("🗑️", key=f"del_{doc['filename']}", help=f"Delete {doc['filename']}"):
                        deleted = vector_store.delete_document(filename=doc["filename"])
                        st.toast(f"Deleted {deleted} chunks from {doc['filename']}")
                        st.rerun()

            if st.button("Clear All Documents", use_container_width=True):
                vector_store.clear_all()
                st.toast("Cleared all indexed documents.")
                st.rerun()

    # Main Dashboard Area
    header_col, action_col = st.columns([4, 1])
    with header_col:
        st.title(Config.APP_TITLE)
        st.caption(Config.APP_SUBTITLE)
    with action_col:
        st.write("")
        if st.button("Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    indexed_docs = vector_store.list_indexed_documents()
    total_chunks = vector_store.count_chunks()

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            f"<div class='metric-card'><div class='metric-label'>Indexed Docs</div>"
            f"<div class='metric-value'>{len(indexed_docs)}</div></div>",
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"<div class='metric-card'><div class='metric-label'>Vector Chunks</div>"
            f"<div class='metric-value'>{total_chunks}</div></div>",
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f"<div class='metric-card'><div class='metric-label'>Embeddings</div>"
            f"<div class='metric-value'>{Config.EMBEDDING_MODEL_NAME}</div></div>",
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            f"<div class='metric-card'><div class='metric-label'>LLM Model</div>"
            f"<div class='metric-value'>{Config.GEMINI_MODEL}</div></div>",
            unsafe_allow_html=True,
        )

    # Optional document filter
    doc_names = ["All Documents"] + [d["filename"] for d in indexed_docs]
    selected_filter = st.selectbox(
        "Filter retrieval by document (optional)",
        options=doc_names,
        index=0,
    )
    filename_filter = None if selected_filter == "All Documents" else selected_filter

    # Render chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("sources"):
                    badges = "".join(
                        f"<span class='source-badge'>📄 {src}</span>" for src in msg["sources"]
                    )
                    st.markdown(badges, unsafe_allow_html=True)
                if msg.get("chunks"):
                    render_retrieved_context(msg["chunks"])

    # Chat input
    user_query = st.chat_input("Ask a question about your uploaded documents...")
    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            if vector_store.count_chunks() == 0:
                reply = "No documents are currently indexed. Please upload a PDF/TXT file or click **Load Samples** in the sidebar."
                st.warning(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
            else:
                with st.spinner("Searching vector store and generating grounded answer..."):
                    retriever = Retriever(embedding_model=embedding_model, vector_store=vector_store)
                    pipeline = RAGPipeline(retriever=retriever)
                    result = pipeline.answer_question(
                        question=user_query,
                        top_k=top_k,
                        min_similarity=min_similarity,
                        filename_filter=filename_filter,
                    )

                if result.error:
                    st.error(result.answer)
                else:
                    st.markdown(result.answer)

                if result.sources:
                    badges = "".join(
                        f"<span class='source-badge'>📄 {src}</span>" for src in result.sources
                    )
                    st.markdown(badges, unsafe_allow_html=True)

                render_retrieved_context(result.retrieved_chunks)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": result.answer,
                        "sources": result.sources,
                        "chunks": result.retrieved_chunks,
                    }
                )


if __name__ == "__main__":
    main()
