"""
RAG PDF Q&A — Streamlit Application
=====================================
A beautiful, portfolio-ready PDF chatbot powered by RAG.

Run with:
    streamlit run app.py
"""

import os
import time
import tempfile

import streamlit as st
from rag_engine import RAGEngine

# ─────────────────────────────────────────────────────────────────────────────
# Page Config  (must be FIRST Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG PDF Q&A | AI Document Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS — Dark Theme + Premium Look
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Google Font ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* ── Base ── */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: #0d1117;
        color: #e6edf3;
    }

    /* ── Hide default Streamlit elements ── */
    #MainMenu, footer, header { visibility: hidden; }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: #161b22;
        border-right: 1px solid #30363d;
    }

    [data-testid="stSidebar"] .stMarkdown h1 {
        background: linear-gradient(135deg, #58a6ff, #bc8cff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 1.5rem;
        font-weight: 700;
        margin-bottom: 0;
    }

    /* ── File uploader ── */
    [data-testid="stFileUploader"] {
        background: #1c2128;
        border: 1px dashed #30363d;
        border-radius: 12px;
        padding: 8px;
        transition: border-color 0.3s;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: #58a6ff;
    }

    /* ── Buttons ── */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #1f6feb, #8957e5);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 600;
        font-family: 'Inter', sans-serif;
        transition: opacity 0.2s, transform 0.1s;
    }
    .stButton > button:hover {
        opacity: 0.88;
        transform: translateY(-1px);
    }

    /* ── Chat messages ── */
    [data-testid="stChatMessage"] {
        background: #161b22;
        border: 1px solid #21262d;
        border-radius: 12px;
        margin-bottom: 0.75rem;
        padding: 0.25rem;
    }

    /* ── Chat input ── */
    [data-testid="stChatInput"] textarea {
        background: #1c2128 !important;
        border: 1px solid #30363d !important;
        border-radius: 10px !important;
        color: #e6edf3 !important;
        font-family: 'Inter', sans-serif !important;
    }
    [data-testid="stChatInput"] textarea:focus {
        border-color: #58a6ff !important;
        box-shadow: 0 0 0 3px rgba(88, 166, 255, 0.15) !important;
    }

    /* ── Expanders (sources) ── */
    [data-testid="stExpander"] {
        background: #1c2128;
        border: 1px solid #21262d;
        border-radius: 10px;
        margin-bottom: 0.5rem;
    }

    /* ── Metric cards ── */
    [data-testid="stMetric"] {
        background: #1c2128;
        border: 1px solid #21262d;
        border-radius: 10px;
        padding: 0.75rem 1rem;
    }
    [data-testid="stMetricValue"] { color: #58a6ff; font-weight: 700; }
    [data-testid="stMetricLabel"] { color: #8b949e; }

    /* ── Info / Success / Warning boxes ── */
    .stAlert {
        border-radius: 10px;
        border: 1px solid #30363d;
    }

    /* ── Spinner ── */
    .stSpinner > div { border-top-color: #58a6ff !important; }

    /* ── Divider ── */
    hr { border-color: #21262d; }

    /* ── Hero header ── */
    .hero-header {
        text-align: center;
        padding: 2rem 1rem 1rem;
    }
    .hero-title {
        font-size: 2.4rem;
        font-weight: 700;
        background: linear-gradient(135deg, #58a6ff 0%, #bc8cff 50%, #ff7b72 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.25rem;
    }
    .hero-subtitle {
        color: #8b949e;
        font-size: 1rem;
        font-weight: 400;
    }

    /* ── Badge ── */
    .badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }
    .badge-blue  { background: #1f6feb22; color: #58a6ff; border: 1px solid #1f6feb55; }
    .badge-green { background: #2ea04326; color: #3fb950; border: 1px solid #2ea04355; }

    /* ── Source card ── */
    .source-text {
        font-size: 0.82rem;
        color: #8b949e;
        line-height: 1.6;
        white-space: pre-wrap;
        word-break: break-word;
    }

    /* ── Empty state ── */
    .empty-state {
        text-align: center;
        padding: 4rem 2rem;
        color: #484f58;
    }
    .empty-icon { font-size: 3.5rem; margin-bottom: 1rem; }
    .empty-title { font-size: 1.2rem; font-weight: 600; color: #6e7681; }
    .empty-desc  { font-size: 0.9rem; color: #484f58; margin-top: 0.5rem; }

    /* ── Pipeline diagram ── */
    .pipeline {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 6px;
        flex-wrap: wrap;
        margin: 0.5rem 0;
    }
    .pipe-step {
        background: #1c2128;
        border: 1px solid #30363d;
        border-radius: 6px;
        padding: 4px 10px;
        font-size: 0.72rem;
        color: #8b949e;
    }
    .pipe-arrow { color: #30363d; font-size: 0.8rem; }

    /* ── Answer timing badge ── */
    .timing {
        display: inline-block;
        font-size: 0.72rem;
        color: #3fb950;
        background: #2ea04318;
        border: 1px solid #2ea04333;
        border-radius: 20px;
        padding: 1px 8px;
        margin-top: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────────
# Session State Initialisation
# ─────────────────────────────────────────────────────────────────────────────
def init_session():
    if "engine" not in st.session_state:
        with st.spinner("Loading AI models..."):
            try:
                st.session_state.engine = RAGEngine()
                st.session_state.engine_ready = True
            except EnvironmentError as e:
                st.session_state.engine = None
                st.session_state.engine_ready = False
                st.session_state.engine_error = str(e)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "pdf_name" not in st.session_state:
        st.session_state.pdf_name = None

    if "last_sources" not in st.session_state:
        st.session_state.last_sources = []

    if "processing" not in st.session_state:
        st.session_state.processing = False


init_session()

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("# 🧠 RAG PDF Q&A")
    st.markdown(
        '<div class="pipeline">'
        '<span class="pipe-step">PDF</span>'
        '<span class="pipe-arrow">→</span>'
        '<span class="pipe-step">Chunks</span>'
        '<span class="pipe-arrow">→</span>'
        '<span class="pipe-step">Embeddings</span>'
        '<span class="pipe-arrow">→</span>'
        '<span class="pipe-step">FAISS</span>'
        '<span class="pipe-arrow">→</span>'
        '<span class="pipe-step">LLM</span>'
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    # ── API Key Check ─────────────────────────────────────────────────────
    if not st.session_state.get("engine_ready", False):
        st.error("⚠️ GROQ_API_KEY missing")
        st.markdown(
            "1. Go to [console.groq.com](https://console.groq.com)\n"
            "2. Create a free account\n"
            "3. Generate an API key\n"
            "4. Add to `.env` file:\n"
            "```\nGROQ_API_KEY=your_key_here\n```\n"
            "5. Restart the app"
        )
        st.stop()

    # ── Document Upload ───────────────────────────────────────────────────
    st.subheader("📄 Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or multiple PDFs to chat across all of them.",
    )

    if uploaded_files:
        # Check if the list of uploaded files has changed
        current_names = sorted([f.name for f in uploaded_files])
        saved_names = sorted(st.session_state.pdf_name) if isinstance(st.session_state.pdf_name, list) else []
        is_new = current_names != saved_names
        
        if is_new:
            st.session_state.processing = True
            with st.spinner(f"Processing {len(uploaded_files)} documents..."):
                tmp_paths = []
                doc_names = []
                for uploaded_file in uploaded_files:
                    suffix = ".pdf"
                    # Using delete=False because we need to pass paths to the loader
                    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                    tmp.write(uploaded_file.getvalue())
                    tmp.close()
                    tmp_paths.append(tmp.name)
                    doc_names.append(uploaded_file.name)

                try:
                    stats = st.session_state.engine.process_pdfs(tmp_paths, doc_names)
                    st.session_state.engine.doc_name = ", ".join(doc_names)
                    st.session_state.pdf_name = current_names
                    st.session_state.chat_history = []   # fresh chat for new docs
                    st.session_state.last_sources = []
                    st.success(f"✅ Ready!")
                except Exception as e:
                    st.error(f"Failed to process PDFs: {e}")
                    stats = None
                finally:
                    for p in tmp_paths:
                        os.unlink(p)
                    st.session_state.processing = False

    # ── Document Stats ────────────────────────────────────────────────────
    if st.session_state.engine and st.session_state.engine.is_ready():
        s = st.session_state.engine.stats()
        st.markdown(f"📌 **{s['doc']}**")
        col_a, col_b = st.columns(2)
        col_a.metric("Pages", s["pages"])
        col_b.metric("Chunks", s["chunks"])
        st.markdown("---")

        if st.button("🗑️ Clear Chat"):
            st.session_state.chat_history = []
            st.session_state.last_sources = []
            st.rerun()

        if st.button("📂 Load New Document"):
            st.session_state.engine.reset()
            st.session_state.pdf_name = None
            st.session_state.chat_history = []
            st.session_state.last_sources = []
            st.rerun()

    st.markdown("---")

    # ── Tech Stack Badge ──────────────────────────────────────────────────
    st.markdown(
        """
        <div style="font-size:0.75rem; color:#484f58; line-height:2;">
        <b style="color:#6e7681">Tech Stack</b><br>
        🔗 LangChain &nbsp;·&nbsp; 🗄️ FAISS<br>
        🤗 HuggingFace &nbsp;·&nbsp; ⚡ Groq<br>
        🦙 Llama 3.1 8B
        </div>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# MAIN CONTENT
# ─────────────────────────────────────────────────────────────────────────────
main_col, source_col = st.columns([3, 1], gap="large")

with main_col:
    # ── Hero Header ───────────────────────────────────────────────────────
    st.markdown(
        """
        <div class="hero-header">
            <div class="hero-title">🧠 RAG PDF Q&A</div>
            <div class="hero-subtitle">
                Ask anything about your document — powered by AI & semantic search
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Empty State ───────────────────────────────────────────────────────
    if not (st.session_state.engine and st.session_state.engine.is_ready()):
        st.markdown(
            """
            <div class="empty-state">
                <div class="empty-icon">📄</div>
                <div class="empty-title">No documents loaded</div>
                <div class="empty-desc">
                    Upload one or more PDFs in the sidebar to start asking questions.<br>
                    Try a research paper, textbook, or any document.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        # ── Chat History ──────────────────────────────────────────────────
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"], avatar="👤" if msg["role"] == "user" else "🧠"):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and "time" in msg:
                    st.markdown(
                        f'<span class="timing">⚡ {msg["time"]:.2f}s</span>',
                        unsafe_allow_html=True,
                    )

        # ── Chat Input ────────────────────────────────────────────────────
        doc_count = len(st.session_state.pdf_name) if isinstance(st.session_state.pdf_name, list) else 1
        placeholder = f"Ask a question across {doc_count} document(s)..."
        if question := st.chat_input(placeholder):
            # Add user message to history
            st.session_state.chat_history.append(
                {"role": "user", "content": question}
            )

            with st.chat_message("user", avatar="👤"):
                st.markdown(question)

            # Generate answer
            with st.chat_message("assistant", avatar="🧠"):
                with st.spinner("Searching document & generating answer..."):
                    t0 = time.time()
                    
                    # Convert chat history to LangChain format [(user, ai), ...]
                    lc_history = []
                    hist = st.session_state.chat_history[:-1] # exclude current question
                    for i in range(0, len(hist), 2):
                        if i + 1 < len(hist):
                            lc_history.append((hist[i]["content"], hist[i+1]["content"]))

                    result = st.session_state.engine.query(question, chat_history=lc_history)
                    elapsed = time.time() - t0

                st.markdown(result["answer"])
                st.markdown(
                    f'<span class="timing">⚡ {elapsed:.2f}s &nbsp;|&nbsp; {len(result["sources"])} sources retrieved</span>',
                    unsafe_allow_html=True,
                )

            # Persist to history
            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "time": elapsed,
                }
            )
            st.session_state.last_sources = result["sources"]
            st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE PANEL (right column)
# ─────────────────────────────────────────────────────────────────────────────
with source_col:
    st.markdown(
        "<br><br>",   # align with chat area below hero header
        unsafe_allow_html=True,
    )
    st.markdown("### 📚 Sources")
    st.caption("Chunks retrieved from your document to answer the last question.")

    sources = st.session_state.last_sources

    if not sources:
        st.markdown(
            '<div style="color:#484f58; font-size:0.85rem; text-align:center; padding:2rem 0;">'
            "Sources will appear here<br>after you ask a question."
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        for i, src in enumerate(sources, 1):
            # Display the source chunk, doc name, page number, and FAISS L2 Distance
            score_str = f"L2 Distance: {src.get('score', 0):.4f}" if 'score' in src else ""
            doc_name = src.get('doc_name', 'Unknown')
            title = f"📄 {doc_name} — Pg {src['page']}  |  {score_str}"
            with st.expander(title):
                st.markdown(
                    f'<div class="source-text">{src["content"]}</div>',
                    unsafe_allow_html=True,
                )
