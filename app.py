import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

import streamlit as st
import src.cache as cache
from src.graph import build_graph

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CRAG – Corrective RAG",
    page_icon="🔍",
    layout="wide",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .verdict-correct   { background:#d4edda; color:#155724; border-radius:8px; padding:6px 14px; font-weight:600; display:inline-block; }
    .verdict-ambiguous { background:#fff3cd; color:#856404; border-radius:8px; padding:6px 14px; font-weight:600; display:inline-block; }
    .verdict-incorrect { background:#f8d7da; color:#721c24; border-radius:8px; padding:6px 14px; font-weight:600; display:inline-block; }
    .cache-badge       { background:#cce5ff; color:#004085; border-radius:8px; padding:4px 10px; font-size:0.8rem; display:inline-block; margin-left:8px; }
    .answer-box        { background:#1e1e1e; color:#f0f0f0; border-left:4px solid #0d6efd; border-radius:6px; padding:16px; margin-top:8px; }
    .section-label     { font-size:0.78rem; font-weight:600; color:#6c757d; text-transform:uppercase; letter-spacing:0.05em; margin-bottom:4px; }
</style>
""", unsafe_allow_html=True)

# ── App build (cached so it runs once per session) ─────────────────────────────
@st.cache_resource(show_spinner="Loading CRAG pipeline …")
def get_app():
    return build_graph()

app = get_app()

EMPTY_STATE = {
    "docs": [], "good_docs": [], "verdict": "", "reason": "",
    "strips": [], "kept_strips": [], "refined_context": "",
    "web_query": "", "web_docs": [], "answer": "",
}

# ── Session state ──────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []   # list of {question, result, from_cache}

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ CRAG Settings")
    st.markdown("---")

    st.markdown("### 🗑️ Cache")
    cache_info = "Cache stores answers so repeated questions are instant."
    st.caption(cache_info)
    if st.button("Clear Cache", use_container_width=True):
        cache.clear()
        st.success("Cache cleared!")

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.history = []
        st.rerun()

    st.markdown("---")
    st.markdown("### 🔀 Pipeline Flow")
    st.markdown("""
    1. **Retrieve** — FAISS similarity search  
    2. **Evaluate** — LLM scores each chunk  
    3. **Route** →  
       - ✅ CORRECT → Refine → Generate  
       - ⚠️ AMBIGUOUS → Web Search → Refine → Generate  
       - ❌ INCORRECT → Web Search → Refine → Generate  
    4. **Refine** — Sentence-level filtering  
    5. **Generate** — GPT-4o-mini answers  
    """)

# ── Main UI ────────────────────────────────────────────────────────────────────
st.title("🔍 CRAG — Corrective Retrieval-Augmented Generation")
st.markdown("---")

# ── Chat history display ───────────────────────────────────────────────────────
for entry in st.session_state.history:
    q      = entry["question"]
    result = entry["result"]
    cached = entry["from_cache"]

    with st.chat_message("user"):
        st.write(q)

    with st.chat_message("assistant"):
        # Verdict badge
        v = result["verdict"]
        badge_class = {
            "CORRECT":   "verdict-correct",
            "AMBIGUOUS": "verdict-ambiguous",
            "INCORRECT": "verdict-incorrect",
        }.get(v, "verdict-ambiguous")

        cache_html = '<span class="cache-badge">⚡ Cached</span>' if cached else ""
        st.markdown(
            f'<span class="{badge_class}">{v}</span>{cache_html}',
            unsafe_allow_html=True,
        )

        # Details expander
        with st.expander("Pipeline details", expanded=False):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown('<p class="section-label">Reason</p>', unsafe_allow_html=True)
                st.write(result["reason"])
            with col2:
                if result.get("web_query"):
                    st.markdown('<p class="section-label">Web Search Query</p>', unsafe_allow_html=True)
                    st.code(result["web_query"], language=None)

        # Answer
        st.markdown('<p class="section-label">Answer</p>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="answer-box">{result["answer"]}</div>',
            unsafe_allow_html=True,
        )

# ── Input ──────────────────────────────────────────────────────────────────────
question = st.chat_input("Ask a question about Python …")

if question:
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        from_cache = False
        cached_result = cache.get(question)

        if cached_result:
            from_cache = True
            result = cached_result
            st.toast("⚡ Loaded from cache!", icon="⚡")
        else:
            with st.spinner("Running CRAG pipeline …"):
                res = app.invoke({"question": question, **EMPTY_STATE})
                result = {
                    "verdict":   res["verdict"],
                    "reason":    res["reason"],
                    "web_query": res.get("web_query", ""),
                    "answer":    res["answer"],
                }
                cache.set(question, result)

        # Verdict badge
        v = result["verdict"]
        badge_class = {
            "CORRECT":   "verdict-correct",
            "AMBIGUOUS": "verdict-ambiguous",
            "INCORRECT": "verdict-incorrect",
        }.get(v, "verdict-ambiguous")

        cache_html = '<span class="cache-badge">⚡ Cached</span>' if from_cache else ""
        st.markdown(
            f'<span class="{badge_class}">{v}</span>{cache_html}',
            unsafe_allow_html=True,
        )

        with st.expander("Pipeline details", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown('<p class="section-label">Reason</p>', unsafe_allow_html=True)
                st.write(result["reason"])
            with col2:
                if result.get("web_query"):
                    st.markdown('<p class="section-label">Web Search Query</p>', unsafe_allow_html=True)
                    st.code(result["web_query"], language=None)

        st.markdown('<p class="section-label">Answer</p>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="answer-box">{result["answer"]}</div>',
            unsafe_allow_html=True,
        )

        # Save to history
        st.session_state.history.append({
            "question":   question,
            "result":     result,
            "from_cache": from_cache,
        })
