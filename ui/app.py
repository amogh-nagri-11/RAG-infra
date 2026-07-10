"""Streamlit console for rag-infra. NOT part of the rag-infra package —
a thin client over the running FastAPI service (GET /health, POST /query,
POST /documents). rag-infra itself stays retrieval-only per CLAUDE.md; this is
a separate consumer, same spirit as scripts/exam_assistant.py.

Two audiences, two tabs: ANSWER shows the single best-matching passage for
someone who just wants the information; DETAILS shows every ranked chunk with
its dense/sparse/rerank scores and per-stage latency for someone inspecting the
pipeline. Neither tab generates prose — this project retrieves, it does not
generate (CLAUDE.md) — ANSWER is simply the top retrieved passage presented
plainly instead of as a scored dev card.

Usage:
    pip install -r ui/requirements.txt
    streamlit run ui/app.py

Requires rag-infra running at RAG_URL (default http://localhost:8000).
"""

from __future__ import annotations

import os

import requests
import streamlit as st

RAG_URL = os.environ.get("RAG_URL", "http://localhost:8000")
REQUEST_TIMEOUT = 30
UPLOAD_TIMEOUT = 120  # a rebuild re-embeds the whole corpus; can take a while
STAGE_ORDER = ["embed", "dense_search", "sparse_search", "fusion", "rerank"]
STAGE_LABEL = {
    "embed": "EMBED",
    "dense_search": "DENSE SEARCH",
    "sparse_search": "SPARSE SEARCH",
    "fusion": "FUSION",
    "rerank": "RERANK",
}

st.set_page_config(
    page_title="rag-infra console",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False
if "results" not in st.session_state:
    st.session_state.results = None
if "last_query" not in st.session_state:
    st.session_state.last_query = ""
if "top_k" not in st.session_state:
    st.session_state.top_k = 5


# --------------------------------------------------------------------------
# Theme
# --------------------------------------------------------------------------

def _palette(dark: bool) -> dict[str, str]:
    if dark:
        return {
            "bg": "#0a0b0f",
            "bg_panel": "#12141c",
            "bg_panel_2": "#161925",
            "border": "#242735",
            "text": "#eef0f6",
            "text_dim": "#8890a4",
            "accent": "#8b93f8",
            "accent_2": "#2dd4e8",
            "accent_soft": "rgba(139, 147, 248, 0.12)",
            "shadow": "rgba(0, 0, 0, 0.45)",
            "good": "#4ade80",
            "bad": "#f87171",
        }
    return {
        "bg": "#f4f5fa",
        "bg_panel": "#ffffff",
        "bg_panel_2": "#fafbfd",
        "border": "#e3e5ee",
        "text": "#12141c",
        "text_dim": "#6b6f80",
        "accent": "#4338ca",
        "accent_2": "#0891b2",
        "accent_soft": "rgba(67, 56, 202, 0.07)",
        "shadow": "rgba(18, 20, 28, 0.06)",
        "good": "#15803d",
        "bad": "#b91c1c",
    }


def inject_css(dark: bool) -> None:
    p = _palette(dark)
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        #MainMenu, header, footer {{ visibility: hidden; }}
        div.block-container {{ padding-top: 2.2rem; max-width: 980px; }}

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif;
        }}

        .stApp {{
            background: {p['bg']};
            color: {p['text']};
        }}

        .rag-topbar {{
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            border-bottom: 1px solid {p['border']};
            padding-bottom: 18px;
            margin-bottom: 28px;
        }}
        .rag-title {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.55rem;
            font-weight: 600;
            letter-spacing: 0.14em;
            color: {p['text']};
            margin: 0;
        }}
        .rag-title span {{
            background: linear-gradient(90deg, {p['accent']}, {p['accent_2']});
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}
        .rag-subtitle {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            letter-spacing: 0.24em;
            color: {p['text_dim']};
            margin-top: 4px;
        }}

        .rag-pill-row {{ display: flex; gap: 10px; margin-bottom: 26px; flex-wrap: wrap; }}
        .rag-pill {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.7rem;
            letter-spacing: 0.08em;
            padding: 7px 14px;
            border-radius: 8px;
            background: {p['bg_panel']};
            border: 1px solid {p['border']};
            color: {p['text_dim']};
        }}
        .rag-pill b {{ color: {p['text']}; font-weight: 600; }}
        .rag-pill.on {{ border-left: 3px solid {p['good']}; }}
        .rag-pill.off {{ border-left: 3px solid {p['bad']}; }}

        .stTextInput input {{
            background: {p['bg_panel']} !important;
            border: 1px solid {p['border']} !important;
            border-radius: 10px !important;
            color: {p['text']} !important;
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.92rem !important;
            padding: 12px 14px !important;
        }}
        .stTextInput input:focus {{
            border-color: {p['accent']} !important;
            box-shadow: 0 0 0 3px {p['accent_soft']} !important;
        }}
        .stTextInput label, .stSlider label {{
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.72rem !important;
            letter-spacing: 0.1em !important;
            color: {p['text_dim']} !important;
            text-transform: uppercase;
        }}

        .stSlider [data-baseweb="slider"] div[role="slider"] {{
            background-color: {p['accent']} !important;
            border-color: {p['accent']} !important;
        }}
        .stSlider [data-baseweb="slider"] > div > div {{
            background: {p['accent']} !important;
        }}
        .stSlider [data-baseweb="slider"] div[style*="height: 0.25rem"] {{
            filter: hue-rotate(230deg) saturate(1.5) brightness(0.95);
        }}
        .stSlider [data-testid="stTickBarMin"],
        .stSlider [data-testid="stTickBarMax"] {{
            font-family: 'JetBrains Mono', monospace !important;
            color: {p['text_dim']} !important;
        }}
        div[data-testid="stThumbValue"] {{
            color: {p['accent']} !important;
            font-family: 'JetBrains Mono', monospace !important;
        }}

        .stToggle label p {{
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.72rem !important;
            letter-spacing: 0.1em !important;
            color: {p['text_dim']} !important;
        }}
        .stToggle [data-baseweb="toggle"] > div:first-child {{
            background: {p['accent']} !important;
        }}

        div.stButton > button, div.stFormSubmitButton > button {{
            background: linear-gradient(90deg, {p['accent']}, {p['accent_2']});
            color: #ffffff;
            border: none;
            border-radius: 10px;
            padding: 0.6rem 1.6rem;
            font-family: 'JetBrains Mono', monospace;
            font-weight: 600;
            font-size: 0.78rem;
            letter-spacing: 0.14em;
            width: 100%;
            transition: opacity 0.15s ease, transform 0.15s ease;
        }}
        div.stButton > button:hover, div.stFormSubmitButton > button:hover {{
            opacity: 0.88;
            transform: translateY(-1px);
        }}

        .streamlit-expanderHeader {{
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.72rem !important;
            letter-spacing: 0.06em !important;
            color: {p['text_dim']} !important;
        }}

        [data-testid="stFileUploaderDropzone"] {{
            background: {p['bg_panel']} !important;
            border: 1px dashed {p['border']} !important;
            border-radius: 10px !important;
        }}
        [data-testid="stFileUploaderDropzone"] section {{
            font-family: 'JetBrains Mono', monospace !important;
        }}
        [data-testid="stFileUploaderDropzone"] small {{
            color: {p['text_dim']} !important;
        }}

        div[data-testid="stAlert"] {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.76rem;
            border-radius: 10px;
        }}

        .stTabs [data-baseweb="tab-list"] {{
            gap: 6px;
            border-bottom: 1px solid {p['border']};
        }}
        .stTabs [data-baseweb="tab"] {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            letter-spacing: 0.14em;
            color: {p['text_dim']};
            padding: 10px 4px;
        }}
        .stTabs [aria-selected="true"] {{
            color: {p['text']} !important;
        }}
        [data-baseweb="tab-highlight"] {{
            background-color: {p['accent']} !important;
        }}

        .rag-answer-panel {{
            background: {p['bg_panel']};
            border: 1px solid {p['border']};
            border-left: 3px solid {p['accent']};
            border-radius: 14px;
            padding: 30px 34px;
            margin-bottom: 24px;
            box-shadow: 0 4px 18px {p['shadow']};
        }}
        .rag-answer-text {{
            font-size: 1.05rem;
            line-height: 1.75;
            color: {p['text']};
        }}
        .rag-answer-source {{
            margin-top: 20px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.68rem;
            letter-spacing: 0.1em;
            color: {p['text_dim']};
        }}
        .rag-answer-source b {{ color: {p['accent']}; }}

        .rag-related-card {{
            background: {p['bg_panel_2']};
            border: 1px solid {p['border']};
            border-radius: 10px;
            padding: 14px 18px;
            margin-bottom: 8px;
        }}
        .rag-related-source {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.64rem;
            letter-spacing: 0.08em;
            color: {p['accent']};
            margin-bottom: 5px;
        }}
        .rag-related-text {{
            font-size: 0.85rem;
            line-height: 1.55;
            color: {p['text_dim']};
        }}

        .rag-card {{
            background: {p['bg_panel']};
            border: 1px solid {p['border']};
            border-radius: 14px;
            padding: 18px 22px;
            margin-bottom: 14px;
            box-shadow: 0 4px 18px {p['shadow']};
            transition: border-color 0.15s ease;
        }}
        .rag-card:hover {{ border-color: {p['accent']}; }}
        .rag-card-head {{
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            margin-bottom: 10px;
        }}
        .rag-rank {{
            font-family: 'JetBrains Mono', monospace;
            color: {p['accent']};
            font-weight: 600;
            font-size: 0.82rem;
            margin-right: 12px;
        }}
        .rag-chunk-id {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.86rem;
            color: {p['text']};
            font-weight: 500;
        }}
        .rag-doc-badge {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.64rem;
            letter-spacing: 0.08em;
            color: {p['text_dim']};
            background: {p['accent_soft']};
            padding: 2px 9px;
            border-radius: 6px;
            margin-left: 10px;
        }}
        .rag-final-score {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.95rem;
            font-weight: 600;
            color: {p['text']};
        }}
        .rag-subscores {{
            display: flex;
            gap: 22px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            color: {p['text_dim']};
            margin-bottom: 12px;
            padding-bottom: 12px;
            border-bottom: 1px solid {p['border']};
        }}
        .rag-subscores b {{ color: {p['text']}; font-weight: 500; }}
        .rag-text-preview {{
            font-size: 0.86rem;
            line-height: 1.55;
            color: {p['text_dim']};
        }}

        .rag-timing-row {{
            display: flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 7px;
        }}
        .rag-timing-label {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.68rem;
            letter-spacing: 0.06em;
            color: {p['text_dim']};
            width: 130px;
            flex-shrink: 0;
        }}
        .rag-timing-track {{
            flex: 1;
            height: 7px;
            background: {p['bg_panel_2']};
            border: 1px solid {p['border']};
            border-radius: 4px;
            overflow: hidden;
        }}
        .rag-timing-fill {{
            height: 100%;
            background: linear-gradient(90deg, {p['accent']}, {p['accent_2']});
        }}
        .rag-timing-value {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.7rem;
            color: {p['text']};
            width: 64px;
            text-align: right;
            flex-shrink: 0;
        }}

        .rag-section-label {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.7rem;
            letter-spacing: 0.16em;
            color: {p['text_dim']};
            margin: 26px 0 12px 0;
            text-transform: uppercase;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# API client
# --------------------------------------------------------------------------

def fetch_health() -> dict | None:
    try:
        resp = requests.get(f"{RAG_URL}/health", timeout=5)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.RequestException:
        return None


def run_query(query: str, top_k: int) -> dict | None:
    try:
        resp = requests.post(
            f"{RAG_URL}/query",
            json={"query": query, "top_k": top_k},
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.RequestException as exc:
        st.session_state.query_error = str(exc)
        return None


def upload_document(filename: str, data: bytes) -> dict | None:
    """POST to /documents. Returns None and sets st.session_state.upload_error
    on any failure (network error or a 4xx/5xx from the service)."""
    try:
        resp = requests.post(
            f"{RAG_URL}/documents",
            files={"file": (filename, data)},
            timeout=UPLOAD_TIMEOUT,
        )
    except requests.exceptions.RequestException as exc:
        st.session_state.upload_error = str(exc)
        return None
    if resp.status_code >= 400:
        try:
            st.session_state.upload_error = resp.json().get("detail", resp.text)
        except ValueError:
            st.session_state.upload_error = resp.text
        return None
    return resp.json()


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

def render_topbar() -> None:
    left, right = st.columns([5, 1])
    with left:
        st.markdown(
            """
            <div class="rag-topbar" style="border-bottom:none; margin-bottom:0; padding-bottom:0;">
                <div>
                    <p class="rag-title">RAG <span>INFRA</span></p>
                    <p class="rag-subtitle">RETRIEVAL CONSOLE</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.toggle("DARK", key="dark_mode")


def render_status(health: dict | None) -> None:
    if health is None:
        pills = ['<div class="rag-pill off">SERVICE <b>UNREACHABLE</b></div>']
    else:
        idx = "READY" if health.get("index_ready") else "NOT BUILT"
        idx_class = "on" if health.get("index_ready") else "off"
        pills = [
            '<div class="rag-pill on">SERVICE <b>ONLINE</b></div>',
            f'<div class="rag-pill {idx_class}">INDEX <b>{idx}</b></div>',
        ]
    st.markdown(f'<div class="rag-pill-row">{"".join(pills)}</div>', unsafe_allow_html=True)


def render_upload_panel() -> None:
    with st.expander("Add a document to the corpus"):
        uploaded = st.file_uploader(
            "File", type=["txt", "md", "pdf"], label_visibility="collapsed", key="uploader"
        )
        if st.button("ADD DOCUMENT", key="upload_btn"):
            if uploaded is None:
                st.warning("Choose a file first.")
            else:
                with st.spinner("Indexing document"):
                    result = upload_document(uploaded.name, uploaded.getvalue())
                if result is None:
                    st.error(f"Upload failed: {st.session_state.get('upload_error', 'unknown error')}")
                else:
                    st.success(
                        f"Added '{result['filename']}' — {result['chunks_indexed']} chunk(s) indexed. "
                        f"Corpus now has {result['total_docs']} document(s), {result['total_chunks']} chunk(s) total."
                    )


def render_search_settings() -> None:
    with st.expander("Search settings"):
        st.slider("Number of chunks to retrieve", min_value=1, max_value=20, key="top_k")


def render_timings(stage_timings: dict[str, float]) -> None:
    max_ms = max(stage_timings.values()) if stage_timings else 1.0
    max_ms = max_ms or 1.0
    rows = []
    for stage in STAGE_ORDER:
        if stage not in stage_timings:
            continue
        ms = stage_timings[stage]
        width_pct = max(3, round((ms / max_ms) * 100))
        rows.append(
            f"""
            <div class="rag-timing-row">
                <div class="rag-timing-label">{STAGE_LABEL[stage]}</div>
                <div class="rag-timing-track">
                    <div class="rag-timing-fill" style="width:{width_pct}%;"></div>
                </div>
                <div class="rag-timing-value">{ms:.1f} ms</div>
            </div>
            """
        )
    st.markdown("".join(rows), unsafe_allow_html=True)


def render_score(label: str, value: float | None) -> str:
    text = f"{value:.4f}" if value is not None else "--"
    return f"{label} <b>{text}</b>"


def render_answer(response: dict) -> None:
    """The plain-language view: the single best-matching passage, presented as
    prose rather than a scored dev card, plus a couple of related passages."""
    results = response["results"]

    if not results:
        st.markdown(
            '<div class="rag-card rag-text-preview">No relevant information was found in the '
            "indexed corpus. Try rephrasing the question, or add a document that covers this topic.</div>",
            unsafe_allow_html=True,
        )
        return

    top = results[0]
    st.markdown(
        f"""
        <div class="rag-answer-panel">
            <div class="rag-answer-text">{top['text'].strip()}</div>
            <div class="rag-answer-source">SOURCE <b>{top['doc_id']}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    related = results[1:4]
    if related:
        st.markdown('<div class="rag-section-label">ALSO RELEVANT</div>', unsafe_allow_html=True)
        for chunk in related:
            preview = chunk["text"].strip().replace("\n", " ")
            preview_short = preview[:200].rstrip() + " ..." if len(preview) > 200 else preview
            st.markdown(
                f"""
                <div class="rag-related-card">
                    <div class="rag-related-source">{chunk['doc_id']}</div>
                    <div class="rag-related-text">{preview_short}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_details(response: dict) -> None:
    """The dev view: every ranked chunk with full score provenance and
    per-stage pipeline latency."""
    results = response["results"]
    latency = response["latency_ms"]
    cached = response["cached"]
    stage_timings = response.get("stage_timings")

    badge = "CACHED" if cached else "LIVE"
    st.markdown(
        f"""
        <div class="rag-pill-row">
            <div class="rag-pill {'on' if cached else ''}">{badge}</div>
            <div class="rag-pill">TOTAL <b>{latency:.1f} ms</b></div>
            <div class="rag-pill">RESULTS <b>{len(results)}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if stage_timings:
        st.markdown('<div class="rag-section-label">STAGE LATENCY</div>', unsafe_allow_html=True)
        render_timings(stage_timings)

    st.markdown('<div class="rag-section-label">RANKED RESULTS</div>', unsafe_allow_html=True)

    if not results:
        st.markdown(
            '<div class="rag-card rag-text-preview">No matching chunks found in the indexed corpus.</div>',
            unsafe_allow_html=True,
        )
        return

    for i, chunk in enumerate(results, start=1):
        subscores = " &nbsp;&nbsp; ".join(
            [
                render_score("DENSE", chunk.get("dense_score")),
                render_score("SPARSE", chunk.get("sparse_score")),
                render_score("RERANK", chunk.get("rerank_score")),
            ]
        )
        preview = chunk["text"].strip().replace("\n", " ")
        truncated = len(preview) > 320
        preview_short = preview[:320].rstrip() + " ..." if truncated else preview

        st.markdown(
            f"""
            <div class="rag-card">
                <div class="rag-card-head">
                    <div>
                        <span class="rag-rank">{i:02d}</span>
                        <span class="rag-chunk-id">{chunk['chunk_id']}</span>
                        <span class="rag-doc-badge">{chunk['doc_id']}</span>
                    </div>
                    <div class="rag-final-score">{chunk['score']:.4f}</div>
                </div>
                <div class="rag-subscores">{subscores}</div>
                <div class="rag-text-preview">{preview_short}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if truncated:
            with st.expander("Show full chunk"):
                st.write(chunk["text"])


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main() -> None:
    inject_css(st.session_state.dark_mode)
    render_topbar()

    health = fetch_health()
    render_status(health)

    render_upload_panel()
    render_search_settings()

    with st.form("query_form"):
        query = st.text_input("QUERY", placeholder="Ask a question about your documents")
        submitted = st.form_submit_button("SEARCH")

    if submitted and query.strip():
        with st.spinner("Searching"):
            response = run_query(query.strip(), st.session_state.top_k)
        st.session_state.results = response
        st.session_state.last_query = query.strip()
    elif submitted:
        st.session_state.results = None

    if st.session_state.results is not None:
        tab_answer, tab_details = st.tabs(["ANSWER", "DETAILS"])
        with tab_answer:
            render_answer(st.session_state.results)
        with tab_details:
            render_details(st.session_state.results)
    elif submitted and not query.strip():
        st.markdown(
            '<div class="rag-card rag-text-preview">Enter a question before searching.</div>',
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
