from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from model import load_manifest, predict_topk

st.set_page_config(page_title="Riftbound Card Classifier", page_icon="🃏")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:wght@400;600;700&display=swap');
    html, body, [class*="css"] {
        font-family: 'Source Serif 4', Georgia, serif;
    }
    h1 {
        letter-spacing: -0.02em;
        font-weight: 700;
    }
    h2, h3 {
        margin-top: 1.5em;
    }
    .result-divider {
        border: none;
        border-top: 1px solid #e0e0e0;
        margin: 32px 0 0 0;
    }
    .pred-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        padding: 8px 0;
        border-bottom: 1px solid #e0e0e0;
        animation: row-enter 300ms cubic-bezier(0.16, 1, 0.3, 1) backwards;
    }
    .pred-row:last-child { border-bottom: none; }
    .pred-name { font-weight: 700; }
    .pred-confidence { color: #757575; font-size: 0.9em; font-variant-numeric: tabular-nums; }
    div[data-testid="stProgress"] div[role="progressbar"] > div {
        transition: width 400ms cubic-bezier(0.16, 1, 0.3, 1);
    }
    @keyframes row-enter {
        from { opacity: 0; transform: translateY(6px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @media (prefers-reduced-motion: reduce) {
        .pred-row { animation: none; }
        div[data-testid="stProgress"] div[role="progressbar"] > div { transition: none; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Riftbound Card Classifier")

source = st.radio("Card image source", ["Upload a file", "Use camera"], horizontal=True)
if source == "Upload a file":
    uploaded = st.file_uploader("Upload a card photo", type=["png", "jpg", "jpeg"])
else:
    uploaded = st.camera_input("Take a photo")

if uploaded is not None:
    st.image(uploaded, caption="Uploaded image", use_container_width=True)

    with tempfile.NamedTemporaryFile(suffix=Path(uploaded.name).suffix, delete=False) as tmp:
        tmp.write(uploaded.getvalue())
        tmp_path = tmp.name

    try:
        with st.spinner("Identifying card..."):
            results = predict_topk(tmp_path, k=5)

        top_name = results[0][0]
        st.markdown('<hr class="result-divider">', unsafe_allow_html=True)

        # Show the canonical image when a card also has a photo row.
        manifest = load_manifest().sort_values("capture_type")
        match = manifest[manifest["name"] == top_name]
        if not match.empty:
            st.subheader("Best match")
            col1, col2 = st.columns(2)
            col1.image(uploaded, caption="Your photo", use_container_width=True)
            col2.image(match.iloc[0]["abs_path"], caption=top_name, use_container_width=True)

        st.subheader("Top 5 predictions")
        # Inline delay: Streamlit wraps each markdown call, so nth-child can't stagger.
        for i, (name, confidence) in enumerate(results):
            st.markdown(
                f'<div class="pred-row" style="animation-delay:{i * 40}ms">'
                f'<span class="pred-name">{name}</span>'
                f'<span class="pred-confidence">{confidence:.1%}</span></div>',
                unsafe_allow_html=True,
            )
            st.progress(min(max(confidence, 0.0), 1.0))
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
    finally:
        Path(tmp_path).unlink(missing_ok=True)
