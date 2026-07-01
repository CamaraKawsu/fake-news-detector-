"""
AI-Powered Fake News Detection System
TF-IDF + Logistic Regression baseline, explained with LIME.

Run with:  streamlit run app.py
"""
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from lime.lime_text import LimeTextExplainer

# --------------------------------------------------------------------------
# Page setup
# --------------------------------------------------------------------------
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

CLASS_NAMES = ["FAKE", "REAL"]  # index 0 = FAKE, index 1 = REAL (matches build_model.py)

SAMPLE_CLAIMS = [
    "Scientists confirm that drinking bleach cures all diseases.",
    "The UN released its annual report on global food security last week.",
    "President secretly signs bill to eliminate free elections permanently.",
    "NASA launches new telescope to study distant galaxies.",
]


# --------------------------------------------------------------------------
# Load (or train) the model once, then cache it in memory
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model...")
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)


model = load_model()
explainer = LimeTextExplainer(class_names=CLASS_NAMES)

if "claim_text" not in st.session_state:
    st.session_state.claim_text = ""

# --------------------------------------------------------------------------
# Header + input
# --------------------------------------------------------------------------
st.markdown("### 📄 Enter a news claim or headline")
claim = st.text_area(
    label="claim_input",
    value=st.session_state.claim_text,
    label_visibility="collapsed",
    height=90,
    placeholder="Type or paste a news claim or headline...",
)

analyze_clicked = st.button("✨ Analyze Claim", type="primary", use_container_width=True)

with st.expander("💡 Try a sample claim"):
    for i, sample in enumerate(SAMPLE_CLAIMS):
        if st.button(sample, key=f"sample_{i}", use_container_width=True):
            st.session_state.claim_text = sample
            st.rerun()

st.divider()

# --------------------------------------------------------------------------
# Prediction + explanation
# --------------------------------------------------------------------------

def predict_proba(texts):
    """LIME needs a function: list[str] -> array of shape (n, n_classes)."""
    return model.predict_proba(texts)


def render_gauge(pct_real: float):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=pct_real,
        number={"suffix": "", "font": {"size": 40}},
        title={"text": "Credibility (% Real)"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#e05a5a" if pct_real < 50 else "#3fbf7f"},
            "steps": [
                {"range": [0, 40], "color": "#f7d9d9"},
                {"range": [40, 60], "color": "#f0e7c8"},
                {"range": [60, 100], "color": "#d7f0dd"},
            ],
        },
    ))
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def render_highlighted_text(text, weights_by_word):
    """weights_by_word: dict word(lower) -> lime weight"""
    html = []
    for token in text.split():
        bare = token.strip(".,!?\"'").lower()
        w = weights_by_word.get(bare)
        if w is None:
            html.append(token)
        elif w > 0:  # pushes toward REAL (green)
            html.append(
                f'<span style="background-color:#bdeecb;border-radius:4px;'
                f'padding:2px 4px;margin:1px;">{token}</span>'
            )
        else:  # pushes toward FAKE (red)
            html.append(
                f'<span style="background-color:#f6c6c6;border-radius:4px;'
                f'padding:2px 4px;margin:1px;">{token}</span>'
            )
    return " ".join(html)


def render_weight_bar_chart(weights):
    # weights: list of (word, weight) sorted by absolute value ascending for a horizontal chart
    words = [w for w, _ in weights]
    vals = [v for _, v in weights]
    colors = ["#3fbf7f" if v > 0 else "#e05a5a" for v in vals]
    fig = go.Figure(go.Bar(
        x=vals, y=words, orientation="h", marker_color=colors
    ))
    fig.update_layout(
        title="Top Influencing Words",
        xaxis_title="LIME Weight",
        height=350,
        margin=dict(l=10, r=10, t=40, b=10),
    )
    return fig


if analyze_clicked:
    if not claim.strip():
        st.warning("Please enter a claim first.")
    else:
        st.session_state.claim_text = claim

        # 1. Predict
        proba = predict_proba([claim])[0]  # [p_fake, p_real]
        p_fake, p_real = proba[0], proba[1]
        pred_idx = int(np.argmax(proba))
        verdict = CLASS_NAMES[pred_idx]
        confidence = proba[pred_idx] * 100

        # 2. Verdict box
        st.markdown("### 🏷️ Verdict")
        if verdict == "FAKE":
            st.error(f"⚠️ **Likely FAKE**  \nConfidence: {confidence:.1f}%")
        else:
            st.success(f"✅ **Likely REAL**  \nConfidence: {confidence:.1f}%")

        # 3. Credibility gauge
        st.markdown("### 📊 Credibility Score")
        st.plotly_chart(render_gauge(p_real * 100), use_container_width=True)

        # 4. LIME explanation
        st.markdown("### 🔍 Why did the model decide this?")
        st.caption("Words highlighted in **red** push toward FAKE. Words highlighted in **green** push toward REAL.")

        with st.spinner("Computing LIME explanation..."):
            exp = explainer.explain_instance(
                claim, predict_proba, num_features=10, labels=[1], num_samples=200
            )
            # exp.as_list(label=1) gives weights toward REAL (positive = REAL, negative = FAKE)
            word_weights = exp.as_list(label=1)

        weights_by_word = {w.lower(): val for w, val in word_weights}
        st.markdown(render_highlighted_text(claim, weights_by_word), unsafe_allow_html=True)

        st.markdown("#### 📈 Top Influencing Words")
        sorted_weights = sorted(word_weights, key=lambda x: x[1])  # ascending for nice bar order
        st.plotly_chart(render_weight_bar_chart(sorted_weights), use_container_width=True)

        st.divider()
        st.caption(
            "⚠️ This tool is a decision-support aid — not an arbiter of truth. "
            "Always verify claims with trusted primary sources. Model predictions may be incorrect. "
            "· AI Final Group Project"
        )
