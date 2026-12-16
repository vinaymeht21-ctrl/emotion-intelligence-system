"""
Emotion Intelligence System — Streamlit app
--------------------------------------------
A small web app that reads a sentence and predicts which of six emotions
it carries: sadness, joy, love, anger, fear or surprise.

The heavy lifting is done by an Attention BiLSTM trained on the
dair-ai/emotion dataset. The trained model lives in models/.

Author: Vinay Mehta
"""

import csv
import html
import io
import json
import os
from pathlib import Path

# Keep TensorFlow's console chatter down before importing it.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

# ---------------------------------------------------------------------------
# Page config (must be the very first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Emotion Intelligence · Vinay Mehta",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "emotion_attention_bilstm.keras"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"

# ---------------------------------------------------------------------------
# Emotion catalogue — colours and copy used across the UI
# ---------------------------------------------------------------------------
EMOTIONS = {
    "sadness": {
        "emoji": "😢",
        "color": "#60A5FA",
        "glow": "rgba(96, 165, 250, 0.45)",
        "blurb": "A quiet, heavy feeling — like the world has dimmed a little.",
    },
    "joy": {
        "emoji": "😄",
        "color": "#FBBF24",
        "glow": "rgba(251, 191, 36, 0.45)",
        "blurb": "Bright and light — this one is practically glowing.",
    },
    "love": {
        "emoji": "💖",
        "color": "#F472B6",
        "glow": "rgba(244, 114, 182, 0.45)",
        "blurb": "Warm, tender and deeply connected to someone or something.",
    },
    "anger": {
        "emoji": "😠",
        "color": "#F87171",
        "glow": "rgba(248, 113, 113, 0.45)",
        "blurb": "There's fire here — frustration, hurt or a sense of injustice.",
    },
    "fear": {
        "emoji": "😨",
        "color": "#A78BFA",
        "glow": "rgba(167, 139, 250, 0.45)",
        "blurb": "A sense of unease or threat — the mind is on high alert.",
    },
    "surprise": {
        "emoji": "😲",
        "color": "#34D399",
        "glow": "rgba(52, 211, 153, 0.45)",
        "blurb": "A sudden twist — the unexpected just walked into the room.",
    },
}
LABELS = list(EMOTIONS.keys())

EXAMPLES = [
    ("🎉 New job", "I can't believe I finally got the job — I'm over the moon right now!"),
    ("💔 Heartbreak", "I feel so lonely and empty without her. Every day just drags on."),
    ("🔥 Betrayal", "I'm absolutely furious — after everything I did for you, this is how you treat me?"),
    ("💞 Devotion", "My heart belongs to you and only you. I love you endlessly."),
    ("😱 Spooked", "I'm terrified. I keep hearing noises downstairs and my hands are shaking."),
    ("🤯 Shocked", "I was completely shocked — I did not see that coming at all."),
]


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
class AttentionLayer(tf.keras.layers.Layer):
    """Additive attention over the BiLSTM outputs.

    This class has to exist here as well, otherwise Keras cannot rebuild
    the saved model (custom layers need to be passed as custom_objects).
    """

    # Tells Keras this layer understands masks, so it won't warn about them.
    supports_masking = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.score_layer = tf.keras.layers.Dense(1)

    def build(self, input_shape):
        # Build the scoring layer once the input shape is known.
        self.score_layer.build(input_shape)
        super().build(input_shape)

    def call(self, inputs, mask=None):
        scores = self.score_layer(inputs)

        # Padding positions should not attract any attention.
        if mask is not None:
            scores = tf.where(
                mask[:, :, tf.newaxis],
                scores,
                tf.cast(-1e9, scores.dtype),
            )

        weights = tf.nn.softmax(scores, axis=1)
        return tf.reduce_sum(inputs * weights, axis=1)


@st.cache_resource(show_spinner=False)
def load_model():
    """Load the trained Keras model once and reuse it across reruns."""
    return tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={"AttentionLayer": AttentionLayer},
    )


@st.cache_data(show_spinner=False)
def load_metrics():
    """Read validation metrics written by the training notebook (if present)."""
    if METRICS_PATH.exists():
        try:
            return json.loads(METRICS_PATH.read_text())
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def predict_proba(texts):
    """Return a (n_texts, 6) probability matrix for a list of sentences.

    We call the model directly on batches of tf.string tensors instead of
    using model.predict(). Keras 3's predict() does not always get along
    with NumPy unicode arrays, and this route is faster anyway.
    """
    model = load_model()
    texts = [str(t) for t in texts]

    batch_size = 64
    all_probs = []
    for start in range(0, len(texts), batch_size):
        batch = tf.constant(texts[start:start + batch_size], dtype=tf.string)
        all_probs.append(model(batch, training=False).numpy())

    return np.vstack(all_probs)


# ---------------------------------------------------------------------------
# Styling — the fun part
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --bg: #070711;
        --text: #ECEDF8;
        --muted: #9CA0BD;
        --border: rgba(255, 255, 255, 0.09);
        --violet: #8B5CF6;
        --pink: #EC4899;
    }

    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(1100px 750px at 88% -8%, rgba(124, 58, 237, 0.24), transparent 60%),
            radial-gradient(900px 700px at -12% 18%, rgba(236, 72, 153, 0.15), transparent 55%),
            radial-gradient(850px 650px at 50% 115%, rgba(59, 130, 246, 0.13), transparent 60%),
            #070711;
        color: var(--text);
    }

    [data-testid="stHeader"] { background: transparent; }
    #MainMenu, footer { visibility: hidden; }
    [data-testid="stAppDeployButton"] { display: none !important; }

    .block-container {
        padding-top: 2.2rem;
        padding-bottom: 3.5rem;
        max-width: 1180px;
    }

    /* ---------------- Sidebar ---------------- */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(14, 14, 30, 0.99), rgba(7, 7, 17, 0.99));
        border-right: 1px solid rgba(255, 255, 255, 0.06);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.4rem; }

    .side-brand {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin-bottom: 0.4rem;
    }
    .side-logo {
        width: 46px;
        height: 46px;
        border-radius: 14px;
        display: grid;
        place-items: center;
        font-size: 1.4rem;
        background: linear-gradient(135deg, rgba(139, 92, 246, 0.35), rgba(236, 72, 153, 0.25));
        border: 1px solid rgba(255, 255, 255, 0.12);
        box-shadow: 0 8px 24px rgba(124, 58, 237, 0.25);
    }
    .side-name {
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
        font-size: 1.02rem;
        line-height: 1.15;
        letter-spacing: -0.01em;
    }
    .side-name span {
        display: block;
        font-size: 0.68rem;
        font-weight: 500;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        color: var(--muted);
        margin-top: 0.18rem;
    }

    .side-section {
        font-size: 0.68rem;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        color: #7B7F9E;
        font-weight: 600;
        margin: 1.5rem 0 0.6rem 0;
    }

    .stat-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.55rem;
    }
    .stat-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 14px;
        padding: 0.7rem 0.8rem;
    }
    .stat-value {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.18rem;
        font-weight: 700;
        color: #F5F3FF;
        letter-spacing: -0.02em;
    }
    .stat-label {
        font-size: 0.7rem;
        color: var(--muted);
        margin-top: 0.1rem;
    }

    .legend-item {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        padding: 0.32rem 0;
        font-size: 0.9rem;
        color: #C9CBE3;
        text-transform: capitalize;
    }
    .legend-dot {
        width: 9px;
        height: 9px;
        border-radius: 50%;
        flex-shrink: 0;
        box-shadow: 0 0 10px currentColor;
    }

    .side-note {
        font-size: 0.78rem;
        line-height: 1.55;
        color: #8387A6;
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 14px;
        padding: 0.8rem 0.9rem;
        margin-top: 1.4rem;
    }

    /* ---------------- Hero ---------------- */
    .hero { padding: 0.4rem 0 1.9rem 0; }
    .hero-eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.2em;
        text-transform: uppercase;
        color: #B7A6FF;
        background: rgba(139, 92, 246, 0.10);
        border: 1px solid rgba(139, 92, 246, 0.22);
        border-radius: 999px;
        padding: 0.38rem 0.85rem;
        margin-bottom: 1.1rem;
    }
    .hero-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(2.4rem, 5.4vw, 4rem);
        font-weight: 700;
        line-height: 1.02;
        letter-spacing: -0.035em;
        margin: 0 0 0.8rem 0;
        color: #F7F5FF;
    }
    .hero-title .grad {
        background: linear-gradient(100deg, #A78BFA 0%, #EC4899 55%, #FB7185 100%);
        -webkit-background-clip: text;
        background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-sub {
        font-size: 1.06rem;
        line-height: 1.65;
        color: #A8ABC7;
        max-width: 620px;
        margin: 0 0 1.15rem 0;
    }
    .hero-badges { display: flex; flex-wrap: wrap; gap: 0.5rem; }
    .badge {
        font-size: 0.78rem;
        color: #CFD0E6;
        background: rgba(255, 255, 255, 0.045);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 999px;
        padding: 0.38rem 0.8rem;
    }
    .badge b { color: #F5F3FF; font-weight: 600; }

    /* ---------------- Tabs ---------------- */
    .stTabs [role="tablist"] {
        gap: 0.3rem;
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.06);
        padding: 0.32rem;
        border-radius: 999px;
        width: fit-content;
        margin-bottom: 1.2rem;
    }
    .stTabs [data-testid="stTab"] {
        border-radius: 999px !important;
        padding: 0.55rem 1.2rem !important;
        color: #9CA0BD !important;
        background: transparent !important;
        font-weight: 500;
        font-size: 0.9rem;
        border: none !important;
        transition: all 0.18s ease;
        white-space: nowrap;
    }
    .stTabs [data-testid="stTab"]:hover { color: #E9E7FF !important; }
    .stTabs [data-testid="stTab"][aria-selected="true"] {
        background: linear-gradient(135deg, rgba(124, 58, 237, 0.95), rgba(219, 39, 119, 0.95)) !important;
        color: #FFFFFF !important;
        box-shadow: 0 6px 20px rgba(124, 58, 237, 0.28);
    }
    .stTabs .react-aria-SelectionIndicator { display: none !important; }
    .stTabs [role="tabpanel"] { padding-top: 0.15rem; }

    /* ---------------- Inputs ---------------- */
    .panel-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.02rem;
        font-weight: 600;
        color: #EDEBFF;
        margin-bottom: 0.15rem;
    }
    .panel-hint {
        font-size: 0.83rem;
        color: #8B8EAC;
        margin-bottom: 0.7rem;
    }

    [data-testid="stTextArea"] textarea {
        background: rgba(9, 9, 22, 0.55) !important;
        border: 1px solid rgba(255, 255, 255, 0.10) !important;
        border-radius: 18px !important;
        color: #ECEDF8 !important;
        font-family: 'Outfit', sans-serif !important;
        font-size: 1rem !important;
        line-height: 1.6 !important;
        padding: 1rem 1.1rem !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }
    [data-testid="stTextArea"] textarea::placeholder { color: #6E7190 !important; }
    [data-testid="stTextArea"] textarea:focus {
        border-color: rgba(139, 92, 246, 0.75) !important;
        box-shadow: 0 0 0 3px rgba(139, 92, 246, 0.14) !important;
    }

    .chip-label {
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #7B7F9E;
        margin: 0.2rem 0 0.5rem 0;
    }

    /* ---------------- Buttons ---------------- */
    .stButton > button {
        border-radius: 999px;
        border: 1px solid rgba(255, 255, 255, 0.10);
        background: rgba(255, 255, 255, 0.035);
        color: #CFD0E6;
        font-family: 'Outfit', sans-serif;
        font-weight: 500;
        transition: all 0.18s ease;
    }
    .stButton > button[kind="secondary"]:hover,
    .stButton > button[data-testid="stBaseButton-secondary"]:hover {
        border-color: rgba(139, 92, 246, 0.6) !important;
        background: rgba(139, 92, 246, 0.12) !important;
        color: #FFFFFF !important;
        transform: translateY(-1px);
    }
    .stButton > button p {
        font-size: 0.86rem;
        white-space: nowrap;
    }
    /* Example chips sit in st-key-example_* wrappers, so they can be compact. */
    div[class*="st-key-example_"] button {
        padding: 0.42rem 0.5rem !important;
        min-height: 2.3rem !important;
    }
    div[class*="st-key-example_"] button p { font-size: 0.8rem; }
    .stButton > button[kind="primary"],
    .stButton > button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #7C3AED 0%, #C026D3 55%, #DB2777 100%);
        border: none;
        color: #FFFFFF;
        font-size: 1rem;
        font-weight: 600;
        padding: 0.78rem 1.2rem;
        box-shadow: 0 12px 32px rgba(124, 58, 237, 0.35);
    }
    .stButton > button[kind="primary"]:hover,
    .stButton > button[data-testid="stBaseButton-primary"]:hover {
        box-shadow: 0 14px 38px rgba(219, 39, 119, 0.42);
        transform: translateY(-2px);
    }
    .stDownloadButton > button {
        border-radius: 999px;
        border: 1px solid rgba(139, 92, 246, 0.35);
        background: rgba(139, 92, 246, 0.10);
        color: #E9E5FF;
        font-weight: 500;
    }
    .stDownloadButton > button:hover {
        background: rgba(139, 92, 246, 0.2);
        border-color: rgba(139, 92, 246, 0.6);
    }

    /* ---------------- Result card ---------------- */
    .result-card {
        position: relative;
        background: linear-gradient(165deg, rgba(255, 255, 255, 0.07), rgba(255, 255, 255, 0.02));
        border: 1px solid rgba(255, 255, 255, 0.10);
        border-radius: 26px;
        padding: 1.5rem 1.6rem 1.4rem 1.6rem;
        overflow: hidden;
        animation: rise 0.5s ease both;
    }
    @keyframes rise {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .result-top {
        display: flex;
        align-items: center;
        gap: 1rem;
        margin-bottom: 0.35rem;
    }
    .result-emoji {
        font-size: 3.2rem;
        line-height: 1;
        filter: drop-shadow(0 0 22px var(--glow));
    }
    .result-name {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        text-transform: capitalize;
        line-height: 1.1;
    }
    .result-confidence {
        font-size: 0.8rem;
        color: #A9ACC8;
        margin-top: 0.18rem;
    }
    .result-confidence b { color: #F3F0FF; font-weight: 600; }
    .result-blurb {
        font-size: 0.92rem;
        color: #A9ACC8;
        line-height: 1.55;
        margin: 0.55rem 0 1.15rem 0;
    }
    .result-quote {
        font-size: 0.82rem;
        color: #8B8EAC;
        border-left: 2px solid rgba(139, 92, 246, 0.5);
        padding-left: 0.75rem;
        margin-bottom: 1.15rem;
        line-height: 1.5;
        font-style: italic;
    }
    .prob-list { display: flex; flex-direction: column; gap: 0.62rem; }
    .prob-row { display: flex; align-items: center; gap: 0.65rem; }
    .prob-emoji { font-size: 1rem; width: 1.35rem; text-align: center; }
    .prob-name {
        width: 4.6rem;
        font-size: 0.8rem;
        color: #C9CBE3;
        text-transform: capitalize;
    }
    .prob-track {
        flex: 1;
        height: 8px;
        background: rgba(255, 255, 255, 0.06);
        border-radius: 999px;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.6s cubic-bezier(0.22, 1, 0.36, 1);
    }
    .prob-value {
        width: 2.8rem;
        text-align: right;
        font-size: 0.76rem;
        color: #8F93B1;
        font-variant-numeric: tabular-nums;
    }
    .prob-row.top .prob-name { color: #F3F0FF; font-weight: 600; }
    .prob-row.top .prob-value { color: #F3F0FF; font-weight: 600; }
    .second-guess {
        margin-top: 1rem;
        font-size: 0.8rem;
        color: #9396B4;
        background: rgba(255, 255, 255, 0.03);
        border: 1px dashed rgba(255, 255, 255, 0.10);
        border-radius: 12px;
        padding: 0.55rem 0.75rem;
    }

    /* ---------------- Empty state ---------------- */
    .empty-card {
        height: 100%;
        min-height: 420px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        background: linear-gradient(165deg, rgba(255, 255, 255, 0.045), rgba(255, 255, 255, 0.012));
        border: 1px dashed rgba(255, 255, 255, 0.12);
        border-radius: 26px;
        padding: 2rem;
    }
    .orb {
        width: 118px;
        height: 118px;
        border-radius: 50%;
        display: grid;
        place-items: center;
        font-size: 2.7rem;
        background: radial-gradient(circle at 32% 28%, rgba(167, 139, 250, 0.38), rgba(236, 72, 153, 0.14) 55%, transparent 72%);
        border: 1px solid rgba(255, 255, 255, 0.10);
        box-shadow: 0 0 60px rgba(124, 58, 237, 0.22), inset 0 0 40px rgba(255, 255, 255, 0.04);
        animation: float 4.5s ease-in-out infinite;
        margin-bottom: 1.2rem;
    }
    @keyframes float {
        0%, 100% { transform: translateY(0); }
        50% { transform: translateY(-10px); }
    }
    .empty-card h3 {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.15rem;
        color: #E9E7FF;
        margin: 0 0 0.4rem 0;
    }
    .empty-card p {
        font-size: 0.88rem;
        color: #8B8EAC;
        line-height: 1.6;
        max-width: 270px;
        margin: 0;
    }

    /* ---------------- About tab ---------------- */
    .section-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.35rem;
        font-weight: 600;
        color: #F3F0FF;
        letter-spacing: -0.02em;
        margin: 0.4rem 0 0.35rem 0;
    }
    .section-sub {
        font-size: 0.9rem;
        color: #8B8EAC;
        margin-bottom: 1.1rem;
    }
    .journey-table {
        width: 100%;
        border-collapse: separate;
        border-spacing: 0;
        background: rgba(255, 255, 255, 0.025);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 18px;
        overflow: hidden;
        font-size: 0.88rem;
    }
    .journey-table th {
        text-align: left;
        font-size: 0.68rem;
        letter-spacing: 0.13em;
        text-transform: uppercase;
        color: #8B8EAC;
        font-weight: 600;
        padding: 0.8rem 1rem;
        background: rgba(255, 255, 255, 0.035);
        border-bottom: 1px solid rgba(255, 255, 255, 0.07);
    }
    .journey-table td {
        padding: 0.78rem 1rem;
        color: #C9CBE3;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        vertical-align: top;
    }
    .journey-table tr:last-child td { border-bottom: none; }
    .journey-table tr.winner td { background: rgba(139, 92, 246, 0.10); color: #F0EDFF; }
    .journey-table td.acc { font-family: 'Space Grotesk', sans-serif; font-weight: 600; white-space: nowrap; }
    .winner-tag {
        display: inline-block;
        margin-left: 0.45rem;
        font-size: 0.62rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #DDD6FE;
        background: rgba(139, 92, 246, 0.22);
        border: 1px solid rgba(139, 92, 246, 0.35);
        border-radius: 999px;
        padding: 0.14rem 0.5rem;
        vertical-align: middle;
    }
    .pipeline {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.45rem;
        margin: 0.4rem 0 1.2rem 0;
    }
    .pipe-step {
        font-size: 0.78rem;
        color: #D5D3EC;
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 0.42rem 0.65rem;
    }
    .pipe-arrow { color: #6E7190; font-size: 0.8rem; }
    .info-card {
        background: rgba(255, 255, 255, 0.035);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 18px;
        padding: 1rem 1.1rem;
        height: 100%;
    }
    .info-card h4 {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.95rem;
        color: #EDEBFF;
        margin: 0 0 0.4rem 0;
    }
    .info-card p, .info-card li {
        font-size: 0.84rem;
        color: #9699B6;
        line-height: 1.6;
        margin: 0;
    }
    .info-card ul { padding-left: 1.05rem; margin: 0; }
    .tech-badges { display: flex; flex-wrap: wrap; gap: 0.45rem; margin-top: 0.3rem; }
    .tech-badge {
        font-size: 0.75rem;
        color: #CFCBF0;
        background: rgba(139, 92, 246, 0.10);
        border: 1px solid rgba(139, 92, 246, 0.22);
        border-radius: 999px;
        padding: 0.32rem 0.7rem;
    }

    /* ---------------- Batch tab ---------------- */
    [data-testid="stFileUploader"] {
        background: rgba(255, 255, 255, 0.025);
        border: 1px dashed rgba(255, 255, 255, 0.13);
        border-radius: 18px;
        padding: 0.6rem;
    }
    [data-testid="stFileUploader"] section { background: transparent; border: none; }

    /* ---------------- Footer ---------------- */
    .footer {
        margin-top: 3rem;
        padding-top: 1.2rem;
        border-top: 1px solid rgba(255, 255, 255, 0.06);
        text-align: center;
        font-size: 0.8rem;
        color: #6E7190;
        line-height: 1.7;
    }
    .footer b { color: #B7A6FF; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
metrics = load_metrics()
accuracy = metrics.get("val_accuracy")
macro_f1 = metrics.get("val_macro_f1")

with st.sidebar:
    st.markdown(
        """
        <div class="side-brand">
            <div class="side-logo">🧠</div>
            <div class="side-name">Emotion Intelligence<span>NLP · Deep Learning</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-section">Model at a glance</div>', unsafe_allow_html=True)

    acc_text = f"{accuracy * 100:.1f}%" if accuracy else "90.7%"
    f1_text = f"{macro_f1 * 100:.1f}%" if macro_f1 else "88.1%"
    st.markdown(
        f"""
        <div class="stat-grid">
            <div class="stat-card">
                <div class="stat-value">{acc_text}</div>
                <div class="stat-label">Validation accuracy</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{f1_text}</div>
                <div class="stat-label">Macro F1 score</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">6</div>
                <div class="stat-label">Emotions</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">16k</div>
                <div class="stat-label">Training texts</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-section">Emotions it knows</div>', unsafe_allow_html=True)
    legend_html = ""
    for name, info in EMOTIONS.items():
        legend_html += (
            f'<div class="legend-item">'
            f'<span class="legend-dot" style="background:{info["color"]}; color:{info["color"]};"></span>'
            f'{info["emoji"]} {name}</div>'
        )
    st.markdown(legend_html, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="side-note">
            <b style="color:#CFCBF0;">A friendly heads-up</b><br>
            Emotions are messy and this model is not a mind reader. Sarcasm, mixed
            feelings and very short texts can still trip it up. Treat the output
            as a hint, not a verdict.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------
hero_badge = (
    f"<span class='badge'>🎯 <b>{acc_text}</b> validation accuracy</span>"
    if accuracy
    else "<span class='badge'>🎯 <b>90.7%</b> validation accuracy</span>"
)
st.markdown(
    f"""
    <div class="hero">
        <div class="hero-eyebrow">🧠 Deep Learning · Natural Language Processing</div>
        <h1 class="hero-title">Emotion <span class="grad">Intelligence</span></h1>
        <p class="hero-sub">
            Every sentence carries a feeling. This Attention BiLSTM reads between
            the lines and tells you which emotion is hiding there — in six
            possible shades.
        </p>
        <div class="hero-badges">
            <span class="badge">⚡ <b>Attention BiLSTM</b></span>
            {hero_badge}
            <span class="badge">💜 <b>6</b> emotions</span>
            <span class="badge">✍️ Built by <b>Vinay Mehta</b></span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_analyze, tab_batch, tab_about = st.tabs(
    ["✨  Analyze", "📁  Batch analysis", "🧠  About the model"]
)

# ===========================================================================
# TAB 1 — single sentence
# ===========================================================================
with tab_analyze:
    left, right = st.columns([1.05, 1], gap="large")

    with left:
        st.markdown('<div class="panel-title">✍️ Your sentence</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="panel-hint">Write a thought, a message, a journal line — anything with a feeling in it.</div>',
            unsafe_allow_html=True,
        )

        text = st.text_area(
            "Sentence",
            key="input_text",
            height=150,
            placeholder="e.g. I finally finished that project and I honestly can't stop smiling...",
            label_visibility="collapsed",
        )

        st.markdown('<div class="chip-label">Or try an example</div>', unsafe_allow_html=True)

        def set_example(sentence: str):
            st.session_state.input_text = sentence

        example_cols = st.columns(3)
        for i, (label, sentence) in enumerate(EXAMPLES):
            with example_cols[i % 3]:
                st.button(
                    label,
                    key=f"example_{i}",
                    on_click=set_example,
                    args=(sentence,),
                    use_container_width=True,
                )

        analyze = st.button(
            "Analyze emotion",
            type="primary",
            use_container_width=True,
            key="analyze_button",
        )

        if analyze:
            if not text.strip():
                st.warning("Give me a sentence to read first 🙂")
            else:
                with st.spinner("Reading between the lines..."):
                    try:
                        probs = predict_proba([text])[0]
                    except Exception as exc:  # noqa: BLE001
                        st.error(
                            "The model could not be loaded. Make sure "
                            "`models/emotion_attention_bilstm.keras` exists — "
                            "run the notebook to create it."
                        )
                        st.exception(exc)
                    else:
                        st.session_state.result = {
                            "text": text.strip(),
                            "probs": probs.tolist(),
                        }

    with right:
        result = st.session_state.get("result")

        if not result:
            st.markdown(
                """
                <div class="empty-card">
                    <div class="orb">🧠</div>
                    <h3>Waiting for a thought...</h3>
                    <p>Type something on the left and I'll tell you what emotion
                    I sense between the words.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            probs = np.array(result["probs"])
            top_idx = int(probs.argmax())
            top_name = LABELS[top_idx]
            top_info = EMOTIONS[top_name]
            top_conf = float(probs[top_idx]) * 100
            order = np.argsort(probs)[::-1]

            bars_html = ""
            for idx in order:
                name = LABELS[int(idx)]
                info = EMOTIONS[name]
                pct = float(probs[int(idx)]) * 100
                is_top = int(idx) == top_idx
                bars_html += f"""
                <div class="prob-row {'top' if is_top else ''}">
                    <span class="prob-emoji">{info['emoji']}</span>
                    <span class="prob-name">{name}</span>
                    <div class="prob-track">
                        <div class="prob-fill" style="width:{max(pct, 1.2):.1f}%;
                             background:linear-gradient(90deg, {info['color']}, {info['color']}cc);"></div>
                    </div>
                    <span class="prob-value">{pct:.1f}%</span>
                </div>
                """

            runner_up_idx = int(order[1])
            runner_up_pct = float(probs[runner_up_idx]) * 100
            second_guess = ""
            if runner_up_pct >= 20:
                runner_info = EMOTIONS[LABELS[runner_up_idx]]
                second_guess = (
                    f'<div class="second-guess">Also sensing a hint of '
                    f'{runner_info["emoji"]} <b>{LABELS[runner_up_idx]}</b> '
                    f'({runner_up_pct:.1f}%) — feelings are rarely one thing only.</div>'
                )

            low_conf = ""
            if top_conf < 45:
                low_conf = (
                    '<div class="second-guess">The model is not fully sure about this one. '
                    'Mixed emotions are genuinely hard!</div>'
                )

            quote = html.escape(result["text"])
            st.markdown(
                f"""
                <div class="result-card" style="--glow:{top_info['glow']};">
                    <div class="result-top">
                        <div class="result-emoji">{top_info['emoji']}</div>
                        <div>
                            <div class="result-name" style="color:{top_info['color']};">{top_name}</div>
                            <div class="result-confidence">Confidence <b>{top_conf:.1f}%</b></div>
                        </div>
                    </div>
                    <div class="result-blurb">{top_info['blurb']}</div>
                    <div class="result-quote">“{quote}”</div>
                    <div class="prob-list">{bars_html}</div>
                    {second_guess}
                    {low_conf}
                </div>
                """,
                unsafe_allow_html=True,
            )

# ===========================================================================
# TAB 2 — batch CSV
# ===========================================================================
with tab_batch:
    st.markdown('<div class="panel-title">📁 Analyze a whole file at once</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-hint">Upload a CSV with a <b>text</b> column and get an emotion '
        "for every row. Handy for survey answers, reviews or journal exports.</div>",
        unsafe_allow_html=True,
    )

    # Build the sample with the csv module so commas inside sentences are
    # quoted properly and pandas can read it back without complaints.
    sample_rows = [
        "I am so grateful for everyone who showed up for me today.",
        "I can't stop thinking about what she said and it's making me furious.",
        "The house was dark and every little sound made me jump.",
        "I did not see that coming at all, what a twist!",
    ]
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["text"])
    for row in sample_rows:
        writer.writerow([row])
    sample_csv = buffer.getvalue()

    upload_col, sample_col = st.columns([3, 1])
    with upload_col:
        uploaded = st.file_uploader(
            "Upload CSV",
            type=["csv"],
            label_visibility="collapsed",
        )
    with sample_col:
        st.download_button(
            "⬇️ Sample CSV",
            data=sample_csv,
            file_name="sample_texts.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
        except Exception:  # noqa: BLE001
            st.error(
                "I couldn't read that file. Please upload a clean CSV — "
                "if a sentence contains a comma, wrap it in quotes."
            )
            batch_df = None

        if batch_df is not None:
            text_col = next(
                (c for c in batch_df.columns if c.strip().lower() == "text"),
                None,
            )
            if text_col is None:
                st.error("The CSV needs a column named `text`. Download the sample to see the format.")
            elif batch_df[text_col].dropna().empty:
                st.warning("That file doesn't contain any text to analyze.")
            else:
                st.markdown(
                    f'<div class="chip-label">Preview · {len(batch_df):,} rows</div>',
                    unsafe_allow_html=True,
                )
                st.dataframe(batch_df.head(8), use_container_width=True, hide_index=True)

                max_rows = 2000
                to_predict = batch_df.dropna(subset=[text_col]).head(max_rows)
                if len(batch_df) > max_rows:
                    st.info(
                        f"To keep things snappy, only the first {max_rows:,} rows will be analyzed."
                    )

                if st.button("Run batch prediction", type="primary", key="batch_button"):
                    with st.spinner(f"Reading {len(to_predict):,} sentences..."):
                        batch_probs = predict_proba(to_predict[text_col].astype(str).tolist())
                        batch_preds = batch_probs.argmax(axis=1)

                    results = pd.DataFrame(
                        {
                            "text": to_predict[text_col].astype(str).values,
                            "emotion": [
                                f"{EMOTIONS[LABELS[i]]['emoji']} {LABELS[i]}"
                                for i in batch_preds
                            ],
                            "confidence": batch_probs.max(axis=1),
                        }
                    )
                    for i, name in enumerate(LABELS):
                        results[name] = batch_probs[:, i]

                    st.markdown('<div class="chip-label">Results</div>', unsafe_allow_html=True)
                    st.dataframe(
                        results,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "text": st.column_config.TextColumn("Text", width="large"),
                            "emotion": st.column_config.TextColumn("Emotion", width="medium"),
                            "confidence": st.column_config.ProgressColumn(
                                "Confidence",
                                min_value=0.0,
                                max_value=1.0,
                                format="percent",
                                width="medium",
                            ),
                        },
                    )

                    st.download_button(
                        "⬇️ Download results as CSV",
                        data=results.to_csv(index=False).encode("utf-8"),
                        file_name="emotion_predictions.csv",
                        mime="text/csv",
                    )

# ===========================================================================
# TAB 3 — about
# ===========================================================================
with tab_about:
    st.markdown('<div class="section-title">The journey to the final model</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">I trained five models, watched a few of them overfit, '
        "and picked the one that handled the rare emotions best.</div>",
        unsafe_allow_html=True,
    )

    journey = [
        ("Baseline ANN (Flatten)", "82.8%", "Learned fast, then memorised the training set."),
        ("Light ANN (GlobalAveragePooling)", "85.1%", "Simpler and steadier, but blind to word order."),
        ("BiLSTM", "90.1%", "Sequence order finally clicked. Big jump."),
        ("BiLSTM + class weights", "90.2%", "Rare emotions like surprise got a fairer chance."),
        ("Attention BiLSTM + class weights", "90.7%", "Best of the bunch — focus on the words that matter."),
    ]

    rows = ""
    for i, (name, acc, note) in enumerate(journey):
        winner = i == len(journey) - 1
        tag = '<span class="winner-tag">final pick</span>' if winner else ""
        rows += (
            f'<tr class="{"winner" if winner else ""}">'
            f"<td>{name}{tag}</td>"
            f'<td class="acc">{acc}</td>'
            f"<td>{note}</td>"
            f"</tr>"
        )

    st.markdown(
        f"""
        <table class="journey-table">
            <thead>
                <tr><th>Model</th><th>Validation accuracy</th><th>What I learned</th></tr>
            </thead>
            <tbody>{rows}</tbody>
        </table>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title" style="margin-top:1.8rem;">How a sentence travels through the model</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="pipeline">
            <span class="pipe-step">📝 Raw text</span><span class="pipe-arrow">→</span>
            <span class="pipe-step">🔤 Vectorizer · 10k vocab</span><span class="pipe-arrow">→</span>
            <span class="pipe-step">🧩 Embedding · 32d</span><span class="pipe-arrow">→</span>
            <span class="pipe-step">🔁 BiLSTM · 32 units</span><span class="pipe-arrow">→</span>
            <span class="pipe-step">🎯 Attention</span><span class="pipe-arrow">→</span>
            <span class="pipe-step">📊 Softmax · 6 emotions</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="info-card">
                <h4>📚 The data</h4>
                <p><b>dair-ai/emotion</b> — 16,000 training sentences, 2,000 validation
                and 2,000 test examples, each labelled with one of six emotions.
                The classes are imbalanced, so I used balanced class weights.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="info-card">
                <h4>🧠 Why attention?</h4>
                <p>Not every word matters equally. Attention lets the model weigh
                the emotional words more heavily — words like <i>beloved</i>,
                <i>helpless</i> or <i>furious</i> pull the prediction in the
                right direction.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="info-card">
                <h4>⚠️ Honest limitations</h4>
                <ul>
                    <li>Sarcasm and irony are still tough.</li>
                    <li>Mixed feelings get squeezed into one label.</li>
                    <li>Very short texts carry little signal.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title" style="margin-top:1.8rem;">Built with</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="tech-badges">
            <span class="tech-badge">Python</span>
            <span class="tech-badge">TensorFlow / Keras</span>
            <span class="tech-badge">Streamlit</span>
            <span class="tech-badge">Hugging Face Datasets</span>
            <span class="tech-badge">scikit-learn</span>
            <span class="tech-badge">Pandas</span>
            <span class="tech-badge">NumPy</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="info-card" style="margin-top:1.4rem;">
            <h4>👋 A note from the builder</h4>
            <p>I'm Vinay Mehta, and this started as a notebook experiment to see if a
            small sequence model could actually understand feelings. It ended with an
            Attention BiLSTM and this little app. If you enjoyed it, feel free to
            fork the repo and try your own sentences.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="footer">
        Built with 🖤 by <b>Vinay Mehta</b><br>
        TensorFlow · Keras · Streamlit · dair-ai/emotion dataset
    </div>
    """,
    unsafe_allow_html=True,
)
