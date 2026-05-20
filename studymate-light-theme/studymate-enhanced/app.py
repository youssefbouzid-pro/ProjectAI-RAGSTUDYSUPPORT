import os
import re
import json
import tempfile
import streamlit as st
from dotenv import load_dotenv

from rag.loader import load_documents
from rag.chunking import split_documents
from rag.embeddings import get_embeddings
from rag.vectorstore import create_vectorstore
from rag.retriever import get_retriever
from rag.generator import get_llm, generate_answer

load_dotenv()

# ══════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════
st.set_page_config(
    page_title="StudyMate AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ══════════════════════════════════════════════
# DESIGN SYSTEM — CSS  (Light Theme Redesign)
# ══════════════════════════════════════════════
st.markdown("""
<style>
/* ── Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

/* ── Design Tokens — Light Theme ── */
:root {
  /* Backgrounds */
  --bg-base:        #f6f7fb;
  --bg-surface:     #ffffff;
  --bg-elevated:    #f0f2f8;
  --bg-hover:       #eaecf5;
  --bg-card:        #ffffff;

  /* Borders */
  --border-subtle:  rgba(99,102,241,0.10);
  --border-mid:     rgba(99,102,241,0.18);
  --border-accent:  rgba(99,102,241,0.38);

  /* Brand */
  --indigo:         #4f52e8;
  --indigo-light:   #6366f1;
  --indigo-pale:    #eef0fe;
  --violet:         #7c3aed;
  --violet-light:   #8b5cf6;
  --violet-pale:    #f3effe;
  --cyan:           #0891b2;
  --emerald:        #059669;
  --rose:           #e11d48;
  --amber:          #d97706;

  /* Text */
  --text-primary:   #111827;
  --text-secondary: #374151;
  --text-muted:     #6b7280;
  --text-faint:     #9ca3af;

  /* Radius */
  --radius-sm:  8px;
  --radius-md:  12px;
  --radius-lg:  16px;
  --radius-xl:  22px;

  /* Shadows — soft and airy */
  --shadow-xs:  0 1px 3px rgba(15,23,42,0.06), 0 1px 2px rgba(15,23,42,0.04);
  --shadow-sm:  0 2px 8px rgba(15,23,42,0.07), 0 1px 3px rgba(15,23,42,0.05);
  --shadow-md:  0 4px 16px rgba(15,23,42,0.08), 0 2px 6px rgba(15,23,42,0.04);
  --shadow-lg:  0 8px 32px rgba(15,23,42,0.10), 0 4px 12px rgba(15,23,42,0.05);
  --shadow-glow:0 0 0 3px rgba(99,102,241,0.14);
}

/* ── Reset & Base ── */
html, body, [class*="css"] {
  font-family: 'DM Sans', sans-serif !important;
  -webkit-font-smoothing: antialiased;
  color: var(--text-primary) !important;
}

.stApp {
  background: var(--bg-base) !important;
  min-height: 100vh;
}

header[data-testid="stHeader"] { display: none !important; }

.block-container {
  padding-top: 2rem !important;
  padding-left: 2.2rem !important;
  padding-right: 2.2rem !important;
  max-width: 1120px !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
  background: var(--bg-surface) !important;
  border-right: 1px solid var(--border-subtle) !important;
  box-shadow: 2px 0 12px rgba(15,23,42,0.05) !important;
}
[data-testid="stSidebar"] > div:first-child {
  padding-top: 0 !important;
}
[data-testid="stSidebar"] * {
  color: var(--text-secondary) !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb {
  background: rgba(99,102,241,0.18);
  border-radius: 99px;
}
::-webkit-scrollbar-thumb:hover {
  background: rgba(99,102,241,0.35);
}

/* ── Buttons ── */
.stButton > button {
  font-family: 'DM Sans', sans-serif !important;
  font-weight: 600 !important;
  font-size: 0.875rem !important;
  letter-spacing: 0.005em !important;
  border-radius: var(--radius-md) !important;
  border: none !important;
  padding: 0.6rem 1.5rem !important;
  background: linear-gradient(135deg, var(--indigo) 0%, var(--violet) 100%) !important;
  color: white !important;
  transition: all 0.17s cubic-bezier(0.4,0,0.2,1) !important;
  box-shadow: 0 2px 8px rgba(79,82,232,0.22), 0 1px 3px rgba(79,82,232,0.12) !important;
}
.stButton > button:hover {
  transform: translateY(-1px) !important;
  box-shadow: 0 6px 20px rgba(79,82,232,0.30), 0 2px 6px rgba(79,82,232,0.15) !important;
  filter: brightness(1.05) !important;
}
.stButton > button:active {
  transform: translateY(0) scale(0.99) !important;
  box-shadow: 0 1px 4px rgba(79,82,232,0.18) !important;
}

/* ── Inputs ── */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
  background: var(--bg-surface) !important;
  border: 1.5px solid var(--border-mid) !important;
  border-radius: var(--radius-md) !important;
  color: var(--text-primary) !important;
  font-family: 'DM Sans', sans-serif !important;
  font-size: 0.9rem !important;
  transition: border-color 0.18s, box-shadow 0.18s !important;
  box-shadow: var(--shadow-xs) !important;
}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
  border-color: var(--indigo-light) !important;
  box-shadow: var(--shadow-glow), var(--shadow-xs) !important;
  outline: none !important;
}
.stTextInput > div > div > input::placeholder,
.stTextArea > div > div > textarea::placeholder {
  color: var(--text-faint) !important;
}
.stTextInput label, .stTextArea label {
  color: var(--text-muted) !important;
  font-size: 0.78rem !important;
  font-weight: 600 !important;
  letter-spacing: 0.05em !important;
  text-transform: uppercase !important;
}

/* ── Selectbox ── */
.stSelectbox > div > div {
  background: var(--bg-surface) !important;
  border: 1.5px solid var(--border-mid) !important;
  border-radius: var(--radius-md) !important;
  color: var(--text-primary) !important;
  box-shadow: var(--shadow-xs) !important;
}
.stSelectbox > div > div:focus-within {
  border-color: var(--indigo-light) !important;
  box-shadow: var(--shadow-glow) !important;
}
.stSelectbox label {
  color: var(--text-muted) !important;
  font-size: 0.78rem !important;
  font-weight: 600 !important;
  letter-spacing: 0.05em !important;
  text-transform: uppercase !important;
}

/* ── Checkboxes ── */
.stCheckbox label {
  color: var(--text-secondary) !important;
  font-size: 0.88rem !important;
}

/* ── Radio ── */
.stRadio label {
  color: var(--text-muted) !important;
  font-size: 0.78rem !important;
  font-weight: 600 !important;
  letter-spacing: 0.05em !important;
  text-transform: uppercase !important;
}
.stRadio > div {
  gap: 0.5rem !important;
  flex-wrap: wrap !important;
}
.stRadio > div > label {
  background: var(--bg-surface) !important;
  border: 1.5px solid var(--border-mid) !important;
  border-radius: var(--radius-sm) !important;
  padding: 0.45rem 1rem !important;
  transition: all 0.16s ease !important;
  color: var(--text-secondary) !important;
  text-transform: none !important;
  letter-spacing: 0 !important;
  font-weight: 500 !important;
  font-size: 0.875rem !important;
  box-shadow: var(--shadow-xs) !important;
}
.stRadio > div > label:hover {
  background: var(--indigo-pale) !important;
  border-color: var(--indigo-light) !important;
  color: var(--indigo) !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
  background: var(--bg-surface) !important;
  border: 2px dashed rgba(99,102,241,0.25) !important;
  border-radius: var(--radius-lg) !important;
  padding: 0.8rem !important;
  transition: border-color 0.2s, background 0.2s !important;
  box-shadow: var(--shadow-xs) !important;
}
[data-testid="stFileUploader"]:hover {
  border-color: var(--indigo-light) !important;
  background: var(--indigo-pale) !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] {
  color: var(--text-muted) !important;
}

/* ── Progress ── */
.stProgress > div {
  background: var(--bg-elevated) !important;
  border-radius: 99px !important;
  height: 6px !important;
  box-shadow: inset 0 1px 2px rgba(15,23,42,0.06) !important;
}
.stProgress > div > div {
  background: linear-gradient(90deg, var(--indigo), var(--violet)) !important;
  border-radius: 99px !important;
  transition: width 0.4s ease !important;
  box-shadow: 0 1px 4px rgba(79,82,232,0.25) !important;
}

/* ── Expander ── */
details {
  background: var(--bg-surface) !important;
  border: 1px solid var(--border-subtle) !important;
  border-radius: var(--radius-md) !important;
  overflow: hidden !important;
  box-shadow: var(--shadow-xs) !important;
}
details > summary {
  color: var(--text-secondary) !important;
  font-weight: 600 !important;
  font-size: 0.875rem !important;
  padding: 0.85rem 1rem !important;
}
details[open] > summary {
  border-bottom: 1px solid var(--border-subtle) !important;
  background: var(--bg-elevated) !important;
}

/* ── Alerts ── */
.stSuccess > div {
  background: #f0fdf4 !important;
  border: 1px solid #bbf7d0 !important;
  border-radius: var(--radius-md) !important;
  color: #166534 !important;
  font-size: 0.88rem !important;
}
.stInfo > div {
  background: #eff6ff !important;
  border: 1px solid #bfdbfe !important;
  border-radius: var(--radius-md) !important;
  color: #1e40af !important;
  font-size: 0.88rem !important;
}
.stError > div {
  background: #fff1f2 !important;
  border: 1px solid #fecdd3 !important;
  border-radius: var(--radius-md) !important;
  color: #9f1239 !important;
  font-size: 0.88rem !important;
}
.stWarning > div {
  background: #fffbeb !important;
  border: 1px solid #fde68a !important;
  border-radius: var(--radius-md) !important;
  color: #92400e !important;
  font-size: 0.88rem !important;
}

/* ── Metrics ── */
[data-testid="stMetric"] {
  background: var(--bg-surface) !important;
  border: 1px solid var(--border-subtle) !important;
  border-radius: var(--radius-lg) !important;
  padding: 1.2rem 1.4rem !important;
  box-shadow: var(--shadow-sm) !important;
  transition: box-shadow 0.18s, transform 0.18s !important;
}
[data-testid="stMetric"]:hover {
  box-shadow: var(--shadow-md) !important;
  transform: translateY(-1px) !important;
}
[data-testid="stMetricValue"] {
  color: var(--indigo) !important;
  font-weight: 700 !important;
}
[data-testid="stMetricLabel"] {
  color: var(--text-muted) !important;
  font-size: 0.75rem !important;
  text-transform: uppercase !important;
  letter-spacing: 0.06em !important;
  font-weight: 600 !important;
}

/* ── Download button ── */
.stDownloadButton > button {
  background: var(--bg-surface) !important;
  border: 1.5px solid var(--border-accent) !important;
  color: var(--indigo) !important;
  font-weight: 600 !important;
  border-radius: var(--radius-md) !important;
  box-shadow: var(--shadow-xs) !important;
  transition: all 0.17s ease !important;
}
.stDownloadButton > button:hover {
  background: var(--indigo-pale) !important;
  border-color: var(--indigo-light) !important;
  transform: translateY(-1px) !important;
  box-shadow: var(--shadow-sm) !important;
}

/* ── Divider ── */
hr {
  border: none !important;
  border-top: 1px solid var(--border-subtle) !important;
  margin: 1.2rem 0 !important;
}

/* ── Spinner ── */
.stSpinner > div > div {
  border-top-color: var(--indigo) !important;
}

/* ── Sidebar section labels ── */
.sidebar-label {
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--text-faint);
  padding: 0.3rem 0.8rem;
  margin-top: 0.5rem;
}

/* ── Markdown text ── */
.stMarkdown p, .stMarkdown li {
  color: var(--text-secondary) !important;
}
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
  color: var(--text-primary) !important;
}
.stMarkdown strong {
  color: var(--text-primary) !important;
}

/* ── Ensure main content text is legible ── */
p, span, div, li {
  color: var(--text-secondary);
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════
# UI COMPONENT LIBRARY
# ══════════════════════════════════════════════

def page_header(icon: str, title: str, subtitle: str):
    st.markdown(f"""
    <div style="
      display:flex; align-items:center; gap:1.1rem;
      background:linear-gradient(120deg, #ffffff 0%, #f5f6fe 100%);
      border:1px solid var(--border-subtle);
      border-radius:var(--radius-xl);
      padding:1.5rem 1.8rem;
      margin-bottom:1.6rem;
      box-shadow:0 2px 8px rgba(15,23,42,0.07);
    ">
      <div style="
        width:48px;height:48px;
        background:linear-gradient(135deg,var(--indigo),var(--violet));
        border-radius:14px;
        display:flex;align-items:center;justify-content:center;
        font-size:1.4rem;
        box-shadow:0 4px 14px rgba(79,82,232,0.28);
        flex-shrink:0;
      ">{icon}</div>
      <div>
        <h1 style="
          margin:0;padding:0;
          font-size:1.45rem;font-weight:700;
          color:var(--text-primary);
          line-height:1.2;
        ">{title}</h1>
        <p style="color:var(--text-muted);margin:0.25rem 0 0;font-size:0.875rem;">{subtitle}</p>
      </div>
    </div>
    """, unsafe_allow_html=True)


def info_card(content: str, accent: str = "#4f52e8", icon: str = ""):
    icon_html = f'<span style="margin-right:0.5rem;">{icon}</span>' if icon else ""
    st.markdown(f"""
    <div style="
      background:var(--bg-surface);
      border:1px solid var(--border-subtle);
      border-left:3px solid {accent};
      border-radius:var(--radius-md);
      padding:1.1rem 1.3rem;
      color:var(--text-secondary);
      line-height:1.75;
      font-size:0.92rem;
      margin-bottom:0.75rem;
      box-shadow:0 1px 3px rgba(15,23,42,0.05);
    ">{icon_html}{content}</div>
    """, unsafe_allow_html=True)


def section_label(text: str):
    st.markdown(f"""
    <p style="
      color:var(--text-faint);
      font-size:0.7rem;
      font-weight:700;
      letter-spacing:0.1em;
      text-transform:uppercase;
      margin:1.2rem 0 0.5rem;
    ">{text}</p>
    """, unsafe_allow_html=True)


def stat_pill(label: str, value: str, color: str = "#4f52e8"):
    st.markdown(f"""
    <div style="
      display:inline-flex;align-items:center;gap:0.5rem;
      background:var(--indigo-pale);
      border:1px solid rgba(99,102,241,0.22);
      border-radius:99px;
      padding:0.3rem 0.85rem;
      font-size:0.8rem;
    ">
      <span style="color:var(--text-muted);">{label}</span>
      <span style="color:{color};font-weight:700;">{value}</span>
    </div>
    """, unsafe_allow_html=True)


def empty_state(icon: str, title: str, body: str):
    st.markdown(f"""
    <div style="
      text-align:center;
      padding:4rem 2rem;
      color:var(--text-muted);
    ">
      <div style="
        width:72px;height:72px;
        background:var(--bg-surface);
        border:1px solid var(--border-subtle);
        border-radius:20px;
        display:flex;align-items:center;justify-content:center;
        font-size:2rem;
        margin:0 auto 1.2rem;
        box-shadow:0 2px 8px rgba(15,23,42,0.06);
      ">{icon}</div>
      <h3 style="color:var(--text-secondary);font-weight:600;font-size:1.05rem;margin:0 0 0.4rem;">{title}</h3>
      <p style="font-size:0.875rem;max-width:320px;margin:0 auto;line-height:1.6;color:var(--text-muted);">{body}</p>
    </div>
    """, unsafe_allow_html=True)


def score_banner(overall: int, tf_score: int, tf_total: int, sa_score: int, sa_total: int):
    emoji = "🏆" if overall >= 80 else "🎯" if overall >= 60 else "📖"
    msg   = "Outstanding!" if overall >= 80 else "Good work!" if overall >= 60 else "Keep studying!"
    bar_w = overall
    bar_color = "#059669" if overall >= 80 else "#d97706" if overall >= 60 else "#e11d48"
    st.markdown(f"""
    <div style="
      background:linear-gradient(135deg, #f8f9ff 0%, #f3f0ff 100%);
      border:1px solid rgba(99,102,241,0.16);
      border-radius:var(--radius-xl);
      padding:2rem;
      text-align:center;
      margin-bottom:1.2rem;
      box-shadow:0 4px 20px rgba(79,82,232,0.08);
    ">
      <div style="font-size:3rem;line-height:1;margin-bottom:0.5rem;">{emoji}</div>
      <div style="
        font-size:2.8rem;font-weight:800;
        color:var(--indigo);
        line-height:1;margin-bottom:0.2rem;
      ">{overall}%</div>
      <div style="color:var(--text-muted);font-size:1rem;margin-bottom:1.2rem;">{msg}</div>
      <div style="
        background:var(--bg-elevated);
        border-radius:99px;height:8px;
        margin:0 auto 1rem;max-width:400px;
        overflow:hidden;
        box-shadow:inset 0 1px 2px rgba(15,23,42,0.06);
      ">
        <div style="
          width:{bar_w}%;height:100%;
          background:{bar_color};
          border-radius:99px;
          transition:width 0.6s ease;
        "></div>
      </div>
      <div style="
        display:flex;justify-content:center;gap:2rem;
        color:var(--text-muted);font-size:0.82rem;
      ">
        <span>True/False &nbsp;<strong style="color:var(--indigo);">{tf_score}/{tf_total}</strong></span>
        <span>Short Answer &nbsp;<strong style="color:var(--violet-light);">{sa_score}/{sa_total} pts</strong></span>
      </div>
    </div>
    """, unsafe_allow_html=True)


def question_card(num: str, badge: str, badge_color: str, text: str):
    st.markdown(f"""
    <div style="
      background:var(--bg-surface);
      border:1px solid var(--border-subtle);
      border-radius:var(--radius-md);
      padding:1.1rem 1.3rem;
      margin-bottom:0.6rem;
      box-shadow:0 1px 3px rgba(15,23,42,0.05);
      transition:box-shadow 0.16s;
    ">
      <div style="display:flex;align-items:center;gap:0.6rem;margin-bottom:0.55rem;">
        <span style="
          background:{badge_color}18;
          color:{badge_color};
          font-size:0.68rem;font-weight:700;
          letter-spacing:0.06em;text-transform:uppercase;
          padding:0.2rem 0.6rem;
          border-radius:99px;border:1px solid {badge_color}30;
        ">{num}</span>
        <span style="
          color:var(--text-faint);font-size:0.7rem;font-weight:600;
          letter-spacing:0.06em;text-transform:uppercase;
        ">{badge}</span>
      </div>
      <p style="color:var(--text-primary);margin:0;font-size:0.94rem;line-height:1.65;">{text}</p>
    </div>
    """, unsafe_allow_html=True)


def result_badge(is_correct: bool, user_ans: str, correct_ans: str, explanation: str):
    color = "#059669" if is_correct else "#e11d48"
    bg    = "#f0fdf4" if is_correct else "#fff1f2"
    border= "#bbf7d0" if is_correct else "#fecdd3"
    icon  = "✓" if is_correct else "✕"
    label = "Correct" if is_correct else "Incorrect"
    st.markdown(f"""
    <div style="
      background:{bg};
      border:1px solid {border};
      border-radius:var(--radius-sm);
      padding:0.8rem 1rem;
      margin-bottom:0.5rem;
      font-size:0.85rem;
    ">
      <div style="color:{color};font-weight:700;margin-bottom:0.3rem;">
        <span style="
          background:{color}22;
          border-radius:50%;
          padding:0.05rem 0.35rem;
          margin-right:0.4rem;
          font-size:0.78rem;
        ">{icon}</span>{label} &mdash; You said: <em>{user_ans}</em> &nbsp;|&nbsp; Answer: <em>{correct_ans}</em>
      </div>
      <div style="color:var(--text-muted);">💡 {explanation}</div>
    </div>
    """, unsafe_allow_html=True)


def sa_result_badge(score: int, feedback: str, model_answer: str, user_answer: str):
    colors = {0: "#e11d48", 1: "#d97706", 2: "#059669"}
    bgs    = {0: "#fff1f2", 1: "#fffbeb", 2: "#f0fdf4"}
    borders= {0: "#fecdd3", 1: "#fde68a", 2: "#bbf7d0"}
    labels = {0: "Needs Work", 1: "Partial Credit", 2: "Full Credit"}
    c = colors.get(score, "#4f52e8")
    b = bgs.get(score, "#f5f6fe")
    br= borders.get(score, "#c7d2fe")
    l = labels.get(score, "")
    dots = "●" * score + "○" * (2 - score)
    st.markdown(f"""
    <div style="
      background:{b};
      border:1px solid {br};
      border-radius:var(--radius-sm);
      padding:0.9rem 1.1rem;
      margin-bottom:0.5rem;
      font-size:0.85rem;
    ">
      <div style="display:flex;align-items:center;gap:0.6rem;margin-bottom:0.4rem;">
        <span style="color:{c};font-size:1rem;letter-spacing:0.1em;">{dots}</span>
        <span style="color:{c};font-weight:700;">{score}/2 — {l}</span>
      </div>
      <div style="color:var(--text-secondary);margin-bottom:0.5rem;">
        <em>Your answer:</em> {user_answer or "<span style='color:var(--text-faint)'>No answer</span>"}
      </div>
      <div style="color:var(--text-muted);margin-bottom:0.3rem;">📣 {feedback}</div>
      <div style="color:var(--text-faint);font-size:0.8rem;border-top:1px solid rgba(15,23,42,0.07);padding-top:0.4rem;margin-top:0.4rem;">
        Model answer: {model_answer}
      </div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════
# RAG / LLM HELPERS  (unchanged logic)
# ══════════════════════════════════════════════

def get_document_context(retriever, topic: str = "key concepts", k: int = 6) -> str:
    docs = retriever.invoke(topic)
    return "\n\n".join([d.page_content for d in docs])


def generate_quiz_questions(llm, context: str, difficulty: str, num_tf: int, num_sa: int) -> dict:
    prompt = f"""
You are an expert educator. Based on the context below, generate a quiz.

Context:
{context}

Generate exactly:
- {num_tf} True/False questions
- {num_sa} Short Answer questions

Difficulty level: {difficulty}

Return ONLY valid JSON in this exact format (no extra text, no markdown):
{{
  "true_false": [
    {{
      "question": "...",
      "answer": true,
      "explanation": "Brief explanation why."
    }}
  ],
  "short_answer": [
    {{
      "question": "...",
      "model_answer": "Concise ideal answer (1-2 sentences).",
      "key_points": ["point1", "point2"]
    }}
  ]
}}

Rules:
- True/False answers must be boolean true or false
- Short answers should be verifiable from the context
- Difficulty {difficulty}: {"use straightforward factual recall" if difficulty=="Easy" else "use application and understanding" if difficulty=="Medium" else "use analysis and synthesis"}
- Do NOT include any text outside the JSON
"""
    response = llm.invoke(prompt)
    raw = re.sub(r"^```[a-z]*\n?", "", response.content.strip())
    raw = re.sub(r"\n?```$", "", raw)
    return json.loads(raw)


def generate_white_test(llm, context, difficulty, num_tf, num_sa, doc_name) -> dict:
    return generate_quiz_questions(llm, context, difficulty, num_tf, num_sa)


def grade_short_answer(llm, question: str, model_answer: str, user_answer: str) -> dict:
    prompt = f"""
You are grading a student's short answer.
Question: {question}
Model answer: {model_answer}
Student answer: {user_answer}

Score 0-2: 2=correct, 1=partial, 0=wrong.
Return ONLY JSON: {{"score": 1, "feedback": "One sentence."}}
"""
    response = llm.invoke(prompt)
    raw = re.sub(r"^```[a-z]*\n?", "", response.content.strip())
    raw = re.sub(r"\n?```$", "", raw)
    return json.loads(raw)


# ══════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════
_defaults = {
    "doc_loaded": False, "retriever": None, "llm": None,
    "vectorstore": None, "doc_name": "", "chunks": [],
    "quiz_data": None, "quiz_submitted": False,
    "tf_answers": {}, "sa_answers": {}, "quiz_results": None,
    "test_data": None, "test_generated": False, "test_config": {},
}
for _k, _v in _defaults.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


# ══════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════
with st.sidebar:
    # Brand
    st.markdown("""
    <div style="
      padding:1.6rem 1.2rem 1rem;
      border-bottom:1px solid var(--border-subtle);
      margin-bottom:0.5rem;
    ">
      <div style="display:flex;align-items:center;gap:0.75rem;">
        <div style="
          width:36px;height:36px;
          background:linear-gradient(135deg,#4f52e8,#7c3aed);
          border-radius:10px;
          display:flex;align-items:center;justify-content:center;
          font-size:1.1rem;
          box-shadow:0 3px 10px rgba(79,82,232,0.28);
        ">📚</div>
        <div>
          <div style="color:var(--indigo);font-weight:800;font-size:1rem;line-height:1;">StudyMate AI</div>
          <div style="color:var(--text-faint);font-size:0.68rem;font-weight:500;letter-spacing:0.05em;text-transform:uppercase;">RAG Learning Platform</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Navigation
    st.markdown('<div class="sidebar-label">Navigation</div>', unsafe_allow_html=True)
    page = st.radio(
        "nav",
        ["💬  Document Q&A", "🧠  Quiz Mode", "📝  White Test"],
        label_visibility="collapsed"
    )

    st.markdown('<div style="height:1px;background:var(--border-subtle);margin:1rem 0;"></div>', unsafe_allow_html=True)

    # Upload
    st.markdown('<div class="sidebar-label">Document</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"], label_visibility="collapsed")

    if uploaded_file and not st.session_state.doc_loaded:
        with st.spinner("Indexing document…"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                pdf_path = tmp.name
            documents   = load_documents(pdf_path)
            chunks      = split_documents(documents)
            embeddings  = get_embeddings()
            vectorstore = create_vectorstore(chunks, embeddings)
            retriever   = get_retriever(vectorstore)
            llm         = get_llm()

            st.session_state.retriever   = retriever
            st.session_state.llm         = llm
            st.session_state.vectorstore = vectorstore
            st.session_state.doc_loaded  = True
            st.session_state.doc_name    = uploaded_file.name
            st.session_state.chunks      = chunks
            st.session_state.quiz_data   = None
            st.session_state.quiz_submitted = False
            st.session_state.test_data   = None
            st.session_state.test_generated = False
            try: os.remove(pdf_path)
            except: pass
        st.success("✅ Document ready!")

    if st.session_state.doc_loaded:
        st.markdown(f"""
        <div style="
          background:var(--indigo-pale);
          border:1px solid rgba(79,82,232,0.18);
          border-radius:var(--radius-md);
          padding:0.8rem 1rem;
          margin-top:0.5rem;
        ">
          <div style="color:var(--indigo);font-size:0.7rem;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;margin-bottom:0.35rem;">Active</div>
          <div style="
            color:var(--text-secondary);
            font-size:0.78rem;
            white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
            margin-bottom:0.3rem;
          ">📄 {st.session_state.doc_name}</div>
          <div style="color:var(--text-muted);font-size:0.7rem;">{len(st.session_state.chunks)} chunks indexed</div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("↩ Clear document", use_container_width=True):
            for k, v in _defaults.items():
                st.session_state[k] = v
            st.rerun()

    # Footer
    st.markdown("""
    <div style="
      position:absolute;bottom:1rem;left:0;right:0;
      text-align:center;
      color:var(--text-faint);
      font-size:0.68rem;
      letter-spacing:0.04em;
    ">StudyMate AI &mdash; v2.0</div>
    """, unsafe_allow_html=True)
# ══════════════════════════════════════════════
if page == "💬  Document Q&A":
    page_header("💬", "Document Q&A", "Ask anything about your uploaded PDF — powered by RAG")

    if not st.session_state.doc_loaded:
        empty_state("📂", "No document loaded", "Upload a PDF in the sidebar to start asking questions about its content.")
    else:
        question = st.text_input(
            "Your question",
            placeholder="e.g.  What are the main concepts explained in this document?",
        )

        if question:
            with st.spinner("Thinking…"):
                answer, docs = generate_answer(
                    st.session_state.llm,
                    st.session_state.retriever,
                    question
                )

            st.markdown("""
            <div style="
              background:linear-gradient(135deg, #f8f9ff 0%, #f3f0ff 100%);
              border:1px solid rgba(99,102,241,0.15);
              border-radius:var(--radius-lg);
              padding:1.4rem 1.6rem;
              margin-bottom:1rem;
              box-shadow:0 2px 10px rgba(79,82,232,0.07);
            ">
              <div style="
                color:var(--indigo);font-size:0.7rem;font-weight:700;
                letter-spacing:0.08em;text-transform:uppercase;margin-bottom:0.7rem;
              ">✦ AI Answer</div>
            """ + f'<div style="color:var(--text-primary);line-height:1.8;font-size:0.93rem;">{answer}</div></div>',
            unsafe_allow_html=True)

            with st.expander(f"📎  Retrieved context ({len(docs)} chunks)"):
                for i, doc in enumerate(docs, 1):
                    st.markdown(f"""
                    <div style="
                      background:var(--bg-surface);
                      border:1px solid var(--border-subtle);
                      border-radius:var(--radius-sm);
                      padding:0.8rem 1rem;
                      margin-bottom:0.6rem;
                      box-shadow:0 1px 3px rgba(15,23,42,0.04);
                    ">
                      <div style="color:var(--text-faint);font-size:0.7rem;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;margin-bottom:0.4rem;">Chunk {i}</div>
                      <pre style="color:var(--text-secondary);font-family:'DM Mono',monospace;font-size:0.78rem;white-space:pre-wrap;margin:0;line-height:1.6;">{doc.page_content[:700]}</pre>
                    </div>
                    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════
# PAGE — QUIZ MODE
# ══════════════════════════════════════════════
elif page == "🧠  Quiz Mode":
    page_header("🧠", "Quiz Mode", "AI-generated True/False & Short Answer questions from your document")

    if not st.session_state.doc_loaded:
        empty_state("🧠", "No document loaded", "Upload a PDF in the sidebar to generate a quiz.")

    # ── Config panel ──
    elif not st.session_state.quiz_data:
        section_label("Quiz Settings")
        c1, c2, c3 = st.columns(3)
        with c1: difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"])
        with c2: num_tf = st.selectbox("True / False", [3, 4, 5, 6, 8], index=1)
        with c3: num_sa = st.selectbox("Short Answer", [2, 3, 4, 5], index=1)

        topic = st.text_input(
            "Topic focus  (optional)",
            placeholder="Leave blank to cover the whole document, or enter a specific topic…"
        )

        st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)

        if st.button("✦ Generate Quiz", use_container_width=True):
            with st.spinner("Generating questions…"):
                context = get_document_context(
                    st.session_state.retriever,
                    topic.strip() or "key concepts summary overview"
                )
                quiz = generate_quiz_questions(st.session_state.llm, context, difficulty, num_tf, num_sa)
                st.session_state.quiz_data      = quiz
                st.session_state.quiz_submitted = False
                st.session_state.tf_answers     = {}
                st.session_state.sa_answers     = {}
                st.session_state.quiz_results   = None
            st.rerun()

    # ── Quiz questions ──
    else:
        quiz  = st.session_state.quiz_data
        tf_qs = quiz.get("true_false", [])
        sa_qs = quiz.get("short_answer", [])
        total = len(tf_qs) + len(sa_qs)
        answered = len([v for v in st.session_state.tf_answers.values()
                        if v is not None]) + \
                   len([v for v in st.session_state.sa_answers.values()
                        if v and v.strip()])

        # Progress
        pct = answered / total if total else 0
        st.markdown(f"""
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.4rem;">
          <span style="color:var(--text-muted);font-size:0.78rem;font-weight:600;letter-spacing:0.04em;text-transform:uppercase;">Progress</span>
          <span style="color:var(--indigo);font-size:0.82rem;font-weight:700;">{answered} / {total}</span>
        </div>
        """, unsafe_allow_html=True)
        st.progress(pct)
        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

        # ── True/False ──
        if tf_qs:
            section_label("Section A — True / False")
            for i, q in enumerate(tf_qs):
                question_card(f"Q{i+1}", "True / False", "#6366f1", q["question"])
                if not st.session_state.quiz_submitted:
                    pick = st.radio(
                        f"tf_{i}", ["True", "False"],
                        key=f"tf_radio_{i}",
                        label_visibility="collapsed",
                        horizontal=True
                    )
                    st.session_state.tf_answers[i] = (pick == "True")
                else:
                    user = st.session_state.tf_answers.get(i)
                    correct = q["answer"]
                    result_badge(
                        user == correct,
                        "True" if user else "False",
                        "True" if correct else "False",
                        q.get("explanation", "")
                    )

        # ── Short Answer ──
        if sa_qs:
            section_label("Section B — Short Answer")
            for i, q in enumerate(sa_qs):
                question_card(f"Q{len(tf_qs)+i+1}", "Short Answer", "#8b5cf6", q["question"])
                if not st.session_state.quiz_submitted:
                    ans = st.text_area(
                        f"sa_{i}", placeholder="Write your answer here…",
                        key=f"sa_text_{i}", label_visibility="collapsed", height=80
                    )
                    st.session_state.sa_answers[i] = ans
                else:
                    results = st.session_state.quiz_results
                    if results and "sa_grades" in results and i < len(results["sa_grades"]):
                        g = results["sa_grades"][i]
                        sa_result_badge(
                            g.get("score", 0), g.get("feedback", ""),
                            q.get("model_answer", ""),
                            st.session_state.sa_answers.get(i, "")
                        )

        st.markdown("---")
        c1, c2 = st.columns(2)

        if not st.session_state.quiz_submitted:
            with c1:
                if st.button("✅  Submit Quiz", use_container_width=True):
                    with st.spinner("Grading…"):
                        tf_score = sum(
                            1 for i, q in enumerate(tf_qs)
                            if st.session_state.tf_answers.get(i) == q["answer"]
                        )
                        sa_grades = []
                        for i, q in enumerate(sa_qs):
                            ua = st.session_state.sa_answers.get(i, "")
                            if ua.strip():
                                g = grade_short_answer(st.session_state.llm, q["question"], q["model_answer"], ua)
                            else:
                                g = {"score": 0, "feedback": "No answer provided."}
                            sa_grades.append(g)
                        st.session_state.quiz_results = {
                            "tf_score": tf_score, "tf_total": len(tf_qs),
                            "sa_score": sum(g["score"] for g in sa_grades),
                            "sa_total": len(sa_qs) * 2, "sa_grades": sa_grades,
                        }
                        st.session_state.quiz_submitted = True
                    st.rerun()
            with c2:
                if st.button("🔄  New Quiz", use_container_width=True):
                    for k in ["quiz_data","quiz_submitted","tf_answers","sa_answers","quiz_results"]:
                        st.session_state[k] = _defaults[k]
                    st.rerun()
        else:
            r = st.session_state.quiz_results
            tf_pct = int(r["tf_score"] / r["tf_total"] * 100) if r["tf_total"] else 0
            sa_pct = int(r["sa_score"] / r["sa_total"] * 100) if r["sa_total"] else 0
            overall = int((r["tf_score"] + r["sa_score"]) / (r["tf_total"] + r["sa_total"] * 0.5) * 50) \
                      if (r["tf_total"] + r["sa_total"]) else 0
            overall = min(100, int(
                (r["tf_score"] / max(r["tf_total"],1) + r["sa_score"] / max(r["sa_total"],1)) / 2 * 100
            ))
            score_banner(overall, r["tf_score"], r["tf_total"], r["sa_score"], r["sa_total"])
            with c1:
                if st.button("🔄  New Quiz", use_container_width=True):
                    for k in ["quiz_data","quiz_submitted","tf_answers","sa_answers","quiz_results"]:
                        st.session_state[k] = _defaults[k]
                    st.rerun()
            with c2:
                if st.button("↩  Retry Same", use_container_width=True):
                    for k in ["quiz_submitted","tf_answers","sa_answers","quiz_results"]:
                        st.session_state[k] = _defaults[k]
                    st.rerun()


# ══════════════════════════════════════════════
# PAGE — WHITE TEST
# ══════════════════════════════════════════════
elif page == "📝  White Test":
    page_header("📝", "White Test Generator", "Generate a clean, printable exam sheet from your document")

    if not st.session_state.doc_loaded:
        empty_state("📝", "No document loaded", "Upload a PDF in the sidebar to generate a white test.")

    elif not st.session_state.test_generated:
        section_label("Test Settings")
        c1, c2, c3 = st.columns(3)
        with c1: difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"], key="td")
        with c2: num_tf = st.selectbox("True / False", [4, 5, 6, 8, 10], index=1, key="ttf")
        with c3: num_sa = st.selectbox("Short Answer", [3, 4, 5, 6], index=1, key="tsa")

        c4, c5 = st.columns(2)
        with c4: student_name_field = st.checkbox("Include Name / Date fields", value=True)
        with c5: show_instructions   = st.checkbox("Include Instructions", value=True)

        topic = st.text_input(
            "Topic focus  (optional)",
            placeholder="Leave blank for full document coverage…",
            key="tt"
        )

        st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)

        if st.button("📄  Generate White Test", use_container_width=True):
            with st.spinner("Generating exam questions…"):
                context = get_document_context(
                    st.session_state.retriever,
                    topic.strip() or "key concepts summary overview"
                )
                test = generate_white_test(
                    st.session_state.llm, context, difficulty, num_tf, num_sa,
                    st.session_state.doc_name
                )
                st.session_state.test_data      = test
                st.session_state.test_generated = True
                st.session_state.test_config    = {
                    "difficulty": difficulty,
                    "student_name_field": student_name_field,
                    "show_instructions": show_instructions,
                    "topic": topic,
                }
            st.rerun()

    else:
        test = st.session_state.test_data
        cfg  = st.session_state.test_config
        tf_qs = test.get("true_false", [])
        sa_qs = test.get("short_answer", [])
        total = len(tf_qs) + len(sa_qs)

        # ── Exam sheet ──
        name_row = ""
        if cfg.get("student_name_field"):
            name_row = """
            <div style="display:flex;gap:2rem;margin-bottom:1.2rem;">
              <div style="flex:1;border-bottom:1.5px solid #cbd5e1;padding-bottom:6px;">
                <span style="color:#64748b;font-size:0.78rem;font-weight:600;letter-spacing:0.05em;">NAME</span>
              </div>
              <div style="width:160px;border-bottom:1.5px solid #cbd5e1;padding-bottom:6px;">
                <span style="color:#64748b;font-size:0.78rem;font-weight:600;letter-spacing:0.05em;">DATE</span>
              </div>
            </div>"""

        instr_block = ""
        if cfg.get("show_instructions"):
            instr_block = """
            <div style="
              background:#eff6ff;
              border:1px solid #bfdbfe;
              border-radius:8px;
              padding:0.85rem 1.1rem;
              margin-bottom:1.4rem;
              color:#1e40af;
              font-size:0.83rem;
              line-height:1.6;
            ">
              <strong style="color:#1e40af;">📋 Instructions:</strong> &nbsp;
              Read each question carefully. For True/False, circle <strong>T</strong> or <strong>F</strong>.
              For short answer, write a clear, concise response in the space provided.
            </div>"""

        tf_html = ""
        for i, q in enumerate(tf_qs):
            tf_html += f"""
            <div style="
              display:flex;align-items:flex-start;gap:1rem;
              padding:0.9rem 0;
              border-bottom:1px solid #e2e8f0;
            ">
              <div style="
                min-width:28px;height:28px;
                background:#eef0fe;
                border-radius:6px;
                display:flex;align-items:center;justify-content:center;
                color:#4f52e8;font-size:0.72rem;font-weight:800;
                flex-shrink:0;margin-top:2px;
              ">Q{i+1}</div>
              <div style="flex:1;">
                <p style="color:#111827;margin:0 0 0.6rem;font-size:0.92rem;line-height:1.6;">{q['question']}</p>
                <div style="display:flex;gap:1rem;">
                  <span style="
                    border:1.5px solid #cbd5e1;border-radius:50%;
                    width:28px;height:28px;
                    display:flex;align-items:center;justify-content:center;
                    color:#64748b;font-size:0.78rem;font-weight:700;
                  ">T</span>
                  <span style="
                    border:1.5px solid #cbd5e1;border-radius:50%;
                    width:28px;height:28px;
                    display:flex;align-items:center;justify-content:center;
                    color:#64748b;font-size:0.78rem;font-weight:700;
                  ">F</span>
                </div>
              </div>
            </div>"""

        sa_html = ""
        for i, q in enumerate(sa_qs):
            sa_html += f"""
            <div style="padding:1rem 0;border-bottom:1px solid #e2e8f0;">
              <div style="display:flex;align-items:flex-start;gap:1rem;margin-bottom:0.8rem;">
                <div style="
                  min-width:28px;height:28px;
                  background:#f3effe;
                  border-radius:6px;
                  display:flex;align-items:center;justify-content:center;
                  color:#7c3aed;font-size:0.72rem;font-weight:800;
                  flex-shrink:0;margin-top:2px;
                ">Q{len(tf_qs)+i+1}</div>
                <p style="color:#111827;margin:0;font-size:0.92rem;line-height:1.6;">{q['question']}</p>
              </div>
              <div style="margin-left:2.5rem;">
                <div style="border-bottom:1.5px solid #cbd5e1;height:28px;margin-bottom:4px;"></div>
                <div style="border-bottom:1.5px solid #cbd5e1;height:28px;margin-bottom:4px;"></div>
                <div style="border-bottom:1.5px solid #cbd5e1;height:28px;"></div>
              </div>
            </div>"""

        st.markdown(f"""
        <div style="
          background:#ffffff;
          border:1px solid rgba(99,102,241,0.13);
          border-radius:var(--radius-xl);
          padding:2rem 2.4rem;
          margin-bottom:1.4rem;
          box-shadow:0 4px 24px rgba(15,23,42,0.08), 0 1px 4px rgba(15,23,42,0.05);
        ">
          <!-- Header -->
          <div style="
            display:flex;justify-content:space-between;align-items:flex-start;
            padding-bottom:1.2rem;
            border-bottom:2px solid rgba(99,102,241,0.15);
            margin-bottom:1.4rem;
          ">
            <div>
              <h2 style="color:#111827;margin:0;font-size:1.25rem;font-weight:800;">📝 Exam Paper</h2>
              <p style="color:#64748b;margin:0.25rem 0 0;font-size:0.8rem;">
                {st.session_state.doc_name}
              </p>
            </div>
            <div style="text-align:right;">
              <div style="
                background:#eef0fe;
                border:1px solid rgba(79,82,232,0.22);
                border-radius:99px;
                padding:0.25rem 0.8rem;
                font-size:0.72rem;font-weight:700;
                color:#4f52e8;letter-spacing:0.05em;text-transform:uppercase;
              ">{cfg.get('difficulty','Medium')}</div>
              <div style="color:#475569;font-size:0.72rem;margin-top:0.4rem;">{total} questions</div>
            </div>
          </div>

          {name_row}
          {instr_block}

          <!-- Section A -->
          <div style="margin-bottom:1.8rem;">
            <div style="
              display:flex;align-items:center;gap:0.6rem;
              margin-bottom:0.8rem;
            ">
              <div style="
                background:#eef0fe;
                border:1px solid rgba(79,82,232,0.22);
                border-radius:6px;
                padding:0.2rem 0.6rem;
                font-size:0.7rem;font-weight:800;
                color:#4f52e8;letter-spacing:0.06em;text-transform:uppercase;
              ">Section A</div>
              <span style="color:#64748b;font-size:0.82rem;">True / False &nbsp;·&nbsp; {len(tf_qs)} questions</span>
            </div>
            {tf_html}
          </div>

          <!-- Section B -->
          <div>
            <div style="
              display:flex;align-items:center;gap:0.6rem;
              margin-bottom:0.8rem;
            ">
              <div style="
                background:#f3effe;
                border:1px solid rgba(124,58,237,0.22);
                border-radius:6px;
                padding:0.2rem 0.6rem;
                font-size:0.7rem;font-weight:800;
                color:#7c3aed;letter-spacing:0.06em;text-transform:uppercase;
              ">Section B</div>
              <span style="color:#64748b;font-size:0.82rem;">Short Answer &nbsp;·&nbsp; {len(sa_qs)} questions</span>
            </div>
            {sa_html}
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Answer key
        with st.expander("🔑  Answer Key  (Teacher Only)"):
            st.markdown("**Section A — True / False**")
            for i, q in enumerate(tf_qs):
                ans = "✅ True" if q["answer"] else "✅ False"
                st.markdown(f"**Q{i+1}:** {ans}  \n_{q.get('explanation','')}_")
            st.markdown("---")
            st.markdown("**Section B — Short Answer**")
            for i, q in enumerate(sa_qs):
                st.markdown(f"**Q{len(tf_qs)+i+1}:** {q.get('model_answer','')}")
                if q.get("key_points"):
                    st.markdown("Key points: " + " · ".join(q["key_points"]))

        # Actions
        c1, c2 = st.columns(2)
        with c1:
            if st.button("🔄  Regenerate", use_container_width=True):
                st.session_state.test_generated = False
                st.session_state.test_data = None
                st.rerun()
        with c2:
            lines = [f"EXAM PAPER\nDocument: {st.session_state.doc_name}\nDifficulty: {cfg.get('difficulty','Medium')}\n"]
            if cfg.get("student_name_field"): lines.append("Name: ___________________________   Date: ____________\n")
            if cfg.get("show_instructions"):  lines.append("INSTRUCTIONS: Read each question carefully.\n")
            lines.append("\n── SECTION A: TRUE / FALSE ──\n")
            for i, q in enumerate(tf_qs):
                lines.append(f"Q{i+1}. {q['question']}\n     ( T )   ( F )\n")
            lines.append("\n── SECTION B: SHORT ANSWER ──\n")
            for i, q in enumerate(sa_qs):
                lines.append(f"Q{len(tf_qs)+i+1}. {q['question']}\n\n   _________________________________________________\n   _________________________________________________\n   _________________________________________________\n")
            lines.append("\n\n── ANSWER KEY (Teacher Only) ──\n")
            for i, q in enumerate(tf_qs):
                lines.append(f"Q{i+1}: {'True' if q['answer'] else 'False'} — {q.get('explanation','')}\n")
            for i, q in enumerate(sa_qs):
                lines.append(f"Q{len(tf_qs)+i+1}: {q.get('model_answer','')}\n")

            st.download_button(
                "⬇️  Download .txt",
                data="\n".join(lines),
                file_name=f"exam_{st.session_state.doc_name.replace('.pdf','')}.txt",
                mime="text/plain",
                use_container_width=True
            )
