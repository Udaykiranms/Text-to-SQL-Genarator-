"""
Text-to-SQL Generator - Streamlit Web Application
Author: Uday Kiran M S | AI & ML Engineer
GitHub: github.com/Udaykiranms

Deploys a full Streamlit web app with:
  - Natural language input box
  - Generated SQL display with syntax highlighting
  - Interactive results table
  - Query history
  - Schema explorer
  - Business insight explanation
"""

import streamlit as st
import pandas as pd
import time
from sql_generator import TextToSQLGenerator

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Text-to-SQL Generator | Uday Kiran M S",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* Import fonts */
  @import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=JetBrains+Mono:wght@400;600&display=swap');

  /* Global dark theme */
  .stApp { background-color: #05090f; color: #e8f0ff; }
  .main .block-container { padding-top: 2rem; max-width: 1200px; }

  /* Header */
  .app-header {
    background: linear-gradient(135deg, rgba(124,106,255,0.15), rgba(0,212,255,0.08));
    border: 1px solid rgba(124,106,255,0.3);
    border-radius: 12px; padding: 24px 32px; margin-bottom: 24px;
    text-align: center;
  }
  .app-header h1 {
    font-family: 'Syne', sans-serif; font-size: 2.2rem; font-weight: 800;
    background: linear-gradient(135deg, #7c6aff, #00d4ff);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin: 0 0 6px 0;
  }
  .app-header p { color: #5a7a9a; font-size: 0.9rem; margin: 0; }

  /* SQL display box */
  .sql-box {
    background: #0a1420; border: 1px solid rgba(124,106,255,0.4);
    border-radius: 8px; padding: 16px 20px; margin: 12px 0;
    font-family: 'JetBrains Mono', monospace; font-size: 14px;
    color: #a8d8ff; line-height: 1.6;
    border-left: 3px solid #7c6aff;
  }

  /* Metric cards */
  .metric-card {
    background: #0a1420; border: 1px solid #1a3045;
    border-radius: 8px; padding: 16px; text-align: center;
  }
  .metric-val {
    font-family: 'Syne', sans-serif; font-size: 1.8rem;
    font-weight: 800; color: #7c6aff;
  }
  .metric-lbl { font-size: 0.75rem; color: #5a7a9a; margin-top: 4px; }

  /* Insight box */
  .insight-box {
    background: rgba(0,255,136,0.06); border: 1px solid rgba(0,255,136,0.25);
    border-radius: 8px; padding: 14px 18px; margin: 12px 0;
    border-left: 3px solid #00ff88; color: #c0f0d8;
    font-size: 0.92rem; line-height: 1.6;
  }

  /* Example query pills */
  .example-pill {
    display: inline-block; background: rgba(124,106,255,0.1);
    border: 1px solid rgba(124,106,255,0.3); border-radius: 20px;
    padding: 6px 14px; margin: 4px; font-size: 0.8rem;
    color: #a090ff; cursor: pointer;
  }

  /* Sidebar */
  .css-1d391kg { background: #0a1420; }
  section[data-testid="stSidebar"] { background: #0a1420; border-right: 1px solid #1a3045; }

  /* Buttons */
  .stButton button {
    background: linear-gradient(135deg, #7c6aff, #5a4aee);
    color: white; border: none; border-radius: 8px;
    padding: 10px 24px; font-weight: 600;
    transition: all 0.2s; width: 100%;
  }
  .stButton button:hover { transform: translateY(-1px); box-shadow: 0 4px 16px rgba(124,106,255,0.4); }

  /* Text area */
  .stTextArea textarea {
    background: #0a1420 !important; color: #e8f0ff !important;
    border: 1px solid #1a3045 !important; border-radius: 8px !important;
    font-size: 1rem !important;
  }

  /* Tables */
  .stDataFrame { border: 1px solid #1a3045; border-radius: 8px; overflow: hidden; }

  /* Status badges */
  .badge-success { background: rgba(0,255,136,0.15); color: #00ff88; padding: 3px 10px; border-radius: 4px; font-size: 0.8rem; font-family: monospace; }
  .badge-error   { background: rgba(255,77,106,0.15); color: #ff4d6a; padding: 3px 10px; border-radius: 4px; font-size: 0.8rem; font-family: monospace; }

  /* Footer */
  .footer { text-align: center; padding: 20px; color: #2a4a6a; font-size: 0.8rem; border-top: 1px solid #1a3045; margin-top: 32px; }
</style>
""", unsafe_allow_html=True)


# ── Initialize generator ────────────────────────────────────────────────────────
@st.cache_resource
def get_generator():
    return TextToSQLGenerator()


# ── Session State ──────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "query_count" not in st.session_state:
    st.session_state.query_count = 0
if "total_latency" not in st.session_state:
    st.session_state.total_latency = 0.0


gen = get_generator()

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
  <h1>🔍 Text-to-SQL Generator</h1>
  <p>Convert plain English business questions into SQL queries using LangChain + GroqLLM (LLaMA3) · github.com/Udaykiranms</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📊 Session Stats")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-val">{st.session_state.query_count}</div>
            <div class="metric-lbl">Queries Run</div></div>""", unsafe_allow_html=True)
    with col2:
        avg = (st.session_state.total_latency / st.session_state.query_count
               if st.session_state.query_count > 0 else 0)
        st.markdown(f"""<div class="metric-card">
            <div class="metric-val">{avg:.1f}s</div>
            <div class="metric-lbl">Avg Latency</div></div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🗃️ Database Schema")
    schema_text = gen.get_schema()
    tables = [line for line in schema_text.split("\n") if line.startswith("TABLE:")]
    for t in tables:
        st.markdown(f"📋 `{t.replace('TABLE: ','')}`")

    with st.expander("View Full Schema"):
        st.code(schema_text, language="sql")

    st.markdown("---")
    st.markdown("### 💡 Example Questions")
    examples = [
        "Top 5 customers by total spending",
        "Total revenue from delivered orders",
        "Most popular products this year",
        "Orders by status breakdown",
        "Employees with salary above 60000",
        "Average order value by payment method",
        "Customers from Karnataka",
        "Products with low stock below 30",
        "Monthly order count trend",
        "Gold and Platinum tier customers",
    ]
    for ex in examples:
        if st.button(f"▷ {ex}", key=f"ex_{ex}"):
            st.session_state["prefill"] = ex

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.75rem;color:#3a5a7a;text-align:center'>
    🐙 github.com/Udaykiranms<br>
    Uday Kiran M S | AI & ML Engineer
    </div>""", unsafe_allow_html=True)


# ── Main Area ──────────────────────────────────────────────────────────────────
col_main, col_history = st.columns([2, 1])

with col_main:
    st.markdown("### Ask a Business Question")

    # Pre-fill from sidebar click
    prefill = st.session_state.pop("prefill", "")
    question = st.text_area(
        "Enter your question in plain English:",
        value=prefill,
        placeholder="e.g. Show me top 10 customers by total order value this year",
        height=100,
        label_visibility="collapsed"
    )

    btn_col1, btn_col2, btn_col3 = st.columns([2, 1, 1])
    with btn_col1:
        run_clicked = st.button("🔍 Generate & Run SQL", type="primary")
    with btn_col2:
        clear_clicked = st.button("🗑️ Clear History")
    with btn_col3:
        schema_clicked = st.button("📋 Show Schema")

    if clear_clicked:
        st.session_state.history = []
        st.session_state.query_count = 0
        st.session_state.total_latency = 0.0
        st.rerun()

    if schema_clicked:
        st.code(gen.get_schema(), language="sql")

    # ── Run Query ──────────────────────────────────────────────────────────────
    if run_clicked and question.strip():
        with st.spinner("🧠 Generating SQL query..."):
            result = gen.generate(question.strip())

        # Save to session
        st.session_state.history.insert(0, result)
        st.session_state.query_count += 1
        st.session_state.total_latency += result["latency_sec"]

        # ── Display Results ────────────────────────────────────────────────────
        st.markdown("---")

        # Status + Latency
        if result["success"]:
            st.markdown(f'<span class="badge-success">✓ SUCCESS</span> &nbsp; ⚡ {result["latency_sec"]}s &nbsp; 📊 {result["row_count"]} rows returned', unsafe_allow_html=True)
        else:
            st.markdown(f'<span class="badge-error">✗ ERROR</span>', unsafe_allow_html=True)

        # Generated SQL
        st.markdown("**Generated SQL:**")
        st.markdown(f'<div class="sql-box">{result["sql"]}</div>', unsafe_allow_html=True)
        st.code(result["sql"], language="sql")

        # Results table
        if result["success"] and result["rows"]:
            st.markdown(f"**Results** ({result['row_count']} rows):")
            df = pd.DataFrame(result["rows"], columns=result["columns"])
            st.dataframe(df, use_container_width=True, height=300)

            # Download
            csv = df.to_csv(index=False)
            st.download_button(
                "⬇ Download Results as CSV",
                data=csv,
                file_name="query_results.csv",
                mime="text/csv"
            )

            # AI Insight
            if result["explanation"]:
                st.markdown(f'<div class="insight-box">💡 <strong>Business Insight:</strong><br>{result["explanation"]}</div>',
                            unsafe_allow_html=True)
        elif not result["success"]:
            st.error(f"SQL Error: {result['error']}")
        else:
            st.info("Query returned no results.")

    elif run_clicked:
        st.warning("Please enter a question first.")


# ── History Panel ──────────────────────────────────────────────────────────────
with col_history:
    st.markdown("### 📜 Query History")
    if not st.session_state.history:
        st.markdown('<p style="color:#3a5a7a;font-size:0.85rem">No queries yet. Ask a question!</p>', unsafe_allow_html=True)
    else:
        for i, h in enumerate(st.session_state.history[:10]):
            status = "✅" if h["success"] else "❌"
            with st.expander(f"{status} {h['question'][:40]}...", expanded=(i==0)):
                st.code(h["sql"], language="sql")
                st.markdown(f'<span style="font-size:0.75rem;color:#5a7a9a">⚡ {h["latency_sec"]}s · 📊 {h["row_count"]} rows</span>',
                            unsafe_allow_html=True)


# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
  🔍 Text-to-SQL Generator · LangChain + GroqLLM + SQLite + Streamlit<br>
  Built by <strong>Uday Kiran M S</strong> · github.com/Udaykiranms
</div>
""", unsafe_allow_html=True)
