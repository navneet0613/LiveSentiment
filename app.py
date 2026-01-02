import time
import pandas as pd
import pickle
from collections import deque
import streamlit as st
import numpy as np
from utils import clean_text

# Load model and vectorizer
@st.cache_resource
def load_artifacts():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

model, vectorizer = load_artifacts()

st.set_page_config(
    page_title="Live Sentiment AI",
    page_icon="💭",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.markdown("""
<style>
.block-container { padding-top: 0rem !important; padding-bottom: 0.5rem !important; }
[data-testid="stAppViewContainer"] { background-color: transparent !important; }
</style>
""", unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = deque(maxlen=8)

# ---------------- PROFESSIONAL CSS ----------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap');
    
    .main {
        background: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%);
        font-family: 'Inter', sans-serif;
    }
    
    .card {
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(20px);
        border-radius: 20px;
        border: 1px solid rgba(148, 163, 184, 0.2);
        box-shadow: 0 20px 40px rgba(0, 0, 0, 0.08);
        padding: 2.5rem;
    }
    
    .header-title {
        font-size: 2.5rem;
        font-weight: 600;
        background: linear-gradient(135deg, #1e293b, #334155);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
        text-align: center;
    }
    
    .header-subtitle {
        font-size: 1.1rem;
        color: #64748b;
        font-weight: 400;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .input-area {
        border-radius: 16px !important;
        border: 2px solid #e2e8f0 !important;
        padding: 1.2rem !important;
        font-size: 16px !important;
        font-family: 'Inter', sans-serif;
        background: #ffffff !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        transition: all 0.3s ease;
    }
    
    .input-area:focus {
        border-color: #3b82f6 !important;
        box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.1) !important;
    }
    
    .analyze-btn {
        background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%);
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.9rem 2.5rem !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        box-shadow: 0 8px 24px rgba(59, 130, 246, 0.3);
        transition: all 0.3s ease;
        width: 100%;
    }
    
    .analyze-btn:hover {
        background: linear-gradient(135deg, #1d4ed8 0%, #1e40af 100%) !important;
        box-shadow: 0 12px 32px rgba(59, 130, 246, 0.4);
        transform: translateY(-2px);
    }
    
    .result-card {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: white;
        border-radius: 16px;
        padding: 1.5rem;
        font-size: 1.3rem;
        font-weight: 600;
        text-align: center;
        box-shadow: 0 12px 32px rgba(16, 185, 129, 0.3);
    }
    
    .metric-card {
        background: rgba(255, 255, 255, 0.9);
        border-radius: 12px;
        padding: 1.2rem;
        border: 1px solid #e2e8f0;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
    }
    
    .history-item {
        background: rgba(59, 130, 246, 0.05);
        border-left: 4px solid #3b82f6;
        padding: 1rem;
        border-radius: 8px;
        margin-bottom: 0.75rem;
    }
    
    .stToolbar, .stToolbarActions, .stFloatingToolbar {
        display: none !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.markdown("## 📊 Project Info")
    st.markdown("""
    **Dataset:** Twitter US Airline Sentiment  
    **Samples:** 14,640 tweets  
    **Classes:** Negative , Neutral , Positive  
    **Model:** TF-IDF + Logistic Regression  
    **ELC Module:** Real-Time Text Analysis
    """)
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- MAIN CONTENT ----------------
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="header-title">Live Sentiment AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="header-subtitle">Real-time social media sentiment analysis</div>', unsafe_allow_html=True)
    
    text = st.text_area(
        "💭 Enter your text, tweet, or message:",
        height=140,
        key="input_text",
        label_visibility="collapsed"
    )
    
    if st.button("🔍 Analyze Sentiment", key="analyze", help="Click to predict sentiment"):
        if not text or not text.strip():
            st.warning("⚠️ Please enter some text to analyze.")
        else:
            start_time = time.time()
            
            # Emoji override
            positive_emojis = ["😀","😃","😄","😁","😊","😍","🤩","🥳","😎","🙂"]
            negative_emojis = ["😡","😠","🤬","😢","😭","😞","😔","😕","☹️","😣"]
            
            label_map = {0: "Negative 😕", 1: "Neutral 😐", 2: "Positive 😁"}
            
            if any(e in text for e in negative_emojis):
                result = "Negative 😢"
                probs = [1.0, 0.0, 0.0]
            elif any(e in text for e in positive_emojis):
                result = "Positive 😁"
                probs = [0.0, 0.0, 1.0]
            else:
                cleaned = clean_text(text)
                vec = vectorizer.transform([cleaned])
                pred = model.predict(vec)[0]
                proba = model.predict_proba(vec)[0]
                result = label_map[pred]
                probs = proba
            
            latency = (time.time() - start_time) * 1000
            
            # Result display
            st.markdown(f'<div class="result-card">{result}</div>', unsafe_allow_html=True)
            
            # Latency & probabilities
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("⚡ Response Time", f"{latency:.1f}ms")
            with col_b:
                st.metric("🎯 Confidence", f"{max(probs)*100:.1f}%")
            
            st.session_state.history.appendleft((text[:100] + "..." if len(text) > 100 else text, result))
    
    st.markdown('</div>', unsafe_allow_html=True)

# with col2:
#     st.markdown('<div class="card">', unsafe_allow_html=True)
#     st.markdown("## 📝 Recent Predictions")
    
#     if st.session_state.history:
#         for text_sample, result in list(st.session_state.history)[:6]:
#             st.markdown(f"""
#             <div class="history-item">
#                 <small style='color: #64748b;'>{text_sample}</small><br>
#                 <strong style='color: #1e293b;'>{result}</strong>
#             </div>
#             """, unsafe_allow_html=True)
#     else:
#         st.info("👆 Analyze some text to see predictions here!")
    
#     st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("## 📝 Recent Predictions")
    
    if st.session_state.history:
        for text_sample, result in list(st.session_state.history)[:6]:
            st.markdown(f"""
            <div class="history-item">
                <small style='color: #64748b;'>{text_sample}</small><br>
                <strong style='color: #1e293b;'>{result}</strong>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("👆 Analyze some text to see predictions here!")
    
    st.markdown('</div>', unsafe_allow_html=True)
