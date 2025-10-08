import os
import time
from datetime import datetime
from typing import List, Dict
import html

import streamlit as st
import pandas as pd
import altair as alt

# Gemini (Google Generative AI)
try:
    import google.generativeai as genai
except Exception as e:
    genai = None

APP_TITLE = "Student Mental Health Companion"
APP_ICON = "💬"
MODEL_NAME_DEFAULT = "gemini-2.0-flash"

st.set_page_config(page_title=APP_TITLE, page_icon=APP_ICON, layout="wide")

# ---------------------------
# Professional dark theme CSS
# ---------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;600;800&display=swap');

:root{
    --bg-main: #121212;
    --bg-secondary: #1E1E2F;
    --accent: #7C3AED;
    --text-color: #E0E0E0;
    --muted: #A0A0A0;
    --border: rgba(120,120,120,0.25);
}

html, body, [data-testid="stAppViewContainer"]{
    font-family:'Outfit',system-ui,Segoe UI,Roboto,Arial,sans-serif;
    background: var(--bg-main);
    color: var(--text-color);
}

/* Topbar */
.topbar{
    position:sticky;
    top:0;
    padding:10px 14px;
    border-bottom:1px solid var(--border);
    background: var(--bg-secondary);
    backdrop-filter: blur(5px);
    border-radius:10px;
    box-shadow:0 4px 12px rgba(0,0,0,0.2);
    z-index:999;
}
.brand{
    font-weight:700;
    font-size:1.2rem;
    color: var(--accent);
}
.tiny{color: var(--muted); font-size:12px;}
.pill{
    display:inline-block;
    padding:6px 12px;
    border-radius:999px;
    border:1px solid var(--border);
    color: var(--text-color);
    background: rgba(124,58,237,0.15);
    cursor:pointer;
    transition:0.2s;
}
.pill:hover{background: rgba(124,58,237,0.25);}

/* Mood card */
.mood-card{
    padding:12px 14px;
    border-radius:12px;
    background: rgba(30,30,47,0.5);
    border:1px solid rgba(124,58,237,0.25);
    box-shadow:0 4px 12px rgba(0,0,0,0.15);
    margin-bottom:12px;
}
.mood-card .label{color: var(--text-color); font-weight:600;}
.mood-card .value{font-size:1.3rem; font-weight:700; color: var(--accent);}
.mood-card .sub{font-size:0.85rem; color: var(--muted);}

/* Chat bubbles */
.clouds{display:flex;flex-direction:column;gap:38px;margin:0 10px 30px 0;}
.cloud-row{display:flex;width:100%;}
.cloud-row.left{justify-content:flex-start;}
.cloud-row.right{justify-content:flex-end;}
.cloud-card{display:flex;align-items:flex-end;gap:8px;max-width:720px;}
.avatar{
    width:36px;height:36px;border-radius:8px;display:flex;align-items:center;justify-content:center;
    font-size:16px;background: rgba(30,30,47,0.8);border:1px solid var(--border);
}
.avatar.a-assistant{background: rgba(124,58,237,0.2); border-color: rgba(124,58,237,0.3);}
.avatar.a-user{background: rgba(99,102,241,0.2); border-color: rgba(99,102,241,0.3);}
.cloud{
    padding:10px 14px;
    border-radius:16px;
    background: var(--bg-secondary);
    border:1px solid var(--border);
    box-shadow: 0 4px 12px rgba(0,0,0,0.15);
}
.cloud.assistant{border-left:3px solid var(--accent);}
.cloud.user{border-right:3px solid #6366F1;}
.c-meta{font-size:11px;color:var(--muted);margin-bottom:4px;}
.c-body{color:var(--text-color);line-height:1.5;white-space:pre-wrap;}

/* Graph panels */
.panel-card{
    background: rgba(30,30,47,0.5);
    border:1px solid var(--border);
    border-radius:12px;
    box-shadow:0 4px 12px rgba(0,0,0,0.15);
    padding:12px;
    margin-bottom:10px;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------
# Utilities and configuration
# ---------------------------
def get_api_key_from_env_or_secrets() -> str:
    key = None
    try:
        key = st.secrets.get("GOOGLE_API_KEY", None)  # type: ignore[attr-defined]
    except Exception:
        pass
    return key or os.getenv("GOOGLE_API_KEY", "")

def config_gemini(api_key: str):
    if genai is None:
        st.error("google-generativeai is not installed. Please run: pip install google-generativeai")
        st.stop()
    try:
        genai.configure(api_key=api_key)
    except Exception as e:
        st.error(f"Failed to configure Gemini: {e}")
        st.stop()

def mood_face(score: int) -> str:
    if score >= 8: return "😄"
    if score >= 6: return "🙂"
    if score >= 4: return "😐"
    if score >= 2: return "🙁"
    return "😢"

def mood_text(score: int) -> str:
    if score >= 8: return "Very positive"
    if score >= 6: return "Positive"
    if score >= 4: return "Neutral"
    if score >= 2: return "Low"
    return "Very low"

def build_model(model_name: str):
    system_instruction = (
        "You are a supportive, professional mental health companion for students. "
        "Offer empathetic, evidence-informed guidance for stress, anxiety, academic pressure, time management, and self-care. "
        "You are not a clinician and do not diagnose. Encourage seeking professional help when concerns persist. "
        "If there are indications of crisis (self-harm, intent to harm, severe distress), you must advise immediate help and crisis resources. "
        "Keep responses practical, concise, and actionable. Suggest short exercises (breathing, grounding, scheduling, reframing) when helpful."
    )
    try:
        model = genai.GenerativeModel(model_name, system_instruction=system_instruction)
        return model
    except Exception as e:
        st.error(f"Failed to create model: {e}")
        st.stop()

# ---------------------------
# Session state
# ---------------------------
if "messages" not in st.session_state:
    st.session_state.messages: List[Dict[str, str]] = [{"role":"assistant","content":"Hi there! I'm here to support you. How are you feeling today? You can tell me about stress, anxiety, study pressure, sleep, or anything on your mind."}]
if "mood_history" not in st.session_state:
    st.session_state.mood_history: List[Dict[str,float]] = []
if "chat" not in st.session_state:
    st.session_state.chat = None
if "current_model" not in st.session_state:
    st.session_state.current_model = None
if "latencies" not in st.session_state:
    st.session_state.latencies: List[float] = []

# ---------------------------
# Top bar
# ---------------------------
with st.container():
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        st.markdown(f"<div class='topbar'><span class='brand'>{APP_ICON} {APP_TITLE}</span><div class='tiny'>Supportive tool, not a substitute for professional care. Crisis: US 988, Intl: findahelpline.com</div></div>", unsafe_allow_html=True)
    with c2:
        api_key_final = get_api_key_from_env_or_secrets()
        target_model = MODEL_NAME_DEFAULT
        if api_key_final:
            config_gemini(api_key_final)
            if st.session_state.chat is None or st.session_state.current_model is None:
                try:
                    st.session_state.chat = build_model(target_model).start_chat(history=[])
                    st.session_state.current_model = target_model
                except Exception:
                    fallback = "gemini-pro"
                    try:
                        st.session_state.chat = build_model(fallback).start_chat(history=[])
                        st.session_state.current_model = fallback
                    except Exception as e2:
                        st.error(f"Failed to start chat: {e2}")
            st.markdown(f"<div class='pill'>Using model: {st.session_state.current_model or target_model}</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='pill'>No API key detected</div>", unsafe_allow_html=True)
    with c3:
        latest_mood_sb = st.session_state.mood_history[-1]["mood"] if st.session_state.mood_history else None
        if latest_mood_sb is not None:
            st.markdown(f"<div class='mood-card'><div class='label'>Mood</div><div class='value'>{int(latest_mood_sb)}/10 {mood_face(int(latest_mood_sb))}</div><div class='sub'>{mood_text(int(latest_mood_sb))}</div></div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='mood-card'><div class='label'>Mood</div><div class='sub'>No check-in yet</div></div>", unsafe_allow_html=True)

st.caption("Privacy: Conversations stay in this session unless exported.")

# ---------------------------
# Quick prompts
# ---------------------------
col1, col2, col3 = st.columns(3)
with col1: qp1 = st.button("I'm overwhelmed with assignments")
with col2: qp2 = st.button("Test anxiety before exams")
with col3: qp3 = st.button("Trouble sleeping and focusing")

quick_prompt = None
if qp1: quick_prompt = "I'm overwhelmed with assignments; help me plan and reduce stress."
elif qp2: quick_prompt = "I have test anxiety. Please suggest practical techniques to calm down and study effectively."
elif qp3: quick_prompt = "I'm having trouble sleeping and focusing. Suggest sleep hygiene and focus tips."

# ---------------------------
# Main layout: Left panel (sticky) + right chat
# ---------------------------
left_col, right_col = st.columns([1, 2], gap="large")

# Left panel: sticky
with left_col:
    st.markdown("""
    <div style='position:sticky; top:20px; height:calc(100vh - 40px); overflow-y:auto; padding-right:4px;'>
    """, unsafe_allow_html=True)

    # Mood card
    latest_mood = st.session_state.mood_history[-1]["mood"] if st.session_state.mood_history else None
    if latest_mood:
        st.markdown(f"<div class='mood-card'><div class='label'>Mood</div><div class='value'>{int(latest_mood)}/10 {mood_face(int(latest_mood))}</div><div class='sub'>{mood_text(int(latest_mood))}</div></div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='mood-card'><div class='label'>Mood</div><div class='sub'>No mood yet</div></div>", unsafe_allow_html=True)

    # Stats charts
    if st.session_state.messages:
        role_counts = pd.DataFrame(st.session_state.messages).groupby("role").size().reset_index(name="count")
        chart_roles = alt.Chart(role_counts).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("count:Q", title="Messages"),
            y=alt.Y("role:N", title="Role"),
            color=alt.value("#7C3AED")
        ).properties(height=140)
        st.altair_chart(chart_roles, use_container_width=True)

    if st.session_state.latencies:
        df_lat = pd.DataFrame({"Turn": list(range(1,len(st.session_state.latencies)+1)),"Latency_ms":[round(ms,0) for ms in st.session_state.latencies]})
        chart_lat = alt.Chart(df_lat).mark_line(point=True).encode(
            x="Turn:Q",
            y=alt.Y("Latency_ms:Q", title="Response time (ms)"),
            color=alt.value("#7C3AED")
        ).properties(height=180)
        st.altair_chart(chart_lat, use_container_width=True)

    # Mood slider
    st.markdown("<div style='margin-top:10px;'><b>Mood check-in</b></div>", unsafe_allow_html=True)
    mood = st.slider("How are you feeling?", 0,10,5)
    if st.button("Save mood"):
        st.session_state.mood_history.append({"t":time.time(),"mood":mood})

    st.markdown("</div>", unsafe_allow_html=True)



# Right panel: chat
with right_col:
    chat_container = st.container()
    with chat_container:
        st.markdown("<div class='clouds'>", unsafe_allow_html=True)
        for msg in st.session_state.messages:
            role = msg.get("role","assistant")
            align = "right" if role=="user" else "left"
            role_class = "user" if role=="user" else "assistant"
            name = "You" if role=="user" else "Companion"
            left_avatar = "<div class='avatar a-assistant'>🌙</div>" if role!="user" else ""
            right_avatar = "<div class='avatar a-user'>⭐</div>" if role=="user" else ""
            ts_val = msg.get("ts")
            try: ts_str = datetime.fromtimestamp(ts_val).strftime("%H:%M:%S") if isinstance(ts_val,(int,float)) else ""
            except: ts_str=""
            safe = html.escape(msg.get("content","")).replace("\n","<br>")
            st.markdown(f"<div class='cloud-row {align}'><div class='cloud-card'>{left_avatar}<div class='cloud {role_class}'><div class='c-meta'>{name}{' • '+ts_str if ts_str else ''}</div><div class='c-body'>{safe}</div></div>{right_avatar}</div></div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------
# Chat input
# ---------------------------
user_input = quick_prompt if quick_prompt else None
user_input = st.chat_input("Type your message…") or user_input

CRISIS_KEYWORDS = ["suicide","hurt myself","kill myself","self-harm","end my life","no reason to live","harm others","kill someone","can't go on","despair","hopeless"]
def maybe_show_crisis_banner(text: str):
    lowered = text.lower()
    if any(kw in lowered for kw in CRISIS_KEYWORDS):
        st.error("If in crisis, seek immediate help: US 988, Intl: https://findahelpline.com")

if user_input:
    now_ts = time.time()
    st.session_state.messages.append({"role":"user","content":user_input,"ts":now_ts})
    maybe_show_crisis_banner(user_input)
    if st.session_state.chat is None:
        st.session_state.messages.append({"role":"assistant","content":"Provide a valid API key to start chat.","ts":time.time()})
    else:
        try:
            t0 = time.time()
            response = st.session_state.chat.send_message(user_input)
            t1 = time.time()
            st.session_state.latencies.append((t1-t0)*1000.0)
            assistant_text = response.text if hasattr(response,"text") else str(response)
        except Exception as e:
            assistant_text = f"I had trouble contacting the model: {e}"
        st.session_state.messages.append({"role":"assistant","content":assistant_text,"ts":time.time()})
    st.rerun()

# ---------------------------
# Footer
# ---------------------------
st.divider()
col_a, col_b = st.columns([2, 1])
with col_a:
    st.caption("Supportive info only. Not a substitute for professional advice.")
with col_b:
    st.caption("Powered by Google Gemini")
