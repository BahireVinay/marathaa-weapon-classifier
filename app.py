import streamlit as st
import os
import time
import sqlite3
from datetime import datetime
from PIL import Image
from ultralytics import YOLO
import plotly.express as px
import pandas as pd

# 1. Page Configuration
st.set_page_config(page_title="Maratha Weapon Classifier", layout="wide", initial_sidebar_state="collapsed")

# 2. Database Initialization
def init_db():
    conn = sqlite3.connect("telemetry.db")
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            filename TEXT,
            predicted_class TEXT,
            confidence REAL,
            inference_time_ms REAL
        )
    ''')
    conn.commit()
    conn.close()

def log_prediction(filename, predicted_class, confidence, inference_time):
    conn = sqlite3.connect("telemetry.db")
    c = conn.cursor()
    c.execute('''
        INSERT INTO predictions (timestamp, filename, predicted_class, confidence, inference_time_ms)
        VALUES (?, ?, ?, ?, ?)
    ''', (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), filename, predicted_class, confidence, inference_time))
    conn.commit()
    conn.close()

# Run DB init
init_db()

# 3. Enhanced CSS
st.markdown("""
    <style>
    .stApp { background-color: #0B0E14; color: #E0E0E0; }
    .title-banner {
        background: linear-gradient(135deg, #131B2A 0%, #1A2639 100%);
        border: 1px solid rgba(212, 175, 55, 0.3);
        border-bottom: 3px solid #D4AF37;
        padding: 24px;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 25px;
    }
    .title-banner h1 { color: #D4AF37; margin: 0; font-weight: 700; }
    .weapon-card {
        background: #131B2A;
        border-left: 4px solid #D4AF37;
        padding: 18px 22px;
        border-radius: 6px;
        margin-top: 15px;
    }
    .weapon-card h3 { color: #D4AF37; margin-top: 0; }
    </style>
""", unsafe_allow_html=True)

# 4. Model Loading with Cache
# Change this line in app.py:
@st.cache_resource
def load_model():
    return YOLO(os.path.join("models", "best.pt"))  # Updated from "runs/classify/train/weights/best.pt"

model = load_model()

# 5. Weapon Historical Registry
WEAPON_INFO = {
    "Barchi": "The Barchi is a spear-like pole weapon used by Indian warriors for thrusting attacks...",
    "Bhala": "The Bhala is a traditional spear with a long shaft and pointed blade...",
    "Bichwa": "The Bichwa is a curved dagger named for its scorpion-sting shape...",
    "Cannon": "Cannons were heavy artillery weapons used to break fortifications...",
    "Dand_Patta": "The Dand Patta is a gauntlet sword with a protective hand guard...",
    "Dhal": "The Dhal is a round shield used with swords and spears...",
    "Firangi": "The Firangi is a straight-bladed sword associated with Indian cavalry...",
    "Indian_Bow": "The Indian bow was used for ranged warfare and hunting...",
    "Jambia": "The Jambia is a short curved dagger known for its distinctive profile...",
    "Katyar": "The Katyar is a push dagger with an H-shaped grip...",
    "Khanda": "The Khanda is a broad double-edged sword used in the Indian subcontinent...",
    "Khanjar": "The Khanjar is a curved dagger used across South Asia and the Middle East...",
    "Musket": "The musket is an early firearm used by infantry...",
    "Talwar": "The Talwar is a type of sabre from the Indian subcontinent...",
    "Wagh_Nakhe": "The Wagh Nakhe, or tiger claws, is a compact claw-like weapon..."
}

# 6. Header
st.markdown("""
    <div class="title-banner">
        <h1>⚔️ Maratha Warfield Weapon Classifier</h1>
        <p>Digital Heritage Preservation & Artifact Intelligence System</p>
    </div>
""", unsafe_allow_html=True)

# 7. Dashboard Layout
col1, col2 = st.columns([1, 1.4], gap="large")
CONFIDENCE_THRESHOLD = 0.60

with col1:
    st.subheader("📸 Artifact Scanner")
    uploaded_file = st.file_uploader("Upload an artifact image for identification", type=["png", "jpg", "jpeg"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Artifact", use_container_width=True)

        with st.spinner("Extracting structural blade and hilt contours..."):
            results = model(image)
            probs = results[0].probs

            top1_index = probs.top1
            raw_top1_name = results[0].names[top1_index]
            top1_conf = float(probs.top1conf.item())
            inference_speed = float(results[0].speed['inference'])

            top1_name = raw_top1_name if top1_conf >= CONFIDENCE_THRESHOLD else "NON WEAPON"

            top5_indices = probs.top5
            top5_names = [results[0].names[i].replace('_', ' ') for i in top5_indices]
            top5_confs = [float(probs.data[i].item()) * 100 for i in top5_indices]
            
            # Log the prediction to our database
            log_prediction(uploaded_file.name, top1_name, top1_conf, inference_speed)

if uploaded_file is not None:
    with col2:
        st.subheader("🎯 Analysis Results")

        if top1_name == "NON WEAPON":
            st.error("🚨 Alert: Non-weapon detected. Please frame a recognized Maratha warfield artifact.")
            st.metric(label="Identification Status", value="NON WEAPON")
        else:
            st.metric(
                label="Weapon Class Identified",
                value=top1_name.upper().replace('_', ' '),
                delta=f"{top1_conf * 100:.1f}% Confidence Match"
            )
            desc = WEAPON_INFO.get(top1_name, "Description unavailable.")
            st.markdown(f'<div class="weapon-card"><h3>Historical Significance</h3><p>{desc}</p></div>', unsafe_allow_html=True)

        st.write("")
        tab1, tab2, tab3 = st.tabs(["📊 Confidence Distribution", "⚙️ Hardware Telemetry", "🗄️ Admin Logs"])

        with tab1:
            df = pd.DataFrame({"Weapon": top5_names, "Score (%)": top5_confs})
            fig = px.bar(df, x="Score (%)", y="Weapon", orientation='h', text_auto='.1f')
            fig.update_traces(marker_color='#D4AF37', textfont_color='#FFFFFF')
            fig.update_layout(yaxis={'categoryorder': 'total ascending'}, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color="#E0E0E0"), margin=dict(l=0, r=0, t=10, b=0), height=260)
            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            st.write(f"- **Pre-processing Time:** `{results[0].speed['preprocess']:.1f} ms`")
            st.write(f"- **Inference Speed:** `{results[0].speed['inference']:.1f} ms`")
            st.write(f"- **Post-processing Time:** `{results[0].speed['postprocess']:.1f} ms`")
            
        with tab3:
            st.markdown("### Production Telemetry Database")
            # Query the SQLite database and display it as a Pandas DataFrame
            conn = sqlite3.connect("telemetry.db")
            logs_df = pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC LIMIT 10", conn)
            conn.close()
            st.dataframe(logs_df, use_container_width=True, hide_index=True)