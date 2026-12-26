import streamlit as st
import os
import time
from PIL import Image
from ultralytics import YOLO
import plotly.express as px
import pandas as pd

# 1. Page Configuration
st.set_page_config(page_title="Maratha Weapon Classifier", layout="wide", initial_sidebar_state="collapsed")

# 2. Enhanced CSS: Neon Gold Theme, Radar Scanner, & Splash Styling
st.markdown("""
    <style>
    .stApp { background-color: #0B0E14; color: #E0E0E0; }

    /* Title Banner */
    .title-banner {
        background: linear-gradient(135deg, #131B2A 0%, #1A2639 100%);
        border: 1px solid rgba(212, 175, 55, 0.3);
        border-bottom: 3px solid #D4AF37;
        padding: 24px;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 25px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.5);
    }
    .title-banner h1 { color: #D4AF37; margin: 0; font-weight: 700; letter-spacing: 1px; }
    .title-banner p { color: #A0AAB8; margin: 5px 0 0 0; font-size: 0.95rem; }

    /* Artifact Card */
    .weapon-card {
        background: #131B2A;
        border-left: 4px solid #D4AF37;
        padding: 18px 22px;
        border-radius: 6px;
        margin-top: 15px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
    }
    .weapon-card h3 { color: #D4AF37; margin-top: 0; }

    /* Image Container with Scanning Laser Animation */
    .scanner-box {
        position: relative;
        overflow: hidden;
        border-radius: 8px;
        border: 1px solid rgba(212, 175, 55, 0.4);
    }
    .scanner-line {
        width: 100%;
        height: 3px;
        background: linear-gradient(90deg, transparent, #D4AF37, transparent);
        box-shadow: 0 0 15px #D4AF37;
        position: absolute;
        top: 0;
        left: 0;
        animation: scan 2s infinite linear;
        z-index: 10;
    }
    @keyframes scan {
        0% { top: 0%; }
        50% { top: 98%; }
        100% { top: 0%; }
    }

    /* Splash Emblem Pulse */
    @keyframes pulse {
        0% { transform: scale(0.95); opacity: 0.7; }
        50% { transform: scale(1.05); opacity: 1; }
        100% { transform: scale(0.95); opacity: 0.7; }
    }
    .splash-emblem {
        font-size: 60px;
        text-align: center;
        animation: pulse 1.5s infinite ease-in-out;
    }
    </style>
""", unsafe_allow_html=True)

# 3. Simulated Startup Splash Screen (Runs only once on session start)
if "app_loaded" not in st.session_state:
    splash_placeholder = st.empty()
    with splash_placeholder.container():
        st.markdown("<br><br><br>", unsafe_allow_html=True)
        st.markdown("<div class='splash-emblem'>⚔️</div>", unsafe_allow_html=True)
        st.markdown("<h2 style='text-align: center; color: #D4AF37;'>MARATHA WAR WEAPONS CLASSIFIER</h2>", unsafe_allow_html=True)
        st.markdown("<p style='text-align: center; color: #8F9CAE;'>Initializing Vision Engine & Neural Weights...</p>", unsafe_allow_html=True)
        prog_bar = st.progress(0)
        for pct in range(1, 101, 20):
            time.sleep(0.08)
            prog_bar.progress(pct)
        time.sleep(0.2)
    splash_placeholder.empty()
    st.session_state.app_loaded = True

# 4. Model Loading with Cache
@st.cache_resource
def load_model():
    return YOLO(os.path.join("runs", "classify", "train", "weights", "best.pt"))

model = load_model()

# 5. Weapon Historical Registry
WEAPON_INFO = {
    "Barchi": "The Barchi is a spear-like pole weapon used by Indian warriors for thrusting attacks, guard duty, and battlefield formations.",
    "Bhala": "The Bhala is a traditional spear with a long shaft and pointed blade, valued for reach, control, and mounted or foot combat.",
    "Bichwa": "The Bichwa is a curved dagger named for its scorpion-sting shape, often used for close combat and concealed defense.",
    "Cannon": "Cannons were heavy artillery weapons used to break fortifications, defend forts, and project power across the battlefield.",
    "Dand_Patta": "The Dand Patta is a gauntlet sword with a protective hand guard, designed for powerful slashing movements in close combat.",
    "Dhal": "The Dhal is a round shield used with swords and spears, built to deflect blows while allowing fast counterattacks.",
    "Firangi": "The Firangi is a straight-bladed sword associated with Indian cavalry, combining reach with strong cutting and thrusting ability.",
    "Indian_Bow": "The Indian bow was used for ranged warfare and hunting, offering mobility, silence, and rapid shooting in skilled hands.",
    "Jambia": "The Jambia is a short curved dagger known for its distinctive profile and role as both weapon and ceremonial object.",
    "Katyar": "The Katyar is a push dagger with an H-shaped grip, made for direct thrusting strikes and close-quarter defense.",
    "Khanda": "The Khanda is a broad double-edged sword used in the Indian subcontinent, known for its strong blade and symbolic importance.",
    "Khanjar": "The Khanjar is a curved dagger used across South Asia and the Middle East, recognized for its arched blade and ornate handle.",
    "Musket": "The musket is an early firearm used by infantry, changing battlefield tactics by adding ranged gunpowder fire.",
    "Talwar": "The Talwar is a type of sabre from the Indian subcontinent, characterized by a distinctively curved blade. Widely used by Maratha warriors.",
    "Wagh_Nakhe": "The Wagh Nakhe, or tiger claws, is a compact claw-like weapon associated with surprise attacks and close-range grappling."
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
        
        # Display scanner animation during processing
        scan_placeholder = st.empty()
        with scan_placeholder.container():
            st.markdown("""
                <div class="scanner-box">
                    <div class="scanner-line"></div>
                </div>
            """, unsafe_allow_html=True)
            st.image(image, caption="Active Scan Area", use_container_width=True)

        with st.spinner("Extracting structural blade and hilt contours..."):
            time.sleep(0.6)  # Allows the scanning beam animation to complete a sweep
            results = model(image)
            probs = results[0].probs

            top1_index = probs.top1
            raw_top1_name = results[0].names[top1_index]
            top1_conf = float(probs.top1conf.item())

            top1_name = raw_top1_name if top1_conf >= CONFIDENCE_THRESHOLD else "NON WEAPON"

            top5_indices = probs.top5
            top5_names = [results[0].names[i].replace('_', ' ') for i in top5_indices]
            top5_confs = [float(probs.data[i].item()) * 100 for i in top5_indices]

        # Remove scanning line after inference finishes
        scan_placeholder.empty()
        st.image(image, caption="Scanned Artifact", use_container_width=True)

if uploaded_file is not None:
    with col2:
        st.subheader("🎯 Analysis Results")

        if top1_name == "NON WEAPON":
            st.error("🚨 Alert: Non-weapon detected. Please frame a recognized Maratha warfield artifact.")
            st.metric(label="Identification Status", value="NON WEAPON")
            st.markdown("""
                <div class="weapon-card">
                    <h3>Notice</h3>
                    <p>The image contours do not sufficiently match any of the 15 weapon categories in the registry, or lighting conditions are insufficient for high-confidence classification.</p>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.metric(
                label="Weapon Class Identified",
                value=top1_name.upper().replace('_', ' '),
                delta=f"{top1_conf * 100:.1f}% Confidence Match"
            )
            desc = WEAPON_INFO.get(top1_name, "Description unavailable.")
            st.markdown(f"""
                <div class="weapon-card">
                    <h3>Historical Significance</h3>
                    <p>{desc}</p>
                </div>
            """, unsafe_allow_html=True)

        st.write("")
        tab1, tab2 = st.tabs(["📊 Confidence Distribution", "⚙️ Hardware Telemetry"])

        with tab1:
            if top1_name == "NON WEAPON":
                st.markdown("<p style='color:#D4AF37; font-style:italic;'>Closest historical weapon signatures to this image:</p>", unsafe_allow_html=True)

            df = pd.DataFrame({"Weapon": top5_names, "Score (%)": top5_confs})
            fig = px.bar(df, x="Score (%)", y="Weapon", orientation='h', text_auto='.1f')
            fig.update_traces(marker_color='#D4AF37', textfont_color='#FFFFFF')
            fig.update_layout(
                yaxis={'categoryorder': 'total ascending'},
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color="#E0E0E0"),
                margin=dict(l=0, r=0, t=10, b=0),
                height=260
            )
            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            st.write(f"- **Pre-processing Time:** `{results[0].speed['preprocess']:.1f} ms`")
            st.write(f"- **Inference Speed:** `{results[0].speed['inference']:.1f} ms`")
            st.write(f"- **Post-processing Time:** `{results[0].speed['postprocess']:.1f} ms`")
            st.write(f"- **Engine Version:** Ultralytics YOLOv8s-cls[cite: 1, 2]")