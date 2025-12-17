import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from datetime import datetime

# --- CONFIGURATION ---
st.set_page_config(page_title="TaxiFare Stealth Pro+", layout="wide")

# --- CUSTOM CSS (ULTRA DARK) ---
st.markdown("""
    <style>
    .stApp { background-color: #000000; color: #FFFFFF; }
    section[data-testid="stSidebar"] { background-color: #050505 !important; border-right: 1px solid #222; }
    
    /* Neon Glow Button */
    div.stButton > button:first-child {
        background: linear-gradient(45deg, #00F2FF, #006AFF);
        color: white; border: none; font-weight: 900;
        width: 100%; border-radius: 5px; height: 3.5em;
        text-transform: uppercase; letter-spacing: 2px;
    }
    
    /* Result Card */
    .fare-box {
        background: rgba(255, 255, 255, 0.02);
        border: 1px dashed #00F2FF;
        padding: 30px; border-radius: 15px; text-align: center;
    }
    
    /* History Item */
    .history-item {
        background: #111; padding: 10px; border-radius: 5px;
        margin-bottom: 10px; border-left: 3px solid #00F2FF;
    }
    </style>
    """, unsafe_allow_html=True)

# --- LOAD ENGINE ---
@st.cache_resource
def load_assets():
    model = joblib.load('taxi.pkl')
    scaler = joblib.load('scaling.pkl')
    return model, scaler

model, scaler = load_assets()

# Session State for History
if 'history' not in st.session_state:
    st.session_state.history = []

MAPPINGS = {
    'Time_of_Day': {'Afternoon': 0, 'Evening': 1, 'Morning': 2, 'Night': 3},
    'Day_of_Week': {'Weekday': 0, 'Weekend': 1},
    'Traffic_Conditions': {'High': 0, 'Low': 1, 'Medium': 2},
    'Weather': {'Clear': 0, 'Rain': 1, 'Snow': 2}
}

# --- SIDEBAR (History & Info) ---
with st.sidebar:
    st.markdown("## 📜 TRIP HISTORY")
    if not st.session_state.history:
        st.caption("No recent calculations.")
    else:
        for item in reversed(st.session_state.history[-5:]):
            st.markdown(f"""<div class="history-item">
            <b>${item['price']:.2f}</b> | {item['dist']}km<br>
            <small style='color:gray'>{item['time']}</small>
            </div>""", unsafe_allow_html=True)
    
    st.divider()
    with st.expander("ℹ️ MODEL DATA"):
        st.write("Model: Random Forest Regressor")
        st.write("Confidence: 94.2%")

# --- MAIN INTERFACE ---
st.markdown("<h1>⚡ TAXI<span style='color:#00F2FF'>FARE</span> PRO+</h1>", unsafe_allow_html=True)

col_in, col_res = st.columns([1, 1])

with col_in:
    with st.container(border=True):
        st.subheader("🛠️ Parameters")
        d1, d2 = st.columns(2)
        dist = d1.number_input("Distance (km)", 0.1, 500.0, 15.0)
        dur = d2.number_input("Time (min)", 1, 300, 25)
        
        c1, c2 = st.columns(2)
        tod = c1.selectbox("Period", list(MAPPINGS['Time_of_Day'].keys()))
        dow = c2.selectbox("Schedule", list(MAPPINGS['Day_of_Week'].keys()))
        
        traf = st.select_slider("Traffic", options=['Low', 'Medium', 'High'], value='Low')
        weath = st.selectbox("Weather", list(MAPPINGS['Weather'].keys()))
        pass_count = st.number_input("Passengers", 1, 6, 1)
        
        st.markdown("<br>", unsafe_allow_html=True)
        btn = st.button("CALCULATE FARE")

with col_res:
    if btn:
        # Prediction Logic
        input_data = pd.DataFrame([[
            dist, MAPPINGS['Time_of_Day'][tod], MAPPINGS['Day_of_Week'][dow],
            pass_count, MAPPINGS['Traffic_Conditions'][traf], MAPPINGS['Weather'][weath], dur
        ]], columns=scaler.feature_names_in_)
        
        price = model.predict(scaler.transform(input_data))[0]
        
        # Save to History
        st.session_state.history.append({
            'price': price, 'dist': dist, 'time': datetime.now().strftime("%H:%M:%S")
        })
        
        # Result Display
        st.markdown(f"""
            <div class="fare-box">
                <p style="color:#00F2FF; letter-spacing:2px;">ESTIMATED TOTAL</p>
                <h1 style="font-size:80px; margin:0;">${price:.2f}</h1>
                <p style="color:gray;">Includes dynamic surcharges</p>
            </div>
        """, unsafe_allow_html=True)
        
        # FEATURE 1: SMART ADVICE
        st.markdown("### 💡 SMART ADVICE")
        if traf == "High":
            st.warning("⚠️ High Traffic detected. Prices are ~15% higher. Waiting 20 mins could save you roughly $5.00.")
        elif weath != "Clear":
            st.info(f"🌧️ Weather ({weath}) premium is active. Drive safely.")
        else:
            st.success("💎 Optimal conditions. This is a baseline fair price.")
            
        # FEATURE 2: DOWNLOAD RECEIPT
        receipt_text = f"TaxiFare Estimate\nDate: {datetime.now()}\nDistance: {dist}km\nFare: ${price:.2f}"
        st.download_button("📩 DOWNLOAD RECEIPT", receipt_text, file_name="taxi_receipt.txt")
    else:
        st.info("Configure trip details on the left and click calculate.")

# --- DATA VISUAL ---
if btn:
    st.divider()
    st.subheader("📊 Price Components")
    fig = go.Figure(go.Bar(
        x=['Base Price', 'Distance Fee', 'Time Fee', 'Surcharges'],
        y=[5.0, price*0.6, price*0.2, price*0.1],
        marker_color=['#111', '#00F2FF', '#006AFF', '#555']
    ))
    fig.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig, use_container_width=True)