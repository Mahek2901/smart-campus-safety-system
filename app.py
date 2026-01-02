import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from datetime import datetime

# ---------- PAGE CONFIG ----------
st.set_page_config(
    page_title="Smart Campus Safety",
    layout="wide",
    page_icon="🚨"
)

# ---------- CUSTOM CSS ----------
st.markdown("""
<style>
.main {
    background-color: #f5f7fa;
}
.block-container {
    padding-top: 1rem;
}
.header {
    background: linear-gradient(90deg, #ff512f, #dd2476);
    padding: 1.5rem;
    border-radius: 10px;
    color: white;
    text-align: center;
}
.status-card {
    padding: 1rem;
    border-radius: 10px;
    margin-bottom: 10px;
    font-size: 18px;
    font-weight: bold;
}
.safe {
    background-color: #d4edda;
    color: #155724;
}
.fire {
    background-color: #f8d7da;
    color: #721c24;
}
.intrusion {
    background-color: #fff3cd;
    color: #856404;
}
</style>
""", unsafe_allow_html=True)

# ---------- HEADER ----------
st.markdown("""
<div class="header">
    <h1>🏫 Smart Campus Safety & Emergency Response</h1>
    <h4>AI-Powered Real-Time Monitoring Dashboard</h4>
</div>
""", unsafe_allow_html=True)

st.write("")

# ---------- MODEL ----------
model = YOLO("yolov8n.pt")

# ---------- SIDEBAR ----------
st.sidebar.markdown("## ⚙ Control Panel")
location = st.sidebar.selectbox(
    "📍 Camera Location",
    ["Main Gate", "Library", "Parking Area", "Hostel", "Classroom"]
)

start = st.sidebar.toggle("▶ Start Monitoring")

# ---------- LAYOUT ----------
col1, col2 = st.columns([3, 1])
alert_placeholder = col2.empty()

# ---------- CAMERA ----------
if start:
    cap = cv2.VideoCapture(0)
    frame_window = col1.image([])

    last_status = "SAFE"

    while True:
        ret, frame = cap.read()
        if not ret:
            st.error("Camera not accessible")
            break

        results = model(frame, conf=0.4)
        annotated = results[0].plot()

        # ---------- FIRE DETECTION ----------
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_red = np.array([0, 120, 70])
        upper_red = np.array([10, 255, 255])
        fire_pixels = cv2.countNonZero(
            cv2.inRange(hsv, lower_red, upper_red)
        )
        fire_detected = fire_pixels > 2000

        # ---------- PERSON DETECTION ----------
        intrusion = False
        for box in results[0].boxes:
            cls = int(box.cls[0])
            if model.names[cls] == "person":
                intrusion = True

        # ---------- STATUS LOGIC ----------
        if fire_detected:
            status = "FIRE"
        elif intrusion:
            status = "INTRUSION"
        else:
            status = "SAFE"

        # ---------- STATUS UI ----------
        if status == "SAFE":
            alert_placeholder.markdown(
                "<div class='status-card safe'>✅ AREA SAFE</div>",
                unsafe_allow_html=True
            )

        elif status == "FIRE":
            alert_placeholder.markdown(
                "<div class='status-card fire'>🔥 FIRE DETECTED</div>",
                unsafe_allow_html=True
            )

        elif status == "INTRUSION":
            alert_placeholder.markdown(
                "<div class='status-card intrusion'>🚶 INTRUSION DETECTED</div>",
                unsafe_allow_html=True
            )

        frame_window.image(annotated, channels="BGR")

else:
    st.info("👈 Start monitoring from sidebar")
