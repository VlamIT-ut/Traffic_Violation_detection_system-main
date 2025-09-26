import streamlit as st
import base64
import pandas as pd
import cv2
import numpy as np
import math
import time
# from modules.video_processing 
from modules.video_processing import process_video, process_camera
from modules.config import FINE_STRUCTURE, COUNT_LINE
from modules.database import initialize_database, update_database_schema
from modules.speed_utils import initialize_homography, CALIBRATION_POINTS, REAL_WIDTH_M, REAL_HEIGHT_M
from modules.plate_detection import process_frame_and_save

# Khởi tạo database và cập nhật schema
initialize_database()
update_database_schema()

def set_background(image_file):
    with open(image_file, "rb") as f:
        img_data = f.read()
    b64_encoded = base64.b64encode(img_data).decode()
    style = f"""
    <style>
    .stApp {{
        background-image: url(data:image/png;base64,{b64_encoded});
        background-size: cover;    
    }}
    </style>
    """
    st.markdown(style, unsafe_allow_html=True)

set_background("Resources/background.png")

st.markdown("<h1 style='color: black;'>🚦 Traffic Violation Detection System</h1>", unsafe_allow_html=True)
st.sidebar.header("Speed Detection Settings")
speed_limit = st.sidebar.slider("Speed Limit (km/h)", min_value=20, max_value=120, value=50, step=5)

st.sidebar.subheader("Calibration Settings")
use_homography = st.sidebar.checkbox("Use Homography Calibration", value=True, help="Enable for more accurate speed measurement")

if use_homography:
    st.sidebar.write("**Calibration Area (pixels):**")
    cal_x1 = st.sidebar.slider("Top-Left X", min_value=0, max_value=1280, value=400)
    cal_y1 = st.sidebar.slider("Top-Left Y", min_value=0, max_value=720, value=300)
    cal_x2 = st.sidebar.slider("Bottom-Right X", min_value=0, max_value=1280, value=600)
    cal_y2 = st.sidebar.slider("Bottom-Right Y", min_value=0, max_value=720, value=500)
    st.sidebar.write("**Real World Dimensions:**")
    real_width = st.sidebar.slider("Width (meters)", min_value=1.0, max_value=50.0, value=10.0, step=0.5)
    real_height = st.sidebar.slider("Height (meters)", min_value=1.0, max_value=50.0, value=5.0, step=0.5)
    CALIBRATION_POINTS = np.array([
        [cal_x1, cal_y1],
        [cal_x2, cal_y1],
        [cal_x2, cal_y2],
        [cal_x1, cal_y2]
    ], dtype=np.float32)
    REAL_WIDTH_M = real_width
    REAL_HEIGHT_M = real_height
    initialize_homography(CALIBRATION_POINTS, REAL_WIDTH_M, REAL_HEIGHT_M)
else:
    pixels_per_meter = st.sidebar.slider("Pixels per Meter (fallback)", min_value=5, max_value=50, value=20, step=1)

option = st.sidebar.selectbox("Choose an option", ["Use Camera", "Upload Video", "View Violations"])

if option == "Use Camera":
    if st.sidebar.button("Start Camera"):
        st.write("Starting the camera...")
        if use_homography:
            process_camera(speed_limit=speed_limit, use_homography=True)
        else:
            process_camera(pixels_per_meter=pixels_per_meter, speed_limit=speed_limit, use_homography=False)
elif option == "Upload Video":
    uploaded_file = st.file_uploader("Choose a video file", type=["mp4", "avi", "mov"])
    if uploaded_file is not None:
        with open("temp_video.mp4", "wb") as f:
            f.write(uploaded_file.read())
        st.write("Processing the uploaded video...")
        if use_homography:
            process_video("temp_video.mp4", speed_limit=speed_limit, use_homography=True)
        else:
            process_video("temp_video.mp4", pixels_per_meter=pixels_per_meter, speed_limit=speed_limit, use_homography=False)
elif option == "View Violations":
    st.header("Violation Records")
    import sqlite3
    conn = sqlite3.connect('violations.db')
    c = conn.cursor()
    c.execute("PRAGMA table_info(violations)")
    columns = [column[1] for column in c.fetchall()]
    # Kiểm tra các cột mới
    if all(col in columns for col in ['speed_kmh', 'vehicle_class', 'speed_excess', 'points_deducted', 'violation_level']):
        c.execute("SELECT id, vehicle_id, violation_type, timestamp, fine_amount, email_sent, speed_kmh, vehicle_class, speed_excess, points_deducted, violation_level FROM violations")
        rows = c.fetchall()
        if rows:
            df = pd.DataFrame(rows, columns=["ID", "Vehicle ID", "Violation Type", "Timestamp", "Fine Amount (VNĐ)", "Email Sent", "Speed (km/h)", "Vehicle Class", "Speed Excess (km/h)", "Points Deducted", "Violation Level"])
            st.write("### Violation Records Table")
            st.dataframe(df)
            
            # Thống kê chi tiết
            if not df.empty:
                st.write("### Speed Violation Statistics")
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Total Violations", len(df))
                with col2:
                    st.metric("Average Speed", f"{df['Speed (km/h)'].mean():.1f} km/h")
                with col3:
                    st.metric("Highest Speed", f"{df['Speed (km/h)'].max():.1f} km/h")
                with col4:
                    total_fine = df['Fine Amount (VNĐ)'].sum()
                    st.metric("Total Fine", f"{total_fine:,.0f} VNĐ".replace(",", "."))
                
                # Thống kê theo loại xe
                st.write("### Statistics by Vehicle Type")
                vehicle_stats = df.groupby('Vehicle Class').agg({
                    'Speed (km/h)': ['count', 'mean', 'max'],
                    'Fine Amount (VNĐ)': 'sum',
                    'Points Deducted': 'sum'
                }).round(1)
                st.dataframe(vehicle_stats)
    elif 'speed_kmh' in columns:
        c.execute("SELECT id, vehicle_id, violation_type, timestamp, fine_amount, email_sent, speed_kmh FROM violations")
        rows = c.fetchall()
        if rows:
            df = pd.DataFrame(rows, columns=["ID", "Vehicle ID", "Violation Type", "Timestamp", "Fine Amount", "Email Sent", "Speed (km/h)"])
            st.write("### Violation Records Table")
            st.dataframe(df)

            if not df.empty:
                st.write("### Speed Violation Statistics")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Speed Violations", len(df))
                with col2:
                    st.metric("Average Speed", f"{df['Speed (km/h)'].mean():.1f} km/h")
                with col3:
                    st.metric("Highest Speed", f"{df['Speed (km/h)'].max():.1f} km/h")
        else:
            st.write("No violations detected.")
    else:
        c.execute("SELECT id, vehicle_id, violation_type, timestamp, fine_amount, email_sent FROM violations")
        rows = c.fetchall()
        if rows:
            df = pd.DataFrame(rows, columns=["ID", "Vehicle ID", "Violation Type", "Timestamp", "Fine Amount", "Email Sent"])
            st.write("### Violation Records Table")
            st.dataframe(df)
            st.info("Speed information not available in this database. Please restart the application to update the database schema.")
        else:
            st.write("No violations detected.")
    conn.close()
