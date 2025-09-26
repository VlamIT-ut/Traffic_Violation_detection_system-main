import cv2
import numpy as np
import math
import streamlit as st
import time
from datetime import datetime
from ultralytics import YOLO
from modules.sort import Sort
# from modules.config import FINE_STRUCTURE, COUNT_LINE, DEFAULT_SPEED_LIMIT
from modules.fine_calculator import calculate_speed_violation_fine
from modules.speed_utils import detect_speed_violation
from modules.database import log_violation
from modules.email_utils import send_email_alert
from modules.plate_detection import process_frame_and_save

tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

last_violation_time = {}
MIN_VIOLATION_INTERVAL = 30  # 30 giây

# ========== CAMERA STREAM ==========
def process_camera(camera_index=0, pixels_per_meter=20, speed_limit=50, use_homography=True):
    cap = cv2.VideoCapture(camera_index)
    detected_vehicles = {}
    logged_violations = set()
    total_detected_vehicles = 0
    model = YOLO('Resources/yolov8n.pt')

    st.sidebar.subheader("🔧 Counting Line Settings")
    line_y_position = st.sidebar.slider("Line Position (Y)", 100, 600, 400, 10)
    global COUNT_LINE
    COUNT_LINE = [0, line_y_position, 1280, line_y_position]

    stop_camera = st.sidebar.button("Stop Camera")

    while cap.isOpened() and not stop_camera:
        ret, frame = cap.read()
        if not ret:
            st.warning("Camera not available or frame not captured.")
            break

        frame = cv2.resize(frame, (1280, 720))
        results = model.predict(source=frame, save=False, conf=0.1)
        annotated_frame = np.copy(results[0].plot())

        detection_array = np.empty((0, 6))  # thêm class_id
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            class_name = model.names[class_id]

            if class_name in ["car", "truck", "bus"] and confidence > 0.3:
                detection_entry = np.array([x1, y1, x2, y2, confidence, class_id])
                detection_array = np.vstack((detection_array, detection_entry))
            elif class_name == "motorbike" and confidence > 0.15:
                detection_entry = np.array([x1, y1, x2, y2, confidence, class_id])
                detection_array = np.vstack((detection_array, detection_entry))

        tracked_objects = tracker.update(detection_array[:, :5] if detection_array.shape[0] > 0 else detection_array)

        for i, obj in enumerate(tracked_objects):
            x1, y1, x2, y2, obj_id = map(int, obj)
            width, height = x2 - x1, y2 - y1
            center_x, center_y = x1 + width // 2, y2
            current_position = (center_x, center_y)
            current_time = time.time()

            # lấy class_id từ detection_array (nếu có)
            vehicle_type = "car"
            if i < detection_array.shape[0]:
                class_id = int(detection_array[i, 5])
                vehicle_type = model.names[class_id]

            # khởi tạo nếu mới
            if obj_id not in detected_vehicles:
                detected_vehicles[obj_id] = "UNKNOWN"
                total_detected_vehicles += 1

            vehicle_roi = frame[y1:y2, x1:x2]
            if vehicle_roi.size > 0 and y2 > y1 and x2 > x1:
                if obj_id in detected_vehicles and detected_vehicles[obj_id] == "UNKNOWN":
                    results = process_frame_and_save(vehicle_roi)
                    if results:
                        path, conf = results[0]
                        detected_vehicles[obj_id] = path
                    else:
                        detected_vehicles[obj_id] = "UNKNOWN"

            license_plate = detected_vehicles[obj_id]
            vehicle_id = license_plate if license_plate != "UNKNOWN" else f"ID_{obj_id}"

            # speed check
            speed_violation, speed = detect_speed_violation(
                obj_id, current_position, current_time, None, pixels_per_meter, speed_limit
            )
            violation_type = speed_violation

            if violation_type and speed > speed_limit:
                fine_info = calculate_speed_violation_fine(vehicle_type, speed_limit, speed, vehicle_type)
                if fine_info:
                    unique_key = f"{vehicle_id}_{violation_type}_{fine_info['violation_level']}"
                    last_time = last_violation_time.get(vehicle_id, 0)

                    if unique_key not in logged_violations and (current_time - last_time) > MIN_VIOLATION_INTERVAL:
                        logged_violations.add(unique_key)
                        last_violation_time[vehicle_id] = current_time
                        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

                        email_sent = send_email_alert(vehicle_id, violation_type, fine_info['fine_amount'])
                        log_violation(
                            vehicle_id, violation_type, timestamp, fine_info['fine_amount'],
                            email_sent, speed, vehicle_type,
                            fine_info['speed_excess'], fine_info['points'], fine_info['violation_level']
                        )

                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        cv2.putText(annotated_frame, f'{vehicle_id} - {vehicle_type.upper()} VIOLATION',
                                    (x1, y1 - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                        cv2.putText(annotated_frame, f'Speed: {speed:.1f} km/h (Limit: {speed_limit} km/h)',
                                    (x1, y1 - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                        fine_text = f'Fine: {int(fine_info["fine_amount"]):,} VND'.replace(",", ".")
                        if fine_info['points'] > 0:
                            fine_text += f' | -{fine_info["points"]} points'
                        cv2.putText(annotated_frame, fine_text,
                                    (x1, y2 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            else:
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
                cv2.putText(annotated_frame, f'ID: {obj_id} ({vehicle_type})', (x1, y1 - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                if speed > 0:
                    cv2.putText(annotated_frame, f'Speed: {speed:.1f} km/h',
                                (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

            cv2.circle(annotated_frame, (center_x, center_y), 5, (0, 0, 255), -1)

        cv2.line(annotated_frame, (COUNT_LINE[0], COUNT_LINE[1]), (COUNT_LINE[2], COUNT_LINE[3]), (0, 255, 0), 3)
        st.image(annotated_frame, channels="BGR", use_container_width=True)

    cap.release()
    st.success("Camera stream ended.")
    st.write(f"### Total Vehicles Detected: {total_detected_vehicles}")


# ========== VIDEO FILE ==========
def process_video(video_path, pixels_per_meter=20, speed_limit=50, use_homography=True):
    cap = cv2.VideoCapture(video_path)
    detected_vehicles = {}
    logged_violations = set()
    total_detected_vehicles = 0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    st.sidebar.subheader("🔧 Counting Line Settings")
    line_y_position = st.sidebar.slider("Line Position (Y)", 100, 600, 400, 10)
    global COUNT_LINE
    COUNT_LINE = [0, line_y_position, 1280, line_y_position]

    progress_bar = st.progress(0)
    status_text = st.empty()
    model = YOLO('Resources/yolov8n.pt')
    class_labels = ["person", "bicycle", "car", "motorbike", "bus", "truck"]

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (1280, 720))
        results = model.predict(source=frame, save=False, conf=0.1)
        annotated_frame = np.copy(results[0].plot())

        detection_array = np.empty((0, 6))
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                class_name = class_labels[class_id] if class_id < len(class_labels) else "car"

                if class_name in ["car", "truck", "bus"] and confidence > 0.3:
                    detection_entry = np.array([x1, y1, x2, y2, confidence, class_id])
                    detection_array = np.vstack((detection_array, detection_entry))
                elif class_name == "motorbike" and confidence > 0.15:
                    detection_entry = np.array([x1, y1, x2, y2, confidence, class_id])
                    detection_array = np.vstack((detection_array, detection_entry))

        tracked_objects = tracker.update(detection_array[:, :5] if detection_array.shape[0] > 0 else detection_array)

        for i, obj in enumerate(tracked_objects):
            x1, y1, x2, y2, obj_id = map(int, obj)
            width, height = x2 - x1, y2 - y1
            center_x, center_y = x1 + width // 2, y2
            current_position = (center_x, center_y)
            current_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if current_time <= 0:
                current_time = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) / fps

            vehicle_type = "car"
            if i < detection_array.shape[0]:
                class_id = int(detection_array[i, 5])
                vehicle_type = class_labels[class_id] if class_id < len(class_labels) else "car"

            if obj_id not in detected_vehicles:
                detected_vehicles[obj_id] = "UNKNOWN"
                total_detected_vehicles += 1

            vehicle_roi = frame[y1:y2, x1:x2]
            if vehicle_roi.size > 0 and y2 > y1 and x2 > x1:
                if obj_id in detected_vehicles and detected_vehicles[obj_id] == "UNKNOWN":
                    results = process_frame_and_save(vehicle_roi)
                    if results:
                        path, conf = results[0]
                        detected_vehicles[obj_id] = path
                    else:
                        detected_vehicles[obj_id] = "UNKNOWN"

            license_plate = detected_vehicles[obj_id]
            vehicle_id = license_plate if license_plate != "UNKNOWN" else f"ID_{obj_id}"

            # speed check
            speed_violation, speed = detect_speed_violation(
                obj_id, current_position, current_time, None, pixels_per_meter, speed_limit
            )
            violation_type = speed_violation

            if violation_type and speed > speed_limit:
                fine_info = calculate_speed_violation_fine(vehicle_type, speed_limit, speed, vehicle_type)
                if fine_info:
                    unique_key = f"{vehicle_id}_{violation_type}_{fine_info['violation_level']}"
                    last_time = last_violation_time.get(vehicle_id, 0)

                    if unique_key not in logged_violations and (time.time() - last_time) > MIN_VIOLATION_INTERVAL:
                        logged_violations.add(unique_key)
                        last_violation_time[vehicle_id] = time.time()
                        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

                        email_sent = send_email_alert(vehicle_id, violation_type, fine_info['fine_amount'])
                        log_violation(
                            vehicle_id, violation_type, timestamp, fine_info['fine_amount'],
                            email_sent, speed, vehicle_type,
                            fine_info['speed_excess'], fine_info['points'], fine_info['violation_level']
                        )

                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        cv2.putText(annotated_frame, f'{vehicle_id} - {vehicle_type.upper()} VIOLATION',
                                    (x1, y1 - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                        cv2.putText(annotated_frame, f'Speed: {speed:.1f} km/h (Limit: {speed_limit} km/h)',
                                    (x1, y1 - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

            cv2.circle(annotated_frame, (center_x, center_y), 5, (0, 0, 255), -1)

        cv2.line(annotated_frame, (COUNT_LINE[0], COUNT_LINE[1]), (COUNT_LINE[2], COUNT_LINE[3]), (0, 255, 0), 3)
        st.image(annotated_frame, channels="BGR", use_container_width=True)

        current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        progress = current_frame / frame_count
        progress_bar.progress(progress)
        status_text.text(f"Processing frame {current_frame}/{frame_count} - {progress*100:.1f}%")

    cap.release()
    st.success("Processing done!")
    st.write(f"### Total Vehicles Detected: {total_detected_vehicles}")