import numpy as np
import cv2
import time
from collections import deque

# Default calibration points and real-world dimensions
CALIBRATION_POINTS = np.array([
    [400, 300],
    [600, 300],
    [600, 500],
    [400, 500]
], dtype=np.float32)
REAL_WIDTH_M = 10.0
REAL_HEIGHT_M = 5.0

vehicle_positions = {}
vehicle_timestamps = {}
speed_history = {}
MAX_REASONABLE_SPEED_KMH = 200.0
SMOOTH_N = 3

def initialize_homography(calibration_points=CALIBRATION_POINTS, real_width=REAL_WIDTH_M, real_height=REAL_HEIGHT_M):
    dst_points = np.array([
        [0.0, 0.0],
        [real_width, 0.0],
        [real_width, real_height],
        [0.0, real_height]
    ], dtype=np.float32)
    H, status = cv2.findHomography(calibration_points, dst_points)
    return H

def pixel_to_meters(pixel_point, homography_matrix=None):
    if homography_matrix is None:
        return pixel_point[0] / 20.0, pixel_point[1] / 20.0
    pt_px = np.array([[[pixel_point[0], pixel_point[1]]]], dtype=np.float32)
    pt_m = cv2.perspectiveTransform(pt_px, homography_matrix)
    return float(pt_m[0, 0, 0]), float(pt_m[0, 0, 1])

def calculate_speed(vehicle_id, current_position, current_time, homography_matrix=None, pixels_per_meter=20, speed_limit=50):
    global vehicle_positions, vehicle_timestamps, speed_history
    if vehicle_id not in vehicle_positions:
        vehicle_positions[vehicle_id] = current_position
        vehicle_timestamps[vehicle_id] = current_time
        speed_history[vehicle_id] = deque(maxlen=SMOOTH_N)
        return 0, False
    prev_position = vehicle_positions[vehicle_id]
    prev_time = vehicle_timestamps[vehicle_id]
    time_elapsed = current_time - prev_time
    if time_elapsed <= 0:
        time_elapsed = 1.0 / 30.0
    if homography_matrix is not None:
        prev_x_m, prev_y_m = pixel_to_meters(prev_position, homography_matrix)
        curr_x_m, curr_y_m = pixel_to_meters(current_position, homography_matrix)
    else:
        prev_x_m, prev_y_m = prev_position[0] / pixels_per_meter, prev_position[1] / pixels_per_meter
        curr_x_m, curr_y_m = current_position[0] / pixels_per_meter, current_position[1] / pixels_per_meter
    dx = curr_x_m - prev_x_m
    dy = curr_y_m - prev_y_m
    distance_meters = np.sqrt(dx*dx + dy*dy)
    speed_ms = distance_meters / time_elapsed
    speed_kmh_candidate = speed_ms * 3.6
    speed_kmh = None
    if 0 <= speed_kmh_candidate <= MAX_REASONABLE_SPEED_KMH:
        speed_history[vehicle_id].append(speed_kmh_candidate)
        if len(speed_history[vehicle_id]) > 0:
            speed_kmh = sum(speed_history[vehicle_id]) / len(speed_history[vehicle_id])
    else:
        if len(speed_history[vehicle_id]) > 0:
            speed_kmh = sum(speed_history[vehicle_id]) / len(speed_history[vehicle_id])
    vehicle_positions[vehicle_id] = current_position
    vehicle_timestamps[vehicle_id] = current_time
    is_overspeeding = speed_kmh is not None and speed_kmh > speed_limit
    return speed_kmh if speed_kmh is not None else 0, is_overspeeding

def is_overspeeding(vehicle_id, current_position, current_time, homography_matrix=None, pixels_per_meter=20, speed_limit=50):
    speed, is_overspeeding_flag = calculate_speed(vehicle_id, current_position, current_time, homography_matrix, pixels_per_meter, speed_limit)
    return is_overspeeding_flag, speed

def detect_speed_violation(vehicle_id, current_position, current_time, homography_matrix=None, pixels_per_meter=20, speed_limit=50):
    if vehicle_id is not None and current_position is not None and current_time is not None:
        is_overspeeding_flag, speed = is_overspeeding(vehicle_id, current_position, current_time, homography_matrix, pixels_per_meter, speed_limit)
        if is_overspeeding_flag:
            return "Overspeeding", speed
    return None, 0
