import cv2
import numpy as np

def detect_violation(vehicle_roi, frame, vehicle_id=None, current_position=None, current_time=None):
    # Chỉ giữ lại vi phạm tốc độ, các vi phạm khác đã được loại bỏ
    # Vi phạm tốc độ được xử lý trong speed_utils.py
    return None
