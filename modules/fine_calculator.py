"""
Tính phạt vi phạm tốc độ theo Nghị định 168/2024/NĐ-CP
"""
import random
from modules.config import FINE_STRUCTURE

FINE_STRUCTURE = {
    "car_5_10":      {"min": 800_000,  "max": 1_000_000, "points": 0},
    "car_10_20":     {"min": 400_000,"max": 6_000_000, "points": 2},
    "car_20_35":     {"min": 6_000_000,"max": 8_000_000, "points": 4},
    "car_over_35":   {"min": 12_000_000,"max": 14_000_000,"points": 6},

    "motorbike_5_10": {"min": 400_000, "max": 600_000, "points": 0},
    "motorbike_10_20":{"min": 800_000, "max": 1_000_000, "points": 0},
    "motorbike_over_20":{"min": 6_000_000, "max": 8_000_000, "points": 4},
}

def get_vehicle_type(class_name):
    """
    Xác định loại phương tiện từ tên class YOLO
    """
    if class_name in ["car", "truck", "bus"]:
        return "car"
    elif class_name in ["motorbike", "bicycle"]:
        return "motorbike"
    else:
        return "car"  # Mặc định là ô tô

def calculate_speed_violation_fine(vehicle_type, speed_limit, actual_speed, class_name=None):
    """
    Tính phạt vi phạm tốc độ theo quy định Việt Nam
    
    Args:
        vehicle_type: Loại xe ("car" hoặc "motorbike")
        speed_limit: Tốc độ giới hạn (km/h)
        actual_speed: Tốc độ thực tế (km/h)
        class_name: Tên class từ YOLO (tùy chọn)
    
    Returns:
        dict: {"fine_amount": int, "points": int, "violation_level": str}
    """
    if class_name:
        vehicle_type = get_vehicle_type(class_name)
    
    speed_excess = actual_speed - speed_limit
    
    if speed_excess < 5:
        return None  # Không vi phạm
    
    # Xác định mức vi phạm
    if vehicle_type == "car":
        if 5 <= speed_excess < 10:
            violation_key = "car_5_10"
        elif 10 <= speed_excess <= 20:
            violation_key = "car_10_20"
        elif 20 < speed_excess <= 35:
            violation_key = "car_20_35"
        elif speed_excess > 35:
            violation_key = "car_over_35"
    else:  # motorbike
        if 5 <= speed_excess < 10:
            violation_key = "motorbike_5_10"
        elif 10 <= speed_excess <= 20:
            violation_key = "motorbike_10_20"
        elif speed_excess > 20:
            violation_key = "motorbike_over_20"
    
    # Lấy thông tin phạt
    fine_info = FINE_STRUCTURE[violation_key]
    
    step = 10000
    fine_amount = random.randrange(fine_info["min"], fine_info["max"], step)
    points = fine_info["points"]
    
    return {
        "fine_amount": fine_amount,
        "points": points,
        "violation_level": violation_key,
        "speed_excess": speed_excess,
        "vehicle_type": vehicle_type
    }

def format_fine_amount(amount):
    """
    Format số tiền phạt theo định dạng Việt Nam
    """
    return f"{amount:,} VNĐ".replace(",", ".")

def get_violation_description(violation_level, speed_excess, vehicle_type):
    """
    Tạo mô tả vi phạm bằng tiếng Việt
    """
    descriptions = {
        "car_5_10": f"Ô tô vượt quá tốc độ {speed_excess:.1f} km/h (5-10 km/h)",
        "car_10_20": f"Ô tô vượt quá tốc độ {speed_excess:.1f} km/h (10-20 km/h)",
        "car_20_35": f"Ô tô vượt quá tốc độ {speed_excess:.1f} km/h (20-35 km/h)",
        "car_over_35": f"Ô tô vượt quá tốc độ {speed_excess:.1f} km/h (trên 35 km/h)",
        "motorbike_5_10": f"Xe máy vượt quá tốc độ {speed_excess:.1f} km/h (5-10 km/h)",
        "motorbike_10_20": f"Xe máy vượt quá tốc độ {speed_excess:.1f} km/h (10-20 km/h)",
        "motorbike_over_20": f"Xe máy vượt quá tốc độ {speed_excess:.1f} km/h (trên 20 km/h)"
    }
    
    return descriptions.get(violation_level, f"Vi phạm tốc độ {speed_excess:.1f} km/h")

# Test function
if __name__ == "__main__":
    # Test với các trường hợp khác nhau
    test_cases = [
        ("car", 50, 58, "car"),      # Ô tô vượt 8 km/h
        ("car", 50, 65, "car"),      # Ô tô vượt 15 km/h  
        ("car", 50, 80, "car"),      # Ô tô vượt 30 km/h
        ("motorbike", 50, 58, "motorbike"),  # Xe máy vượt 8 km/h
        ("motorbike", 50, 75, "motorbike"),  # Xe máy vượt 25 km/h
    ]
    
    for vehicle_type, speed_limit, actual_speed, class_name in test_cases:
        result = calculate_speed_violation_fine(vehicle_type, speed_limit, actual_speed, class_name)
        if result:
            print(f"{vehicle_type.upper()}: {actual_speed} km/h (giới hạn: {speed_limit} km/h)")
            print(f"  Phạt: {format_fine_amount(result['fine_amount'])}")
            print(f"  Điểm trừ: {result['points']}")
            print(f"  Mô tả: {get_violation_description(result['violation_level'], result['speed_excess'], vehicle_type)}")
            print()
