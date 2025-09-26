# Cấu trúc phạt theo Nghị định 168/2024/NĐ-CP
FINE_STRUCTURE = {
    # Phạt cho ô tô (car, truck, bus)
    "car_5_10": {"min": 800000, "max": 1000000, "points": 0},      # 5-10 km/h
    "car_10_20": {"min": 4000000, "max": 6000000, "points": 2},    # 10-20 km/h  
    "car_20_35": {"min": 6000000, "max": 8000000, "points": 4},    # 20-35 km/h
    "car_over_35": {"min": 12000000, "max": 14000000, "points": 6}, # >35 km/h
    
    # Phạt cho xe máy (motorbike)
    "motorbike_5_10": {"min": 400000, "max": 600000, "points": 0},  # 5-10 km/h
    "motorbike_10_20": {"min": 800000, "max": 1000000, "points": 0}, # 10-20 km/h
    "motorbike_over_20": {"min": 6000000, "max": 8000000, "points": 0}, # >20 km/h
    
    # Phạt khi gây tai nạn
    "accident": {"min": 20000000, "max": 22000000, "points": 10}
}

# Default speed limit (adjustable)
DEFAULT_SPEED_LIMIT = 50  # km/h

# Vehicle counting line - can be adjusted to span across the entire screen
# Format: [x1, y1, x2, y2] - coordinates of start and end points of the line
# To span across 1280x720 screen: [0, y, 1280, y]
COUNT_LINE = [0, 400, 1280, 400]  # Horizontal line in the middle of the screen
