import sqlite3
from datetime import datetime

def initialize_database():
    conn = sqlite3.connect('violations.db') 
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS violations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            vehicle_id TEXT NOT NULL,
            violation_type TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            fine_amount REAL NOT NULL,
            email_sent TEXT NOT NULL DEFAULT 'No',
            speed_kmh REAL DEFAULT 0,
            vehicle_class TEXT DEFAULT 'unknown',
            speed_excess REAL DEFAULT 0,
            points_deducted INTEGER DEFAULT 0,
            violation_level TEXT DEFAULT 'unknown'
        )
    ''')
    c.execute("PRAGMA table_info(violations)")
    columns = [column[1] for column in c.fetchall()]
    if 'speed_kmh' not in columns:
        c.execute("ALTER TABLE violations ADD COLUMN speed_kmh REAL DEFAULT 0")
    conn.commit()
    conn.close()

def update_database_schema():
    conn = sqlite3.connect('violations.db')
    c = conn.cursor()  # Thêm dòng này để tạo cursor
    c.execute("PRAGMA table_info(violations)")
    columns = [column[1] for column in c.fetchall()]
    if 'speed_kmh' not in columns:
        try:
            c.execute("ALTER TABLE violations ADD COLUMN speed_kmh REAL DEFAULT 0")
            conn.commit()
        except sqlite3.OperationalError as e:
            print(f"Error adding speed_kmh column: {e}")
    conn.close()

def log_violation(vehicle_id, violation_type, timestamp, fine_amount, email_sent, speed_kmh=0, 
                 vehicle_class='unknown', speed_excess=0, points_deducted=0, violation_level='unknown'):
    # Nếu không nhận diện được biển số thì lưu là 'UNKNOWN'
    if not vehicle_id or vehicle_id.strip() == "":
        vehicle_id = "UNKNOWN"
    conn = sqlite3.connect('violations.db')
    c = conn.cursor()
    c.execute("PRAGMA table_info(violations)")
    columns = [column[1] for column in c.fetchall()]
    
    # Kiểm tra và thêm các cột mới nếu cần
    new_columns = ['vehicle_class', 'speed_excess', 'points_deducted', 'violation_level']
    for col in new_columns:
        if col not in columns:
            if col == 'points_deducted':
                c.execute(f"ALTER TABLE violations ADD COLUMN {col} INTEGER DEFAULT 0")
            else:
                c.execute(f"ALTER TABLE violations ADD COLUMN {col} TEXT DEFAULT 'unknown'")
    
    # Insert dữ liệu
    if all(col in columns for col in ['speed_kmh', 'vehicle_class', 'speed_excess', 'points_deducted', 'violation_level']):
        c.execute(
            "INSERT INTO violations (vehicle_id, violation_type, timestamp, fine_amount, email_sent, speed_kmh, vehicle_class, speed_excess, points_deducted, violation_level) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (vehicle_id, violation_type, timestamp, fine_amount, email_sent, speed_kmh, vehicle_class, speed_excess, points_deducted, violation_level)
        )
    elif 'speed_kmh' in columns:
        c.execute(
            "INSERT INTO violations (vehicle_id, violation_type, timestamp, fine_amount, email_sent, speed_kmh) VALUES (?, ?, ?, ?, ?, ?)",
            (vehicle_id, violation_type, timestamp, fine_amount, email_sent, speed_kmh)
        )
    else:
        c.execute(
            "INSERT INTO violations (vehicle_id, violation_type, timestamp, fine_amount, email_sent) VALUES (?, ?, ?, ?, ?)",
            (vehicle_id, violation_type, timestamp, fine_amount, email_sent)
        )
    conn.commit()
    conn.close()

def print_all_violations():
    conn = sqlite3.connect('violations.db')
    c = conn.cursor()
    c.execute("SELECT * FROM violations")
    rows = c.fetchall()
    for row in rows:
        print(row)
    conn.close()

