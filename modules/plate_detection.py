# detectplates.py
import os, time, sqlite3, cv2
from datetime import datetime
from ultralytics import YOLO

DB_PATH = 'traffic_violation.db'
PLATE_SAVE_FOLDER = 'plates'
os.makedirs(PLATE_SAVE_FOLDER, exist_ok=True)

yolo_plate_model = YOLO(r'Resources/best.pt').to('cpu')

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute('''
        CREATE TABLE IF NOT EXISTS plates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            plate_image BLOB,
            confidence REAL,
            detected_at TEXT
        )
    ''')
    conn.commit()
    conn.close()

init_db()

def save_plate_image(image_bgr, confidence=None):
    success, img_encoded = cv2.imencode('.jpg', image_bgr)
    if not success:
        return None
    img_bytes = img_encoded.tobytes()

    timestamp = datetime.utcnow().isoformat(timespec='seconds') + 'Z'
    filename = f"plate_{int(time.time()*1000)}.jpg"
    path = os.path.join(PLATE_SAVE_FOLDER, filename)
    with open(path, 'wb') as f:
        f.write(img_bytes)

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute('''
        INSERT INTO plates (filename, plate_image, confidence, detected_at)
        VALUES (?, ?, ?, ?)
    ''', (path, img_bytes, confidence, timestamp))
    conn.commit()
    conn.close()
    return path

def process_frame_and_save(frame_bgr, conf_thresh=0.35):
    results = yolo_plate_model(frame_bgr)
    saved_paths = []
    r = results[0]
    if hasattr(r, 'boxes'):
        for box in r.boxes:
            conf = float(box.conf.cpu().numpy())
            if conf < conf_thresh:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            crop = frame_bgr[y1:y2, x1:x2].copy()
            path = save_plate_image(crop, confidence=conf)
            saved_paths.append((path, conf))
    return saved_paths
