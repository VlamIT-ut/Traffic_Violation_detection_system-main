# Traffic_Violation_detection_system
# 🚦 Real-Time Traffic Violation Detection System

This project is a real-time traffic violation monitoring system that uses YOLOv8 for object detection and Streamlit for user interface. It detects, tracks, and logs traffic violations like overspeeding from both live camera feeds and uploaded videos.

## ✨ Features

- ✅ Detects vehicles (cars, bikes, trucks, buses) using YOLOv8.
- 🚗 Tracks vehicles using a tracker (e.g., SORT).
- 📍 Identifies license plates (YOLO).
- 🚨 Detects common traffic violations:
  - Overspeeding
- 📧 Sends email alerts for violations.
- 📊 Stores violations in an SQLite database.
- 📹 Works with both live camera and video file uploads.
- 📈 Displays results and violation logs in a clean Streamlit dashboard.

---

## 🛠️ Technologies Used

- Python
- OpenCV
- YOLOv8 (Ultralytics)
- Streamlit
- SQLite
- NumPy / Pandas
- smtplib (for email alerts)

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
https://github.com/VlamIT-ut/Traffic_Violation_detection_system-main.git
```
### 2. Create a virtual environment

python -m venv "your venv name"
source venv/bin/activate      # On Windows: venv\Scripts\activate
pip install -r requirements.txt

### 3. Install dependencies

```bash
pip install -r requirements.txt
```


### 4. Run the application

```bash
python -m streamlit run main.py
```

---

## 🧠 Future Enhancements

- Integrate ANPR (Automatic Number Plate Recognition)
- Add a fine payment portal
- Export reports to Excel/PDF
- Multi-camera support

---

## 📬 Contact

For any inquiries or collaboration, feel free to reach out:

- **GitHub:**(https://github.com/VlamIT-ut)

---

