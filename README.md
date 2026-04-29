# 🎯 AI Proctored Examination System

Deep Learning based live proctoring with cheating detection, multi-person tracking,
automatic screenshot capture, and a real-time web dashboard.

---

## 📦 Project Structure

```
proctor_system/
├── proctor_backend.py     ← Main Python server (Flask + CV + YOLO)
├── dashboard.html         ← Live dashboard UI (auto-served)
├── requirements.txt       ← Python dependencies
├── cheating_screenshots/  ← Auto-created, stores evidence images
├── cheating_log.json      ← Auto-created, full event log
└── .vscode/
    └── launch.json        ← VS Code run config
```

---

## ⚙️ Setup (One-Time)

### 1. Install Python 3.10+
Download from https://python.org

### 2. Install Dependencies
Open a terminal in the project folder and run:
```bash
pip install -r requirements.txt
```
> **Note:** PyTorch install may take a few minutes. YOLOv8 weights (~6 MB)
> will auto-download on first run.

### 3. (Optional) GPU Acceleration
For faster detection with NVIDIA GPU:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

---

## 🚀 Running in VS Code

**Option A — F5 Key:**
1. Open the project folder in VS Code
2. Press **F5** (uses `.vscode/launch.json`)

**Option B — Terminal:**
```bash
python proctor_backend.py
```

Then open your browser to:
```
http://localhost:5000
```

---

## 🖥️ Dashboard Usage

| Button | Action |
|--------|--------|
| ▶ START | Activates camera and begins monitoring |
| ■ STOP | Stops monitoring (saves all data) |

### Tabs:
- **EVENTS** — Live feed of all detected cheating events
- **PERSONS** — Per-person cheating count and history
- **CAPTURES** — Thumbnail grid of all screenshot evidence (click to enlarge)

---

## 🔍 What It Detects

| Detection | Method | Trigger |
|-----------|--------|---------|
| Multiple persons | YOLOv8 | > 1 person in frame |
| Phone / device | YOLOv8 | cell phone, laptop, book detected |
| Head turn left/right | MediaPipe FaceMesh + PnP | Yaw > 25° |
| Looking down (phone in lap) | MediaPipe FaceMesh + PnP | Pitch < -20° |

---

## 📁 Evidence Storage

- **Screenshots** saved to `cheating_screenshots/` with format:
  `P{id}_{reason}_{timestamp}.jpg`
- **Full log** saved to `cheating_log.json` (JSON, human-readable)
- Screenshots have a **5-second cooldown** per person to avoid flooding

---

## ⚙️ Configuration (top of proctor_backend.py)

```python
MAX_PERSONS_ALLOWED = 1       # Change to allow more
HEAD_TURN_THRESHOLD = 25      # Degrees before flagging (lower = stricter)
LOOK_DOWN_THRESHOLD = 20      # Degrees below center
PHONE_CONFIDENCE = 0.45       # YOLO confidence for devices
SCREENSHOT_COOLDOWN = 5       # Seconds between screenshots per person
```

---

## 🛠️ Troubleshooting

| Problem | Fix |
|---------|-----|
| Camera not opening | Check another app isn't using it; try `cv2.VideoCapture(1)` |
| YOLO download fails | Run `from ultralytics import YOLO; YOLO("yolov8n.pt")` separately |
| MediaPipe error | `pip install mediapipe --upgrade` |
| Port 5000 in use | Change port in last line: `socketio.run(app, port=5001)` |
| Slow FPS | Reduce camera resolution in `camera_loop()` to 640×480 |
