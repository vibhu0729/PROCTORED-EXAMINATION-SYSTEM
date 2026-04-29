import cv2
import numpy as np
import threading
import time
import os
import json
import base64
from datetime import datetime
from flask import Flask, Response, jsonify, render_template_string, send_from_directory
from flask_socketio import SocketIO, emit
import mediapipe as mp
from ultralytics import YOLO

# ─── Configuration ─────────────────────────────────────────────
SCREENSHOTS_DIR = "cheating_screenshots"
LOG_FILE = "cheating_log.json"
CONFIDENCE_THRESHOLD = 0.5
MAX_PERSONS_ALLOWED = 1          # Exam rule: 1 person only
HEAD_TURN_THRESHOLD = 25         # degrees
LOOK_DOWN_THRESHOLD = 20         # degrees (phone check)
PHONE_CONFIDENCE = 0.45
SCREENSHOT_COOLDOWN = 5          # seconds between screenshots per person
os.makedirs(SCREENSHOTS_DIR, exist_ok=True)

# ─── Flask App ──────────────────────────────────────────────────
app = Flask(__name__)
app.config['SECRET_KEY'] = 'proctor_secret_2024'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# ─── Global State ───────────────────────────────────────────────
class ProctoringState:
    def __init__(self):
        self.is_running = False
        self.cap = None
        self.frame_lock = threading.Lock()
        self.latest_frame = None
        self.persons = {}           # person_id -> PersonRecord
        self.total_cheating_events = 0
        self.session_start = None
        self.frame_count = 0
        self.fps = 0
        self.last_screenshot_time = {}  # person_id -> timestamp

state = ProctoringState()

class PersonRecord:
    def __init__(self, person_id):
        self.person_id = person_id
        self.cheating_count = 0
        self.cheating_events = []
        self.first_seen = datetime.now().isoformat()
        self.bbox = None
        self.active = True

    def to_dict(self):
        return {
            "person_id": self.person_id,
            "cheating_count": self.cheating_count,
            "cheating_events": self.cheating_events[-10:],
            "first_seen": self.first_seen,
            "active": self.active
        }

# ─── Model Loader ───────────────────────────────────────────────
class ModelManager:
    def __init__(self):
        self.yolo = None
        self.face_mesh = None
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self._load_models()

    def _load_models(self):
        print("[INFO] Loading YOLOv8 model...")
        try:
            self.yolo = YOLO("yolov8n.pt")   # auto-downloads on first run
            print("[INFO] YOLO loaded ✓")
        except Exception as e:
            print(f"[WARN] YOLO load failed: {e}")

        print("[INFO] Loading MediaPipe FaceMesh...")
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=10,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        print("[INFO] FaceMesh loaded ✓")

models = ModelManager()

# ─── Head Pose Estimation ────────────────────────────────────────
def estimate_head_pose(landmarks, frame_shape):
    """Return (yaw, pitch, roll) from MediaPipe face landmarks."""
    h, w = frame_shape[:2]
    # 3D model points (standard face model)
    model_points = np.array([
        (0.0,   0.0,    0.0),      # Nose tip
        (0.0,  -330.0, -65.0),     # Chin
        (-225.0, 170.0,-135.0),    # Left eye corner
        (225.0,  170.0,-135.0),    # Right eye corner
        (-150.0,-150.0,-125.0),    # Left mouth corner
        (150.0, -150.0,-125.0)     # Right mouth corner
    ], dtype=np.float64)

    idxs = [1, 152, 263, 33, 287, 57]
    image_points = np.array([
        (landmarks[i].x * w, landmarks[i].y * h) for i in idxs
    ], dtype=np.float64)

    focal = w
    cam_matrix = np.array([
        [focal, 0,     w / 2],
        [0,     focal, h / 2],
        [0,     0,     1    ]
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1))

    success, rvec, tvec = cv2.solvePnP(
        model_points, image_points, cam_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not success:
        return 0, 0, 0

    rmat, _ = cv2.Rodrigues(rvec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
    pitch, yaw, roll = angles[0], angles[1], angles[2]
    return yaw, pitch, roll

# ─── Screenshot Saver ───────────────────────────────────────────
def save_screenshot(frame, person_id, reason):
    now = time.time()
    last = state.last_screenshot_time.get(person_id, 0)
    if now - last < SCREENSHOT_COOLDOWN:
        return None
    state.last_screenshot_time[person_id] = now

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"P{person_id}_{reason}_{ts}.jpg"
    path = os.path.join(SCREENSHOTS_DIR, filename)
    # Overlay text on screenshot
    annotated = frame.copy()
    cv2.putText(annotated, f"CHEATING: {reason}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    cv2.putText(annotated, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    cv2.imwrite(path, annotated)
    print(f"[SCREENSHOT] Saved: {path}")
    return filename

# ─── Cheating Logger ────────────────────────────────────────────
def log_cheating(person_id, reason, screenshot=None):
    if person_id not in state.persons:
        state.persons[person_id] = PersonRecord(person_id)

    record = state.persons[person_id]
    record.cheating_count += 1
    state.total_cheating_events += 1

    event = {
        "timestamp": datetime.now().isoformat(),
        "reason": reason,
        "screenshot": screenshot
    }
    record.cheating_events.append(event)

    # Persist log
    log_data = {
        "session_start": state.session_start,
        "total_events": state.total_cheating_events,
        "persons": {pid: p.to_dict() for pid, p in state.persons.items()}
    }
    with open(LOG_FILE, "w") as f:
        json.dump(log_data, f, indent=2)

    # Emit to dashboard
    socketio.emit('cheating_event', {
        "person_id": person_id,
        "reason": reason,
        "timestamp": event["timestamp"],
        "screenshot": screenshot,
        "total_count": record.cheating_count
    })

# ─── Main Detection Frame Processor ─────────────────────────────
def process_frame(frame):
    """Run all detections on a single frame. Returns annotated frame + data."""
    detected_persons = []
    cheating_flags = []
    person_id_counter = 1

    h, w = frame.shape[:2]

    # ── 1. Person & Object Detection via YOLO ──
    if models.yolo:
        results = models.yolo(frame, verbose=False)[0]
        persons_boxes = []
        phone_detected = False

        for box in results.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            label = models.yolo.names[cls]
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if label == "person" and conf > CONFIDENCE_THRESHOLD:
                persons_boxes.append((x1, y1, x2, y2, conf))

            elif label in ["cell phone", "book", "laptop", "remote"] and conf > PHONE_CONFIDENCE:
                phone_detected = True
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
                cv2.putText(frame, f"⚠ {label.upper()} {conf:.2f}",
                            (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

        # Multiple persons check
        num_persons = len(persons_boxes)
        if num_persons > MAX_PERSONS_ALLOWED:
            cheating_flags.append(("multi", f"Multiple persons detected ({num_persons})"))

        # Draw person boxes
        for (x1, y1, x2, y2, conf) in persons_boxes:
            pid = person_id_counter
            person_id_counter += 1
            color = (0, 255, 0) if num_persons == 1 else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"Person {pid} ({conf:.2f})",
                        (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            detected_persons.append(pid)

        if phone_detected:
            cheating_flags.append(("phone", "Phone/Device detected"))

    # ── 2. Face Pose & Gaze via MediaPipe ──
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_results = models.face_mesh.process(rgb)

    face_id = 1
    if face_results.multi_face_landmarks:
        for face_landmarks in face_results.multi_face_landmarks:
            lm = face_landmarks.landmark
            yaw, pitch, roll = estimate_head_pose(lm, frame.shape)

            # Head turn (looking left/right)
            if abs(yaw) > HEAD_TURN_THRESHOLD:
                direction = "LEFT" if yaw < 0 else "RIGHT"
                cheating_flags.append((f"face_{face_id}", f"Head turned {direction} (yaw={yaw:.1f}°)"))

            # Looking down (phone in lap)
            if pitch < -LOOK_DOWN_THRESHOLD:
                cheating_flags.append((f"face_{face_id}", f"Looking DOWN (pitch={pitch:.1f}°)"))

            # Draw pose info
            nose = lm[1]
            nx, ny = int(nose.x * w), int(nose.y * h)
            pose_color = (0, 255, 0) if abs(yaw) < HEAD_TURN_THRESHOLD else (0, 0, 255)
            cv2.putText(frame, f"Yaw:{yaw:.1f} Pitch:{pitch:.1f}",
                        (nx - 60, ny - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, pose_color, 1)

            # Eye landmarks (simplified gaze indicator)
            left_eye_outer  = lm[33]
            left_eye_inner  = lm[133]
            right_eye_outer = lm[362]
            right_eye_inner = lm[263]
            for lmk in [left_eye_outer, left_eye_inner, right_eye_outer, right_eye_inner]:
                ex, ey = int(lmk.x * w), int(lmk.y * h)
                cv2.circle(frame, (ex, ey), 2, (255, 255, 0), -1)

            face_id += 1

    # ── 3. Log cheating events ──
    for (flag_id, reason) in cheating_flags:
        pid = 1 if flag_id.startswith("face") else 1
        screenshot = save_screenshot(frame, pid, flag_id)
        log_cheating(pid, reason, screenshot)

    # ── 4. HUD Overlay ──
    draw_hud(frame, num_persons=len(detected_persons) if models.yolo else 0,
             faces=face_id - 1, flags=cheating_flags)

    return frame, detected_persons, cheating_flags

def draw_hud(frame, num_persons, faces, flags):
    h, w = frame.shape[:2]
    # Semi-transparent top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 55), (15, 15, 35), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    total_cheats = state.total_cheating_events
    status_color = (0, 255, 80) if not flags else (0, 60, 255)
    status_text  = "✓ NORMAL" if not flags else f"⚠ CHEATING DETECTED"

    cv2.putText(frame, f"PROCTOR AI  |  Persons: {num_persons}  |  Faces: {faces}  |  Events: {total_cheats}  |  {status_text}",
                (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

    # Bottom timestamp
    ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    cv2.putText(frame, ts, (w - 230, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    # Alert banners
    for i, (_, reason) in enumerate(flags):
        y = 85 + i * 32
        cv2.rectangle(frame, (0, y - 22), (min(len(reason) * 11 + 20, w), y + 8), (0, 0, 200), -1)
        cv2.putText(frame, f"⚠  {reason}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

# ─── Camera Thread ──────────────────────────────────────────────
def camera_loop():
    state.cap = cv2.VideoCapture(0)
    state.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    state.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    state.cap.set(cv2.CAP_PROP_FPS, 30)

    if not state.cap.isOpened():
        print("[ERROR] Cannot open camera!")
        state.is_running = False
        return

    state.session_start = datetime.now().isoformat()
    print("[INFO] Camera started. Proctoring active...")

    prev_time = time.time()
    while state.is_running:
        ret, frame = state.cap.read()
        if not ret:
            print("[WARN] Frame read failed, retrying...")
            time.sleep(0.1)
            continue

        state.frame_count += 1

        # Calculate FPS
        cur_time = time.time()
        state.fps = 1.0 / max(cur_time - prev_time, 1e-6)
        prev_time = cur_time

        # Process
        try:
            annotated, persons, flags = process_frame(frame)
        except Exception as e:
            print(f"[ERROR] Frame processing: {e}")
            annotated = frame

        # Store latest frame
        with state.frame_lock:
            state.latest_frame = annotated.copy()

        # Emit stats every 10 frames
        if state.frame_count % 10 == 0:
            socketio.emit('stats_update', get_stats())

    state.cap.release()
    print("[INFO] Camera released.")

def get_stats():
    return {
        "is_running": state.is_running,
        "fps": round(state.fps, 1),
        "total_events": state.total_cheating_events,
        "session_start": state.session_start,
        "frame_count": state.frame_count,
        "persons": {pid: p.to_dict() for pid, p in state.persons.items()}
    }

# ─── Video Stream ───────────────────────────────────────────────
def generate_frames():
    while True:
        if not state.is_running:
            time.sleep(0.1)
            continue
        with state.frame_lock:
            frame = state.latest_frame
        if frame is None:
            time.sleep(0.05)
            continue
        ret, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ret:
            continue
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
        time.sleep(0.033)  # ~30 fps cap

# ─── Routes ─────────────────────────────────────────────────────
@app.route('/')
def index():
    with open('dashboard.html', 'r') as f:
        return f.read()

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/start', methods=['POST'])
def start_proctoring():
    if state.is_running:
        return jsonify({"status": "already_running"})
    state.is_running = True
    state.total_cheating_events = 0
    state.persons.clear()
    state.frame_count = 0
    t = threading.Thread(target=camera_loop, daemon=True)
    t.start()
    return jsonify({"status": "started"})

@app.route('/api/stop', methods=['POST'])
def stop_proctoring():
    state.is_running = False
    time.sleep(1)
    return jsonify({"status": "stopped"})

@app.route('/api/stats')
def stats():
    return jsonify(get_stats())

@app.route('/api/screenshots')
def screenshots():
    files = []
    if os.path.exists(SCREENSHOTS_DIR):
        for f in sorted(os.listdir(SCREENSHOTS_DIR), reverse=True)[:30]:
            files.append(f)
    return jsonify({"screenshots": files})

@app.route('/screenshots/<filename>')
def serve_screenshot(filename):
    return send_from_directory(SCREENSHOTS_DIR, filename)

@app.route('/api/log')
def get_log():
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE) as f:
            return jsonify(json.load(f))
    return jsonify({})

@socketio.on('connect')
def on_connect():
    emit('stats_update', get_stats())

# ─── Entry Point ────────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 60)
    print("  AI Proctored Examination System")
    print("  Open http://localhost:5000 in your browser")
    print("=" * 60)
    socketio.run(app, host='0.0.0.0', port=5000, debug=False)
