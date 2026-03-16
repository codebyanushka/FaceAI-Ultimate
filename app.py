from flask import Flask, render_template, Response, jsonify, send_file
import io
import base64
from datetime import datetime
import cv2
import numpy as np
import threading
import sys
import os
import time
from collections import Counter, deque

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from insightface.app import FaceAnalysis
from deepface import DeepFace

app = Flask(__name__)

# InsightFace
face_analyzer = FaceAnalysis(allowed_modules=['detection', 'genderage'])
face_analyzer.prepare(ctx_id=0, det_size=(320, 320))

EMOTION_COLORS = {
    'angry':    (0, 0, 255),
    'disgust':  (0, 200, 0),
    'fear':     (180, 0, 180),
    'happy':    (0, 220, 220),
    'sad':      (255, 80, 0),
    'surprise': (0, 140, 255),
    'neutral':  (180, 180, 180),
    'contempt': (0, 100, 255)
}

BUFFER_SIZE = 12
emotion_buffer = deque(maxlen=BUFFER_SIZE)
gender_buffer = deque(maxlen=BUFFER_SIZE)
fps_counter = deque(maxlen=30)

state = {
    "emotion": "—",
    "emotion_confidence": 0,
    "gender": "—",
    "gender_confidence": 0,
    "emotion_history": [],
    "fps": 0,
    "face_detected": False
}
lock = threading.Lock()

camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_FPS, 15)

frame_count = 0

def generate_frames():
    global frame_count

    while True:
        t_start = time.time()
        success, frame = camera.read()
        if not success:
            break

        frame_count += 1

        if frame_count % 4 == 0:
            try:
                faces = face_analyzer.get(frame)

                if faces:
                    iface = faces[0]
                    bbox = iface.bbox.astype(int)
                    x1 = max(0, bbox[0])
                    y1 = max(0, bbox[1])
                    x2 = min(frame.shape[1], bbox[2])
                    y2 = min(frame.shape[0], bbox[3])

                    raw_gender = 'man' if iface.gender == 1 else 'woman'
                    gender_buffer.append(raw_gender)

                    face_crop = frame[y1:y2, x1:x2]
                    emotion_conf = 0.0
                    raw_emotion = 'neutral'

                    if face_crop.size > 0:
                        try:
                            result = DeepFace.analyze(
                                face_crop,
                                actions=['emotion'],
                                enforce_detection=False,
                                silent=True
                            )
                            raw_emotion = result[0]['dominant_emotion'].lower()
                            emotion_conf = float(result[0]['emotion'][result[0]['dominant_emotion']])
                            emotion_buffer.append(raw_emotion)
                        except:
                            pass

                    stable_emotion = Counter(emotion_buffer).most_common(1)[0][0] if emotion_buffer else 'neutral'
                    stable_gender = Counter(gender_buffer).most_common(1)[0][0] if gender_buffer else '—'

                    color = EMOTION_COLORS.get(stable_emotion, (200, 200, 200))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    label_y = max(y1 - 35, 0)
                    cv2.rectangle(frame, (x1, label_y), (x2, y1), (0, 0, 0), -1)
                    cv2.putText(frame,
                                f'{stable_gender.upper()}  {stable_emotion.upper()} {emotion_conf:.0f}%',
                                (x1 + 4, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)

                    with lock:
                        state["emotion"] = stable_emotion
                        state["emotion_confidence"] = round(emotion_conf, 1)
                        state["gender"] = stable_gender
                        state["gender_confidence"] = 99.0
                        state["face_detected"] = True
                        h = state["emotion_history"]
                        if not h or h[-1] != stable_emotion:
                            h.append(stable_emotion)
                        if len(h) > 40:
                            h.pop(0)
                else:
                    with lock:
                        state["face_detected"] = False

            except Exception:
                pass

        t_end = time.time()
        fps_counter.append(1.0 / max(t_end - t_start, 0.001))
        with lock:
            state["fps"] = round(sum(fps_counter) / len(fps_counter), 1)

        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/data')
def data():
    with lock:
        return jsonify(state)

@app.route('/snapshot')
def snapshot():
    success, frame = camera.read()
    if not success:
        return jsonify({"error": "Camera read failed"}), 500

    with lock:
        emotion = state.get("emotion", "—")
        emotion_conf = state.get("emotion_confidence", 0)
        gender = state.get("gender", "—")

    # Draw overlay on snapshot
    color = EMOTION_COLORS.get(emotion, (200, 200, 200))

    # Top bar
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 50), (0, 0, 0), -1)
    cv2.putText(frame, "FACEAI SNAPSHOT",
                (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 200), 1, cv2.LINE_AA)
    ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    cv2.putText(frame, ts,
                (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 120, 110), 1, cv2.LINE_AA)

    # Bottom info bar
    cv2.rectangle(frame, (0, h - 50), (w, h), (0, 0, 0), -1)
    cv2.putText(frame, f"EMOTION: {emotion.upper()}  {emotion_conf:.1f}%",
                (12, h - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
    cv2.putText(frame, f"GENDER: {gender.upper()}",
                (12, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 200), 1, cv2.LINE_AA)

    # Encode
    _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    img_bytes = io.BytesIO(buffer.tobytes())
    img_bytes.seek(0)

    fname = f"faceai_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    return send_file(img_bytes, mimetype='image/jpeg',
                     as_attachment=True, download_name=fname)

if __name__ == '__main__':
    app.run(debug=False, threaded=True)