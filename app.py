"""Read an ESP32-CAM stream, detect shapes and show them on a web dashboard."""
import os
import threading
import time

import cv2
import numpy as np
from flask import Flask, Response, render_template

from detector import detect_shapes

CAMERA_IP = os.environ.get("CAMERA_IP", "192.168.4.1")
STREAM_URL = f"http://{CAMERA_IP}:81/stream"

app = Flask(__name__)
lock = threading.Lock()
state = {"frame": None, "camera": "Connecting", "shape": "Waiting for camera..."}


def update(**values):
    with lock:
        state.update(values)


def camera_worker():
    """Read frames forever and reconnect if the stream drops."""
    while True:
        camera = cv2.VideoCapture(STREAM_URL)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not camera.isOpened():
            update(camera="Camera disconnected")
            camera.release()
            time.sleep(3)
            continue

        update(camera="Connected")
        while True:
            ok, frame = camera.read()
            if not ok:
                update(camera="Connection lost")
                break
            annotated, shapes = detect_shapes(frame)
            update(frame=annotated, shape=", ".join(shapes) or "No shapes detected")
        camera.release()
        time.sleep(2)


def placeholder():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(frame, "Waiting for ESP32-CAM...", (120, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return frame


def generate_video():
    while True:
        with lock:
            frame = state["frame"]
        ok, buffer = cv2.imencode(".jpg", placeholder() if frame is None else frame)
        if ok:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                   + buffer.tobytes() + b"\r\n")
        time.sleep(0.03)


@app.route("/")
def home():
    return render_template("index.html", camera_ip=CAMERA_IP)


@app.route("/video_feed")
def video_feed():
    return Response(generate_video(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/status")
def status():
    with lock:
        return {"camera": state["camera"], "shape": state["shape"]}


if __name__ == "__main__":
    threading.Thread(target=camera_worker, daemon=True).start()
    print("Dashboard: http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, threaded=True)
