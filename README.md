# ESP32-CAM Shape Detection

Live shape detection on an ESP32-CAM video stream, shown on a web dashboard. The ESP32-CAM sends video over Wi-Fi; a computer runs OpenCV on each frame and serves the result with Flask.

## How it works

```
ESP32-CAM  --MJPEG over Wi-Fi-->  Python + OpenCV  -->  Flask dashboard
```

1. A background thread reads the camera stream and reconnects if it drops.
2. Each frame is converted to grayscale, blurred and passed through Canny edge detection.
3. Contours are simplified to polygons. The corner count, side ratio and circularity decide the shape.
4. The dashboard shows the annotated video, the camera status and the detected shapes.

It detects triangles, squares (including rotated ones), rectangles, circles and other polygons. This is classical computer vision, so it needs no trained model.

## Run it

You need an ESP32-CAM running a camera web server that streams on port 81, such as the Arduino `CameraWebServer` example. Connect your computer to the same network.

```bash
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000. The default camera address is `192.168.4.1`. To use another one, set `CAMERA_IP` first:

```bash
CAMERA_IP=192.168.1.50 python app.py          # Linux / macOS
$env:CAMERA_IP="192.168.1.50"; python app.py  # Windows PowerShell
```

The dashboard has no login, so run it only on a network you trust.

## Tests

```bash
pip install pytest
pytest
```

## Limitations

- Works best with solid shapes on a plain background in even light.
- Overlapping shapes are read as one outline.

## Files

| File | Purpose |
|---|---|
| `detector.py` | Shape detection |
| `app.py` | Camera thread and web server |
| `templates/index.html` | Dashboard page |
| `tests/` | Detector tests |
