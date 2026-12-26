"""Contour-based shape detection with OpenCV."""
import cv2
import numpy as np

MIN_AREA = 700            # ignore contours smaller than this (pixels)
POLY_TOLERANCE = 0.04     # polygon approximation, as a fraction of the perimeter
MIN_CIRCULARITY = 0.70    # 1.0 is a perfect circle


def classify(contour):
    """Return (shape name, simplified polygon) for one contour."""
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    polygon = cv2.approxPolyDP(contour, POLY_TOLERANCE * perimeter, True)
    corners = len(polygon)

    if corners == 3:
        return "Triangle", polygon
    if corners == 4:
        # minAreaRect also handles squares that are rotated in the frame
        (_, (w, h), _) = cv2.minAreaRect(polygon)
        ratio = w / h if h else 0
        return ("Square" if 0.90 <= ratio <= 1.10 else "Rectangle"), polygon
    if corners > 7:
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        if circularity > MIN_CIRCULARITY:
            return "Circle", polygon
    return "Polygon", polygon


def detect_shapes(frame):
    """Return (annotated copy of the frame, sorted list of unique shape names)."""
    output = frame.copy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    found = set()
    for contour in contours:
        if cv2.contourArea(contour) < MIN_AREA:
            continue
        shape, polygon = classify(contour)
        found.add(shape)
        x, y, w, h = cv2.boundingRect(polygon)
        cv2.drawContours(output, [polygon], -1, (0, 255, 0), 2)
        cv2.rectangle(output, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(output, shape, (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return output, sorted(found)
