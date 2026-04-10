import cv2
import numpy as np
import math

# Face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
cap = cv2.VideoCapture(0)


# Volume control setup
from pycaw.pycaw import AudioUtilities
devices = AudioUtilities.GetSpeakers()
volume = devices.EndpointVolume
volMin, volMax = volume.GetVolumeRange()[:2]

# Camera initialization with fallback
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    cap = cv2.VideoCapture(1)

if not cap.isOpened():
    raise RuntimeError('Unable to open camera on index 0 or 1')

last_vol = None

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        print('Camera frame read failed')
        break

    # Face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(50, 50))
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Hand contour detection (skin color) for volume gesture
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = np.array([0, 30, 60], dtype=np.uint8)
    upper = np.array([20, 150, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.GaussianBlur(mask, (7, 7), 0)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        hand_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(hand_contour) > 2000:
            hull = cv2.convexHull(hand_contour)
            if len(hull) >= 2:
                pts = hull.squeeze()
                if pts.ndim == 2 and len(pts) > 1:
                    max_dist = 0
                    p1 = (0, 0)
                    p2 = (0, 0)
                    for i in range(len(pts)):
                        for j in range(i + 1, len(pts)):
                            dist = np.linalg.norm(pts[i] - pts[j])
                            if dist > max_dist:
                                max_dist = dist
                                p1 = tuple(pts[i])
                                p2 = tuple(pts[j])

                    cv2.drawContours(frame, [hand_contour], -1, (255, 0, 0), 2)
                    cv2.circle(frame, p1, 8, (0, 255, 255), cv2.FILLED)
                    cv2.circle(frame, p2, 8, (0, 255, 255), cv2.FILLED)
                    cv2.line(frame, p1, p2, (0, 255, 255), 2)

                    vol = np.interp(max_dist, [40, 300], [volMin, volMax])
                    vol = max(min(vol, volMax), volMin)
                    if last_vol is None or abs(vol - last_vol) > 0.02:
                        volume.SetMasterVolumeLevel(vol, None)
                        last_vol = vol

                    vol_pct = int(np.interp(max_dist, [40, 300], [0, 100]))
                    cv2.putText(frame, f'Volume: {vol_pct}%', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

    cv2.imshow('Face + Gesture Volume Control', frame)
    cv2.imshow('Skin Mask', mask)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
