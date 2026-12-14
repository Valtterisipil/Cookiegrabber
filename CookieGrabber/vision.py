import time
import cv2
from ultralytics import YOLO
from motion import show

# --- cookie (YOLO) ---
MODEL_PATH = "CookieGrabber/models/weights/cookie.pt"
CONFIDENCE = 0.5
READY_FRAMES = 15       
COOKIE_TIMEOUT = 5.0   


BIG_WIDTH = 250
RELEASE_DELAY = 1.5


model = YOLO(MODEL_PATH)
cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def cookie_seen(robot, timeout=COOKIE_TIMEOUT):
    frames_with_cookie = 0
    start = time.time()
    while time.time() - start < timeout:
        obs = robot.get_observation()
        image = obs["wrist"].copy()         
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        results = model(bgr, conf=CONFIDENCE, verbose=False)[0]

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

        if len(results.boxes) > 0:
            frames_with_cookie += 1
        else:
            frames_with_cookie = 0

        show(image, f"cookie {frames_with_cookie}/{READY_FRAMES}")
        if frames_with_cookie >= READY_FRAMES:
            return True
    return False


def wait_for_face_release(robot):
    timer_start = None

    while True:
        obs = robot.get_observation()
        image = obs["wrist"].copy()
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        w = 0
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda rect: rect[2])
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)

        if timer_start is None and w >= BIG_WIDTH:
            timer_start = time.time()            

        if timer_start is not None:
            remaining = RELEASE_DELAY - (time.time() - timer_start)
            if remaining <= 0:
                return
            text = f"releasing in {remaining:.1f} s"
        else:
            text = f"waiting for you ({w}px)"

        show(image, text)