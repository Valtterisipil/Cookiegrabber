"""
test_detection.py - live camera view with cookie detection. No arm involved.

Shows:
  - green box  = the cookie the arm would go for (the biggest one)
  - grey boxes = other cookies
  - white cross = image centre, the point the arm will try to line the cookie up with
  - yellow line = from image centre to the target cookie (the "error" the arm must fix)

Press q in the video window to quit.
"""

import time
from pathlib import Path

import cv2

from detector import CookieDetector

# ---- Settings you may need to change ----------------------------------------------------
# Folder layout this assumes:
#   Robottikasi\CookieGrabber\test_detection.py        <- this file
#   Robottikasi\runs\detect\train-4\weights\best.pt    <- your trained model
MODEL_PATH = Path(__file__).resolve().parent.parent / "runs" / "detect" / "train-4" / "weights" / "best.pt"

# 0 = first camera Windows finds. A laptop's built-in webcam is usually 0,
# so the wrist camera is probably 1. Change this if you see the wrong camera.
CAMERA_INDEX = 1

# Ignore detections the model is less sure about than this (0..1).
MIN_CONFIDENCE = 0.5
# ------------------------------------------------------------------------------------------


def main():
    print(f"Loading model: {MODEL_PATH}")
    detector = CookieDetector(MODEL_PATH, CAMERA_INDEX, MIN_CONFIDENCE)
    print("Running. Press q in the video window to quit.")

    last_time = time.time()
    try:
        while True:
            frame, detections = detector.read()
            if frame is None:
                print("Camera returned no image, stopping.")
                break

            h, w = frame.shape[:2]
            cx_img, cy_img = w // 2, h // 2
            target = detector.pick_target(detections)

            # Other cookies: thin grey boxes
            for d in detections:
                if d is not target:
                    cv2.rectangle(frame, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), (160, 160, 160), 1)

            # Image centre cross
            cv2.drawMarker(frame, (cx_img, cy_img), (255, 255, 255), cv2.MARKER_CROSS, 30, 2)

            if target is not None:
                tx, ty = target.center
                # The error: how many pixels the cookie is from the centre.
                # +x = cookie is right of centre, +y = cookie is below centre.
                error_x = tx - cx_img
                error_y = ty - cy_img
                cut_off = target.touches_edge(w, h)

                cv2.rectangle(frame, (int(target.x1), int(target.y1)), (int(target.x2), int(target.y2)), (0, 255, 0), 2)
                cv2.line(frame, (cx_img, cy_img), (int(tx), int(ty)), (0, 255, 255), 2)

                text = f"cookie {target.confidence:.2f}  err x={error_x:+.0f} y={error_y:+.0f}  size={target.size:.0f}px"
                if cut_off:
                    text += "  (cut off - size not reliable)"
                cv2.putText(frame, text, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

            # Frames per second, top-left
            now = time.time()
            fps = 1.0 / max(now - last_time, 1e-6)
            last_time = now
            cv2.putText(frame, f"{fps:.0f} FPS  cookies: {len(detections)}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow("Cookie detection (q = quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        # Always release the camera, even after an error, so the next run can open it.
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
