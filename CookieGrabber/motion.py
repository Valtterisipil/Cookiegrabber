import time
import cv2

TOLERANCE = 5.0        
TIMEOUT = 10.0         
LOOP_TIME = 1 / 30     
WINDOW = "CookieGrabber"


def show(image, text):
    frame = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow(WINDOW, frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        raise KeyboardInterrupt   
    return key


def move_to(robot, pose, max_lead=4.5, ignore_gripper=False):
    targets = dict(pose)
    if ignore_gripper:
        targets.pop("gripper.pos", None) 

    start_time = time.time()
    while True:
        loop_start = time.time()
        obs = robot.get_observation()

        action = {}
        arrived = True
        for key, target in targets.items():
            actual = obs[key]
            error = target - actual
            step = max(-max_lead, min(max_lead, error))
            action[key] = actual + step
            if abs(error) > TOLERANCE:
                arrived = False

        robot.send_action(action)
        show(obs["wrist"], "moving")

        if arrived:
            return True
        if time.time() - start_time > TIMEOUT:
            missing = [k for k, t in targets.items() if abs(t - obs[k]) > TOLERANCE]
            print(f"move_to timed out, not reached: {missing}")
            return False

        time.sleep(max(0, LOOP_TIME - (time.time() - loop_start)))