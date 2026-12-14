import json
from pathlib import Path
import cv2
from lerobot.cameras.opencv.configuration_opencv import Cv2Backends, OpenCVCameraConfig
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

POSES_FILE = Path("CookieGrabber/poses.json")
poses = {}

if POSES_FILE.exists():
    with open(POSES_FILE, "r") as f:
        poses = json.load(f)

def save_pose(name, obs):
    pose = {key: value for key, value in obs.items() if key.endswith(".pos")}
    poses[name] = pose                   
    with open(POSES_FILE, "w") as f:    
        json.dump(poses, f, indent=2)    
    print(f"Saved {name} pose: {pose}")

camera_config = OpenCVCameraConfig(index_or_path=0, fps=30, width=640, height=480, backend=Cv2Backends.DSHOW)
config = SO101FollowerConfig(port="COM5", id="my_follower", cameras={"wrist": camera_config})
robot = SO101Follower(config)
robot.connect()

try:
    input("Hold the arm, then press Enter to make it limp")
    robot.bus.disable_torque()          

    while True:
        obs = robot.get_observation()    
        image = cv2.cvtColor(obs["wrist"], cv2.COLOR_RGB2BGR)
        cv2.putText(image, "h = save home   f = save feed   q = quit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("Teach mode", image)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("h"):
            save_pose("home", obs)
        elif key == ord("f"):
            save_pose("feed", obs)
        elif key == ord("l"):
            save_pose("lift", obs)
        elif key == ord("q"):
            break

finally:
    robot.disconnect()
    cv2.destroyAllWindows()