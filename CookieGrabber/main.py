import json
import time
import cv2
import torch
from lerobot.cameras.opencv.configuration_opencv import Cv2Backends, OpenCVCameraConfig
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.utils import build_inference_frame, make_robot_action
from lerobot.utils.feature_utils import hw_to_dataset_features
from lerobot.utils.constants import ACTION, OBS_STR
from motion import move_to, show
from vision import cookie_seen, wait_for_face_release

# --- Hardware ---
camera_config = OpenCVCameraConfig(index_or_path=0, fps=30, width=640, height=480, backend=Cv2Backends.DSHOW)
config = SO101FollowerConfig(port="COM5", id="my_follower", max_relative_target=6.0, cameras={"wrist": camera_config})

# --- Files (relative to the Robottikasi folder) ---
POSES_PATH = "CookieGrabber/poses.json"
POLICY_PATH = "outputs/train/act_cookie_v2/checkpoints/last/pretrained_model"

# --- Settings ---
ENTER = 13
TASK = "Pick up the cookie"    
GRAB_TIME = 9.0                
N_ACTION_STEPS = 10           
RELEASE_OPEN = 15              
FEED_SPEED = 4.0              
DEVICE = torch.device("cuda")

with open(POSES_PATH) as f:
    poses = json.load(f)
HOME = poses["home"]
FEED = poses["feed"]


def wait_for_start(robot):
    while True:
        obs = robot.get_observation()
        if show(obs["wrist"], "press ENTER to start") == ENTER:
            return


def act_grab(robot):
    
    policy.reset()                                        
    start = time.time()
    while time.time() - start < GRAB_TIME:
        loop_start = time.time()
        obs = robot.get_observation()
        frame = build_inference_frame(observation=obs, ds_features=dataset_features,
                                      device=DEVICE, task=TASK, robot_type=robot.name)
        action = policy.select_action(preprocess(frame)) 
        action = make_robot_action(postprocess(action), dataset_features)
        robot.send_action(action)
        show(obs["wrist"], "grabbing")
        time.sleep(max(0, 1 / 30 - (time.time() - loop_start)))


def release_cookie(robot):
    obs = robot.get_observation()
    move_to(robot, {"gripper.pos": obs["gripper.pos"] + RELEASE_OPEN})
    time.sleep(0.5)


robot = SO101Follower(config)
robot.connect()


print("Loading ACT policy...")
policy = ACTPolicy.from_pretrained(POLICY_PATH)
policy.config.n_action_steps = N_ACTION_STEPS
policy.to(DEVICE)
policy.eval()
preprocess, postprocess = make_pre_post_processors(policy.config, pretrained_path=POLICY_PATH)
dataset_features = {**hw_to_dataset_features(robot.action_features, ACTION),
                    **hw_to_dataset_features(robot.observation_features, OBS_STR)}
print("Ready.")

try:
    move_to(robot, HOME)
    while True:
        wait_for_start(robot)

        if not cookie_seen(robot):
            print("No cookie on the plate")
            continue

        act_grab(robot)
        move_to(robot, FEED, max_lead=FEED_SPEED, ignore_gripper=True)
        wait_for_face_release(robot)
        release_cookie(robot)
        move_to(robot, HOME)

except KeyboardInterrupt:
    print("Stopped")
finally:
    try:
        move_to(robot, HOME)
    except KeyboardInterrupt:
        pass
    robot.disconnect()
    cv2.destroyAllWindows()
