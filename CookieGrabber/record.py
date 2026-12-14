import sys
import cv2
from lerobot.cameras.opencv.configuration_opencv import Cv2Backends, OpenCVCameraConfig
import time
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.utils.feature_utils import hw_to_dataset_features, build_dataset_frame
from lerobot.utils.constants import ACTION, OBS_STR
import pygame
from lerobot.datasets import LeRobotDataset
from pathlib import Path
pygame.init()

HOME_POSE = {
    "shoulder_pan.pos": -25.0,
    "shoulder_lift.pos": -110.0,
    "elbow_flex.pos": 95.0,
    "wrist_roll.pos": -75.0,
    "wrist_flex.pos": 20.0,
    "gripper.pos": 30.0
}

BUTTON_X = 0
BUTTON_CIRCLE = 1
BUTTON_SQUARE = 2
BUTTON_TRIANGLE = 3
REPO_ID = "cookie_grab"
DATASET_ROOT = "data/cookie_grab"
BASE_RANGE_MIN = -92
BASE_RANGE_MAX = 107
WRIST_FLEX_RANGE_MIN = -105
WRIST_FLEX_RANGE_MAX = 75
SHOULDER_LIFT_RANGE_MIN = -110
SHOULDER_LIFT_RANGE_MAX = -10
ELBOW_FLEX_RANGE_MIN = -1
ELBOW_FLEX_RANGE_MAX = 95
GRIPPER_RANGE_MIN = 0
GRIPPER_RANGE_MAX = 100
WRIST_ROLL_RANGE_MIN = -90
WRIST_ROLL_RANGE_MAX = 90
SPEED = 4.0
DEADZONE = 0.15
PAN_RANGE = 100
MAX_LEAD = 4.5
def clamp(actual, target):
    return max(min(target, actual + MAX_LEAD), actual - MAX_LEAD)

def move_to_feed(robot):
    while True:
        start_time = time.time()
        obs = robot.get_observation()
        action = FEED_POSE.copy()
        action["shoulder_pan.pos"] = clamp(obs["shoulder_pan.pos"], FEED_POSE["shoulder_pan.pos"])
        action["shoulder_lift.pos"] = clamp(obs["shoulder_lift.pos"], FEED_POSE["shoulder_lift.pos"])
        action["elbow_flex.pos"] = clamp(obs["elbow_flex.pos"], FEED_POSE["elbow_flex.pos"])
        action["wrist_roll.pos"] = clamp(obs["wrist_roll.pos"], FEED_POSE["wrist_roll.pos"])
        action["wrist_flex.pos"] = clamp(obs["wrist_flex.pos"], FEED_POSE["wrist_flex.pos"])
        action["gripper.pos"] = clamp(obs["gripper.pos"], FEED_POSE["gripper.pos"])
        robot.send_action(action)
        time.sleep(1/30)
        if all(abs(obs[key] - FEED_POSE[key]) < 3.0 for key in FEED_POSE):
            break
        if time.time() - start_time > 10:
            print("Failed to move to feed position within 10 seconds.")
            break

def move_to_home(robot):
    while True:
        start_time = time.time()
        obs = robot.get_observation()
        action = HOME_POSE.copy()
        action["shoulder_pan.pos"] = clamp(obs["shoulder_pan.pos"], HOME_POSE["shoulder_pan.pos"])
        action["shoulder_lift.pos"] = clamp(obs["shoulder_lift.pos"], HOME_POSE["shoulder_lift.pos"])
        action["elbow_flex.pos"] = clamp(obs["elbow_flex.pos"], HOME_POSE["elbow_flex.pos"])
        action["wrist_roll.pos"] = clamp(obs["wrist_roll.pos"], HOME_POSE["wrist_roll.pos"])
        action["wrist_flex.pos"] = clamp(obs["wrist_flex.pos"], HOME_POSE["wrist_flex.pos"])
        action["gripper.pos"] = clamp(obs["gripper.pos"], HOME_POSE["gripper.pos"])
        robot.send_action(action)
        time.sleep(1/30)
        if all(abs(obs[key] - HOME_POSE[key]) < 3.0 for key in HOME_POSE):
            break
        if time.time() - start_time > 10:
            print("Failed to move to home position within 10 seconds.")
            break

prev_buttons = {}   
times_saved = 0
exists = Path(DATASET_ROOT).exists()
backend=Cv2Backends.DSHOW
camera_config = OpenCVCameraConfig(index_or_path=0, fps=30, width=640, height=480, backend=backend)

joysticks = [pygame.joystick.Joystick(x) for x in range(pygame.joystick.get_count())]
if len(joysticks) == 0:
    print("No joysticks found.")
    sys.exit()
joystick = joysticks[0]

config = SO101FollowerConfig(port="COM5", id="my_follower", max_relative_target=6.0, cameras = {"wrist": camera_config})
robot = SO101Follower(config)
robot.connect()

action_features = hw_to_dataset_features(robot.action_features, ACTION)
obs_features = hw_to_dataset_features(robot.observation_features, OBS_STR)
features = {**action_features, **obs_features}
print("Features:", features)


if exists:
    print("resuming dataset")
    dataset = LeRobotDataset.resume(repo_id=REPO_ID, root=DATASET_ROOT, image_writer_threads=4)
else:
    print("creating new dataset")
    dataset = LeRobotDataset.create(
        repo_id=REPO_ID,
        root=DATASET_ROOT,
        fps=30,
        features=features,
        robot_type=robot.name,
        use_videos=True,
        image_writer_threads=4)

try:
    start_obs = robot.get_observation()
    wrist_flex_target = start_obs["wrist_flex.pos"]
    shoulder_target = start_obs["shoulder_pan.pos"]
    lift_target = start_obs["shoulder_lift.pos"]
    elbow_flex_target = start_obs["elbow_flex.pos"]
    wrist_roll_target = start_obs["wrist_roll.pos"]
    gripper_target = start_obs["gripper.pos"]
    base_min = BASE_RANGE_MIN
    base_max = BASE_RANGE_MAX
    shoulder_min = SHOULDER_LIFT_RANGE_MIN
    shoulder_max = SHOULDER_LIFT_RANGE_MAX
    wrist_flex_min = WRIST_FLEX_RANGE_MIN
    wrist_flex_max = WRIST_FLEX_RANGE_MAX
    elbow_min = ELBOW_FLEX_RANGE_MIN
    elbow_max = ELBOW_FLEX_RANGE_MAX
    wrist_roll_min = WRIST_ROLL_RANGE_MIN
    wrist_roll_max = WRIST_ROLL_RANGE_MAX

    print(str(start_obs["shoulder_pan.pos"]))
    def deadzone(value, deadzone=DEADZONE):
        if value < deadzone and value > -deadzone:
            return 0
        return value

    def pressed(button):
                now = joysticks[0].get_button(button)
                before = prev_buttons.get(button, 0)   
                prev_buttons[button] = now           
                return before == 0 and now == 1   
    
    print(start_obs["wrist"].shape)
    recording = False

    while True:

        start_time = time.time()
        pygame.event.pump()
        obs = robot.get_observation()
        rec = cv2.cvtColor(obs["wrist"], cv2.COLOR_RGB2BGR)
        cv2.putText(rec, f"Times Saved: {times_saved}", (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        if recording:
            cv2.putText(rec, "Recording", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imshow("Wrist Camera", rec)
        cv2.waitKey(1)
        stick = joysticks[0].get_axis(0)
        stick = deadzone(stick)
        stick2 = joysticks[0].get_axis(3)
        stick2 = deadzone(stick2)
        stick3 = joysticks[0].get_axis(1)
        stick3 = deadzone(stick3)
        stick4 = joysticks[0].get_axis(2)
        stick4 = deadzone(stick4)
        button = joysticks[0].get_button(9)
        button2 = joysticks[0].get_button(10)
        button3 = joysticks[0].get_button(11)
        button4 = joysticks[0].get_button(12)
        button_left = joysticks[0].get_button(13)
        button_right = joysticks[0].get_button(14)
        

        if pressed(BUTTON_X):
            if recording == False:
                recording = True
                print("recording started")
        if pressed(BUTTON_CIRCLE):
            if recording:
                dataset.save_episode()
                times_saved += 1
                print("recording saved")
                recording = False
        if pressed(BUTTON_SQUARE):
            if recording:
                dataset.clear_episode_buffer()
                recording = False
                print("recording discarded")
        if pressed(BUTTON_TRIANGLE):
            if  recording == False:
                print("moving to home position")
                move_to_home(robot)
                shoulder_target = HOME_POSE["shoulder_pan.pos"]
                lift_target = HOME_POSE["shoulder_lift.pos"]
                elbow_flex_target = HOME_POSE["elbow_flex.pos"]
                wrist_roll_target = HOME_POSE["wrist_roll.pos"]
                wrist_flex_target = HOME_POSE["wrist_flex.pos"]
                gripper_target = HOME_POSE["gripper.pos"]


        shoulder_target += stick * SPEED
        shoulder_target = max(min(shoulder_target, BASE_RANGE_MAX), BASE_RANGE_MIN)
        shoulder_target = clamp(obs["shoulder_pan.pos"], shoulder_target)
        lift_target += stick2 * SPEED
        lift_target = max(min(lift_target, SHOULDER_LIFT_RANGE_MAX), SHOULDER_LIFT_RANGE_MIN)
        lift_target = clamp(obs["shoulder_lift.pos"], lift_target)
        elbow_flex_target += stick3 * SPEED
        elbow_flex_target = max(min(elbow_flex_target, ELBOW_FLEX_RANGE_MAX), ELBOW_FLEX_RANGE_MIN)
        elbow_flex_target = clamp(obs["elbow_flex.pos"], elbow_flex_target)
        wrist_roll_target += (button_right - button_left) * SPEED
        wrist_roll_target = max(min(wrist_roll_target, wrist_roll_max), wrist_roll_min)
        wrist_roll_target = clamp(obs["wrist_roll.pos"], wrist_roll_target)
        wrist_flex_target += (button4 - button3) * SPEED
        wrist_flex_target = max(min(wrist_flex_target, wrist_flex_max), wrist_flex_min)
        wrist_flex_target = clamp(obs["wrist_flex.pos"], wrist_flex_target)
        gripper_target += (button2 - button) * SPEED
        gripper_target = max(min(gripper_target, GRIPPER_RANGE_MAX), GRIPPER_RANGE_MIN)
        gripper_target = clamp(obs["gripper.pos"], gripper_target)

        action = start_obs.copy()
        action["gripper.pos"] = gripper_target
        action["shoulder_pan.pos"] = shoulder_target 
        action["shoulder_lift.pos"] = lift_target
        action["elbow_flex.pos"] = elbow_flex_target
        action["wrist_roll.pos"] = wrist_roll_target
        action["wrist_flex.pos"] = wrist_flex_target

        sent = robot.send_action(action)

        if recording:
            obs_part = build_dataset_frame(features, obs, OBS_STR)     
            action_part = build_dataset_frame(features, sent, ACTION)   
            frame = {**obs_part, **action_part, "task": "Pick up the cookie"}
            dataset.add_frame(frame)
        #print(stick, stick2, shoulder_target, lift_target, elbow_flex_target, wrist_roll_target, wrist_flex_target)
        minus_time = (time.time() - start_time)
        time.sleep(max((1/30) - minus_time, 0))
        elapsed_time = max(time.time() - start_time, 0)
        #print(f"Elapsed time: {elapsed_time:.4f} seconds")
       
        opt_button = joysticks[0].get_button(6)
        if opt_button == 1:
            break 

finally:
    try:
        move_to_home(robot)
    except:
        pass
    robot.disconnect()
    dataset.finalize()
    cv2.destroyAllWindows()