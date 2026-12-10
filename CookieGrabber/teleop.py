import sys
import cv2
from lerobot.cameras.opencv.configuration_opencv import Cv2Backends, OpenCVCameraConfig
from lerobot.utils.feature_utils import hw_to_dataset_features
from lerobot.utils.constants import ACTION, OBS_STR
import time
import pygame
pygame.init()

SPEED = 4.0
DEADZONE = 0.15
PAN_RANGE = 100
MAX_LEAD = 4.5
def clamp(actual, target):
    return max(min(target, actual + MAX_LEAD), actual - MAX_LEAD)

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

backend=Cv2Backends.DSHOW
camera_config = OpenCVCameraConfig(index_or_path=0, fps=30, width=640, height=480, backend=backend)

joysticks = [pygame.joystick.Joystick(x) for x in range(pygame.joystick.get_count())]
if len(joysticks) == 0:
    print("No joysticks found.")
    sys.exit()
joystick = joysticks[0]
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
config = SO101FollowerConfig(port="COM5", id="my_follower", max_relative_target=6.0, cameras = {"wrist": camera_config})
robot = SO101Follower(config)
robot.connect()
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
    
    print(start_obs["wrist"].shape)


    while True:
        start_time = time.time()
        pygame.event.pump()
        obs = robot.get_observation()
        cv2.imshow("Wrist Camera", obs["wrist"])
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

        robot.send_action(action)
        print(stick, stick2, shoulder_target, lift_target, elbow_flex_target, wrist_roll_target, wrist_flex_target)
        time.sleep(max((1/30) - (time.time() - start_time), 0))
       
        opt_button = joysticks[0].get_button(6)
        if opt_button == 1:
            break 

finally:
    robot.disconnect()
    cv2.destroyAllWindows()

    