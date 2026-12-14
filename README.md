 CookieGrabber

SO-ARM101 robot arm that finds a cookie, picks it up on its own, and feeds it to the user.
It combines three kinds of computer vision / AI: YOLO object detection, an ACT imitation-learning
policy trained on my own demonstrations, and OpenCV face detection.

[![Demo](https://img.youtube.com/vi/ZnZLwBXTl3c/0.jpg)](https://youtube.com/shorts/ZnZLwBXTl3c)

The way it works is it first checks if there is a cookie on the plate and counts 15 frames. Once it has detected 15 frames, the ACT kicks into action and grabs the cookie.
It then moves to the FEED position and waits for the user to bring their face towards the camera. It detects the face and once the box gets big enough, it starts a 1.5s countdown,
before releasing the cookie from the gripper. It then returns home and waits for the user to press enter again.

The only learned motion is the grab. Everything else is deterministic code, so the parts that
need to be predictable (moving next to my face) are not left to a neural network.

- SO-ARM101 follower arm (6× Feetech STS3215, 12 V), no leader arm
- Waveshare Bus Servo Adapter (A)
- USB wrist camera, 640×480 @ 30 fps
- PS5 DualSense controller (for teleoperation / data collection)
- Laptop with RTX 4070 (training + inference), Windows

Since I don't have a leader arm, I wrote my own controller teleoperation and recorder.

| File | Purpose |
|---|---|
| `teleop.py` | Drive the arm with a PS5 controller |
| `record.py` | Teleop + record demonstrations into a LeRobotDataset (v3) |
| `teach.py` | Arm goes limp, move it by hand, save HOME / FEED poses to `poses.json` |
| `motion.py` | `move_to()` — smooth, rate-limited moves to a pose |
| `vision.py` | `cookie_seen()` (YOLO gate) and `wait_for_face_release()` (face detection) |
| `main.py` | The full autonomous cycle |

Data → model
1. Recorded 212 demonstrations (~52 000 frames, ~8 s each) from a fixed home pose with cookies.
2. Trained ACT for 200 000 steps with LeRobot (12h) on the RTX 4070
3. Deployed it inside my own control loop in `main.py`

Engineering notes

Things that didn't work at first, and why:

- Lag and overshoot in teleop. The target position ran ahead of the motors while I held the stick.
- Fixed by clamping the target to max 4.5° ahead of the actual position ("lead clamp").
  
- Loop timing. Sleeping a fixed 1/30 s gave 26 Hz, because the work itself takes time. Sleeping
  only the remaining time gives a stable 30 Hz. important, because the dataset is labelled as 30 fps.
  
- A post-grab check that didn't work. I tried using YOLO at the feed pose to confirm the cookie is
  in the gripper. It was unreliable, because the YOLO model was trained on top-down images of
  cookies on a plate, not cookies held in a gripper.
  
- Collision on the way to FEED. All joints move simultaneously, so the forearm could reach forward
  before the arm had lifted, which caused the arm to drag the claw across my desk. Solved it by starting the FEED move from
  the end pose, where the arm is already lifted.

  Near-misses from the policy. ACT predicts 100 actions at once. Executing all of them means
  3.3 s of open-loop motion. Re-planning every 20 actions (n_action_steps=20) fixed the near-misses.

Notes

The model is trained for one fixed setup. All the training was done, starting from the same home pose which makes the AI a bit unreliable if that changes.
The AI was also trained with a ps5 controller controlling the arm which makes the overall model a bit shaky. With better equipment and more training (~500 grabs maybe), the model cou-
-ld be a lot smoother and faster. It could be made so that the home and feed can be set using a button in the future but with the current limits, but it was dropped for this version.

Results

7/ 10 successful grabs from the home pose.

How to run

```bash
conda activate lerobot
cd Robottikasi
python CookieGrabber/main.py
```
