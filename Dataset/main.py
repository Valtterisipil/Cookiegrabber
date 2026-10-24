from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

config = SO101FollowerConfig(port="COM5", id="my_follower", max_relative_target=10)
robot = SO101Follower(config)
robot.connect()

obs = robot.get_observation()
print(obs)  # joint positions in degrees, gripper 0-100

action = {k: v for k, v in obs.items() if k.endswith(".pos")}
action["gripper.pos"] = 50
robot.send_action(action)

robot.disconnect()