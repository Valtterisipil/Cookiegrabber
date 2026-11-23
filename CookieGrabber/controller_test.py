from os import sys
import time
import pygame
pygame.init()
joysticks = [pygame.joystick.Joystick(x) for x in range(pygame.joystick.get_count())]
if len(joysticks) == 0:
    print("No joysticks found.")
    sys.exit()

joystick = joysticks[0]
print(f"Joystick name: {joystick.get_name()}")
print(f"Number of axes: {joystick.get_numaxes()}")
print(f"Number of buttons: {joystick.get_numbuttons()}")

while True:
    pygame.event.pump()
    axes = [round(joystick.get_axis(i), 2) for i in range(joystick.get_numaxes())]
    buttons = [round(joystick.get_button(i), 2) for i in range(joystick.get_numbuttons())]

    print(f"Axes: {axes}")
    print(f"Buttons: {buttons}")
    time.sleep(1)