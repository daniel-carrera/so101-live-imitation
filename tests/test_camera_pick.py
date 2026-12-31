#!/usr/bin/env python3
"""Camera plumbing: the tear check skips border rows. The wrist camera is picked by USB port when two cameras share its name; an unplugged arm stops cleanly."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live_imitation.cameras import WRIST_USB_LOCATION, pick_wrist, usb_location
from live_imitation.robot import RigConfig, SO101Rig

NEW = ("USB2.0_CAM1", "0x11000005a39230")      # on the Ethernet hub
WRIST = ("USB2.0_CAM1", "0x114000005a39230")   # on the wrist port
FRONT = ("HD Pro Webcam C920", "0x120000046d08e5")

assert usb_location(WRIST[1]) == WRIST_USB_LOCATION == "0x01140000"
assert usb_location(NEW[1]) == "0x00110000"
assert usb_location("6C707041-05AC-0010") == "?"

assert pick_wrist([FRONT]) is None                       # no wrist camera at all
assert pick_wrist([NEW, FRONT]) == 0                     # one camera with the name: take it, as before
assert pick_wrist([NEW, WRIST, FRONT]) == 1              # two: the one on the wrist port
assert pick_wrist([WRIST, FRONT, NEW]) == 0
moved = ("USB2.0_CAM1", "0x213000005a39230")
assert pick_wrist([NEW, moved, FRONT]) is None           # two, neither on the port: refuse to guess

rig = SO101Rig(RigConfig(follower_port="/dev/tty.usbmodem_NOT_THERE", wrist_guard=False))
try:
    rig.connect()
except SystemExit as stop:
    assert stop.code == 1
else:
    raise AssertionError("an unplugged arm must stop the session")

# Tear check: a dark edge along the picture's last row is scenery, a jump in the middle is a tear.
import numpy as np
from live_imitation.cameras import detect_tear
table = np.full((140, 140, 3), 160, np.uint8)
edge = table.copy(); edge[139] = 60
assert detect_tear(edge, table) == (False, False)
torn = table.copy(); torn[70:] = 40
assert detect_tear(torn, table) == (True, False)
print("ok: wrist camera by port, unplugged arm stops cleanly")
