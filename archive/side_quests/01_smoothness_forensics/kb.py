import os, pty, sys, time
sys.path.insert(0, ".")
m, s = pty.openpty()
os.dup2(s, 0)
from robot import RawKeyboard
with RawKeyboard() as k:
    os.write(m, b"abc"); time.sleep(.1)
    print("3 keys sent, poll 1:", k.poll_keys()); print("poll 2:", k.poll_keys())
    os.write(m, b"d"); time.sleep(.1)
    print("1 more sent, poll 3:", k.poll_keys()); print("poll 4:", k.poll_keys())
