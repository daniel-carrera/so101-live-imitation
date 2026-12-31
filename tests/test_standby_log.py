"""The standby log: every tick outside an episode is saved, and survives a cut-short last line."""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from live_imitation.standby_log import HEADER, StandbyLog, read


def test_rows_come_back_as_written():
    folder = Path(tempfile.mkdtemp(prefix="standby_log_"))
    log = StandbyLog(folder, hz=20)
    for i in range(45):
        log.write(i / 20, "MANUAL", np.full(6, i), np.full(6, i + 1.5), np.full(6, i + 2), np.full(6, -12.3), np.full(6, 650))
    log.write(45 / 20, "HOLDING", np.zeros(6), None, np.zeros(6), np.zeros(6), np.zeros(6))   # nothing commanded yet
    on_disk_before_close = len(log.path.read_text().splitlines())
    assert on_disk_before_close >= 41, "a row is on disk within a second of being written"
    log.close()
    got = read(log.path)
    assert len(got["t_s"]) == 46 and got["mode"][0] == "MANUAL" and got["mode"][-1] == "HOLDING"
    assert got["follower"].shape == (46, 6) and got["cmd"][3, 2] == 4.5 and got["load"][0, 0] == -12.3
    assert got["current"][0, 5] == 650 and np.isnan(got["cmd"][-1]).all()


def test_a_cut_short_last_line_is_dropped():
    folder = Path(tempfile.mkdtemp(prefix="standby_log_"))
    log = StandbyLog(folder)
    log.write(0.0, "SYNCING", np.zeros(6), np.zeros(6), np.zeros(6), np.zeros(6), np.zeros(6))
    log.close()
    with log.path.open("a") as f:
        f.write("0.050,MANUAL,1.0,2.0")
    assert len(read(log.path)["t_s"]) == 1 and len(HEADER) == 44


def test_temperature_and_faults_are_logged_and_an_old_log_still_reads():
    folder = Path(tempfile.mkdtemp(prefix="standby_log_"))
    log = StandbyLog(folder)
    log.write(0.0, "HOLDING", np.zeros(6), np.zeros(6), np.zeros(6), np.zeros(6), np.zeros(6), np.full(6, 31.0), np.array([0, 0, 32, 0, 0, 0]))
    log.write(0.05, "HOLDING", np.zeros(6), np.zeros(6), np.zeros(6), np.zeros(6), np.zeros(6))      # a caller that has neither
    log.close()
    got = read(log.path)
    assert got["temp"][0, 0] == 31 and got["fault"][0, 2] == 32 and np.isnan(got["temp"][1]).all()
    old = folder / "old.csv"                         # a log written before these two groups existed
    old.write_text(",".join(HEADER[:32]) + "\n" + ",".join(["0.000", "MANUAL"] + ["1.0"] * 30) + "\n")
    got = read(old)
    assert got["current"].shape == (1, 6) and "temp" not in got


def test_the_live_loop_writes_it():
    from test_live_loop_dry_run import run
    _, _, session = run()
    got = read(session / "standby_telemetry.csv")
    assert len(got["t_s"]) > 20 and set(got["mode"]) <= {"SYNCING", "MANUAL", "HOLDING", "GLIDING_HOME"}
    assert np.all(np.diff(got["t_s"]) > 0)


def test_the_arm_lets_go_when_a_manual_move_ends_outside_an_episode():
    """Hand-back outside an episode: the goal held is where the arm is, not where the leader last pointed."""
    from fake_rig import Script
    from test_live_loop_dry_run import run
    script = Script(keys={5: " ", 30: " ", 80: " ", 100: "q"}, driving=[(30, 80)])   # sync, go, hand back, quit
    _, _, session = run(script)
    got = read(session / "standby_telemetry.csv")
    manual = np.flatnonzero(got["mode"] == "MANUAL")
    assert len(manual) > 20, "the manual move was logged"
    ahead = np.abs(got["cmd"][manual] - got["follower"][manual]).max()
    assert ahead > 1.0, "during the move the command runs ahead of the arm"
    held = manual[-1] + 1
    assert got["mode"][held] == "HOLDING"
    assert np.allclose(got["cmd"][held], got["follower"][held], atol=0.01), "on hand-back the goal is where the arm is"
    assert np.allclose(got["cmd"][held:], got["cmd"][held], atol=0.01), "and it stays there"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
