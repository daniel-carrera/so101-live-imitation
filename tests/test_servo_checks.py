"""The checks that keep a servo from being driven into something it cannot move (live_imitation/servo_checks.py).

The 'thirtieth' cases are the readings from 30 Dec 2026, when the elbow burnt out: each check must stop that day.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live_imitation.robot import JOINT_NAMES, FaultShutdown, SO101Rig, StallShutdown
from live_imitation.servo_checks import (
    FaultWatch, StallWatch, TempFilter, ceiling_problems, fault_names, hold_problems, rest_pose_problems, startup_problems, tooth_tolerance,
)

CAL = {j: SimpleNamespace(homing_offset=100 + i, range_min=889, range_max=3107) for i, j in enumerate(JOINT_NAMES)}


class FakeBus:
    """Just enough of the servo bus: a table of registers per joint."""

    def __init__(self, dead=()):
        self.is_connected = True
        self.dead = set(dead)             # joints that no longer answer
        self.reg = {j: {"Present_Position": 2000, "Operating_Mode": 0, "Torque_Enable": 0, "Present_Current": 0,
                        "Min_Position_Limit": 889, "Max_Position_Limit": 3107, "Homing_Offset": CAL[j].homing_offset,
                        "Status": 0, "Present_Temperature": 30, "Torque_Limit": 1000, "Max_Torque_Limit": 1000,
                        "Overload_Torque": 80, "Protective_Torque": 20, "Protection_Current": 500,
                        "Protection_Time": 200, "Over_Current_Protection_Time": 200, "Lock": 1,
                        "P_Coefficient": 16, "I_Coefficient": 0, "D_Coefficient": 32} for j in JOINT_NAMES}

    def sync_read(self, name, normalize=False, num_retry=0):
        return {j: self.reg[j][name] for j in JOINT_NAMES}

    def read(self, name, joint, normalize=False):
        return self.reg[joint][name]

    def write(self, name, joint, value, normalize=False, num_retry=0):
        if joint in self.dead:
            raise ConnectionError("no status packet")
        self.reg[joint][name] = value
        if self.reg[joint]["Status"]:      # the real library: the write lands, then the fault bit in the reply raises
            raise RuntimeError("[RxPacketError] Overload error!")

    def disable_torque(self, joint, num_retry=0):
        self.write("Torque_Enable", joint, 0)
        self.write("Lock", joint, 0)

    def disconnect(self, disable_torque=False):
        self.is_connected = False


def thirtieth() -> FakeBus:
    bus = FakeBus()
    bus.reg["elbow_flex"]["Present_Position"] = 411      # -139.5 deg: the horn had been re-mounted
    return bus


def test_a_healthy_arm_passes():
    assert startup_problems(FakeBus(), CAL, JOINT_NAMES) == []


def test_a_joint_resting_on_its_stop_passes():
    bus = FakeBus()
    bus.reg["elbow_flex"]["Present_Position"] = 3107 + 20     # under 2 deg past the limit
    assert startup_problems(bus, CAL, JOINT_NAMES) == []


def test_thirtieth_is_stopped_before_torque():
    problems = startup_problems(thirtieth(), CAL, JOINT_NAMES)
    assert len(problems) == 1 and "elbow_flex" in problems[0] and "42 deg outside" in problems[0]


def test_wheel_mode_a_swapped_servo_and_idle_current_are_each_named():
    bus = FakeBus()
    bus.reg["wrist_flex"]["Operating_Mode"] = 1
    bus.reg["shoulder_pan"]["Homing_Offset"] = 0            # a new servo: nothing written to it yet
    bus.reg["gripper"]["Present_Current"] = 40              # 260 mA with torque off
    problems = startup_problems(bus, CAL, JOINT_NAMES)
    assert len(problems) == 3
    assert any("wrist_flex" in p and "operating mode 1" in p for p in problems)
    assert any("shoulder_pan" in p and "calibration" in p for p in problems)
    assert any("gripper" in p and "torque off" in p for p in problems)


def test_the_rig_never_enables_torque_on_the_thirtieth():
    rig = SO101Rig()
    rig.follower_bus, rig._follower_cal = thirtieth(), CAL
    try:
        rig.enable_follower_safe()
        raise AssertionError("torque was enabled")
    except SystemExit:
        pass
    assert all(r["Torque_Enable"] == 0 for r in rig.follower_bus.reg.values())


REST = np.array([-7.4, -101.5, 95.5, 53.1, 107.0, 0.0])     # the arm folded at rest, as it read on 30 Dec (elbow as it should have)


def test_an_arm_at_rest_passes_and_the_wrist_is_free_to_differ():
    assert rest_pose_problems(REST, JOINT_NAMES) == []
    other_wrist = REST.copy()
    other_wrist[3:5] = (38.0, -90.0)
    assert rest_pose_problems(other_wrist, JOINT_NAMES) == []


def test_a_horn_one_tooth_off_is_caught_on_each_joint_that_has_a_reference():
    for i, joint in ((0, "shoulder_pan"), (1, "shoulder_lift"), (2, "elbow_flex")):
        for tooth in (14.4, -14.4):
            q = REST.copy()
            q[i] += tooth
            problems = rest_pose_problems(q, JOINT_NAMES)
            assert len(problems) == 1 and joint in problems[0], (joint, tooth, problems)


def test_wrist_and_gripper_references_use_their_own_units():
    reference = {"wrist_flex": {"deg": 98.0, "tol": 5.8}, "gripper": {"deg": 99.0, "tol": 4.8, "unit": "% open"}}
    q = REST.copy()
    q[3], q[5] = 97.0, 100.0                                  # wrist on its stop, jaws fully open
    assert rest_pose_problems(q, JOINT_NAMES, reference) == []
    q[5] = 3.0                                                # jaws left closed on something
    problems = rest_pose_problems(q, JOINT_NAMES, reference)
    assert len(problems) == 1 and "gripper reads 3.0 % open" in problems[0]
    q[5], q[3] = 100.0, 97.0 - 14.4                           # wrist horn one tooth off
    assert len(rest_pose_problems(q, JOINT_NAMES, reference)) == 1
    gripper = {"gripper": SimpleNamespace(range_min=2047, range_max=3412)}
    tol, unit = tooth_tolerance("gripper", gripper)
    assert unit == "% open" and 4.5 < tol < 5.2, "a tooth is 12% of the gripper's travel; the tolerance is under half of it"
    assert tooth_tolerance("wrist_flex", gripper) == (5.8, "deg")


def test_fault_bytes_are_named():
    assert fault_names(0) == "none" and fault_names(32) == "overload"
    assert fault_names(36) == "overheating, overload" and "unknown bits 64" in fault_names(96)


def test_a_ceiling_under_the_overload_level_is_refused():
    bus = FakeBus()
    assert ceiling_problems(bus, JOINT_NAMES) == []
    bus.reg["elbow_flex"].update(Torque_Limit=600, Overload_Torque=80)      # 30 Dec: 60% ceiling, stock 80% level
    problems = ceiling_problems(bus, JOINT_NAMES)
    assert len(problems) == 1 and "elbow_flex" in problems[0] and "60%" in problems[0] and "80%" in problems[0]
    bus.reg["elbow_flex"].update(Torque_Limit=1000, Max_Torque_Limit=500, Overload_Torque=50)   # the saved ceiling counts too
    assert len(ceiling_problems(bus, JOINT_NAMES)) == 1
    bus.reg["elbow_flex"]["Overload_Torque"] = 25                           # the bench servo: trips at 2 s under 40%
    assert ceiling_problems(bus, JOINT_NAMES) == []


def test_a_fault_at_startup_stops_the_start():
    bus = FakeBus()
    bus.reg["wrist_flex"]["Status"] = 32
    problems = startup_problems(bus, CAL, JOINT_NAMES)
    assert len(problems) == 1 and "wrist_flex reports a fault: overload" in problems[0]


def test_one_garbled_fault_read_is_ignored_and_two_running_count():
    watch = FaultWatch(JOINT_NAMES)
    clean, tripped = {j: 0 for j in JOINT_NAMES}, {j: 0 for j in JOINT_NAMES} | {"elbow_flex": 32}
    assert watch.update(tripped) == {} and watch.update(clean) == {}, "a single flagged read is not a fault"
    assert watch.update(tripped) == {} and watch.update(tripped) == {"elbow_flex": 32}


def test_wrong_temperature_readings_from_a_driven_servo_are_ignored():
    # The run of 31 Dec: 26 C every 24 ms, then 55 and 40 on the last two samples. It stopped at "40 C reached".
    temps, out = TempFilter(), None
    for i, c in enumerate([26] * 40 + [55, 40]):
        out = temps.add(i * 0.024, c)
    assert out == 26
    # One read in four wrong, far worse than the 1 in 27 measured, and still the true value.
    temps = TempFilter()
    assert {temps.add(i * 0.024, 72 if i % 4 == 0 else 27) for i in range(100)} - {None} == {27}


def test_a_real_temperature_rise_gets_through_within_a_second():
    temps = TempFilter()
    for i in range(50):
        temps.add(i * 0.02, 30)
    rising = [temps.add(1.0 + i * 0.02, 60) for i in range(50)]
    assert rising[0] == 30 and rising[-1] == 60
    assert rising.index(60) * 0.02 <= 0.6, "the middle reading follows a real rise in about half a second"


def test_the_temperature_filter_waits_for_three_readings_and_takes_the_lower_middle():
    temps = TempFilter()
    assert temps.add(0.0, [30, 31]) is None and temps.add(0.25, [30, 70]) is None
    assert list(temps.add(0.5, [64, 31])) == [30, 31]
    assert list(temps.add(0.75, [55, 66])) == [30, 31], "four readings, two of them wrong: the lower middle one"


def test_the_logged_temperature_is_the_middle_of_the_last_second():
    rig, bus = SO101Rig(), FakeBus()
    rig.follower_bus = bus
    for c in (30, 68, 30):                        # one wrong reading among three
        bus.reg["elbow_flex"]["Present_Temperature"] = c
        rig._health_at = -1.0
        rig._watch_health()
    assert rig.follower_temp_c[JOINT_NAMES.index("elbow_flex")] == 30


def test_the_grippers_overload_is_normal_and_its_other_faults_are_not():
    watch = FaultWatch(JOINT_NAMES, expected={"gripper": 32})
    clean = {j: 0 for j in JOINT_NAMES}
    for _ in range(3):
        assert watch.update(clean | {"gripper": 32}) == {}, "a held grip trips the gripper's overload by design"
    assert watch.update(clean | {"gripper": 32 | 4}) == {} and watch.update(clean | {"gripper": 32 | 4}) == {"gripper": 4}
    assert watch.update(clean | {"elbow_flex": 32}) == {} and watch.update(clean | {"elbow_flex": 32}) == {"elbow_flex": 32}


def test_a_gripping_arm_is_not_switched_off():
    rig, bus = SO101Rig(), FakeBus()
    rig.follower_bus = bus
    for j in JOINT_NAMES:
        bus.reg[j]["Torque_Enable"] = 1
    bus.reg["gripper"]["Status"] = 32
    for _ in range(3):
        rig._health_at = -1.0
        rig._watch_health()
    assert all(bus.reg[j]["Torque_Enable"] == 1 for j in JOINT_NAMES)
    assert rig.follower_fault[JOINT_NAMES.index("gripper")] == 32, "the fault byte is still recorded"


def test_a_tripped_servo_switches_the_whole_arm_off():
    rig, bus = SO101Rig(), FakeBus()
    rig.follower_bus = bus
    for j in JOINT_NAMES:
        bus.reg[j]["Torque_Enable"] = 1
    bus.reg["elbow_flex"]["Status"] = 32          # from here every plain write to it raises, as on the bench
    rig._health_at = -1.0
    rig._watch_health()                           # first sighting: nothing yet
    assert rig.follower_fault[JOINT_NAMES.index("elbow_flex")] == 32
    assert np.isnan(rig.follower_temp_c[0]), "one temperature reading is not yet trusted"
    rig._health_at = -1.0
    try:
        rig._watch_health()
        raise AssertionError("a fault seen twice must stop the session")
    except FaultShutdown as err:
        assert "elbow_flex: overload" in str(err) and "EXCEPT" not in str(err)
    assert all(bus.reg[j]["Torque_Enable"] == 0 for j in JOINT_NAMES), "every servo is off, the tripped one included"
    assert rig.shutdown() == "torque-off"


def test_a_joint_that_keeps_stalling_switches_the_arm_off():
    rig = SO101Rig()
    rig.follower_bus = FakeBus()
    for r in rig.follower_bus.reg.values():
        r["Torque_Enable"] = 1
    rig._present_q = np.zeros(6, dtype=np.float32)
    rig.stall_watch = SimpleNamespace(update=lambda q, ma: ["elbow_flex"])     # stalls on every look
    rig._watch_for_stalls(np.zeros(6))
    rig._watch_for_stalls(np.zeros(6))
    assert rig.follower_bus.reg["elbow_flex"]["Torque_Enable"] == 1, "two stalls: eased back, still powered"
    try:
        rig._watch_for_stalls(np.zeros(6))
        raise AssertionError("a third stall in 30 s did not stop the arm")
    except StallShutdown:
        pass
    assert all(r["Torque_Enable"] == 0 for r in rig.follower_bus.reg.values())


def test_holding_still_must_cost_almost_nothing():
    quiet = np.full((20, 6), 13.0)
    assert hold_problems(quiet, JOINT_NAMES, 500) == []
    stalled = quiet.copy()
    stalled[:, 2] = 760.0                                    # the elbow on the 30th, from the first tick
    problems = hold_problems(stalled, JOINT_NAMES, 500)
    assert len(problems) == 1 and "elbow_flex" in problems[0]
    stalled[::3, 2] = np.nan                                 # missed reads do not hide it
    assert len(hold_problems(stalled, JOINT_NAMES, 500)) == 1


def test_stall_watch():
    now = [0.0]
    arm = JOINT_NAMES[:-1]
    watch = StallWatch(arm, limit_ma=700, hold_s=3.0, move_deg=1.0, relax_s=1.0, clock=lambda: now[0])
    q, ma = np.zeros(5), np.zeros(5)

    def run(seconds, elbow_ma, speed_deg_s=0.0):
        tripped = []
        for _ in range(int(seconds * 20)):
            now[0] += 0.05
            q[2] += speed_deg_s * 0.05
            ma[2] = elbow_ma
            tripped += watch.update(q, ma)
        return tripped

    assert run(2.0, 1000) == [], "a 2 s push is a normal insertion"
    assert run(0.5, 100) == [] and run(2.5, 1000) == [], "letting go starts the clock again"
    assert run(1.0, 1000) == ["elbow_flex"], "3 s over the limit without moving is a stall, reported once"
    assert watch.relaxed().tolist() == [False, False, True, False, False]
    run(1.1, 100)
    assert not watch.relaxed().any(), "after a second the joint is commanded normally again"
    assert run(6.0, 1000, speed_deg_s=5.0) == [], "high current while moving is work, not a stall"
    ma[2] = np.nan
    assert watch.update(q, ma) == [], "a missed read says nothing"


def test_a_stalled_joint_is_sent_where_it_is():
    rig = SO101Rig()
    rig.wrist_guard = None
    sent = {}
    rig.follower_bus = SimpleNamespace(sync_write=lambda name, goal, normalize=True: sent.update(goal))
    present, target = np.zeros(6, dtype=np.float32), np.full(6, 10.0, dtype=np.float32)
    rig.stall_watch._relax_until[2] = rig.stall_watch._clock() + 5
    cmd = rig.send_follower(target, present)
    assert cmd[2] == 0.0 and sent["elbow_flex"] == 0.0, "the stalled elbow stays put"
    assert cmd[1] == 10.0 and cmd[5] == 10.0, "the other joints still follow"


def test_shutdown_leaves_nothing_powered_even_when_a_servo_is_dead():
    rig = SO101Rig()
    rig.follower_bus, rig.leader_bus = FakeBus(dead={"elbow_flex"}), FakeBus()
    for bus in (rig.follower_bus, rig.leader_bus):
        for r in bus.reg.values():
            r["Torque_Enable"] = 1
    rig._follower_torque_on = True
    status = rig.shutdown()
    assert "EXCEPT elbow_flex" in status
    off = {j: r["Torque_Enable"] for j, r in rig.follower_bus.reg.items()}
    assert off == {j: (1 if j == "elbow_flex" else 0) for j in JOINT_NAMES}, "every servo that answers is switched off"
    assert all(r["Torque_Enable"] == 0 for r in rig.leader_bus.reg.values())
    assert rig.shutdown() == "untouched", "a second call does nothing"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
