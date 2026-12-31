#!/usr/bin/env python3
"""Gate 2 Hardware Dry-Run (v2) — Active Leader Sync + Calibrated Voice Trigger.

Flow:
  AUTO [h=0]  -> tap SPACE -> SYNCING (follower holds; leader softly glides to follower_q & holds)
              -> say "go" (or SPACE) -> HUMAN [h=1] (leader torque OFF, 1:1 matched teleop!)
              -> say "done" (or SPACE) -> AUTO [h=0] (follower resumes; set leader back to rest)

Controls:
  SPACE       In AUTO: start leader sync. In SYNCING/HUMAN: advance state (backup for voice).
  VOICE       Calibrated normal-volume word ("go" / "done"): SYNCING(ready) -> HUMAN -> AUTO.
  c           Cancel SYNCING -> back to AUTO (drops leader torque immediately).
  w           Mark episode success (y=1) & exit safely (follower holds pose).
  q / Ctrl-C  Abort (y=0) & exit safely (leader torque OFF, follower holds pose).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live_imitation.robot import (
    ChunkExecutor,
    ControlMode,
    MicVoiceTrigger,
    RawKeyboard,
    RigConfig,
    SO101Rig,
    TakeoverStateMachine,
)


def synthetic_chunks(
    center_q: np.ndarray,
    phase_rad: float,
    amp_deg: float,
    freq_hz: float = 0.25,
    control_hz: float = 20.0,
) -> np.ndarray:
    """Build (K=8, 5, 6) gentle sine-wave chunks on pan & wrist_flex around `center_q`."""
    dt = 1.0 / control_hz
    chunk = np.repeat(center_q[None, :], 5, axis=0)
    if amp_deg > 0.0:
        for step in range(5):
            ang = phase_rad + 2.0 * math.pi * freq_hz * (step * dt)
            chunk[step, 0] = center_q[0] + amp_deg * math.sin(ang)
            chunk[step, 3] = center_q[3] + 0.6 * amp_deg * math.sin(ang)
    return np.repeat(chunk[None, :, :], 8, axis=0)


def rms_bar(rms: float, thresh: float, width: int = 16) -> str:
    scale = max(thresh * 2.0, 1e-4)
    filled = int(min(width, round((rms / scale) * width)))
    marker = int(min(width - 1, round((thresh / scale) * width)))
    chars = ["#" if i < filled else "." for i in range(width)]
    chars[marker] = "|"
    return "[" + "".join(chars) + "]"


def main() -> None:
    p = argparse.ArgumentParser(description="Gate 2 SO-101 Active Leader Sync + Calibrated Voice dry-run")
    p.add_argument("--hz", type=float, default=20.0, help="Control loop frequency (default 20 Hz)")
    p.add_argument("--wave-deg", type=float, default=5.0, help="Synthetic AUTO wave amplitude in deg (0 = hold still)")
    p.add_argument("--max-step", type=float, default=15.0, help="Hard per-step follower clamp in deg (default 15.0)")
    p.add_argument("--sync-speed", type=float, default=65.0, help="Leader sync cosine speed deg/s (default 65)")
    p.add_argument("--mic-thresh", type=float, default=None, help="Manual mic RMS threshold (omit to auto-calibrate)")
    p.add_argument("--mic-device", default=None, help="Audio input device name/index (default: MacBook Pro Mic)")
    p.add_argument("--no-mic", action="store_true", help="Disable voice trigger (Spacebar only)")
    p.add_argument("--release-on-exit", action="store_true", help="Disable follower torque on exit (SUPPORT ARM!)")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "gate2")
    args = p.parse_args()

    rig = SO101Rig(RigConfig(max_step_deg=args.max_step))
    sm = TakeoverStateMachine(sync_speed_dps=args.sync_speed)
    executor = ChunkExecutor(max_step=args.max_step, control_hz=args.hz)
    mic = MicVoiceTrigger(
        threshold=args.mic_thresh if args.mic_thresh is not None else 0.025,
        device=int(args.mic_device) if (args.mic_device and args.mic_device.isdigit()) else args.mic_device,
    )

    print("Connecting to SO-101 leader & follower...")
    rig.connect()

    mic_cal_stats: dict[str, float] | None = None
    if not args.no_mic:
        if mic.start():
            if args.mic_thresh is None:
                mic_cal_stats = mic.calibrate()
            else:
                print(f"Mic voice trigger active (manual threshold={mic.threshold:.4f})")
        else:
            print(f"[WARN] Mic trigger unavailable ({mic.error}) — Spacebar still active.")

    print("Seeding follower Goal_Position <- Present_Position (raw ticks) and enabling torque...")
    q0 = rig.enable_follower_safe()
    executor.reset(q0)

    center_q = q0.copy()
    wave_phase = 0.0
    dt_target = 1.0 / args.hz
    outcome_y = 0

    loop_dts_ms: list[float] = []
    sync_final_errs_deg: list[float] = []
    takeover_snaps_deg: list[float] = []
    handback_snaps_deg: list[float] = []
    max_step_seen = 0.0
    voice_triggers = 0
    space_presses = 0
    episode_log: list[dict] = []

    print(
        "\n=== GATE 2 LIVE DRY-RUN (Active Leader Sync + Calibrated Voice) ===\n"
        "  AUTO    -> SPACE         : follower pauses, leader glides to match follower\n"
        "  SYNCING -> VOICE / SPACE : leader goes limp, 1:1 HUMAN [h=1] starts (c = cancel)\n"
        "  HUMAN   -> VOICE / SPACE : hand back to AUTO [h=0] (set leader down at rest)\n"
        "  w = mark success (y=1)   | q / Ctrl-C = abort (y=0) & exit safely\n"
    )

    hud_lines = 5
    first_hud = True
    step_idx = 0

    def enter_human_now(fq: np.ndarray, lq: np.ndarray) -> None:
        rig.disable_leader_torque()
        sm.enter_human()
        if mic.enabled:
            mic.arm(debounce_s=0.70)
        err = float(np.max(np.abs(lq - fq)))
        takeover_snaps_deg.append(err)

    def return_to_auto_now(fq: np.ndarray) -> None:
        nonlocal center_q, wave_phase
        rig.disable_leader_torque()
        sm.exit_to_auto()
        mic.disarm()
        center_q = fq.copy()
        wave_phase = 0.0
        executor.reset(fq)

    try:
        with RawKeyboard() as kb:
            next_tick = time.perf_counter()
            while True:
                t_start = time.perf_counter()
                follower_q = rig.read_follower()
                leader_q = rig.read_leader()

                # 1. Keyboard events
                stop_now = False
                for ch in kb.poll_keys():
                    if ch == " ":
                        space_presses += 1
                        if sm.mode == ControlMode.AUTO:
                            rig.enable_leader_sync_safe()
                            sm.request_sync(follower_q, leader_q, now=t_start)
                            if sm.sync_ready and mic.enabled:
                                mic.arm(debounce_s=0.40)
                        elif sm.mode == ControlMode.SYNCING:
                            sync_final_errs_deg.append(float(np.max(np.abs(leader_q - follower_q))))
                            enter_human_now(follower_q, leader_q)
                        elif sm.mode == ControlMode.HUMAN:
                            return_to_auto_now(follower_q)
                    elif ch in ("c", "C") and sm.mode == ControlMode.SYNCING:
                        return_to_auto_now(follower_q)
                    elif ch in ("w", "W"):
                        outcome_y = 1
                        stop_now = True
                    elif ch in ("q", "Q"):
                        outcome_y = 0
                        stop_now = True

                if stop_now:
                    break

                # 2. Voice trigger events
                if mic.enabled and mic.consume_trigger():
                    voice_triggers += 1
                    if sm.mode == ControlMode.SYNCING and sm.sync_ready:
                        sync_final_errs_deg.append(float(np.max(np.abs(leader_q - follower_q))))
                        enter_human_now(follower_q, leader_q)
                    elif sm.mode == ControlMode.HUMAN:
                        return_to_auto_now(follower_q)

                # 3. Mode-specific control action
                if sm.mode == ControlMode.SYNCING:
                    leader_wp, became_ready = sm.step_sync(leader_q, now=t_start)
                    rig.send_leader(leader_wp, leader_q)
                    if became_ready and mic.enabled:
                        mic.arm(debounce_s=0.35)
                    # Follower holds exact frozen pose while leader aligns.
                    cmd_q = rig.send_follower(sm.hold_follower_q, follower_q)
                    executor.record_commanded(cmd_q)
                    h_flag = 0
                elif sm.mode == ControlMode.HUMAN:
                    # True 1:1 teleop (leader is torque-off and kinematically matched!)
                    cmd_q = rig.send_follower(leader_q, follower_q)
                    executor.record_commanded(cmd_q)
                    h_flag = 1
                else:
                    if executor.needs_chunk():
                        cands = synthetic_chunks(
                            center_q, wave_phase, amp_deg=args.wave_deg, control_hz=args.hz
                        )
                        chosen = executor.select_and_load(cands, anchor=follower_q)
                        if step_idx > 0 and len(episode_log) > 0 and episode_log[-1]["h"] == 1:
                            handback_snaps_deg.append(float(np.max(np.abs(chosen[0] - follower_q))))
                    raw_target = executor.next_target()
                    cmd_q = rig.send_follower(raw_target, follower_q)
                    executor.record_commanded(cmd_q)
                    wave_phase += 2.0 * math.pi * 0.25 * dt_target
                    h_flag = 0

                step_jump = float(np.max(np.abs(cmd_q - follower_q)))
                if step_jump > max_step_seen:
                    max_step_seen = step_jump

                episode_log.append(
                    {
                        "step": step_idx,
                        "mode": sm.mode.value,
                        "h": h_flag,
                        "q": np.round(follower_q, 3).tolist(),
                        "cmd": np.round(cmd_q, 3).tolist(),
                    }
                )
                step_idx += 1

                # 4. Compact in-place HUD (10 Hz)
                t_work_ms = (time.perf_counter() - t_start) * 1000.0
                loop_dts_ms.append(t_work_ms)

                if step_idx % 2 == 0:
                    if sm.mode == ControlMode.AUTO:
                        mode_str = f"AUTO  [h=0] wave±{args.wave_deg:.0f}°"
                        cue_str = "SPACE -> sync leader"
                    elif sm.mode == ControlMode.SYNCING:
                        err_now = float(np.max(np.abs(leader_q - follower_q)))
                        if sm.sync_ready:
                            mode_str = f"SYNCED! err={err_now:4.1f}°"
                            cue_str = "GRAB LEADER -> say GO / SPACE"
                        else:
                            mode_str = f"SYNCING err={err_now:4.1f}°"
                            cue_str = "Leader gliding... (c=cancel)"
                    else:
                        mode_str = "HUMAN [h=1] 1:1 LIMP"
                        cue_str = "Say DONE / SPACE -> AUTO"

                    mic_str = (
                        f"{rms_bar(mic.last_rms, mic.threshold, width=12)} {mic.last_rms:.3f}/{mic.threshold:.3f}"
                        if mic.enabled
                        else "off"
                    )
                    cols = max(60, shutil.get_terminal_size((80, 24)).columns - 1)
                    lines = [
                        f"MODE: {mode_str:<24} step={step_idx:<5} dt={t_work_ms:4.1f}ms",
                        f"NEXT: {cue_str:<32} MIC:{mic_str}",
                        f"FOLL: " + " ".join(f"{v:+6.1f}" for v in follower_q),
                        f"LEAD: " + " ".join(f"{v:+6.1f}" for v in leader_q),
                        f"STAT: spc={space_presses} vox={voice_triggers} max_d={max_step_seen:4.1f}°",
                    ]
                    if not first_hud:
                        sys.stdout.write(f"\033[{hud_lines}A")
                    sys.stdout.write("\n".join(line[:cols] + "\033[K" for line in lines) + "\n")
                    sys.stdout.flush()
                    first_hud = False

                # 5. Fixed-rate 20 Hz sleep
                next_tick += dt_target
                sleep_s = next_tick - time.perf_counter()
                if sleep_s > 0:
                    time.sleep(sleep_s)
                else:
                    next_tick = time.perf_counter()

    except KeyboardInterrupt:
        outcome_y = 0
    finally:
        mic.stop()
        arm_state = rig.shutdown(release_torque=args.release_on_exit)
        print(f"\nShutdown complete: leader=torque-off, follower={arm_state}")

    dts = np.array(loop_dts_ms, dtype=np.float64) if loop_dts_ms else np.array([0.0])
    h1_steps = sum(r["h"] for r in episode_log)
    summary = {
        "outcome_y": outcome_y,
        "total_steps": len(episode_log),
        "human_h1_steps": h1_steps,
        "auto_or_sync_steps": len(episode_log) - h1_steps,
        "space_presses": space_presses,
        "voice_triggers": voice_triggers,
        "mic_calibration": mic_cal_stats,
        "sync_final_err_deg_max": round(max(sync_final_errs_deg), 3) if sync_final_errs_deg else 0.0,
        "takeover_snap_deg_max": round(max(takeover_snaps_deg), 3) if takeover_snaps_deg else 0.0,
        "handback_snap_deg_max": round(max(handback_snaps_deg), 3) if handback_snaps_deg else 0.0,
        "max_step_cmd_deg": round(max_step_seen, 3),
        "loop_work_ms": {
            "median": round(float(np.median(dts)), 2),
            "p95": round(float(np.percentile(dts, 95)), 2),
            "max": round(float(np.max(dts)), 2),
            "misses_ge_50ms": int(np.sum(dts >= 50.0)),
        },
        "arm_shutdown_state": arm_state,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / "gate2_v2_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== GATE 2 (v2) SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved summary to {out_path}")


if __name__ == "__main__":
    main()
