"""The 20 Hz live imitation session.

The main thread owns the SO-101 arms, the two USB cameras, Active Leader Sync, the voice trigger, the
ChunkExecutor and the on-screen windows. The network trains on a background thread that shares the GPU
with it: see live_imitation/trainer.py.
"""

from __future__ import annotations

import atexit
import json
import signal
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from live_imitation.buffer import CachedPatchBuffer, EpisodeArchiver, EpisodeData, training_ticks
from live_imitation.cameras import WRIST_NAME, CameraStream, DualCameraRig, discover_macos_cameras
from live_imitation.evaluation import (
    NOT_JUDGED, EvalLog, EvalPlan, JudgeWorker, Try, Verdict, evaluated_name, read_tries, summarize, task_rule,
)
from live_imitation.model import CURVE_DIM, FrozenDINOv2Small
from live_imitation.grasp import find_holds
from live_imitation.guide_window import GuideWindow
from live_imitation.push_view import PushView
from live_imitation.standby_log import StandbyLog
from live_imitation.placement import Layout, SpotPlan
from live_imitation.session_io import EpisodeRecorder, episode_record, saved_home, session_summary
from live_imitation.session_manifest import describe, finish_manifest, write_manifest
from live_imitation.table_objects import EMPTY_TABLE_PICTURE, EpisodeTableLog, picture_lab
from live_imitation.cloud.client import CloudTrainer, cloud_address
from live_imitation.trainer import CooperativeMPSTrainer
from live_imitation.trimmer import ReviewWindow
from live_imitation.robot import (
    ChunkExecutor,
    ControlMode,
    CosineSyncRamp,
    MicVoiceTrigger,
    RawKeyboard,
    RigConfig,
    relative_clamp,
    SEAM_DECAY,
    SO101Rig,
    TakeoverStateMachine,
    StallShutdown,
)
from live_imitation.viewer import (
    MODE_AUTO,
    MODE_HUMAN,
    MODE_STANDBY,
    MODE_SYNCED,
    MODE_SYNCING,
    NetViewDisplay,
)




@dataclass
class LiveSessionConfig:
    hz: float = 20.0
    batch_size: int = 256
    lr: float = 3e-4
    head_lr_scale: float = 1.0          # the head's learning rate as a share of lr (0.1 = ten times slower than the planner)
    vision: str = "dinov2"              # "resnet34": the paper's network, trained from scratch by the cloud learner
    cloud: str | None = None            # "host:port" of the cloud learner (default: the LI_CLOUD environment variable)
    lock_after_episodes: int = 2
    buffer_capacity: int = 16000
    max_step_deg: float = 15.0
    goal_time: float = 1.0  # ticks the arm takes to reach each of the network's targets (the paper's --goal-time; 1 = sent as they are)
    follower_accel: int = 254
    sync_speed_dps: float = 65.0
    cam_warmup_s: float = 2.0
    mic_thresh: float | None = None
    mic_device: int | str | None = None
    no_mic: bool = False
    show_view: bool = True
    layout_path: Path | None = None  # placement layout; None = no placement guide
    learn_rule: str = "human_success"   # or "approved": also learn from network driving approved with 'k' (buffer.training_ticks)
    review: bool = False                # after each episode, mark in a replay window what to learn from (needs learn_rule "approved")
    keep_trim_s: float = 0.5            # un-keep this much before each tap-off or takeover (reaction time)
    snapshot_every: int = 5        # save the network after every this many episodes (0 = only at the end)
    eval_from: Path | None = None  # a saved session to test: its network is loaded, frozen, and tried with no help
    tries_per_spot: int = 5
    time_limit_s: float = 30.0     # a try that has not ended by then is ended, and the table is judged
    eval_seed: int = 0             # the order of the tries
    home_from: Path | None = None  # a saved session whose Home pose this one uses ('g' glides there); an evaluation uses the tested session's
    purpose: str = "unspecified"  # what this session is for, e.g. demos, baseline, eval (kept in the manifest)
    note: str = ""
    front_cam_idx: int | None = None
    wrist_cam_idx: int | None = None
    third_cam_idx: int | None = None    # a third camera shown in the viewer and saved per tick as `third`; never fed to the network (-1 = find it)
    wrist_guard: bool = True            # keep the gripper off the arm's own column (live_imitation/wrist_guard.py)
    rest_check: bool = True             # refuse to start unless the arm reads like an arm folded at rest (RigConfig)
    elbow_torque_limit: int = 600       # the elbow servo's ceiling on its own drive, out of 1000 (RigConfig)
    standby_log: bool = True            # save telemetry for every tick outside an episode (live_imitation/standby_log.py)
    push_view: bool = False             # a 3D window of the arm, the leader's command and the push between them (live_imitation/push_view.py)
    sessions_root: Path = Path(__file__).resolve().parents[1] / "results" / "sessions"


def _rms_bar(rms: float, thresh: float, width: int = 10) -> str:
    scale = max(thresh * 2.0, 1e-4)
    filled = int(min(width, round((rms / scale) * width)))
    marker = int(min(width - 1, round((thresh / scale) * width)))
    chars = ["#" if i < filled else "." for i in range(width)]
    chars[marker] = "|"
    return "[" + "".join(chars) + "]"


def run_live_session(cfg: LiveSessionConfig) -> dict:
    ts_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = cfg.sessions_root / ts_name
    if cfg.goal_time < 1.0:
        raise ValueError("--goal-time is in ticks and cannot be under 1 (1 = each target is sent as it is)")
    if cfg.eval_from is not None:  # refuse before anything is opened or switched on
        if cfg.layout_path is None:
            raise ValueError("Evaluation needs a layout: it holds the spots to try and the rule for success")
        if not (Path(cfg.eval_from) / "policy.pt").exists():
            raise FileNotFoundError(f"No saved network (policy.pt) in {cfg.eval_from}")
        task_rule(Layout.load(cfg.layout_path))  # raises if the layout names a success rule that does not exist
    session_dir.mkdir(parents=True, exist_ok=True)

    # What this session runs on: the commit, the layout, the table reference and every setting.
    manifest = write_manifest(
        session_dir, asdict(cfg), purpose=cfg.purpose, note=cfg.note,
        layout_path=cfg.layout_path, reference_path=EMPTY_TABLE_PICTURE,
        model={"encoder": "DINOv2 ViT-S/14, frozen", "picture_px": 140, "plan_numbers": CURVE_DIM,
               "candidates": 8, "seam_decay": SEAM_DECAY.tolist()},
    )
    print(describe(manifest))
    if manifest["git"].get("uncommitted"):
        print("[WARN] Code has uncommitted changes; the difference is saved in uncommitted.diff")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== SO-101 LIVE IMITATION SESSION ({ts_name}) ===")
    print(f"Device: {device} | batch_size={cfg.batch_size} | N_lock={cfg.lock_after_episodes} | lr={cfg.lr} | head lr x{cfg.head_lr_scale:g}")

    # 1. Open & warm up dual USB cameras (2.0s lets C920 macOS autofocus settle cleanly).
    names, f_idx, w_idx = discover_macos_cameras()
    if cfg.front_cam_idx is not None:
        f_idx = cfg.front_cam_idx
    if cfg.wrist_cam_idx is not None:
        w_idx = cfg.wrist_cam_idx
    if f_idx is None or w_idx is None:
        raise RuntimeError(f"Could not auto-detect both USB cameras (found: {names})")
    print(f"Opening cameras: front=[{f_idx}] {names[f_idx]}, wrist=[{w_idx}] {names[w_idx]}...")
    cams = DualCameraRig(f_idx, w_idx, size=140)
    cams.start()
    third_cam: CameraStream | None = None
    if cfg.third_cam_idx is not None:
        t_idx = cfg.third_cam_idx
        if t_idx < 0:   # find it: the other camera with the wrist camera's name
            others = [i for i, n in enumerate(names) if n == WRIST_NAME and i != w_idx]
            if not others:
                raise SystemExit(f"--third-cam: no second {WRIST_NAME} camera found (found: {names})")
            t_idx = others[0]
        print(f"Third camera, shown and recorded, not fed to the network: [{t_idx}] {names[t_idx]}")
        third_cam = CameraStream("third", t_idx, size=140)
        third_cam.start()
    if cfg.cam_warmup_s > 0:
        print(f"Warming up camera autofocus ({cfg.cam_warmup_s:.1f}s)...")
        time.sleep(cfg.cam_warmup_s)

    viewer: NetViewDisplay | None = None
    if cfg.show_view:
        viewer = NetViewDisplay(tile_px=420, tiles=3) if third_cam is not None else NetViewDisplay(tile_px=420)
        viewer.start()
        init_pair, _ = cams.get_pair()
        viewer.publish(init_pair, MODE_STANDBY, "Loading model & calibrating mic...")

    # Placement guide: a second window showing where the object goes next (its own process, like the viewer).
    spot_plan: SpotPlan | None = None
    guide_win: GuideWindow | None = None
    if cfg.layout_path is not None and EMPTY_TABLE_PICTURE.exists():
        spot_plan = SpotPlan(Layout.load(cfg.layout_path))
        guide_win = GuideWindow(cfg.layout_path, EMPTY_TABLE_PICTURE)
        guide_win.start()
    elif cfg.layout_path is not None:
        print("Placement guide off: no empty-table picture (run: python scripts/table_check.py --set-empty)")

    # Push view: the arm, the leader's command and the push between them in 3D (its own process, like the guide).
    standby_log = StandbyLog(session_dir, hz=cfg.hz) if cfg.standby_log else None
    if standby_log is not None:
        print(f"Telemetry outside episodes: {standby_log.path}")
    push_win: PushView | None = None
    if cfg.push_view:
        push_win = PushView()
        push_win.start()

    # Evaluation: a saved network, frozen, tried a fixed number of times at every spot with no help.
    eval_plan: EvalPlan | None = None
    eval_log: EvalLog | None = None
    judge_worker: JudgeWorker | None = None
    if cfg.eval_from is not None:
        eval_layout = Layout.load(cfg.layout_path)
        eval_plan = EvalPlan(eval_layout, cfg.tries_per_spot, seed=cfg.eval_seed)
        eval_log = EvalLog(session_dir)
        judge_worker = JudgeWorker(eval_layout, EMPTY_TABLE_PICTURE)
        spot_plan = None  # the guide follows the evaluation's order, not the practice rotation
    shown_plan = eval_plan if eval_plan is not None else spot_plan  # the spot the guide shows and the episode records

    # 2. The learner. Either the local one (frozen DINOv2 + head, trained on this chip) or the cloud one
    #    (the paper's ResNet-34, trained on a rented GPU; this machine only plans). Both offer the same calls.
    training_ticks(np.zeros(1, np.uint8), None, 1, cfg.learn_rule)   # an unknown rule stops the session here, not after an episode
    if cfg.review and (cfg.learn_rule != "approved" or cfg.eval_from is not None):
        raise ValueError("Reviewing episodes needs the 'approved' learning rule, and is not for evaluation")
    if cfg.vision in ("resnet34", "paper34"):
        address = cloud_address(cfg.cloud)
        if address is None and cfg.eval_from is None:
            raise ValueError(f"--vision {cfg.vision} trains in the cloud: set LI_CLOUD (see docs/cloud_checklist.md)")
        print(f"ResNet-34 from scratch; learner at {address[0]}:{address[1]}" if address else "ResNet-34 (evaluation, no learner needed)")
        trainer = CloudTrainer(device=device, address=address if cfg.eval_from is None else None,
                               learn_rule=cfg.learn_rule, session=session_dir.name, arch=cfg.vision)
        buffer = trainer.buffer_view
    else:
        print("Loading FrozenDINOv2Small (pretrained) + pre-allocating fp16 patch buffer...")
        encoder = FrozenDINOv2Small(img_size=140, pretrained=True, use_hub=False).to(device).eval()
        buffer = CachedPatchBuffer(capacity=cfg.buffer_capacity, grid_size=10, device=device)
        buffer.learn_rule = cfg.learn_rule
        trainer = CooperativeMPSTrainer(
            encoder=encoder,
            buffer=buffer,
            device=device,
            batch_size=cfg.batch_size,
            lr=cfg.lr,
            head_lr_scale=cfg.head_lr_scale,
            lock_after_episodes=cfg.lock_after_episodes,
        )
    archiver = EpisodeArchiver(session_dir)
    if cfg.eval_from is not None:
        trainer.load_checkpoint(Path(cfg.eval_from))
        if not trainer.stats_locked:
            raise ValueError(f"The network in {cfg.eval_from} was saved before it had trained (normalization not locked)")
        print(f"EVALUATION of {evaluated_name(cfg.eval_from)}: network frozen at {trainer.grad_steps} training steps, "
              f"{cfg.tries_per_spot} tries per spot, {cfg.time_limit_s:.0f} s each")

    # Warm up Metal shaders with 1 dummy inference pass before enabling robot torque.
    dummy_pair, _ = cams.get_pair()
    trainer.query_policy(dummy_pair, np.zeros(6, dtype=np.float32))
    print("Metal shaders warmed up.")

    # 3. Connect SO-101 leader & follower + calibrate MacBook mic.
    rig = SO101Rig(RigConfig(max_step_deg=cfg.max_step_deg, follower_accel=cfg.follower_accel, wrist_guard=cfg.wrist_guard,
                              elbow_torque_limit=cfg.elbow_torque_limit, rest_check=cfg.rest_check))
    sm = TakeoverStateMachine(sync_speed_dps=cfg.sync_speed_dps)
    if cfg.vision.startswith("paper"):   # the paper's policy: the paper's own smoothing, limits and choice of candidate
        from live_imitation.paper_executor import PaperChunkExecutor
        executor: ChunkExecutor = PaperChunkExecutor(max_step=cfg.max_step_deg, control_hz=cfg.hz)
    else:
        executor = ChunkExecutor(max_step=cfg.max_step_deg, control_hz=cfg.hz)
    mic = MicVoiceTrigger(
        threshold=cfg.mic_thresh if cfg.mic_thresh is not None else 0.025,
        device=cfg.mic_device,
    )

    print("Connecting to SO-101 leader & follower...")
    # From here on, however this process ends (quit, Ctrl-C, an error, a kill), both arms go limp.
    # shutdown() is safe to call twice, so the normal exit below and this one do not clash.
    atexit.register(lambda: rig.shutdown())
    try:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    except ValueError:       # not the main thread (a test harness): the normal exit path still runs
        pass
    rig.connect()

    mic_cal_stats: dict | None = None
    if not cfg.no_mic:
        if mic.start():
            if cfg.mic_thresh is None:
                mic_cal_stats = mic.calibrate()
            else:
                print(f"Mic voice trigger active ({mic.device_name}, threshold={mic.threshold:.4f})")
        else:
            print(f"[WARN] Mic unavailable ({mic.error}) — Spacebar controls still active.")

    print("Seeding follower Goal_Position <- Present_Position (raw ticks) and enabling torque...")
    q0 = rig.enable_follower_safe()
    executor.reset(q0)
    home_q = q0.copy()
    # The state of the rig when this session began: where the arm rested, and how bright and what colour each
    # camera's picture was. Per-episode tag positions and brightness are in table_objects.jsonl.
    views = {"front": cams.front.latest(), "wrist": cams.wrist.latest()}
    baseline = {
        "arm_at_launch_q": [round(float(v), 2) for v in q0],
        **{f"{name}_picture_lab": picture_lab(packet.raw_bgr) if packet is not None else None for name, packet in views.items()},
    }
    home_source = cfg.home_from or cfg.eval_from
    loaded_home = saved_home(home_source) if home_source is not None else None
    if loaded_home is not None:
        home_q, home_note = loaded_home[0].copy(), loaded_home[1]
        print(f"Home pose from {Path(home_source).name} ({home_note}): {np.round(home_q, 1).tolist()}")
        print(f"  the arm is {np.round(q0 - home_q, 1).tolist()} deg from it: press 'g' in STANDBY to glide there before the first episode")

    if eval_plan is None:
        trainer.start()  # in evaluation the training thread never runs: the network stays as it was saved
    archiver.start()

    print(
        "\n=== CONTROLS (work in BOTH Full-Screen Camera Window AND Terminal!) ===\n"
        "  STANDBY (not recording — trainer keeps learning while you reset object!):\n"
        "    SPACE      : sync leader & position arm manually (say 'GO' -> move -> 'DONE')\n"
        "    h          : save current pose as Home   | g : glide follower smoothly to Home\n"
        "    n / ENTER  : start next episode (the network starts once it is training)\n"
        "    m          : start next episode with the arm holding until you take over (you start)\n"
        "  DURING EPISODE:\n"
        "    SPACE      : pause follower & sync leader -> say 'GO' (or SPACE) for 1:1 HUMAN [h=1]\n"
        "    VOICE/SPC  : exit HUMAN [h=1] back to AUTO [h=0] (c = cancel sync)\n"
        "    w          : mark SUCCESS (y=1) immediately (even from HUMAN!) -> STANDBY\n"
        "    f          : mark FAIL    (y=0) & archive only                -> STANDBY\n"
        "    k          : (--learn approved) keep the network's driving for training; k again to stop\n"
        "  q / Ctrl-C   : save checkpoint & safe shutdown (both arms go limp: SUPPORT THE ARM)\n"
    )

    dt_target = 1.0 / cfg.hz
    in_episode = False
    episode_id = 0
    going_home_ramp: CosineSyncRamp | None = None
    going_home_t0 = 0.0

    rec = EpisodeRecorder()  # the ticks of the episode being recorded
    approved = cfg.learn_rule == "approved" and cfg.eval_from is None   # the 'k' key is live
    keeping = False                                                      # 'k' is on: network-driven ticks are being kept
    keep_trim_ticks = int(round(cfg.keep_trim_s * cfg.hz))
    review_win: ReviewWindow | None = None
    if cfg.review:
        review_win = ReviewWindow()
        review_win.start()
    in_review: tuple[EpisodeData, dict] | None = None   # an episode (and its summary line) the person is still marking

    def to_learner(ep: EpisodeData) -> None:
        archiver.submit(ep)
        # Before the network exists only successful demonstrations count; after that the learning rule decides.
        if eval_plan is None and (ep.outcome_y == 1 or (approved and trainer.stats_locked)):
            trainer.submit_episode(ep)

    def open_review(ep: EpisodeData) -> None:
        holding = np.zeros(len(ep.human), dtype=np.uint8)
        for hold in find_holds(ep.states[:, 5], ep.actions[:, 5], ep.loads_pct[:, 5], cfg.hz):
            holding[int(hold.start_s * cfg.hz):int(hold.end_s * cfg.hz)] = 1
        marks = training_ticks(ep.human, ep.keep, ep.outcome_y, cfg.learn_rule)
        label = f"Episode {ep.episode_id} ({'success' if ep.outcome_y == 1 else 'failed'})"
        # Copying the episode's pictures takes tens of ms: on its own thread, so the loop does not wait.
        threading.Thread(target=review_win.review, args=(ep.episode_id, ep.images, ep.human, marks, holding, label, cfg.hz),
                         name="open-review", daemon=True).start()

    def close_review(result: dict | None) -> None:
        """The person confirmed their marks (or the session is ending: then the episode goes in unreviewed)."""
        nonlocal in_review
        ep, meta = in_review
        in_review = None
        if result is not None:
            ep.learn, ep.review_s = np.asarray(result["learn"], dtype=np.uint8), float(result["seconds"])
            meta["review_s"], meta["learn_steps"] = ep.review_s, int(ep.learn.sum())
            log_event(f"Ep {ep.episode_id} reviewed in {ep.review_s:.0f} s: learning from {ep.learn.sum() / cfg.hz:.1f} s "
                      f"({(ep.learn & (1 - ep.human)).sum() / cfg.hz:.1f} s of it the network's) — 'n'=next")
        to_learner(ep)
    limit_ticks = int(round(cfg.time_limit_s * cfg.hz))
    snapshot_threads: list[threading.Thread] = []
    try_ended: dict | None = None  # evaluation: a try that is over and waits for the arm to be home and the table judged

    # Telemetry
    episodes_meta: list[dict] = []
    loop_work_ms: list[float] = []
    infer_latencies_ms: list[float] = []
    policy_lags_ms: list[float] = []
    cam_ages_ms: list[float] = []
    max_step_seen = 0.0
    tick_idx = 0
    session_t0 = time.perf_counter()
    last_train_log_ts = 0.0
    network_drove = False  # this tick's command came from the network
    eased_q: np.ndarray | None = None  # goal time: what the arm was last sent while the network drove (None = it was not driving)
    human_start = False  # this episode was started with 'm': the network never drives in it, the arm holds whenever the person is not driving
    first_episode_ts: float | None = None  # when episode 1 started (the session clock)
    train_start_ts: float | None = None    # first tick on which training was seen running (the training clock)

    def log_event(msg: str) -> None:
        elapsed = time.perf_counter() - session_t0
        print(f"[{elapsed:6.1f}s] {msg}", flush=True)

    table_log = EpisodeTableLog(session_dir, log_event)  # where each object is when an episode starts

    log_event("STANDBY — position arm (SPACE -> 'go' -> 'h' to save Home), or press 'n' to start Ep 1")

    def enter_human_now(fq: np.ndarray) -> None:
        trainer.resume()
        rig.disable_leader_torque()
        sm.enter_human()
        if mic.enabled:
            mic.arm(debounce_s=0.70)
        tag = f"Ep {episode_id} HUMAN [h=1] recording" if in_episode else "STANDBY manual move (not recording)"
        log_event(tag)

    def return_to_auto_now(fq: np.ndarray, msg: str = "AUTO [h=0] resumed") -> None:
        trainer.resume()
        rig.disable_leader_torque()
        sm.exit_to_auto()
        mic.disarm()
        if in_episode:
            # Preserve executor.last_cmd so bootstrap tick keeps exact gravity-comp Goal_Position!
            executor.clear_chunk()
        else:
            # Outside an episode the arm lets go: it holds where it IS, not where the leader last pointed. A push
            # that was under way stops here, instead of being held at full lead until someone notices.
            executor.reset(rig.send_follower(fq, fq))
        log_event("HOLDING [you start]: the network does not drive this episode ('w' / 'f' ends it)" if human_start and in_episode else msg)

    def stop_keeping(why: str, trim: bool = True) -> None:
        nonlocal keeping
        if keeping:
            keeping = False
            dropped = rec.drop_kept_tail(keep_trim_ticks) if trim else 0
            log_event(f"KEEP off ({why}): {sum(rec.keep)} ticks kept so far" + (f", last {dropped} dropped" if dropped else ""))

    def commit_episode(outcome_y: int) -> None:
        nonlocal in_episode, in_review
        stop_keeping("episode ended", trim=False)   # a failed ending drops the whole last stretch: buffer.training_ticks
        trainer.resume()
        rig.disable_leader_torque()
        sm.exit_to_auto()
        mic.disarm()
        in_episode = False

        ep = rec.finish(episode_id, outcome_y)
        if ep is not None:
            meta = episode_record(ep, grad_steps=trainer.grad_steps, buffer_frames=buffer.size)
            if review_win is not None and trainer.stats_locked:   # the network drove: the person marks what to learn from first
                in_review = (ep, meta)
                open_review(ep)
            else:
                to_learner(ep)
            episodes_meta.append(meta)
            tag = "SUCCESS y=1 -> learner" if outcome_y == 1 else "FAIL y=0 -> archived"
            if eval_plan is not None:
                tag = "evaluation try -> archived, not learned from"
            if in_review is not None:
                tag = ("SUCCESS" if outcome_y == 1 else "FAIL") + " -> REVIEW WINDOW: mark what to learn from, then ENTER"
            log_event(
                f"Ep {episode_id} SAVED ({tag}, h1={meta['h1_steps']}/{meta['steps']}, max_load={meta['arm_max_load_pct']:.0f}%, "
                f"max_curr={meta['arm_max_current_ma']:.0f}mA, max_err={meta['arm_max_track_err_deg']:.1f}°) — 'g'=Home, 'n'=next"
            )
        else:
            log_event(f"Ep {episode_id} empty — press 'n' to start")
        if spot_plan is not None:
            log_event(f"Next spot: {spot_plan.episode_done().name} ('[' / ']' to pick another)")

        # A copy of the network as it is now, so it can be evaluated later (--eval <session>/snapshots/ep_XXXX).
        # It has not yet learned from the episode that just ended. Saved on its own thread: the loop does not wait.
        if eval_plan is None and cfg.snapshot_every > 0 and episode_id % cfg.snapshot_every == 0 and trainer.stats_locked:
            snap_dir = session_dir / "snapshots" / f"ep_{episode_id:04d}"
            saver = threading.Thread(target=trainer.save_checkpoint, args=(snap_dir,), name="snapshot", daemon=True)
            saver.start()
            snapshot_threads.append(saver)
            log_event(f"Snapshot of the network after Ep {episode_id} -> snapshots/{snap_dir.name}")

        rec.clear()

    def record_try(verdict: Verdict) -> None:
        """Evaluation: write the try that just ended to the results file and move on to the next spot."""
        nonlocal try_ended
        spot = try_ended["spot"]
        t = Try(eval_plan.done_count + 1, try_ended["episode_id"], spot.name, spot.role, try_ended["ended_by"],
                round(try_ended["seconds"], 2), verdict, try_ended["human_says"])
        eval_log.add(t)
        eval_plan.try_done()
        try_ended = None
        log_event(
            f"Try {t.index}: {spot.name} ({spot.role}) -> {'SUCCESS' if t.success else 'not a success'} "
            f"[{verdict.where}{', ' + str(verdict.measured) if verdict.measured else ''}] | next: {eval_plan.progress()}"
        )

    def end_try(ended_by: str, human_says: int | None, fq: np.ndarray, now: float) -> None:
        """Evaluation: stop the try, save its episode, and send the arm home so the camera can see the table.

        A try the person stopped with SPACE holds where it is instead, and is recorded at once as not a success.
        The episode file's y is the person's key (1 only after 'w'); the results file holds the judged outcome.
        """
        nonlocal try_ended, going_home_ramp, going_home_t0
        seconds = len(rec) / cfg.hz
        commit_episode(outcome_y=1 if human_says == 1 else 0)
        try_ended = {"episode_id": episode_id, "spot": eval_plan.spot, "ended_by": ended_by, "seconds": seconds,
                     "human_says": human_says, "settle_ticks": int(cfg.hz * 0.5), "sent": False}
        if ended_by == "stopped":
            log_event("Try STOPPED by you: holding still ('g' = glide Home)")
            record_try(Verdict(NOT_JUDGED, None))
        else:
            going_home_ramp = CosineSyncRamp(fq, home_q, speed_dps=50.0)
            going_home_t0 = now
            log_event(f"Try ended ({ended_by}): gliding Home, then judging the table")

    try:
        with RawKeyboard() as kb:
            next_tick = time.perf_counter()
            while True:
                t_start = time.perf_counter()
                if not network_drove:
                    eased_q = None           # the network did not drive last tick: the goal-time blend starts afresh
                network_drove = False
                follower_q = rig.read_follower()
                leader_q = rig.read_leader()
                pair_u8, cam_meta = cams.get_pair()
                cam_ages_ms.append(float(cam_meta["max_age_ms"]))

                # 1. Keyboard handling (merged from BOTH Terminal AND Full-Screen Camera Window!)
                keys = kb.poll_keys()
                if viewer is not None:
                    keys.extend(viewer.poll_keys())
                if guide_win is not None:
                    keys.extend(guide_win.poll_keys())

                stop_now = False
                for ch in keys:
                    if ch in ("q", "Q"):
                        if in_episode:
                            commit_episode(outcome_y=0)
                        if in_review is not None:
                            close_review(None)
                        stop_now = True
                    elif ch == " " and eval_plan is not None and in_episode:
                        end_try("stopped", None, follower_q, t_start)  # no takeovers in evaluation: SPACE stops the try
                    elif ch == " ":
                        going_home_ramp = None
                        stop_keeping("takeover")
                        if sm.mode == ControlMode.AUTO:
                            trainer.resume()
                            rig.enable_leader_sync_safe()
                            sm.request_sync(
                                follower_q,
                                leader_q,
                                now=t_start,
                                hold_cmd_q=executor.last_cmd,
                            )
                            if sm.sync_ready and mic.enabled:
                                mic.arm(debounce_s=0.40)
                            log_event("SYNCING leader to follower...")
                        elif sm.mode == ControlMode.SYNCING:
                            enter_human_now(follower_q)
                        elif sm.mode == ControlMode.HUMAN:
                            return_to_auto_now(
                                follower_q,
                                msg="AUTO [h=0] resumed" if in_episode else "STANDBY holding pose",
                            )
                    elif ch in ("c", "C") and sm.mode == ControlMode.SYNCING:
                        return_to_auto_now(
                            follower_q,
                            msg="Sync cancelled -> AUTO" if in_episode else "Sync cancelled -> STANDBY",
                        )
                    elif not in_episode:
                        if ch in ("n", "N", "\n", "\r") and eval_plan is not None and (try_ended is not None or eval_plan.finished):
                            log_event("Wait: the last try is still being judged" if try_ended is not None
                                      else "All tries are done: press 'q' to save and quit")
                        elif ch in ("n", "N", "\n", "\r") and in_review is not None:
                            log_event("Finish the review first: mark what to learn from, then ENTER in the review window")
                        elif ch in ("n", "N", "m", "M", "\n", "\r"):
                            going_home_ramp = None
                            rig.disable_leader_torque()
                            mic.disarm()
                            episode_id += 1
                            in_episode = True
                            human_start = ch in ("m", "M") and eval_plan is None
                            if first_episode_ts is None:
                                first_episode_ts = time.perf_counter()
                            planned = (
                                {"name": shown_plan.spot.name, "role": shown_plan.spot.role, "centre_mm": list(shown_plan.spot.centre_mm)}
                                if shown_plan is not None
                                else None
                            )
                            table_log.record(episode_id, cams.front.latest().raw_bgr, planned)  # measured on a background thread
                            if judge_worker is not None:
                                judge_worker.start(episode_id, cams.front.latest().raw_bgr)  # where the object starts
                            if guide_win is not None:
                                guide_win.pause()
                            rec.clear()
                            off_home = float(np.abs(follower_q - home_q).max())
                            if off_home > 3.0:
                                log_event(f"[WARN] this episode starts {off_home:.1f} deg from Home ('g' in STANDBY glides there)")
                            sm.exit_to_auto()
                            executor.clear_chunk()
                            log_event(
                                f"Ep {episode_id} START (EVALUATION {eval_plan.progress()}; SPACE = stop)"
                                if eval_plan is not None
                                else f"Ep {episode_id} START (you start: the arm holds until SPACE)"
                                if human_start
                                else f"Ep {episode_id} START (LIVE AUTO POLICY)"
                                if trainer.stats_locked
                                else f"Ep {episode_id} START (demo {buffer.success_episodes + 1}/{cfg.lock_after_episodes}: SPACE to steer)"
                            )
                        elif ch in ("[", "]") and spot_plan is not None:
                            log_event(f"Next spot: {spot_plan.step(+1 if ch == ']' else -1).name}")
                        elif ch in ("h", "H"):
                            home_q = follower_q.copy()
                            log_event("Saved current follower pose as Home (press 'g' in STANDBY to return)")
                        elif ch in ("g", "G"):
                            rig.disable_leader_torque()
                            sm.exit_to_auto()
                            mic.disarm()
                            going_home_ramp = CosineSyncRamp(follower_q, home_q, speed_dps=50.0)
                            going_home_t0 = t_start
                            log_event("Gliding follower smoothly to Home pose...")
                    elif eval_plan is not None:  # evaluation: your key ends the try and is kept beside the table's verdict
                        if ch in ("w", "W"):
                            end_try("key_w", 1, follower_q, t_start)
                        elif ch in ("f", "F"):
                            end_try("key_f", 0, follower_q, t_start)
                    else:
                        if ch in ("w", "W"):
                            commit_episode(outcome_y=1)
                        elif ch in ("f", "F"):
                            commit_episode(outcome_y=0)
                        elif ch in ("k", "K") and approved and sm.mode == ControlMode.AUTO and trainer.stats_locked:
                            if keeping:
                                stop_keeping("tapped off")
                            else:
                                keeping = True
                                log_event("KEEP on: the network's driving is being kept for training ('k' again to stop)")

                if stop_now:
                    break

                # 2. Voice trigger handling (works in BOTH Episode and STANDBY positioning!)
                if mic.enabled and mic.consume_trigger():
                    if sm.mode == ControlMode.SYNCING and sm.sync_ready:
                        enter_human_now(follower_q)
                    elif sm.mode == ControlMode.HUMAN:
                        return_to_auto_now(
                            follower_q,
                            msg="Voice -> AUTO [h=0]" if in_episode else "Voice -> STANDBY holding",
                        )

                # 3. Control step
                if not in_episode:
                    standby_cmd = None       # what the follower is sent this tick (None = nothing: it holds its last goal)
                    if sm.mode == ControlMode.SYNCING:
                        leader_wp, became_ready = sm.step_sync(leader_q, now=t_start)
                        rig.send_leader(leader_wp, leader_q)
                        if became_ready and mic.enabled:
                            mic.arm(debounce_s=0.35)
                            log_event("SYNCED! Grab leader -> say 'GO' (or SPACE)")
                        standby_cmd = rig.send_follower(sm.hold_follower_q, follower_q)
                    elif sm.mode == ControlMode.HUMAN:
                        cmd_q = rig.send_follower(leader_q, follower_q)
                        executor.record_commanded(cmd_q)
                        standby_cmd = cmd_q
                    elif going_home_ramp is not None:
                        elapsed = t_start - going_home_t0
                        wp = going_home_ramp.waypoint(elapsed)
                        cmd_q = rig.send_follower(wp, follower_q)
                        executor.record_commanded(cmd_q)
                        standby_cmd = cmd_q
                        if going_home_ramp.is_ramp_done(elapsed):
                            going_home_ramp = None
                            if try_ended is None:
                                log_event("At Home pose — reset object and press 'n' (or Enter)")
                    # Outside an episode nothing is recorded, so every tick's telemetry goes to the standby log.
                    manual = sm.mode == ControlMode.HUMAN
                    if True:    # read on every tick, logged or not: this read is also what feeds the rig's stall watch
                        loads_pct, currents_ma = rig.read_follower_effort()
                        if standby_log is not None:
                            what = ("SYNCING" if sm.mode == ControlMode.SYNCING else "MANUAL" if manual
                                    else "HOLDING" if standby_cmd is None else "GLIDING_HOME")
                        if standby_cmd is None:
                            standby_cmd = executor.last_cmd
                        if standby_log is not None:
                            standby_log.write(t_start - session_t0, what, follower_q, standby_cmd, leader_q, loads_pct, currents_ma,
                                              getattr(rig, "follower_temp_c", None), getattr(rig, "follower_fault", None))
                        if push_win is not None and manual:
                            push_win.publish(follower_q, standby_cmd, loads_pct, currents_ma)
                else:
                    if sm.mode == ControlMode.SYNCING:
                        leader_wp, became_ready = sm.step_sync(leader_q, now=t_start)
                        rig.send_leader(leader_wp, leader_q)
                        if became_ready and mic.enabled:
                            mic.arm(debounce_s=0.35)
                            log_event("SYNCED! Grab leader -> say 'GO' (or SPACE)")
                        cmd_q = rig.send_follower(sm.hold_follower_q, follower_q)
                        executor.record_commanded(cmd_q)
                        h_flag = 0
                    elif sm.mode == ControlMode.HUMAN:
                        cmd_q = rig.send_follower(leader_q, follower_q)
                        executor.record_commanded(cmd_q)
                        h_flag = 1
                    else:
                        if trainer.stats_locked and not human_start:
                            # 1. Always write this tick's motor command FIRST (zero inference latency):
                            #    on bootstrap (0 remaining), hold `executor.last_cmd` (preserves gravity-comp
                            #    Goal_Position -> 0.0 deg handback jolt!) while prefetching [slot 1..4].
                            if executor.steps_remaining() == 0:
                                raw_target = executor.last_cmd if executor.last_cmd is not None else follower_q
                            else:
                                raw_target = executor.next_target()
                            # The network's target for this tick, limited to max_step from where the arm is. The next
                            # plan starts from it, as before.
                            target_q = relative_clamp(raw_target, follower_q, max_step=cfg.max_step_deg)
                            # Goal time (the paper's --goal-time): the arm is sent only part of the way from what it
                            # was last sent to the target, so with 2 it is always about halfway to the newest target.
                            if eased_q is None:
                                eased_q = executor.last_cmd if executor.last_cmd is not None else follower_q
                            eased_q = target_q if cfg.goal_time == 1.0 else eased_q + (target_q - eased_q) / cfg.goal_time
                            cmd_q = rig.send_follower(eased_q, follower_q)
                            network_drove = True
                            executor.record_commanded(target_q)

                            # 2. 1-tick early prefetch (Stanford Appendix A.1):
                            #    - 1 step left -> pre-pause trainer 50 ms ahead so Metal drains cleanly.
                            #    - 0 steps left -> we just sent tick t's command; hide ~10 ms inference
                            #      inside tick t's remaining ~47 ms, skip slot 0 (tick t), and load
                            #      raw [slot 1..4] anchored at cmd_q for ticks t+1..t+4!
                            if executor.steps_remaining() == 1:
                                trainer.request_pause()
                            elif executor.steps_remaining() == 0:
                                chunks_856, inf_ms, lag_ms = trainer.query_policy(pair_u8, follower_q)
                                infer_latencies_ms.append(inf_ms)
                                policy_lags_ms.append(lag_ms)
                                executor.select_and_load(chunks_856, anchor=target_q)
                                # Log the raw plan against this tick's row (the tick is appended below).
                                rec.add_plan(chunks_856, executor.last_choice)
                        else:
                            # Holding still safely while waiting for initial N=2 demos
                            hold_q = executor.last_cmd if executor.last_cmd is not None else follower_q
                            cmd_q = rig.send_follower(hold_q, follower_q)
                            executor.record_commanded(cmd_q)
                        h_flag = 0

                    step_jump = float(np.max(np.abs(cmd_q - follower_q)))
                    if step_jump > max_step_seen:
                        max_step_seen = step_jump

                    # Passive STS3215 effort telemetry (Present_Load % + Present_Current mA, ~1 ms)
                    loads_pct, currents_ma = rig.read_follower_effort()
                    if push_win is not None:
                        push_win.publish(follower_q, cmd_q, loads_pct, currents_ma)

                    rec.add(pair_u8, follower_q, cmd_q, h_flag, t_start, loads_pct, currents_ma,
                            keep=int(keeping and h_flag == 0 and sm.mode == ControlMode.AUTO),
                            target=target_q if network_drove else None,
                            third=third_cam.latest().rgb if third_cam is not None else None)
                    if eval_plan is not None and len(rec) >= limit_ticks:
                        end_try("time_limit", None, follower_q, t_start)

                # Evaluation: once the arm is home (or its glide was interrupted), wait half a second for a
                # fresh picture, have the table judged on the background thread, and record the verdict.
                if try_ended is not None and not in_episode and going_home_ramp is None:
                    if not try_ended["sent"]:
                        try_ended["settle_ticks"] -= 1
                        if try_ended["settle_ticks"] <= 0:
                            judge_worker.end(try_ended["episode_id"], cams.front.latest().raw_bgr)
                            try_ended["sent"] = True
                    else:
                        for judged_id, verdict in judge_worker.poll():
                            if try_ended is not None and judged_id == try_ended["episode_id"]:
                                record_try(verdict)

                t_work_ms = (time.perf_counter() - t_start) * 1000.0
                loop_work_ms.append(t_work_ms)
                tick_idx += 1

                # 4. Publish exact 140x140 network crops + 2-line HUD to Full-Screen Camera Window (~0.003 ms)
                loss_s = f"{trainer.loss_ema:.3f}" if trainer.loss_ema is not None else "n/a"
                inf_s = f"{infer_latencies_ms[-1]:.1f}ms" if infer_latencies_ms else "n/a"
                mic_s = f"{mic.last_rms:.3f}/{mic.threshold:.3f}" if mic.enabled else "off"
                if train_start_ts is None and trainer.stats_locked:
                    train_start_ts = t_start
                t_sess = t_start - first_episode_ts if first_episode_ts is not None else 0.0
                t_train = t_start - train_start_ts if train_start_ts is not None else 0.0
                telemetry = (
                    f"{int(t_sess // 60):02d}:{int(t_sess % 60):02d} session | {int(t_train // 60):02d}:{int(t_train % 60):02d} training | "
                    f"TRAIN: {trainer.grad_steps} ({trainer.grad_steps_per_sec:.0f}/s) loss={loss_s} v={trainer.weights_version} "
                    f"| D_H={buffer.size} (y1={buffer.success_episodes}) | MIC={mic_s} | dt={t_work_ms:.1f}ms inf={inf_s}"
                )

                if viewer is not None:
                    if not in_episode:
                        if sm.mode == ControlMode.SYNCING:
                            v_mode = MODE_SYNCED if sm.sync_ready else MODE_SYNCING
                            v_banner = (
                                "STANDBY SYNCED! Grab leader -> say 'GO' (or SPACE) to position"
                                if sm.sync_ready
                                else "STANDBY SYNCING leader to follower..."
                            )
                        elif sm.mode == ControlMode.HUMAN:
                            v_mode = MODE_HUMAN
                            v_banner = "STANDBY MANUAL MOVE (not recording) | 'h'=save Home  'DONE'/SPACE=hold"
                        else:
                            v_mode = MODE_STANDBY
                            v_banner = f"STANDBY (after Ep {episode_id}) | 'n'=start Ep {episode_id + 1}  'g'=Home  'h'=set Home  SPACE=move"
                    elif sm.mode == ControlMode.SYNCING:
                        v_mode = MODE_SYNCED if sm.sync_ready else MODE_SYNCING
                        v_banner = (
                            f"Ep {episode_id} SYNCED! Grab leader -> say 'GO' (or SPACE)"
                            if sm.sync_ready
                            else f"Ep {episode_id} SYNCING leader to follower..."
                        )
                    elif sm.mode == ControlMode.HUMAN:
                        v_mode = MODE_HUMAN
                        v_banner = f"Ep {episode_id} HUMAN [h=1] RECORDING (t={len(rec)}) | 'w'=SUCCESS  'f'=FAIL  'DONE'=AUTO"
                    else:
                        v_mode = MODE_AUTO
                        if eval_plan is not None:
                            left_s = -(-(limit_ticks - len(rec)) // int(cfg.hz))  # whole seconds left in this try, rounded up
                            v_banner = f"{left_s:2d} s LEFT | EVALUATION {eval_plan.progress()} | SPACE=STOP  'w'/'f'=your verdict"
                        elif human_start:
                            v_banner = f"Ep {episode_id} HOLDING [you start] | SPACE=steer  'w'=SUCCESS  'f'=FAIL"
                        elif trainer.stats_locked:
                            v_banner = f"Ep {episode_id} AUTO [LIVE POLICY] (t={len(rec)}) | SPACE=takeover  'w'=SUCCESS  'f'=FAIL"
                            if approved:
                                v_banner = (f"Ep {episode_id} KEEPING the network's driving ({sum(rec.keep)} ticks) | 'k'=stop  SPACE=takeover  'w'  'f'"
                                            if keeping else v_banner + "  'k'=KEEP")
                        else:
                            v_banner = f"Ep {episode_id} AUTO [HOLD demo {buffer.success_episodes}/{cfg.lock_after_episodes}] | SPACE=steer  'w'=SUCCESS"
                    held = getattr(rig, "wrist_held_deg", 0.0)
                    if held > 0.5:   # the follower's wrist is not where it was asked to be: say why
                        v_banner = f"WRIST GUARD (-{held:.0f} deg) | {v_banner}"
                    if third_cam is not None:
                        viewer.publish(pair_u8, v_mode, v_banner, telemetry, third=third_cam.latest().rgb)
                    else:
                        viewer.publish(pair_u8, v_mode, v_banner, telemetry)
                if guide_win is not None and not in_episode:
                    guide_win.show(cams.front.latest().raw_bgr, shown_plan.number)
                if in_review is not None:
                    reviewed = review_win.poll()
                    if reviewed is not None and reviewed["id"] == in_review[0].episode_id:
                        close_review(reviewed)

                # Periodic 5s heartbeat in Terminal ONLY while actively training (never spams!)
                if trainer.stats_locked and eval_plan is None and (t_start - last_train_log_ts) >= 5.0:
                    last_train_log_ts = t_start
                    log_event(telemetry)

                # 5. Fixed-rate 20 Hz sleep
                next_tick += dt_target
                sleep_s = next_tick - time.perf_counter()
                if sleep_s > 0:
                    time.sleep(sleep_s)
                else:
                    next_tick = time.perf_counter()

    except KeyboardInterrupt:
        if in_episode:
            commit_episode(outcome_y=0)
    except StallShutdown:                  # a stall or a servo fault switched the arm off: keep what led up to it
        if in_episode:
            commit_episode(outcome_y=0)
        raise
    finally:
        mic.stop()
        for saver in snapshot_threads:
            saver.join(timeout=10.0)
        trainer.stop()
        trainer.save_checkpoint(session_dir)
        if in_review is not None:          # the session ended mid-review (Ctrl-C or an error): the episode is still saved
            archiver.submit(in_review[0])
        archiver.close()
        table_log.close()
        if judge_worker is not None:
            judge_worker.close()
        if review_win is not None:
            review_win.close()
        if guide_win is not None:
            guide_win.close()
        if push_win is not None:
            push_win.close()
        if standby_log is not None:
            standby_log.close()
        if viewer is not None:
            viewer.close()
        if third_cam is not None:
            third_cam.close()
        cams.close()
        arm_state = rig.shutdown()
        print(f"\nShutdown complete: leader=torque-off, follower={arm_state}")

    summary = session_summary(
        session_dir=session_dir, cfg=cfg, trainer=trainer, buffer=buffer, archiver=archiver,
        mic_calibration=mic_cal_stats, loop_work_ms=loop_work_ms, infer_latencies_ms=infer_latencies_ms,
        policy_lags_ms=policy_lags_ms, cam_ages_ms=cam_ages_ms, max_step_seen=max_step_seen,
        arm_state=arm_state, episodes=episodes_meta,
    )
    summary["baseline"] = baseline
    summary["home_q"] = [round(float(v), 2) for v in home_q]   # the pose 'g' glides to; an evaluation of this session loads it
    summary["home_from"] = str(home_source) if loaded_home is not None else None
    t_end = time.perf_counter()
    summary["clock"] = {
        "session_s": round(t_end - first_episode_ts, 1) if first_episode_ts is not None else None,
        "training_s": round(t_end - train_start_ts, 1) if train_start_ts is not None else None,
        "demos_s": round(train_start_ts - first_episode_ts, 1) if first_episode_ts is not None and train_start_ts is not None else None,
    }
    results = {"episodes": len(episodes_meta), "successes": sum(e["outcome_y"] for e in episodes_meta), "grad_steps": trainer.grad_steps}
    if eval_plan is not None:
        summary["evaluation"] = {"of_session": str(cfg.eval_from), "tries_planned": len(eval_plan.order), **summarize(read_tries(session_dir))}
        results = {"evaluation_of": evaluated_name(cfg.eval_from), **summary["evaluation"]["all"]}
    out_path = session_dir / "session_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    finish_manifest(session_dir, **results)
    print("\n=== LIVE IMITATION SESSION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved checkpoint & summary to {session_dir}")
    return summary
