#!/usr/bin/env python3
"""Start the learner. Runs on the rented GPU; also runs on this Mac's CPU as a stand-in for rehearsals.

    LI_CLOUD_TOKEN=... python scripts/cloud_learner.py                      # the paper's settings, on the GPU
    LI_CLOUD_TOKEN=... python scripts/cloud_learner.py --arch tiny --batch 32 --device cpu --capacity 2000   # rehearsal

It listens on 127.0.0.1 only: reach it through an SSH tunnel (scripts/cloud.sh tunnel).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from live_imitation.cloud.learner import CloudLearner, serve  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8299)
    ap.add_argument("--arch", default="resnet34", choices=["resnet34", "tiny", "paper34", "paper_tiny"])
    ap.add_argument("--batch", type=int, default=960, help="paper: 960")
    ap.add_argument("--lr", type=float, default=3e-4, help="paper: 3e-4")
    ap.add_argument("--lock-after", type=int, default=2, help="successful episodes before scaling is fixed and training starts (ours: 2; paper: 10)")
    ap.add_argument("--capacity", type=int, default=40000, help="frames kept (4.7 GB of GPU memory at 40000)")
    ap.add_argument("--device", default="auto", help="auto = cuda if present, else cpu (never the Mac's GPU)")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch's choice); rehearsals use 2")
    ap.add_argument("--full-precision", action="store_true", help="train without mixed precision (the paper's policy always does)")
    ap.add_argument("--out", type=Path, default=Path("cloud_runs") / time.strftime("%Y%m%d_%H%M%S"))
    args = ap.parse_args()

    token = os.environ.get("LI_CLOUD_TOKEN", "")
    if not token:
        sys.exit("Set LI_CLOUD_TOKEN first (scripts/cloud.sh does this from config/cloud.env).")
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    learner = CloudLearner(device, arch=args.arch, batch_size=args.batch, lr=args.lr, lock_after_episodes=args.lock_after,
                           capacity=args.capacity, out_dir=args.out, full_precision=args.full_precision)
    learner.start()
    server = serve(learner, token, port=args.port)
    name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Learner ready on 127.0.0.1:{args.port} | {args.arch}, batch {args.batch}, "
          f"{'mixed' if learner.amp else 'full'} precision, {name} | saving to {args.out}", flush=True)
    try:
        last = -1
        while server.socket.fileno() != -1 and learner._thread.is_alive():
            time.sleep(5.0)
            s = learner.state()
            if s["grad_steps"] != last:
                last = s["grad_steps"]
                loss = f"{s['loss_ema']:.3f}" if s["loss_ema"] is not None else "n/a"
                print(f"steps {s['grad_steps']} ({s['steps_per_sec']:.1f}/s, {s['steps_per_sec'] * args.batch:.0f} examples/s) "
                      f"loss {loss} | frames {s['frames']} from {s['success_episodes']} episodes", flush=True)
            if s["error"]:
                print(f"LEARNER ERROR: {s['error']}", flush=True)
                break
    except KeyboardInterrupt:
        pass
    finally:
        print(f"saved: {learner.save()}", flush=True)
        learner.stop()


if __name__ == "__main__":
    main()
