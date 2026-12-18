"""Gate 1 Verification + 1-Variable Latency Isolation (Suspects A, B, C).

Default mode: Runs real dual USB cameras + FastDINOv2Small (fused SDPA pretrained weights)
at paced 5 Hz and logs timing + crop preview.

`--isolate`: Proves mathematical parity vs torch.hub AND isolates Suspect A (hub vs SDPA),
Suspect B (burst vs paced 5 Hz GPU idle downclock), and Suspect C (live camera threads vs static).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch

from live_imitation.cameras import DualCameraRig, discover_macos_cameras
from live_imitation.model import FrozenDINOv2Small, LivePolicy


def pct_stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    p = np.percentile(arr, [0, 50, 95, 99, 100])
    return {k: round(float(v), 2) for k, v in zip(("min", "median", "p95", "p99", "max"), p)}


def save_crop_preview(rig: DualCameraRig, out_path: Path) -> None:
    f = rig.front.latest()
    w = rig.wrist.latest()
    assert f is not None and w is not None
    rows = []
    for label, pkt in (("FRONT", f), ("WRIST", w)):
        raw = pkt.raw_bgr.copy()
        h, ww = raw.shape[:2]
        x0 = (ww - h) // 2
        cv2.rectangle(raw, (x0, 0), (x0 + h - 1, h - 1), (0, 255, 0), 3)
        cv2.putText(raw, f"{label} raw 640x480 (green = 1.1A crop)", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        crop_vis = cv2.resize(cv2.cvtColor(pkt.rgb, cv2.COLOR_RGB2BGR), (480, 480),
                              interpolation=cv2.INTER_NEAREST)
        cv2.putText(crop_vis, f"{label} 140x140 -> DINOv2", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        rows.append(np.hstack((raw, crop_vis)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack(rows))


def time_queries(
    encoder: FrozenDINOv2Small,
    policy: LivePolicy,
    device: torch.device,
    n: int,
    paced_hz: float | None,
    rig: DualCameraRig | None = None,
) -> tuple[list[float], list[float], list[float]]:
    joints_t = torch.zeros((1, 6), device=device, dtype=torch.float32)
    static_pair = np.random.randint(0, 256, size=(2, 140, 140, 3), dtype=np.uint8)

    for _ in range(15):
        pair = rig.get_pair()[0] if rig is not None else static_pair
        imgs = torch.from_numpy(pair).to(device)
        patches = encoder.encode_views(imgs).unsqueeze(0)
        _ = policy.predict_chunks(patches, joints_t).cpu()
    torch.mps.synchronize()

    inf_ms, age_ms, skew_ms = [], [], []
    tick = (1.0 / paced_hz) if paced_hz else 0.0
    next_t = time.monotonic() + tick
    for _ in range(n):
        if paced_hz:
            rem = next_t - time.monotonic()
            if rem > 0.004:
                time.sleep(rem - 0.003)
            while time.monotonic() < next_t:
                pass
        q0 = time.monotonic()
        if rig is not None:
            pair, meta = rig.get_pair()
            age_ms.append(meta["max_age_ms"])
            skew_ms.append(meta["skew_ms"])
        else:
            pair = static_pair
        imgs = torch.from_numpy(pair).to(device)
        patches = encoder.encode_views(imgs).unsqueeze(0)
        chunks = policy.predict_chunks(patches, joints_t).cpu().numpy()
        assert np.isfinite(chunks).all()
        inf_ms.append((time.monotonic() - q0) * 1000.0)
        next_t += tick
    return inf_ms, age_ms, skew_ms


def run_isolation(device: torch.device, rig: DualCameraRig | None) -> dict:
    policy = LivePolicy(grid_size=10).to(device).eval()
    dummy_q = np.random.uniform(-45.0, 45.0, size=(200, 6)).astype(np.float32)
    policy.lock_normalization(dummy_q, dummy_q)

    fast_enc = FrozenDINOv2Small(img_size=140, pretrained=True, use_hub=False).to(device)
    hub_enc = FrozenDINOv2Small(img_size=140, pretrained=True, use_hub=True).to(device)

    # 1. Exact numerical parity check on identical uint8 images
    test_img = torch.randint(0, 256, (2, 140, 140, 3), dtype=torch.uint8, device=device)
    p_fast = fast_enc.encode_views(test_img).cpu()
    p_hub = hub_enc.encode_views(test_img).cpu()
    max_diff = float((p_fast - p_hub).abs().max().item())
    cos_sim = float(torch.nn.functional.cosine_similarity(p_fast.flatten(), p_hub.flatten(), dim=0).item())
    print(f"Parity check (FastSDPA vs torch.hub): max_abs_diff={max_diff:.2e}, cos_sim={cos_sim:.6f}")

    results = {"parity": {"max_abs_diff": round(max_diff, 6), "cosine_sim": round(cos_sim, 6)}}
    cases = [
        ("hub_burst_nocam", hub_enc, None, None, 60),
        ("hub_paced5hz_nocam", hub_enc, 5.0, None, 40),
        ("sdpa_burst_nocam", fast_enc, None, None, 60),
        ("sdpa_paced5hz_nocam", fast_enc, 5.0, None, 40),
    ]
    if rig is not None:
        cases.append(("sdpa_paced5hz_livecam", fast_enc, 5.0, rig, 40))

    for label, enc, hz, r, count in cases:
        inf, _, _ = time_queries(enc, policy, device, count, hz, r)
        s = pct_stats(inf)
        misses = int(sum(x >= 50.0 for x in inf))
        results[label] = {**s, "misses_ge_50ms": misses}
        print(f"  {label:24s} -> min={s['min']:5.2f}  med={s['median']:5.2f}  p95={s['p95']:5.2f}  max={s['max']:5.2f}  misses={misses}/{count}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--front-index", type=int, default=None)
    parser.add_argument("--wrist-index", type=int, default=None)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--isolate", action="store_true", help="Run 1-variable isolation across Suspects A, B, C")
    parser.add_argument("--no-cam", action="store_true", help="Skip opening live cameras (for --isolate)")
    parser.add_argument("--out", type=Path, default=Path("results/gate1"))
    args = parser.parse_args()

    device = torch.device("mps")
    rig = None
    names, auto_front, auto_wrist = discover_macos_cameras()
    if not args.no_cam:
        front_idx = args.front_index if args.front_index is not None else auto_front
        wrist_idx = args.wrist_index if args.wrist_index is not None else auto_wrist
        if front_idx is None or wrist_idx is None:
            raise SystemExit(f"Could not find both cameras (front={front_idx}, wrist={wrist_idx}).")
        print(f"Opening front={front_idx} ({names[front_idx]}), wrist={wrist_idx} ({names[wrist_idx]})...")
        rig = DualCameraRig(front_idx, wrist_idx, size=140)
        rig.start()
        time.sleep(0.4)

    try:
        if args.isolate:
            iso = run_isolation(device, rig)
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / "isolation.json").write_text(json.dumps(iso, indent=2))
            return

        assert rig is not None
        save_crop_preview(rig, args.out / "gate1_crops.png")
        encoder = FrozenDINOv2Small(img_size=140, pretrained=True, use_hub=False).to(device)
        policy = LivePolicy(grid_size=10).to(device).eval()
        dummy_q = np.random.uniform(-45.0, 45.0, size=(200, 6)).astype(np.float32)
        policy.lock_normalization(dummy_q, dummy_q)

        inf_ms, age_ms, skew_ms = time_queries(encoder, policy, device, args.queries, 5.0, rig)
        summary = {
            "encoder": "FastDINOv2Small (fused SDPA + pre-interpolated pos_embed)",
            "queries": args.queries,
            "inference_ms": pct_stats(inf_ms),
            "misses_ge_50ms": int(sum(x >= 50.0 for x in inf_ms)),
            "camera_max_age_ms": pct_stats(age_ms),
            "camera_skew_ms": pct_stats(skew_ms),
            "torn_frames": {"front": rig.front.torn_count, "wrist": rig.wrist.torn_count},
            "frozen_events": {"front": rig.front.frozen_events, "wrist": rig.wrist.frozen_events},
        }
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
        print("\n=== GATE 1 SUMMARY (Fused SDPA) ===")
        print(json.dumps(summary, indent=2))
    finally:
        if rig is not None:
            rig.close()


if __name__ == "__main__":
    main()
