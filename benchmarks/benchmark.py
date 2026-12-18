"""Time the replay-only SO-101 diffusion policy on Apple Metal. This script has no motor I/O."""
import argparse
import csv
import json
import platform
import re
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch

from policy import Policy


def observations(root, n):
    """Decode matched 30 Hz frame pairs up front, retaining every sixth frame for 5 Hz inference."""
    stem = "chunk-000/file-000"
    table = pq.read_table(root / "data" / (stem + ".parquet"))
    rows = np.arange(n) * 6
    if n < 1 or rows[-1] >= len(table):
        raise ValueError("Requested count outside the first video shard")
    np.testing.assert_array_equal(table["index"].to_numpy(), np.arange(len(table)))
    episodes = table["episode_index"].to_numpy()
    info = json.loads((root / "meta/info.json").read_text())
    assert info["fps"] == 30 and set(episodes[episodes < 10]) == set(range(10))
    for record in pq.read_table(root / "meta/episodes").to_pylist():
        if record["dataset_from_index"] > rows[-1]:
            continue
        for view in ("front", "wrist"):
            key = "videos/observation.images." + view
            assert record[key + "/file_index"] == record[key + "/chunk_index"] == 0
            assert round(record[key + "/from_timestamp"] * 30) == record["dataset_from_index"]
    states = np.stack(table["observation.state"].to_numpy())
    actions = np.stack(table["action"].to_numpy())
    frames = np.empty((n, 2, 480, 640, 3), dtype=np.uint8)
    for camera, view in enumerate(("front", "wrist")):
        path = root / "videos" / ("observation.images." + view) / (stem + ".mp4")
        capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        try:
            assert capture.isOpened() and int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == len(table)
            assert abs(capture.get(cv2.CAP_PROP_FPS) - 30) < .01
            for index in range(rows[-1] + 1):
                if not capture.grab():
                    raise RuntimeError(f"Missing {view} frame {index}")
                if index % 6 == 0:
                    ok, frame = capture.retrieve()
                    if not ok:
                        raise RuntimeError(f"Undecodable {view} frame {index}")
                    frames[index // 6, camera] = frame
        finally:
            capture.release()
    prev = np.where(table["frame_index"].to_numpy()[rows] > 0, rows - 1, rows)
    velocity = (actions[rows] - actions[prev]) * 30
    model = Policy(states[episodes < 10], actions[episodes < 10]).eval()
    return model, frames, states[rows], actions[rows], velocity, episodes[rows]


def crop(bgr, baseline=False):
    # Centered square for this timing test. Match the upstream 512 -> 128 integer pooling.
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb[:, 80:560], (512, 512), interpolation=cv2.INTER_AREA)
    if not baseline:
        # Sum exact, disjoint 4x4 blocks via corner differences. 512² * 255 fits int32.
        a = cv2.integral(resized, sdepth=cv2.CV_32S)[::4, ::4]
        sums = a[1:, 1:] - a[1:, :-1] - a[:-1, 1:] + a[:-1, :-1]
        return (sums // 16).astype(np.uint8)
    sums = resized.reshape(128, 4, 512 * 3).sum(1, dtype=np.uint16)
    sums = sums.reshape(128, 128, 4, 3).sum(2, dtype=np.uint16)
    return (sums // 16).astype(np.uint8)


times = np.arange(1, 5, dtype=float)
basis = np.column_stack((times, times**2))
projection = basis @ np.linalg.pinv(basis)


def select(chunks, anchor, velocity, low, high):
    """Use the four targets after the prefetched tick. All bounds here are replay proxies."""
    candidates = anchor + projection @ (chunks[:, 1:] - anchor)
    # Evaluate every candidate. These sample-based scales have no physical control authority.
    bounded = np.clip(candidates, low, high)
    step = (high - low) * .1
    previous = anchor
    for i in range(4):
        bounded[:, i] = np.clip(bounded[:, i], previous - step, previous + step)
        previous = bounded[:, i]
    speeds = np.diff(bounded, axis=1, prepend=np.broadcast_to(anchor, (8, 1, 6))) * 20
    accels = np.diff(speeds, axis=1, prepend=np.broadcast_to(velocity, (8, 1, 6))) * 20
    scores = np.max(np.abs(accels) / (step * 400), axis=(1, 2))
    inside = ((candidates >= low) & (candidates <= high)).all(axis=(1, 2))
    eligible = np.flatnonzero(inside & (scores <= 1))
    best = eligible[0] if eligible.size else scores.argmin()
    return bounded[best].astype(np.float32)


def monitor(stop, samples):
    """System-wide GPU snapshots. Other applications may contribute."""
    while not stop.wait(1):
        result = subprocess.run(["ioreg", "-r", "-c", "AGXAccelerator", "-d", "1"],
                                capture_output=True, text=True, check=False)
        match = re.search(r'"Device Utilization %"\s*=\s*(\d+)', result.stdout)
        if match:
            samples.append(int(match[1]))


def stats(values):
    return dict(zip(("min", "median", "p95", "p99", "max"),
                    np.round(np.percentile(values, [0, 50, 95, 99, 100]), 3).tolist()))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path)
    parser.add_argument("--burst", type=int, default=2000)
    parser.add_argument("--paced", type=int, default=500)
    parser.add_argument("--baseline", action="store_true",
                        help="Use NumPy pooling and one long sleep between requests")
    parser.add_argument("--out", type=Path, default=Path("rerun"))
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is required")
    if args.data is None:
        args.data, = (Path.home() / ".cache/huggingface/lerobot").glob("*/tolrad-spread-v1")
    torch.manual_seed(101)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    print("Loading recorded camera pairs and matching joints...", flush=True)
    model, frames, states, actions, velocities, episodes = observations(args.data, args.burst + args.paced)
    low, high = actions.min(0), actions.max(0)
    assert np.all(high > low)
    print("Loaded", len(frames), "pairs from", len(np.unique(episodes)), "episodes", flush=True)
    if not args.baseline:
        for pair in frames[:200]:
            for view in pair:
                np.testing.assert_array_equal(crop(view), crop(view, baseline=True))

    def prepare(index):
        pair = np.concatenate([crop(view, args.baseline) for view in frames[index]], axis=-1)
        return torch.from_numpy(pair[None]), torch.from_numpy(states[index:index + 1])

    # Cross-check a fixed noise tensor before benchmarking stochastic predictions.
    image, joints = prepare(0)
    noise = torch.randn(10, 8, 30)
    reference = model(image, joints, noise)
    model.to(device="mps", memory_format=torch.channels_last)
    actual = model(image.to("mps"), joints.to("mps"), noise.to("mps")).cpu()
    assert actual.shape == (8, 5, 6)
    torch.testing.assert_close(actual, reference, atol=.005, rtol=.0001)
    report = dict(dataset=args.data.name, samples=len(frames), episodes=len(np.unique(episodes)),
                  baseline=args.baseline,
                  seed=101, warmup=50, torch=torch.__version__, macos=platform.mac_ver()[0],
                  chip=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
                  parameters=sum(p.numel() for p in model.parameters()), dtype="float32", device="mps",
                  cpu_mps_max_diff=float((reference - actual).abs().max()))

    def predict(index):
        start = time.perf_counter()
        image, joints = prepare(index)
        ready = time.perf_counter()
        noise = torch.randn(10, 8, 30, device="mps")
        chunks = model(image.to("mps"), joints.to("mps"), noise).cpu().numpy()
        # Copy to CPU above is blocking. Explicitly drain queued GPU work before timing the filter.
        torch.mps.synchronize()
        returned = time.perf_counter()
        targets = select(chunks, actions[index], velocities[index], low, high)
        if targets.shape != (4, 6) or not np.isfinite(chunks).all() or not np.isfinite(targets).all():
            raise RuntimeError("Invalid inference output")
        end = time.perf_counter()
        return ((ready - start) * 1000, (returned - ready) * 1000, (end - returned) * 1000, (end - start) * 1000)

    for index in range(50):
        predict(index % len(frames))
    args.out.mkdir(exist_ok=True, parents=True)
    print("Warm-up and CPU check complete", report, flush=True)
    with (args.out / "timings.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["mode", "frame", "episode", "prep_ms", "inference_ms", "filter_ms", "total_ms", "late_start_ms"])
        for name, offset, count, period in (("burst", 0, args.burst, 0.), ("paced", args.burst, args.paced, .2)):
            if not count:
                continue
            timings, gpu = [], []
            stop = threading.Event()
            monitor_thread = threading.Thread(target=monitor, args=(stop, gpu), daemon=True)
            monitor_thread.start()
            began = time.perf_counter()
            for j in range(count):
                index = offset + j
                due = began + j * period
                if period:
                    # Limit timer coalescing on the long sleep, then sleep the remaining few ms.
                    if not args.baseline:
                        remaining = due - time.perf_counter()
                        if remaining > .01:
                            time.sleep(remaining - .01)
                    time.sleep(max(0., due - time.perf_counter()))
                lateness = (time.perf_counter() - due) * 1000 if period else 0.
                timing = predict(index)
                writer.writerow([name, index * 6, episodes[index], *timing, lateness])
                timings.append((*timing, lateness))
                if (j + 1) % 100 == 0:
                    file.flush()
                    print(name, j + 1, "requests", flush=True)
            elapsed = time.perf_counter() - began
            stop.set()
            monitor_thread.join()
            prep, inference, post, total, late = np.array(timings).T
            report[name] = dict(count=count, elapsed_s=round(elapsed, 3), total_ms=stats(total),
                                prep_ms=stats(prep), inference_ms=stats(inference), filter_ms=stats(post),
                                misses_50ms=int(np.sum(total >= 50)), scheduled_ms=stats(total + late),
                                scheduled_misses_50ms=int(np.sum(total + late >= 50)),
                                gpu_system_percent=stats(gpu) if gpu else None, gpu_samples=len(gpu),
                                mps_allocated_MiB=round(torch.mps.current_allocated_memory() / 2**20, 1),
                                mps_driver_MiB=round(torch.mps.driver_allocated_memory() / 2**20, 1))
            print(name, report[name], flush=True)
            (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
