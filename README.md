# Live Imitation on the SO-101

Can an SO-101 learn faster from live leader-arm corrections than from corrections collected in batches?

## What Stanford found

The released system starts with 10 successful demonstrations. A diffusion policy then trains continuously on human-controlled movements from successful, completed attempts. Each new motion request uses the latest weights, even midway through an attempt.

- At matched action counts, live training reached 16/16 successful pours in 22 minutes. Alternating collection and retraining reached 12/16 in 44 minutes.
- On needle threading, freezing the imitation policy and learning small corrections with residual reinforcement learning reached 63% success after an hour. Continuing imitation reached 13%. Each result used 16 evaluation trials.

[Paper, Figures 4 and 8](https://aneeshers.github.io/live-imitation/assets/live_imitation.pdf) · [Code and training workflow](https://github.com/Aneeshers/live-imitation)

## Proposed setup

Start with one leader–follower pair and the cube study's placement and scoring tools. Register the light box again after remounting. The M4 Max would control the arm and run inference. Cloud GPUs would train on uploaded episodes and send updated weights back periodically. Measure how long corrections take to reach the Mac.

## First test — local inference

Replay recorded front and wrist images plus six follower joint values, with motors disconnected. Benchmark the adapted diffusion policy on the M4 Max (128 GB). Stanford used two A40s and a different arm configuration.

At 20 Hz, the robot executes four of five predicted targets per request. Requests are 200 ms apart, but the next request starts only **50 ms** before the current moves run out.

### M4 Max results — December 11, 2026

Local inference looks feasible for a live-camera trial. The optimized replay met 499 of 500 deadlines. Its 99th percentile left just 2.2 ms of margin. Measure camera frame age and timing during weight updates with motors disconnected before testing physical control.

| Run | Requests | Median | p99 | Worst | ≥50 ms |
|---|---:|---:|---:|---:|---:|
| [Baseline](results/summary.json), 5 Hz | 500 | 32.2 ms | 52.5 ms | 63.8 ms | 9 |
| [Optimized](results/optimized/summary.json), 5 Hz | 500 | 28.4 ms | 47.8 ms | 51.5 ms | 1 |
| Optimized, back-to-back | 2,000 | 14.8 ms | 24.4 ms | 29.4 ms | 0 |

Paced timing starts at each scheduled request and includes any delay before the process wakes. Both runs replayed the same 2,500 frame pairs from 25 episodes, with the last 500 pairs paced over about 100 seconds. The second run used integral images for 4 × 4 averaging and split the sleep before each request into two waits. Both versions gave identical pixels on 400 checked images. The two changes were tested together, once each for baseline and optimized settings.

During optimized paced replay, the model and synchronized transfer took a median 19.8 ms. PyTorch reported 135 MiB of active Metal allocations and 207 MiB allocated by the driver, excluding host replay buffers. Median GPU utilization was 47% system-wide. Random weights let us test latency only. Task success remains unmeasured.

### Reproduce the timing test

From this directory on the Mac, run the following command with the existing LeRobot environment.

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 ~/miniconda3/envs/lerobot/bin/python -B benchmark.py --out rerun
PYTORCH_ENABLE_MPS_FALLBACK=0 ~/miniconda3/envs/lerobot/bin/python -B benchmark.py --baseline --out rerun-baseline
```

The default input is the local LeRobot cache for `tolrad-spread-v1`. Use `--data PATH` for a different location. The benchmark decodes the front and wrist recordings before timing and pairs every sixth frame with its joint state. It uses the first ten episodes for normalization, with a fixed random seed for the untrained weights. It checks the same input and noise on CPU and Metal before 50 warm-up calls.

The timed path includes two centered crops from 640 × 480 to 128 × 128, normalization, the ResNet-34 encoder, ten DDIM steps for eight candidate sequences, a synchronized CPU readback, smoothing and selection. The filter uses observed action ranges as timing proxies. It has no motor interface. The test excludes camera capture, video decoding, cloud weight updates and robot communication.

The [PyTorch port](benchmarks/policy.py) follows Stanford’s [networks](https://github.com/Aneeshers/live-imitation/blob/80b95d418603a77c30ae52533fc42230d83374bb/learner/networks.py) and [sampler](https://github.com/Aneeshers/live-imitation/blob/80b95d418603a77c30ae52533fc42230d83374bb/learner/policy.py). The CPU check compares two executions of the port. Original JAX checkpoint compatibility remains untested.

[Stanford timing and hardware details](https://github.com/Aneeshers/live-imitation/blob/master/docs/TUTORIAL.md)
