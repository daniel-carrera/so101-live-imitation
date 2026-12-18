# Live Imitation on SO-101: Local + Cloud Architecture Brainstorm

> **Status:** Working brainstorm notes (not set in stone). Based on initial dissection of [live_imitation.pdf](https://aneeshers.github.io/live-imitation/assets/live_imitation.pdf) and local M4 Max benchmarks in [results/optimized/summary.json](../results/optimized/summary.json).

## 1. Core Paper Principles (What We Keep vs. Defer)

- **Optimize wall-clock time from power-on, not just sample efficiency:** Skip offline demo collection, offline pretraining, and reward classifiers. Start from random weights and empty replay buffer.
- **Imitation core:** Train only on human-controlled steps (`h_t = 1`) from successful episodes (`y = 1`), masking action chunks at intervention boundaries. Autonomous steps and failed episodes are not imitated (only retained if RL is added later).
- **Minimize policy lag:** Continuously update and deploy fresh weights so each new human intervention corrects a policy that has already absorbed earlier corrections (beating 4-minute batch-online rounds at matched sample counts).
- **Defer RL for Phase 1:** Pure live imitation solved 7/9 bimanual tasks in the paper (88% to 100%). Deferring IDQL and Residual RL removes the separate critic vision encoder, 10-critic ensemble, and high critic-throughput requirement while keeping the first experiment simple.

## 2. Local Node: Mac M4 Max (Control, Inference, Preprocessing)

### Current Measured Replay Performance (`policy.py`, 32.3M params, `float32`, MPS)
- **Paced (5 Hz, 50 ms budget):** 28.4 ms median, **47.8 ms p99**, 51.5 ms max (1/500 misses) -> only **2.2 ms p99 headroom** before adding live USB camera capture and Feetech motor I/O.
- **Burst (back-to-back):** 14.8 ms median, 24.4 ms p99.
- **Why paced is ~2x slower than burst:** macOS downclocks CPU/GPU during the ~170 ms idle gaps between 5 Hz requests (`prep_ms` rises from 2.3 ms to 7.8 ms; `inference_ms` rises from 12.4 ms to 19.8 ms).

### Candidate Headroom Improvements
1. **Inference precision (`fp32` -> `fp16`):** Halves parameter memory traffic (129 MB -> 65 MB), speeds up the memory-bound 10-step denoiser on Apple Silicon, and halves cloud weight download size.
2. **Move image preprocessing to GPU:** CPU OpenCV crop/resize/pool currently takes 7.8 ms median in paced mode (~28% of latency).
3. **Runtime alternatives:** Explore MLX or CoreML if PyTorch MPS launch overhead remains tight.
4. **Wider prefetch window (fallback):** Predicting `H = 6` and requesting 2 ticks early (skipping 2 actions instead of 1) doubles the inference deadline from 50 ms to 100 ms at the cost of +50 ms older observations.
5. **Zero-stall weight swaps:** Load downloaded weights into a shadow model on a background thread and swap references atomically between chunks.

## 3. Cloud Node: Single Rented GPU (Training Only)

- **Why training needs a cloud GPU:** Per Appendix B.1 of the paper, **~99% of imitation training time is the ResNet-34 vision encoder** (81 ms vs. <1 ms for the diffusion denoiser MLP per microbatch). Training locally on M4 Max MPS would be ~10x to 20x slower than Stanford's 2x A40s and would contend directly with the 50 ms inference deadline.
- **Hardware verdict:**
  - **Use:** Single rented cloud **RTX 4090 / L40S / A100** (~$0.50 to $1.50/hr).
  - **Skip local Windows GTX 1070:** Pascal (`sm_61`, ~6.5 TFLOPS FP32, crippled FP16, no Tensor Cores, 8 GB VRAM) is slower than the M4 Max itself and adds CUDA compatibility friction.
- **Cloud optimizations worth doing (standard PyTorch only):**
  - `bf16`/`fp16` AMP, `torch.compile`, `channels_last`, and a **GPU-resident `uint8` replay buffer** (decode JPEGs once, run normalization and color jitter on GPU to avoid Python GIL sampling stalls).
- **Skip custom CUDA/CUTLASS kernels:** Stanford needed them because inference shared the training GPU and they targeted 115 ms lag on fixed A40s. With local M4 Max inference, the cloud GPU only trains, and network download time dominates lag anyway.

## 4. Network & Continuous Streaming Protocol (You Own Both Ends)

Run a lightweight custom Python service on the cloud VM connected to the Mac over a persistent **WebSocket or ZeroMQ** stream (via Tailscale or SSH tunnel).

- **Why WebSocket / ZeroMQ instead of WebRTC video:** WebRTC video is designed for lossy human calls (frame drops, variable bitrate, complex ICE/STUN setup). Training needs lossless, exact alignment of `(front_img, wrist_img, joint_state, h_t)` at every tick.

### Direction 1: Mac -> Cloud (Episode Upload)
- **Local preprocessing + compression is a huge win:** For a 15 s episode (300 steps at 20 Hz, 2 cameras):
  - Raw 640x480: ~553 MB
  - Local 128x128 raw `uint8`: ~29 MB
  - Local 128x128 + JPEG (q ≈ 90 to 95): **~3 to 4.5 MB** (~2.5 Mbps continuous stream)
- Streaming compressed steps continuously during the episode means frames are already on the cloud GPU when the episode ends; the final `y = 1` commit packet takes ~30 ms RTT (~0 ms upload wait).

### Direction 2: Cloud -> Mac (Weight Sync, the Primary Bottleneck)
- **Raw bandwidth sets the floor on policy lag:**
  - Full 32.3M-param model (`fp16` = **~65 MB**): ~1.1 s at 500 Mbps, ~2.6 s at 200 Mbps, ~5.2 s at 100 Mbps.
  - Pipelined continuous pull removes polling gaps: as soon as one snapshot finishes downloading and swaps in, the cloud starts streaming the newest checkpoint.
  - Expected end-to-end **policy lag: ~2 to 6 s** (compared to Stanford's 0.115 s local and 240 s batch-online).
- **Levers if we want <1 to 2 s lag:**
  - Swap ResNet-34 -> **ResNet-18** (and/or narrower denoiser for 6-DoF): cuts weights roughly in half (~30 MB `fp16`).
  - Quantize weights to **`int8`** over the wire (~32 MB for ResNet-34, ~15 MB for ResNet-18).
  - *(Weight diffs/deltas do not compress dense Adam updates much since all weights move slightly every step.)*

## 5. Open Questions for Experiment Design

1. **SO-101 intervention interface:** Stanford used kinesthetic gravity-comp teaching; SO-101 uses leader-follower teleop. How do we make takeover/handback smooth without position jumps, and how should recorded actions align with commanded vs. measured positions?
2. **Actual home WAN speed:** Measure real upload/download throughput to target cloud region to pin down exact weight-sync lag.
3. **Experimental hypothesis:** Does ~2 to 6 s cloud policy lag preserve most of the sample-efficiency and wall-clock advantage over batch-online retraining on an SO-101 task?
4. **Live-camera + motor timing test:** Re-run local M4 Max latency benchmarks with `fp16`, live USB cameras, and background weight swaps (motors disconnected first) before physical control.
