# Cloud baseline: checklist, design choices and what was tested

Branch `cloud-baseline`, its own worktree.
Nothing here is on `main`. No account exists yet and nothing has been rented. Why RunPod and this machine:
[cloud_baseline_plan.md](cloud_baseline_plan.md).

All commands below are run from the worktree folder, in the Mac's terminal.

## Checklist: from sign-up to the first training step

Times are my estimates unless a source is given. RunPod's own pages state no start-up times.

| # | Step | Time | Cost |
|---|---|---|---|
| 1 | **Account.** Open `https://www.console.runpod.io/signup`, sign up, verify the email. Two-factor sign-in is offered and recommended. | 5 min | free |
| 2 | **Funds.** Billing page (`https://www.console.runpod.io/user/billing`): add $25 by card. Leave "auto-pay" off. A pod needs at least one hour of credit to start. Credit is not refundable. | 3 min | $25, spent only as used |
| 3 | **Low-balance warning (optional).** Settings -> Notification settings -> General notifications -> Edit -> Low balance notification. | 1 min | free |
| 4 | **SSH key.** If `~/.ssh/id_ed25519.pub` does not exist: `ssh-keygen -t ed25519`. Then `cat ~/.ssh/id_ed25519.pub`, and paste that line at `https://console.runpod.io/user/credentials` -> SSH Public Keys -> Add SSH Key. | 2 min | free |
| 5 | **Disk.** Storage page -> New Network Volume: pick the data center nearest you **that lists the RTX 5090**, name it, 50 GB, Standard. | 2 min | about $0.15 a day ($3.50-4.50 a month; RunPod's pages disagree) |
| 6 | **Pod.** Pods -> Deploy. Network volume: the one from step 5 (this limits the GPU list to its data center). Cloud type: Secure. GPU: **RTX 5090** (fallback RTX 4090). Template: a RunPod **PyTorch** template with **PyTorch 2.7 or newer and CUDA 12.8 or newer** (a 5090 needs these; the one whose image reads `...cu1281-torch280-ubuntu2404` fits, but confirm the name in the console). Tick "SSH terminal access". "Start Jupyter notebook" can be unticked. In the template's overrides, "Expose TCP Ports" must include `22`. On-demand. Deploy. | 3-10 min (image download) | $1.39 an hour from now (4090: $0.89), billed per second |
| 7 | **Address.** Pod -> Connect -> "SSH over exposed TCP" shows `ssh root@<IP> -p <PORT> -i ...`. Run `scripts/cloud.sh init`, then put that IP and port into `config/cloud.env` as `CLOUD_SSH_HOST` and `CLOUD_SSH_PORT`. **This file is the one setting**; it is ignored by git and holds a random token made on this Mac. The port changes whenever the pod is reset. | 2 min | |
| 8 | **Check.** `scripts/cloud.sh check` (GPU name, PyTorch version, disk) and `scripts/cloud.sh speed` (ping, upload and download speed). | 2 min | |
| 9 | **Code up.** `scripts/cloud.sh push` | 1 min | |
| 10 | **Training speed.** `scripts/cloud.sh bench` prints examples per second at batch 960. The paper's figure is 6,800-7,700. | 1 min | |
| 11 | **Offline test first.** `scripts/cloud.sh push-session 20261219_160803` (0.9 GB; about 6 min at 20 Mbit/s upload), then `scripts/cloud.sh offline 20261219_160803 --steps 6000 --seeds 0`, then `scripts/cloud.sh logs offline.log`. It prints the held-out error four times; the DINOv2 network scored 1.50 deg (arm), 1.84 (gripper) on the same split. 6,000 steps of 960 is the same number of examples as that test used. | 15-25 min | about $0.50 |
| 12 | **Decide** from step 11 whether a live session is worth it (see "Decisions"). | | |
| 13 | **Plan time on the Mac** (rig idle, a few seconds of its GPU): `python scripts/cloud_bench.py plan`. Must be well under 50 ms. | 1 min | |
| 14 | **Learner.** `scripts/cloud.sh start` (first training step happens once two successful episodes have arrived). | 1 min | |
| 15 | **Tunnel.** In its own terminal tab: `scripts/cloud.sh tunnel` and leave it running. Then `scripts/cloud.sh status` in another tab: it must print the learner's state and the round-trip time. | 1 min | |
| 16 | **Live session.** `eval "$(scripts/cloud.sh env)"` then `python scripts/run_live.py --vision resnet34 --purpose cloud-baseline`. Everything else (keys, review, layout, evaluation with `--eval SESSION --vision resnet34`) is as before. Evaluation needs no learner and no tunnel. | | |
| 17 | **When done.** `scripts/cloud.sh stop` (the learner saves), `scripts/cloud.sh fetch` (brings results back), then in the console **Terminate** the pod. The volume keeps the code, sessions and results. | 3 min | pod: $0. Volume: about $0.15 a day until deleted |

**What it costs to leave things on.** A running 5090 pod is $1.39 an hour: $33 a day if forgotten. "Stop" does not
help here: a stopped pod may find its GPU taken when restarted, and a pod on a network volume loses nothing by
being terminated. The volume alone costs about $1 a week. RunPod stops all pods when the balance reaches $0.

**Next evening:** steps 6-9 again (new pod, new IP and port in `config/cloud.env`, push), then 14-16.

## Design choices (yours to make; the recommended one is built)

**1. Whose code trains.**
- A. *Our PyTorch loop with the paper's networks ported in* (built). Vision is the only thing that changes; the rig code, the review tool, the evaluation and the reports all still apply. Gives up: it is my port, not their exact code.
- B. *Their JAX repo on two A40s.* Their exact code and custom kernels. Gives up: it expects a Linux robot computer and Trossen arms, so the SO-101 drivers, takeover and evaluation would be rewritten around it; inference lives on the GPU machine.
- C. *The ported network trained on the Mac, no cloud.* Nothing to rent. Gives up: batch 960 from scratch on this chip is several times below the paper's rate (not measured), which is the thing being tested.

**2. Where the plan is computed.**
- A. *On the Mac* (built). The internet is never inside the 50 ms deadline; an outage only makes the weights older. Gives up: weights are seconds old, not 115 ms.
- B. *On the rented GPU,* as in the paper. Fresh weights. Gives up: every plan waits on the home connection; one late reply stalls the arm.

**3. What the network outputs.** *Our curve (start, speed, bend)* (built: the planner and loss are untouched) or *their 5 raw targets.* Keeping ours isolates vision; switching would be a second change at once.

**Smaller settings, each one flag or one line:**

| Setting | Built as | To change |
|---|---|---|
| Learning rule | the paper's (person's steps, successful episodes) | `run_live.py --learn approved` or `--review` |
| Training starts after | 2 successful episodes (ours) | `scripts/cloud.sh start --lock-after 10` (paper) |
| Picture size | recorded at 140, resized to 128 in the network | `img_size` in `ARCHS`, `live_imitation/resnet_policy.py` |
| Colour jitter | 0.2 / 0.2 / 0.2 / 0.02, per camera, training only | `JITTER` in the same file |
| Batch, learning rate | 960, 3e-4 | `scripts/cloud.sh start --batch N --lr X` |
| Weights sent as | half precision (plan differs by at most 0.13 deg on an untrained network) | `HALF_ABOVE` in `live_imitation/cloud/learner.py` |
| Frames kept on the GPU | 40,000 (the paper keeps all) | `start --capacity N` |

Two known differences from the paper's code that are not settings: PyTorch pads stride-2 convolutions evenly
(JAX pads one more on the right), and the loss is averaged over the whole batch (theirs is averaged per example
first). Their repository shows no licence, so nothing was copied from it; the network was written from its description.

## What changed in the live loop (on this branch only)

- `live_imitation/runtime.py`: two new settings (`vision`, `cloud`), and where the trainer is built, an `if`:
  `--vision resnet34` builds a `CloudTrainer`, anything else builds the trainer exactly as before. 27 lines
  added, 14 removed (the old lines, indented under `else`). No other line of the loop changed, because
  `CloudTrainer` answers the same calls.
- `scripts/run_live.py`: the two flags `--vision` and `--cloud`.
- `.gitignore`: `config/cloud.env`, `cloud_runs/`.

**The one piece of core to read before a live run** is `CloudTrainer._install` in
`live_imitation/cloud/client.py` (12 lines): new weights are written into a spare copy of the network and the two
copies are swapped between plans. It sits where the Metal scheduling used to be. On the CPU the swap took 15 ms
for the real network; on the Mac's GPU it has not been measured.

## The load-bearing lines

What this plumbing prevents: (1) the internet getting into the control loop, (2) an episode lost or counted
twice when the connection drops, (3) planning with weights that do not match the scaling they were trained
with, (4) a stranger's bytes running code on either machine.

| Where | What it does |
|---|---|
| `client.py` `query_policy` | Plans locally with whatever weights are here. It never touches the network connection. |
| `client.py` `_install` | Spare copy + swap, only while no plan is running. |
| `client.py` `_upload_loop` | The same episode is re-sent until the learner confirms it. |
| `learner.py` `submit` | An episode already seen (same session and number) is ignored, so a re-send cannot double it. |
| `client.py` `submit_episode` | Sends frames only for the ticks to learn from; joints and commands for every tick, so chunks are cut identically. |
| `learner.py` `FrameBuffer.add` | Calls the same `extract_human_chunks` the Mac's buffer uses. |
| `learner.py` `snapshot` | The scaling values travel with the weights, exactly, in one message. |
| `learner.py` `train_step` | Batch 960, mixed precision, Adam on vision and AdamW on the planner, a new version every 5 steps. |
| `learner.py` `serve` | Listens on 127.0.0.1 only; the first message must carry the token. |
| `wire.py` `recv` | JSON and plain number arrays only, sizes checked first. No pickle. |
| `wire.py` `send` | Large arrays go out in 256 KB pieces (see the first bug below). |
| `scripts/cloud.sh tunnel` | The only door to the learner is SSH; it reopens itself if it drops. |

## What was tested tonight

All on this Mac. The rig was not used and no live session was running.

- **Unit tests** (`tests/test_cloud_baseline.py`, CPU): the ResNet-34 layout against the paper's code; colour
  jitter; messages bit for bit; the learner's buffer against `extract_human_chunks`; a wrong token refused;
  weights after a block of 5 steps equal on both sides; the same noise giving the same plan on both sides; a
  re-sent episode not added twice; the learner unreachable; the saved network reloading for evaluation.
- **The real live loop with a fake arm** (`tests/test_live_loop_cloud_dry_run.py`, CPU, tiny network, learner
  on localhost): two demonstrations, the learner trains, the network drives with one takeover, a failed episode,
  snapshots; then an evaluation with the learner switched off.
- **The existing 12 test files** still pass, including the unchanged live loop in its normal mode. Those two
  existing tests used the Mac's GPU for about 80 s.
- **Rehearsal** (`scripts/cloud_rehearsal.py`): the real learner program as a separate process, the Mac-side
  client, and a relay between them that adds delay, limits speed and cuts connections. Episodes came from
  session `20261219_201803`, read only. Results: [cloud_rehearsal_resnet34.json](cloud_rehearsal_resnet34.json)
  and [cloud_rehearsal_tiny.json](cloud_rehearsal_tiny.json).

| Measured (real ResNet-34, CPU) | Value |
|---|---|
| Weights, one fetch | 64.7 MB |
| Weights fetch, localhost | 0.10 s; installing them 15 ms |
| Episode upload | 12.9 MB and 16.0 MB (349 and 414 ticks); 0.3 s on localhost |
| Small request, round trip | 0.2 ms on localhost; 100 ms with 40 ms of delay each way |
| With 100 down / 20 up Mbit/s and 40 ms delay | weights 8.2 s, episode 7.2 s, weights in use 11 s old (median), 16 s at worst |
| Connection cut during an upload | one failed attempt, re-sent, counted once |
| Learner unreachable for 6 s | all 24 plans still made, weights frozen and ageing, back to fresh weights 9 s after it returned |
| One plan, CPU with 2 threads | 47 ms (all cores: 38 ms). The Mac's GPU was not measured |

Two bugs the rehearsal found and that are fixed: an upload lasting over 20 s was cut by the socket's total time
limit and retried for ever, and a single true/false value changed shape in transit.

## Not tested until the instance exists

- Anything on a real GPU: mixed precision, the training speed, GPU memory at batch 960, whether one 5090 reaches the paper's rate.
- `scripts/cloud.sh` commands that log in (`check`, `speed`, `push`, `push-session`, `bench`, `offline`, `start`, `tunnel`, `logs`, `fetch`). Only `init`, `env`, `status` and `stop` were run, against a local learner.
- The RunPod template: that its PyTorch is new enough (2.3 or newer for this code, 2.7 or newer for a 5090) and has `tar` and `nohup`.
- The real connection: delay, speed, how old the weights really get.
- ResNet-34 plan time and the weight swap on the Mac's GPU, and their effect on the 20 Hz loop (step 13, then a dry run).
- Whether the network learns the task. Tonight's runs only prove the path; the loss fell on a few hundred steps, nothing more.
