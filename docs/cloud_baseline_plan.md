# Cloud baseline: the paper's training setup on our task

Nothing has been rented or signed up for. Prices read on 2026-12-19.
The code is on this branch and was rehearsed locally: see [cloud_checklist.md](cloud_checklist.md) for what to do, in order, and what was tested.

## Goal

Find out whether frozen DINOv2 vision is what holds our arm back, by training the paper's
own recipe on our pick-and-place task: ResNet-34 (3,4,6,3) with GroupNorm from scratch,
512-d output, 128x128 images stacked by channel (two cameras, so 6 channels), denoiser
3x512, batch 960, Adam 3e-4, blocks of 5 steps, colour jitter per camera.

## Recommendation

- **Provider:** RunPod, Secure Cloud.
- **Machine:** one RTX 5090 (32 GB), $1.39/hour, billed per second. Fallback: one RTX 4090, $0.89/hour.
- **Disk:** a 50 GB network volume (about $3.50-4.50 a month). Terminate the pod after each evening; the volume keeps everything.
- **Split:** train in the cloud, keep inference on the M4 Max.
- **Code:** port the paper's networks into our PyTorch learner. Do not run their repo as it is.
- **First step:** an offline test on sessions already recorded, before any live link is built.

## What rate we need

From the paper (Appendix B), on two A40s:

| Learner | Examples per second | Steps of 960 per second |
|---|---|---|
| Stock JAX | about 2,960 | about 3 |
| Custom kernels, while serving the robot | 6,800-7,700 | 7-8 |

A like-for-like run needs roughly 7,000 examples per second. My estimate, not measured, is
that one RTX 4090 with mixed precision reaches 5,000-8,000 and a 5090 somewhat more. I found
no benchmark covering these cards on this network, so step 2 of the plan measures it. Memory
is no issue: batch 960 at 128x128 needs well under 24 GB.

## Providers

| | RunPod (Secure) | Lambda | Vast.ai |
|---|---|---|---|
| RTX 5090 | $1.39/h | not offered | about $0.70/h median, varies by host |
| RTX 4090 | $0.89/h | not offered | about $0.31-0.50/h on verified hosts |
| A40 / A6000 (48 GB) | $0.59 / $0.69 per GPU | $1.09 per GPU | little data |
| H100 | $2.89/h (PCIe) | $3.79/h (PCIe) | from about $1.73/h |
| Billing | per second; balance must cover one hour to start | per minute (as quoted by a third party) | per second |
| Storage | network volume $0.07-0.09/GB/month (two RunPod pages disagree) | filesystem, price not found | set by each host, charged while stopped |
| Data transfer | no fees | not stated | charged per TB, set by each host |
| Stop and keep disk | yes, but the GPU is released and may be gone on resume; a network volume avoids this | could not confirm | yes, same GPU not guaranteed |
| Access | SSH on a public IP; TCP ports can be exposed, mapped port changes on reset; no UDP | SSH; firewall, port 22 open by default | not checked |
| Regions | "30+ regions"; list not on the pages read, chosen in the console | "multiple locations"; list not read | depends on host |

Not found: typical start time for any provider. RunPod Community Cloud prices were not on the
official page, and RunPod says it no longer accepts new Community hosts.

Why RunPod: it has the newer single cards at a fixed price, per-second billing, free data
transfer and a disk that outlives the machine. Lambda has only older cards near this price
and costs more for them. Vast.ai is cheaper per hour but charges for bandwidth, and this plan
moves a lot of data (see below).

Why one 5090 and not two A40s ($1.18/h): one card means no two-GPU code. Two A40s are the
right choice only for running the paper's own JAX code unchanged, since their fast kernels are
built for that card and their pinned JAX (0.4.13) is unlikely to support a 5090.

## Where inference runs

**Recommended: on the Mac.** The paper's repo runs inference on the GPU machine and sends
raw images for every plan (about 98 KB for two cameras) over a tunnel on a campus network.
Over a home connection the round trip would be internet delay plus 2-12 ms of compute, against
our 50 ms deadline, and one late reply stalls the arm.

With inference on the Mac, the internet only carries weights down and episodes up:

- **Weights.** Measured in the rehearsal: the network has 32.3 M numbers (25.5 M in the ResNet-34, 6.8 M in
  the planner), which is 129 MB, or 64.7 MB sent in half precision.

  | Download speed | Time for 64.7 MB |
  |---|---|
  | 50 Mbit/s | about 10 s |
  | 100 Mbit/s | about 5 s (8 s in the rehearsal, where the Mac's CPU also ran the learner) |
  | 300 Mbit/s | about 1.7 s |
  | 1 Gbit/s | about 0.5 s |

  So the weights on the arm would be several seconds old, against 115 ms in the paper. This is the one real
  departure. It is likely small here: in the paper new data reaches the learner only once per episode.
- **Data volume.** Pulling 65 MB every 5 s for 3 hours is about 140 GB. Free on RunPod; check for a home data cap.
- **Episodes.** Only the frames of the ticks to learn from are sent, compressed without loss (42% of their size).
  Measured: 12.9 MB and 16.0 MB for two demonstrations of 17 s and 21 s, which is about 7 s each at 20 Mbit/s.
  They are sent in the background after the episode ends; the next episode does not wait for them.

To measure tomorrow, since none of this could be measured from here: a ping and a speed test
(up and down) to the chosen region, the real step rate on the card, the real weight transfer
time, and how long ResNet-34 planning takes on the Mac.

## Cost

| Option | 3 hours | A week (about 12 hours) |
|---|---|---|
| RunPod RTX 5090 | $4.17 | about $17 |
| RunPod RTX 4090 | $2.67 | about $11 |
| RunPod two A40s | $3.54 | about $14 |
| Lambda two A6000s | $6.54 | about $26 |
| Vast.ai RTX 5090 | about $2 | about $8, plus bandwidth and storage |

Add about $1 a week for the 50 GB volume on RunPod.

## Setup plan

1. **Daniel:** create the RunPod account, add about $25 of credit, add an SSH public key,
   create a 50 GB network volume in the nearest data center, deploy one RTX 5090 pod there
   from the official PyTorch template with the volume attached and TCP port 22 exposed.
2. **Offline test first (about 1 hour of GPU).** Upload the two reviewed sessions (about 1.9 GB,
   they hold the raw 140x140 frames). Train the paper's network on 16 episodes and score the
   held-out ones, the same way as the frozen-head test (1.50 degrees arm error for the current
   network). This measures the step rate and checks the port, with no networking code.
3. **Decide whether to go live.** If the offline error is no better, the live link is probably
   not worth building.
4. **Live link.** A learner process on the pod: receives ticks, trains continuously, writes a
   half-precision snapshot after each block of 5 steps. On the Mac: an uploader for ticks and a
   background downloader that swaps in new weights between plans. Everything goes through one
   SSH tunnel, so only port 22 is open.
5. **Dry run with the arm off,** then a live session and the 45-try evaluation.

To write: the ResNet-34 and colour jitter in PyTorch (plumbing), a `--vision resnet34` choice,
the cloud learner and the tick uploader (plumbing), the weight swap on the Mac (core: it sits
inside the MPS scheduling that Daniel owns).

## Decisions for Daniel

- Port into our PyTorch learner (recommended) or run their JAX repo on two A40s.
- Keep our curve-fit action (start, speed, bend) so vision is the only change, or also switch
  to their 5 raw targets.
- Their learning rule (person's steps in successful episodes only) or our reviewed rule.
- 128x128 as in the paper, or our 140x140.
- Whether to do the offline test first.
- Region, and a spending limit.

## Sources

- https://www.runpod.io/pricing ("Updated December 15, 2026"), https://docs.runpod.io/pods/pricing,
  https://docs.runpod.io/pods/storage/types, https://docs.runpod.io/pods/configuration/use-ssh,
  https://docs.runpod.io/pods/configuration/expose-ports, https://docs.runpod.io/pods/manage-pods
- https://lambda.com/pricing, https://docs.lambda.com/public-cloud/on-demand/
- https://docs.vast.ai/documentation/instances/pricing, and third-party price trackers for Vast.ai rates
- https://github.com/Aneeshers/live-imitation (README, wire.py, learner/server.py, docs/KERNELS.md,
  docs/TUTORIAL.md, learner/networks.py), and papers/live_imitation.pdf Appendix A and B
