# Live imitation on the SO-101

A low-cost SO-101 arm that learns a task while a person is teaching it. The person demonstrates with a leader arm, the network starts driving within minutes, and the person takes over whenever it goes wrong. Only the person's corrections from successful attempts are learned from, and training never stops while the arm runs.

This is a from-scratch build of the idea in Stanford's [Live Imitation paper](https://aneeshers.github.io/live-imitation/assets/live_imitation.pdf) ([their code](https://github.com/Aneeshers/live-imitation)), on one leader and follower pair and a laptop. It is a working log of an experiment, not a finished library: results are small-sample and several of them are negative.

## The system

```mermaid
flowchart LR
    subgraph rig["Rig"]
        leader["Leader arm<br/>(the person's hands)"]
        follower["Follower arm<br/>6 STS3215 servos"]
        cams["Front + wrist cameras<br/>640x480, 30 Hz"]
    end

    subgraph mac["Laptop (Apple M4 Max), one process"]
        loop["Control loop, 20 Hz<br/>takeover clutch, step clamp"]
        planner["Planner, 5 Hz<br/>vision encoder -> diffusion head<br/>-> 5-step plan"]
        buffer["Replay buffer<br/>person's steps, successful episodes"]
        trainer["Trainer<br/>shares the GPU with the planner"]
        safety["Servo checks<br/>before torque, while running, on exit"]
    end

    cloud["Cloud GPU learner (optional)<br/>the paper's ResNet-34 recipe"]

    cams --> planner
    follower -- "joint angles, load, current" --> loop
    leader -- "joint angles" --> loop
    planner -- "plan" --> loop
    loop -- "position commands" --> follower
    loop -- "episode" --> buffer
    buffer --> trainer
    trainer -- "new weights, continuously" --> planner
    safety -.-> loop
    buffer -. "episodes over an SSH tunnel" .-> cloud
    cloud -. "weights" .-> planner
```

**One tick (50 ms).** The loop reads both arms and sends the follower one position command. Every fourth tick the planner turns the two camera pictures and the joint angles into a plan for the next five ticks. The plan request is hidden inside the spare time of a tick, so the arm never waits for the network.

**Who is driving.** The network drives until the person presses the spacebar. The leader arm then glides to match the follower, and a spoken word hands over control one to one. A second word hands it back. Because the leader is moved to the follower first, a takeover does not jolt the arm.

**What is learned.** Each episode ends with a success or failure key. By default only the ticks the person drove, in episodes marked successful, go into the replay buffer. The trainer samples from it continuously and the planner always uses the latest weights.

**Two vision set-ups.**

| | Local | Paper recipe |
|---|---|---|
| Vision | DINOv2 ViT-S/14, frozen, with a small trained head | ResNet-34 trained from scratch |
| Training | On the laptop, about 67 steps a second, batch 256 | On a rented GPU, batch 960 |
| Inference | On the laptop | On the laptop |

## Results

Every number below is from this one rig, with 16 or 45 tries per evaluation. The ranges are wide, so read differences of a few tries as noise.

### Timing

| Measure | Value |
|---|---|
| Planning time, median | 9.6 ms, against a 50 ms deadline |
| Ticks over 50 ms in a 17-minute session | 0 |
| Training speed while the arm runs | 67.5 steps a second |
| Age of the weights the planner uses (cloud learner) | 1.6 s, median |

### Picking up a cube and putting it in a tray

In the first full session (28 episodes, 17 minutes), 23 episodes succeeded and 4 of them needed no help from the person.

Evaluated with the network frozen and nobody helping:

| Set-up | Trained on | Score |
|---|---|---|
| Local, 20 live episodes, 9-spot table | 6 practice spots | 12 of 45 |
| Local, person reviews each episode afterwards | 6 practice spots | 15 of 45 |
| Local, vision head trained ten times more slowly | 6 practice spots | 8 of 45 |
| Paper recipe, 10 fixed demonstration positions | 10 positions, each visited 3 to 4 times | 7 of 16, then 9 of 16 with slower commands |
| Paper recipe, new position every live episode | 53 episodes | 9 of 16 |
| Local, new position every live episode | 43 episodes | 12 of 16 |

What the failures showed:

- Most failed tries never closed on the cube or never let go of it. The arm hovered at poses nobody had demonstrated.
- Giving every live episode a new cube position moved the failures from "never grasped" to "holds the cube over the tray", and it helped the local set-up more than the paper recipe.
- The frozen vision model sees where the cube is (readable to 2 to 7 mm). The small head after it loses most of that as training goes on. Slowing the head kept the position and did not raise the score.

### Smooth motion

The first network produced plans that zigzagged, and the arm shook. Filtering after the network hid it. Making the network output a curve per joint (a start, a speed and a bend) removed it at the source: direction changes inside a plan fell from 5.15 to 0.01 per plan in an offline comparison. Feeding the last command back in as an input made handoffs smoother and made the arm a third slower, so it was taken out again.

### Plugging in an Ethernet cable

| Gripper | Score | Where it failed |
|---|---|---|
| Stock | 3 of 16 | 9 tries failed to grasp the plug |
| [Paraflex](https://github.com/FrederikHasecke/paraflex-gripper) | 0 of 16 | Every try gripped the plug; 9 reached the port and pushed without a click |

Nothing visible changes when the latch clicks, and the network sees only pictures and joint angles. The task is now split in two stages: stage one ends with the plug resting in the port. Stage two is not built yet.

### A burnt-out servo, and what the servo's firmware really does

During insertion practice the elbow servo was damaged, and after its horn was re-mounted without re-zeroing it burnt out in about four minutes. It had read 42° outside its saved limits and pushed against the arm at its torque ceiling with no command from anyone.

Bench tests on a spare STS3215 (firmware 3.10) then established:

1. A goal outside the servo's saved limits is silently replaced by the nearest limit. The goal register still shows what was written.
2. A servo sitting outside its limits drives to the limit by itself the moment torque comes on.
3. With the torque ceiling below the overload level, the overload cut-out can never trip. At a 20% ceiling under a 25% level the servo pushed for the whole test with no fault.
4. With the ceiling above the overload level, it trips after 2.0 seconds, then keeps pushing at its fallback level with torque still on until something switches it off.

The live script now refuses to power an arm that fails any of these checks, switches the whole arm off on any servo fault, and leaves both arms limp on every exit. [`scripts/servo_bench.py`](scripts/servo_bench.py) repeats the tests. These checks pass their tests against a simulated servo; they have not yet been run on the arm.

The reasoning behind each change, with the options that were rejected, is in [`DECISIONS.md`](DECISIONS.md).

## What is in the repository

| Path | What it holds |
|---|---|
| [`live_imitation/runtime.py`](live_imitation/runtime.py) | The live session: control loop, episodes, keys |
| [`live_imitation/robot.py`](live_imitation/robot.py) | Servo bus, takeover clutch, plan execution |
| [`live_imitation/model.py`](live_imitation/model.py), [`resnet_policy.py`](live_imitation/resnet_policy.py) | The two networks |
| [`live_imitation/trainer.py`](live_imitation/trainer.py), [`buffer.py`](live_imitation/buffer.py) | Training beside the control loop |
| [`live_imitation/cloud/`](live_imitation/cloud) | The learner on a rented GPU and its link |
| [`live_imitation/servo_checks.py`](live_imitation/servo_checks.py) | The checks that keep a servo from being driven into something it cannot move |
| [`live_imitation/table_objects.py`](live_imitation/table_objects.py), [`placement.py`](live_imitation/placement.py) | Measuring where the object is, and guiding where to put it |
| [`scripts/`](scripts) | Entry points: `run_live.py`, `report.py`, bench and check tools |
| [`tests/`](tests) | The live loop run against a fake arm, and unit tests |
| [`archive/side_quests/`](archive/side_quests) | Offline experiments, kept as they were run |
| [`PROTOCOL.md`](PROTOCOL.md) | The rules a baseline run follows |

Recorded sessions and model weights are not in the repository.

## Running it

The code expects an SO-101 leader and follower calibrated with [LeRobot](https://github.com/huggingface/lerobot), two USB cameras, and a Python environment with LeRobot and PyTorch. The serial ports and camera choices are specific to this rig and will need changing in `live_imitation/robot.py` and `live_imitation/cameras.py`.

```bash
python scripts/run_tests.py --fast        # no hardware needed
python scripts/audit_servos.py            # read-only check of both arms
python scripts/run_live.py --purpose practice
python scripts/run_live.py --eval results/sessions/<session> --tries 5
```

Read the "Servo and Horn Work" section of [`AGENTS.md`](AGENTS.md) before powering an arm whose servo or horn has been off it.

## Credits and licence

- The method is from Live Imitation by the Stanford authors linked above. This repository is an independent reimplementation and is not affiliated with them.
- The arm is the [SO-ARM100 / SO-101](https://github.com/TheRobotStudio/SO-ARM100) by TheRobotStudio, driven through LeRobot's servo bus.
- The arm and gripper model under [`assets/so101_paraflex/`](assets/so101_paraflex) is from the [Paraflex gripper](https://github.com/FrederikHasecke/paraflex-gripper) project (Apache-2.0) and carries its own licence and notice files.

Everything else is under the [MIT licence](LICENSE).
