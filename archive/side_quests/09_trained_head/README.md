# 09 — What does the trained head keep of where the cube is? (2026-12-19)

**Question.** Side quest 08 showed frozen DINOv2 marks the cube's patch clearly at 140 pixels. Side quest 07
suggested the plan barely uses the cube's place in the overhead picture. Is the position lost in the trained head?

**What was done.** `head_probe.py` takes the frame at tick 4 of each of the 45 evaluation tries of the first
reviewed network (`20261219_163515`, network from `20261219_160803`): arm at Home (pose spread about 1 degree),
cube at a known spot, 9 spots, 5 tries each. For each stage of the network it asks: leaving one try out, does its
nearest other try have the cube at the same spot? Guessing gives 11%.

**Result.**

| Stage | Spot named correctly | Different spots vs same spot, distance |
|---|---|---|
| DINOv2 patches, overhead (frozen) | 89% | 1.36x |
| head, never trained (same shape, random weights) | 87% | 1.35x |
| trained head, after its two conv layers | 71% | 1.13x |
| trained head, its 512-number output | 53% | 1.12x |

Practice and test spots score the same in the trained head (53% each). 11% of the head's 512 outputs vary mostly
with the spot. Swapping only the overhead picture at Home changes the plan by 1.55 deg for another try at the same
spot and 2.26 deg for a different spot, against a first move of 13.7 deg.

**Reading.** Training made the cube's position less prominent in the head's output than in what the head is given;
an untrained head of the same shape keeps it. The position is not gone (53% against 11% by chance), but most of the
output varies with other things.

**Limits.** "Nearest try" measures how prominent the position is, not whether it could be dug out; a straight-line
fit to millimetres was tried and was useless even on DINOv2's own patches (44 examples), so it says nothing either
way. Only frames at Home are tested, where the first move is much the same for every spot, so the plan not
depending on the spot there is not by itself a fault. One network, 45 frames.

**Correction (same day).** An earlier version of this note said the network had little training data from the start
of the episode ("10 s near Home of 290 s"). That was a misreading: the arm is within 15 degrees of Home for only
about 0.3 s per episode, and that launch was learned from in all 20 episodes. Of 130 s of approach (start of motion
to the jaws first closing), 92.5 s were learned from. What is true: from episode 6 on Daniel drove none of the
approach (episode 16: 10%), so about 77 of those 92.5 s are the network's own driving, marked as good in review,
and about 16 s are Daniel's.

## One-layer probe across the whole approach (`spot_probe.py`)

**What was done.** 1,863 frames from the 45 evaluation tries, every 0.2 s from the start until the jaws first
close (cube untouched). For each kind of feature, one linear layer + softmax is fitted to name which of the nine
spots the cube is on. Five rounds; in each, one try per spot is held out and the layer is fitted on the other 36
tries. The 38,400-number patch grids are first reduced to their 256 strongest directions. Guessing gives 11%.

| Features given to the probe | at Home (51 frames) | reaching (192) | far out (1,620) | all |
|---|---|---|---|---|
| the six joint angles only | 14% | 18% | 30% | 28% |
| DINOv2 patches, overhead (frozen) | 100% | 100% | 98% | 99% |
| DINOv2 patches, wrist (frozen) | 51% | 88% | 78% | 78% |
| head, never trained | 96% | 98% | 88% | 89% |
| head, trained (512 numbers) | 49% | 71% | 65% | 65% |
| trained head + joint angles | 47% | 73% | 66% | 67% |

Trained head by spot: C1 86%, B1 79%, A2 72%, B3 71%, C3 65%, A1 63%, A3 62%, C2 53%, B2 44%.

**Reading.** The overhead patches say where the cube is in essentially every frame, with the arm moving and
reaching over the table. The trained head's output lets one layer recover it in about two frames of three; an
untrained head of the same shape, in about nine of ten. The joint angles alone say little, so the head's 65% is
read from the pictures, not from the arm's pose. The two weakest spots for the probe, B2 and C2, are next to each
other in the middle of the grid; C2 had the most stalling.

**Limits.** The probe only names spots it has seen (all nine are in every round), so it says nothing about a new
spot. One network. The wrist camera scoring 51% at Home, where it should not see the cube, rests on 51 frames and
is unexplained. A one-layer probe shows what is easy to read out, which is what the next layer of the network
also needs, but a deeper reader might recover more.
