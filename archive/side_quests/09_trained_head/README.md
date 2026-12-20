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
