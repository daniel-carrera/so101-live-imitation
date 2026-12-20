# 10 — Freeze the head at random weights? (2026-12-19, offline)

**Question.** Side quest 09: the cube's spot is readable from DINOv2's patches (99%) and from an untrained head
(89%), but only 65% from the head of the first reviewed network. Does freezing the head at its random starting
weights, so only the planner learns, work as well for copying the driving?

**What was done.** `frozen_head.py` retrains on the saved episodes of `20261219_160803` (16 episodes, 4,659
chunks; episodes 5, 10, 15, 20 held out), batch 256, lr 3e-4, 20,000 steps, two random starts each way.
Measured: error against the recorded commands on the held-out episodes (five slots, mean of the eight candidates),
and the one-layer spot probe of side quest 09 on the 45 evaluation tries. Code `b5cc43b`. Nothing in the live code
was changed.

| | steps | arm error, deg | gripper error | spot read from the head |
|---|---|---|---|---|
| head trained as now | 2,500 | 1.71 / 1.59 | 2.00 / 2.03 | 84% / 85% |
| | 5,000 | 1.57 / 1.55 | 2.00 / 1.96 | 82% / 83% |
| | 10,000 | 1.47 / 1.47 | 1.88 / 1.85 | 78% / 80% |
| | 20,000 | 1.50 / 1.49 | 1.84 / 1.84 | 73% / 75% |
| head frozen, random | 2,500 | 2.10 / 1.98 | 2.43 / 2.46 | 89% / 88% |
| | 5,000 | 2.07 / 2.00 | 2.28 / 2.45 | 89% / 88% |
| | 10,000 | 2.16 / 1.76 | 2.36 / 2.32 | 89% / 88% |
| | 20,000 | 1.85 / 1.81 | 2.31 / 2.19 | 89% / 88% |

(Two numbers = the two random starts. Doing nothing, i.e. commanding the current position, gives 2.60 deg.)

**Reading.** The frozen head keeps the spot but copies the driving worse: about 1.8 deg against 1.5 on the arm,
2.25 against 1.84 on the gripper. So a random squeeze is not a usable replacement. In the trained head the spot
fades steadily as training goes on (85% -> 74% by 20,000 steps; 65% in the live network after 71,000) while the
held-out error stops improving after about 10,000 steps. The later training buys nothing on unseen episodes and
costs position.

**Limits.** Held-out error measures copying on recorded frames, not driving on the rig. Four held-out episodes,
two random starts. The probe covers the nine spots only.

## Follow-up: the head learning more slowly than the planner (`slow_head.py`)

Same data, same measurements; the planner at lr 3e-4, the head at 3e-5 or 3e-6. Two random starts each.

| at 20,000 steps | arm error, deg | gripper error | spot read from the head |
|---|---|---|---|
| head trained as now (3e-4) | 1.50 / 1.49 | 1.84 / 1.84 | 73% / 75% |
| head at 1/10 the rate | 1.64 / 1.60 | 1.92 / 1.99 | 84% / 84% |
| head at 1/100 the rate | 1.84 / 1.76 | 2.34 / 2.35 | 88% / 88% |
| head frozen, random | 1.85 / 1.81 | 2.31 / 2.19 | 89% / 88% |

At 1/10 the rate the arm error was still falling at 20,000 steps (1.77 / 1.67 at 10,000); as now, it had stopped
by 10,000.

**Reading.** A straight trade: the slower the head learns, the more of the cube's position it keeps and the worse
it copies the recorded driving. On these recordings, keeping the position does not help copying; the head that
loses the most position copies best. So held-out copying error cannot tell us whether keeping the position would
reduce stalling. Only driving on the rig can. 1/10 is the candidate worth a rig session: 84% position for about
0.12 deg of copying error, and it may close that gap with the longer training a live session does.
