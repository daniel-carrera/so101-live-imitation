# 07 — Why does the arm stall? (2026-12-19)

**Question.** In the evaluation of the first reviewed network (`20261219_163515`, network from `20261219_160803`,
code `8b826e1`) the arm spent 21% of the time stuck within 4 degrees of one pose, almost always before any grasp.
Is the network unable to tell where the cube is, or are its steps too small to move the arm?

**What was done.** `stall_probe.py` loads the saved network and replays recorded frames through it offline. At
stalled moments and at moving moments it replaces the pictures with ones from another try (same cube spot, or a
different cube spot, arm pose within 5 degrees) while keeping the joint positions, and measures how much the
planned motion changes. It needs `stalls.pkl`, which the stall-finding snippet in the session transcript wrote;
the paths at the top point at a scratch folder and must be changed to rerun.

**Result.** Offline plans match the rig's (0.15 deg median difference; the rig's own candidates spread 0.35).

| Planned motion changes by (deg, median) | moving toward the cube | stuck, cube untouched |
|---|---|---|
| the plan's own motion in 0.25 s | 2.95 | 1.74 |
| both pictures from another try, same cube spot (noise floor) | 2.46 | 2.06 |
| both pictures, different cube spot | 3.48 | 3.01 |
| overhead only: same spot / different spot | 1.03 / 1.49 | 1.07 / 1.15 |
| wrist only: same spot / different spot | 2.12 / 3.12 | 1.90 / 2.58 |
| overhead blanked / wrist blanked | 2.06 / 2.96 | 2.07 / 2.97 |
| joints shifted by 4 deg | 0.27 | 0.19 |

**Reading.** The cube's place in the overhead picture has little effect on the plan, and almost none at stalled
moments. The wrist picture drives the plan most. The joint input barely affects the planned motion. The noise
floor is as large as the plan's own motion, partly because the pose match (5 degrees) is loose, so this is
suggestive, not proof. 20 to 66 moments per cell.

**Nothing was changed in the code.**
