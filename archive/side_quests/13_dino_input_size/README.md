# 13 · DINOv2 on the wrist view at 140, 224 and 280 pixels

**Question (Daniel, 19 Dec 2026):** the arm gets near the cube but fails the grasp. Is 140 pixels too coarse
for the close-in view? Show the comparison.

**Code and data:** `main` at `a1f01b0`. Three wrist frames from evaluation `20261219_204036`, try 5.

**Limit of this test:** recordings are stored at 140 only, so the 224 and 280 pictures are the same pixels
enlarged. This shows what a finer patch grid does on its own. A sharper picture would add to it, and that
needs full-size wrist snaps taken with the arm near the cube (the existing snaps were taken at Home, where
the cube is not in the wrist view at all).

`sizes.py` writes `dino_sizes_wrist.png`: each patch coloured by how much it resembles the cube's own patch.

| Frame | Size | Patches the cube is on | Patches it fills over half of | Jaw patches resemble the cube | Table |
|---|---|---|---|---|---|
| Far | 140 | 4 | 1 | 0.47 | 0.40 |
| Far | 224 | 7 | 2 | 0.32 | 0.27 |
| Far | 280 | 8 | 6 | 0.32 | 0.23 |
| Halfway | 140 | 6 | 2 | 0.50 | 0.28 |
| Halfway | 224 | 15 | 7 | 0.47 | 0.27 |
| Halfway | 280 | 20 | 13 | 0.43 | 0.22 |
| Just ahead of the jaws | 140 | 15 | 6 | 0.57 | 0.31 |
| Just ahead of the jaws | 224 | 33 | 16 | 0.43 | 0.23 |
| Just ahead of the jaws | 280 | 49 | 22 | 0.51 | 0.23 |

**Reading:** at 140 the cube is a blob two or three patches across whose edge blurs into the jaw; at 224 and
280 its outline and the gap to the jaw are drawn in several patches. The jaw resembles the cube at every
size (both are orange), a little less at the larger sizes. Three frames from one try; not a test of whether
the policy grasps better.

## With real extra detail (full-size snap `cube_near`, taken by Daniel the same evening)
`sizes.py cube_near` shrinks the 480x480 wrist snap to each size and writes `dino_sizes_wrist_fullsize.png`.
Daniel took the snap twice; the second replaced the first on disk.

| Snap | Size | Cube width | Patches the cube is on | Fills over half of | Jaw resembles the cube | Table |
|---|---|---|---|---|---|---|
| First: cube at middle distance | 140 | 24 px | 6 | 3 | 0.58 | 0.31 |
| | 224 | 38 px | 13 | 7 | 0.50 | 0.27 |
| | 280 | 47 px | 17 | 10 | 0.51 | 0.24 |
| Second: cube against the left jaw (the picture kept) | 140 | 63 px | 19 | 10 | 0.49 | 0.33 |
| | 224 | 101 px | 42 | 27 | 0.48 | 0.29 |
| | 280 | 126 px | 63 | 42 | 0.33 | 0.24 |

With the cube against the jaw, 140 and 224 draw jaw and cube as one connected shape; at 280 the jaw drops to
0.33 and stands apart from the cube. At 280 the cube's own patches also stop looking alike (a flat face seen
up close has little in each patch). Two pictures; not a test of whether the policy grasps better.

## Cube between the jaws (full-size snap `cube_in_jaws`)
| Size | Cube width | Patches the cube is on | Jaw resembles the cube | Table |
|---|---|---|---|---|
| 140 | 73 px | 10 | 0.46 | 0.34 |
| 224 | 117 px | 18 | 0.47 | 0.27 |
| 280 | 148 px | 29 | 0.52 | 0.25 |

Here size does not help: cube and jaws form one orange mass at every size, and the jaws resemble the cube
at about 0.5 throughout. (The patch counts are low because the cube is shaded between the jaws and the
colour rule misses part of it.) What would separate them is colour, not resolution: an object that is not
orange.

## Cube against hexagon, same place in the view (full-size snaps `cube_near` retaken, `hexagon_near`)
Daniel retook `cube_near` with the cube where the hexagon had been, so both objects are the same size in
the picture (about 32 px wide at 140) and the same distance from the jaw. This replaced the earlier
`cube_near` snap on disk.

| Size | Jaw resembles the cube | Jaw resembles the hexagon | Table, cube / hexagon |
|---|---|---|---|
| 140 | 0.53 | 0.33 | 0.28 / 0.26 |
| 224 | 0.50 | 0.37 | 0.25 / 0.22 |
| 280 | 0.51 | 0.40 | 0.23 / 0.19 |

Like for like, the orange jaw resembles the orange cube at about 0.5 at every size, and the blue hexagon
at 0.33-0.40. Size does not change the cube's figure (the 0.33 at 280 in the earlier snap was particular
to that pose). The jaw stays above the table's level for the hexagon too, so colour is not the whole of it.
Not yet covered: the hexagon between the jaws.

## A steadier measure, and the matched pair (`cube_closer`, `hexagon_near` retaken at the same size)
The figures above compare each patch with ONE patch of the object. A third cube snap showed that this
swings with the pose (jaw 0.34 / 0.47 / 0.30 for a cube that is plainly orange beside an orange jaw), so
`sizes.py` now compares with the average of the object's own patches. Daniel also retook both objects at
the same size in the view (47-48 px wide at 140); the cube snap is kept as `cube_closer`. Earlier tables in
this note use the old one-patch measure and should be read as rough.

| Size | Jaw resembles the cube | Jaw resembles the hexagon | Jaw resembles the cube, cube in the jaws | Table: cube / hexagon |
|---|---|---|---|---|
| 140 | 0.57 | 0.44 | 0.55 | 0.39 / 0.30 |
| 224 | 0.47 | 0.44 | 0.65 | 0.31 / 0.25 |
| 280 | 0.46 | 0.42 | 0.65 | 0.30 / 0.24 |

- The hexagon's advantage over the cube is clear only at 140 (0.44 against 0.57) and small at 224 and 280.
- For the cube, going from 140 to 224 lowers the jaw's resemblance (0.57 to 0.47) and the table's (0.39 to 0.31).
- With the cube between the jaws, a larger size makes the jaws look MORE like the cube, not less.
- Single pictures per case. These describe what the network is given, not whether it grasps better.

## Hexagon between the jaws (`hexagon_in_jaws`; `cube_in_jaws` as it is on disk now)
Same steadier measure.

| Size | Jaws resemble the cube in them | Jaws resemble the hexagon in them | Table: cube / hexagon |
|---|---|---|---|
| 140 | 0.56 | 0.53 | 0.32 / 0.29 |
| 224 | 0.58 | 0.58 | 0.31 / 0.22 |
| 280 | 0.60 | 0.58 | 0.29 / 0.21 |

A blue object in orange jaws scores the same as an orange one. So in the grip neither colour nor size
separates object from jaws: DINOv2's patches there describe "jaws holding something" as one thing. The
hexagon's only consistent gain is a cleaner table background at 224 and 280.
