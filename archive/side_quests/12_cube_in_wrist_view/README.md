# 12 · Where the cube is in the wrist camera's picture, and what the arm does there

**Question (Daniel, 19 Dec 2026):** the arm seems to watch the cube without engaging, or misses and hovers,
or picks it up and then just holds it. Look at the frames: where is the cube relative to the gripper as the
arm approaches, grasps, hovers and stalls?

**Code and data:** `main` at `b5f6030`. Live sessions `20261219_160803` and `20261219_201803`, and their
evaluations `20261219_163515` and `20261219_204036` (45 tries each).

## How
`wrist_view.py` finds the orange cube in every 140x140 wrist picture by colour and writes one row per frame
to `data/` (not in git; rerun to rebuild, about 8 minutes): the cube's size and position in the picture, the
gripper, who was driving, whether the frame was learned from, and whether the arm was stuck (within 4 degrees
of one pose for 2 s). "Size" is the cube's area in pixels: bigger means closer to the jaws.

The first version reported the cube in 100% of frames. Drawing the outline on sample pictures showed it was
taking the shaded edges of the jaws (hue 7-8) for the cube when the cube was out of view. The rule is now
hue <= 6, which drops about a quarter of the cube's own pixels, so sizes are relative.

## What it shows

**1. Empty closes happen too early.** When the jaws close on nothing, the cube is in view but still ahead.

| Evaluation | Cube size at real grasps | Cube size at empty closes | Lowest edge of cube, grasp / empty |
|---|---|---|---|
| Tonight (`204036`) | 1257 (890-2003), 20 grasps | 641 (166-1880), 33 closes | 118 / 104 |
| Afternoon (`163515`) | 1339 (966-1982), 20 grasps | 1124 (292-1653), 44 closes | 140 / 110 |

Median, with the 10th-90th percentile range. The lowest edge is a row in the picture; 140 is the bottom,
which is where the cube sits when it is between the jaws.

**2. The arm hovers with the cube in plain view.** The cube was visible in 94-99% of the stuck time before
a grasp. Hovering is not tied to one distance: tonight 29% of the time with the cube far and 23% with it
close; in the afternoon 28% far and 41% close.

**3. What it learned from does not hover and is two to three times faster than what it does.**

| | Approach speed | Speed while holding |
|---|---|---|
| Learned from the person | 21 deg/s | 16-18 |
| Learned from the network's own marked driving | 28-30 | 16 |
| Evaluation | 9-11 | 7 (tonight), 12 (afternoon) |

Only 6-8% of learned frames ask the arm to stay as it is for the next quarter second (2% during the
approach). So the hovering is not copied from pauses in the data.

**4. The close-in part of the approach has little data from the person.** Of about 130 s of learned
approach per session, 23-36 s has the cube close in view, and 14-17 s of that is the person. About 60% of
all learned approach time is the network's own marked driving.

**5. Not letting go is two different failures.** Tonight 12 tries ended with the cube still held. In 5 the
arm reached within 6 degrees of a pose where a release happened in training and sat there for 3-14 s. In 7
it never got that close; 3 of those stopped more than 20 degrees away.
Near a release pose, the learned data itself is split: 18-23% of frames say stay, 8-19% say open, the rest
say keep moving. Nothing in the picture separates "wait" from "open now".

## Reading
- Supported: empty closes are early closes; hovering is not an imitation of pauses; the policy acts much
  more slowly than its data.
- Not explained: why the policy's motions are so much smaller than the data's. Earlier (side quest 07) the
  plans during stalls asked for about 1.6 degrees per quarter second with all 8 candidates agreeing.
- Not tested: whether more of the person's close-in data fixes the early closes.
