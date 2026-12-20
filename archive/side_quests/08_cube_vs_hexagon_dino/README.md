# 08 — How DINOv2 sees the cube and the hexagon, at 140 and 280 pixels (2026-12-19)

**Question.** The stall probe (07) suggested the network gets little from the overhead picture about where the cube
is. Is that because frozen DINOv2 cannot see a 30 mm object in a 140-pixel picture, would a contrasting object
(blue hexagon, 28 mm) be seen better, and would a 280-pixel picture help?

**What was done.** Five full-size snaps of the overhead camera with the arm at Home (`scripts/snap_views.py`, kept
in `results/table/views/`, not in git): empty table, cube and hexagon on C2 and on B3. `compare.py` crops and
shrinks them as the live loop does, runs the frozen encoder at 140 and at 280 pixels, and compares each patch's
features with the same patch of the empty table (cosine distance). Code `41ee7d3`.

**Result.**

| | cube, 140 | hexagon, 140 | cube, 280 | hexagon, 280 |
|---|---|---|---|---|
| object across, pixels | 10 | 9 | 20 | 18–19 |
| patches more than half covered | 0 | 0 | 1–2 | 1–2 |
| feature change at the object (C2 / B3) | 0.41 / 0.71 | 0.51 / 0.72 | 0.52 / 0.78 | 0.66 / 0.84 |
| change elsewhere, 95th percentile | 0.04–0.07 | 0.04–0.07 | 0.18–0.22 | 0.22–0.28 |
| object against the rest | 11x | 10–13x | 3x | 3x |
| similarity of the object's patch to the arm | 0.37–0.39 | 0.31–0.34 | 0.36–0.43 | 0.31–0.34 |

**Reading.** At 140 pixels the encoder already marks the object's patch clearly, for both objects: the object is
visible in the features, and moving it between spots moves the mark. The hexagon is slightly stronger and slightly
less like the arm, a small difference. At 280 the mark is somewhat stronger and finer, but blank-table patches
flicker far more between two pictures, so the object stands out less against the rest (3x against 11x).

**Limits.** One snap per case and one empty-table picture, so the "elsewhere" figure mixes camera noise with the
encoder's own instability. The arm is at Home in all of them, so nothing here covers the arm hiding the object.
Only the frozen encoder is tested, not what the trained head does with its output.
