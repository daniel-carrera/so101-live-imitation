# Baseline protocol: live imitation on the measured table

The rules for a baseline run, fixed before the data is collected, so that two runs can be compared.
Change a rule here first (with the date and the reason), then run. Each session's `manifest.json` records
the code and layout it used; this page records what the person does.

Status: **draft 1, 2026-12-19.** Items marked *to confirm* are suggestions Daniel has not yet agreed.

## Setup (the same for every session)

| | |
|---|---|
| Task | Pick up the 30 mm orange cube and put it in the taped tray |
| Layout | `config/layouts/cube_6_3.json`: six practice spots, three test-only spots |
| Table reference | `results/table/empty_table.png`, taken with the tray taped in and nothing else on the table |
| Before starting | `python scripts/table_check.py` on the empty table must report "No objects" and tags within 3 px |
| Cube placement | On the guide's target, green (within 5 mm), square to the grid |
| Lighting | Light box on, room lights as on 2026-12-18 *(to confirm: note anything different in `--note`)* |
| Arm start pose | The pose the follower is in when the session starts is Home; do not move it with `h` |
| Code | Committed (the session warns if not), all tests passing: `python scripts/run_tests.py` |

## Phase 1: the live session

```
python scripts/run_live.py --purpose baseline --note "<anything unusual>"
```

- **Episodes: 15** to start (then 20 and 30 in later runs).
- **Spots:** the six practice spots only, in the guide's rotation. Never a test spot.
  15 episodes is two and a half rounds, so A2, A3 and B1 are visited three times and B3, C1, C2 twice.
  *(to confirm: 18 would be three full rounds.)*
- **Episodes 1 and 2** are demonstrations: take over with SPACE and drive the whole task.
- **From episode 3** the network drives. Take over only when it is stuck, about to drop or miss, or has
  stopped making progress for about 3 seconds. Hand back as soon as it is on a good path.
- **Every episode ends with `w`**, with the cube in the tray (you finish it if the network cannot).
  Use `f` only for an episode that should not be learned from (cube knocked off the table, a bad start).
- **Between episodes:** `g` to send the arm home, place the cube on the next target, `n`.
- **Snapshots** of the network are saved after episodes 5, 10 and 15 (`--snapshot-every 5`, the default).
- **End:** press `q` within a minute of the last `w`. The network keeps training while the arm waits,
  so the final network is the last snapshot plus that waiting time.

## Phase 2: evaluation (no help, nothing learned)

```
python scripts/run_live.py --eval results/sessions/<session> --tries 5
python scripts/run_live.py --eval results/sessions/<session>/snapshots/ep_0010 --tries 2
```

- **Final network:** 5 tries at each of the nine spots, 45 tries, about 35 minutes.
- **Snapshots (5, 10):** 2 tries per spot, 18 tries, about 15 minutes each. *(to confirm: with 2 tries a
  spot's result is coarse; the practice / test totals are what to read.)*
- **Time limit:** 30 s per try. The arm then glides home by itself and the table is judged.
- **Success:** the cube's outline centre is inside the tray, as measured by the overhead camera
  (the layout's `object_in_goal` rule). Press `w` or `f` as well when you can see the result: it is kept
  beside the camera's verdict so the two can be compared.
- **No takeovers.** SPACE stops the try; it counts as not a success.
- **Order:** shuffled, the same for every evaluation (`--eval-seed 0`).
- **Do not** adjust the cube after `n`, and do not re-run a try because it went badly.

## What is reported

| Number | From |
|---|---|
| Success rate at practice spots and at test spots, with its plausible range | `eval_tries.jsonl` |
| The same after 5, 10 and 15 episodes (the learning curve) | the snapshot evaluations |
| Share of each episode driven by the person, by episode number | the live session's episode files |
| Seconds of human control per success, and total correction time | the same |
| How failed tries ended: cube not moved, moved but left on the table (distance to the tray), not seen | `eval_tries.jsonl` |

With 15 tries at the test spots, a measured 60% means roughly 36% to 80%. Differences smaller than that
between two runs are not evidence of anything.

## Known limits of this baseline

- One person, one cube, one tray position, one lighting setup.
- Normalization is fixed from the first two demonstrations.
- Nothing is varied on purpose (cube rotation, background, distractors). Those come after the baseline.
