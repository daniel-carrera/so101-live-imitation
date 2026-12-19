# Archived side quests

Everything here is finished or parked. None of it is used by the live system. The live system is the
baseline model plus the placement overlay on `main` (tag `baseline-1`).

Each folder holds the throwaway scripts of one investigation, as they were when it ended, with its graphs
and small result files. `data/` subfolders (trained networks, prepared data, camera stills) are on disk
only and ignored by git.

The scripts were written for one use. They are kept as a record, not as tools: expect hard-coded paths
and session names. To re-run one faithfully, check out the commit named in its row first, because the
scripts import `live_imitation` from the repo and that code has changed since.

| # | Folder | Date | Question | Code it ran against | Outcome | Written up in |
|---|---|---|---|---|---|---|
| 01 | `01_smoothness_forensics` | 16 Dec | Why does the arm jitter under the network's control? | before git; the state in `e790820` | Reversals sat at plan handoffs. Led to the 5-run smoothness ablation. | `DECISIONS.md` Gate 3 |
| 02 | `02_curve_output` | 17 Dec | Does predicting a curve per joint (18 numbers) beat five separate slots (30)? | `887f46e` (old) vs `5a709bf` (new) | Adopted. In the baseline. | `DECISIONS.md` Gate 3b |
| 03 | `03_last_command_input` | 17 Dec | Does giving the network its last command close the handoff gap? | `bc00eb7` | Gap halved, but the arm drove a third slower. Removed in `7a6546d`; seam decay turned back on. | `DECISIONS.md` Gate 3c |
| 04 | `04_picture_size_and_dino_detail` | 18 Dec | Would larger pictures into DINOv2 (224, 280 instead of 140) help? | `ea1af5f` | No gain on enlarged 140 px frames; 140 costs 3.1 ms, 224 5.1 ms, 280 7.4 ms. Not a fair test until full-size frames are saved. Parked. | this file |
| 05 | `05_table_finder_prototypes` | 18 Dec | Can the overhead camera measure where the cube is? | `ea1af5f`, became `4d585b1` to `1df1641` | Adopted as `live_imitation/table_objects.py`, `placement.py`, `guide_window.py`. | `DECISIONS.md` Gate 4 |
| 06 | `06_offline_learning_check` | 18 Dec | Is the network learning, and what limits it? | `1df1641` (model code unchanged since `7a6546d`) | See below. Nothing adopted yet. | `DECISIONS.md` Gate 5, and below |

## 06 in detail: offline learning check

**Data.** The 110 October demonstrations from the tolerance-radius project (`tolrad-clustered-v1`: 55 runs,
5 rounds at 11 cube positions; `tolrad-spread-v1`: 55 runs at 55 positions). Different camera view, a basket
task and 30 Hz recording, so these numbers do not transfer to the current rig. They compare variants with
each other.

**Score.** The network predicts the next five commands; the score is the mean absolute difference from the
human's commands, in degrees, over the five arm joints. Train on rounds 1 to 4 (44 runs), score on round 5.
Two no-learning guesses for reference: "stay" (hold the current position) 3.08°, "carry on" (repeat the last
change; uses information the network lacks) 0.59°.

**Model versions.** Each is the baseline `LivePolicy` with one change, defined in `octlib.py`. Weights are in
`data/exp_<name>.pt`, scores in `results/exp_<name>.json`.

| Name | Change against the baseline | Held-back error | Verdict |
|---|---|---|---|
| `base` | none, 6,000 steps | 2.06° | reference |
| `long` | 24,000 steps | 1.79° | small gain from longer training |
| `q1` | + joint positions 50 ms ago | 1.34° | see `cmd1` |
| `cmd1` | + last command | 1.17° | unstable on its own predictions: error doubles every 100 ms |
| `cmd5` | + last five commands | 1.11° | same |
| `direct` | no noise removal, predicts the plan directly | 2.46° | worse |
| `dropA`, `dropB` | three cube positions left out of training | 2.13°, 2.29° at the left-out positions | the score barely reacts to cube position |
| `dropA_cmd1` | both | 1.20° | same |

**Other findings.**
- More data: 2 runs 3.97°, 5 runs 2.79°, 11 runs 2.52°, 22 runs 2.14°, 44 runs 2.06° (`more_data.png`).
- The cube's position can be read from DINOv2's patches to 2 to 7 mm, but from the head's 512-number
  summary only to 24 to 27 mm (`batch2.png`, right). 6% of the summary's values sit at the tanh limit.
- The average-error score mostly measures pace, not aim. An aim score (error in the seconds before the
  grasp, by cube position) is the missing piece.
- Three training runs at once is the most the chip takes (159 steps/s total; four gives 139).

**Scripts.** `convert_oct.py` and `prep_oct.py` build the prepared data. `exp.py` trains one variant.
`eval2.py` to `eval4.py` score them. `more_data.py` is the data-amount curve. `offline1.py` is the first
check on session `20261217_221423`.

**Not run yet.** Head without tanh, a head that keeps patch positions, picture shifts and brightness
variation, full-size October frames at 224, learning-rate decay, longer plans, two pictures in time.

## Which code each live session ran on

| Session | Episodes | Code | What was being tried |
|---|---|---|---|
| `20261216_*` (six sessions) | | before git | Gate 3 smoothness runs |
| `20261217_200454` | | `70c5359` | seam decay off, stock servo acceleration |
| `20261217_214523` | | `5a709bf` | curve output |
| `20261217_220158` | 11 | `bc00eb7` | last command as input |
| `20261217_221423` | 14 | `7a6546d` | curve output + seam decay: the baseline |
| `20261218_213919` | 3 | `acfc2f7` | baseline + placement overlay |
