# 14 · Frozen DINOv3 against our frozen DINOv2, on the wrist view

**Question (Daniel, 19 Dec 2026):** is DINOv2 the best frozen choice? What about DINOv3, or another DINO?

**Code and data:** `main` at `7afcfd1`. The four full-size wrist snaps taken that evening
(`results/table/views`: `cube_closer`, `hexagon_near`, `cube_in_jaws`, `hexagon_in_jaws`; not in git).
Weights fetched from Hugging Face into the usual cache with Daniel's go-ahead:
`timm/vit_small_patch16_dinov3.lvd1689m` and `timm/vit_small_patch14_reg4_dinov2.lvd142m` (about 86 MB each).
`encoders.py` needs `timm`, which the lerobot environment lacks; it was run from a throwaway environment.

## How
Each picture goes through each frozen model. Every patch is then scored by how much it resembles the
object's own patches (cosine, after taking away the model's average patch over these pictures).
"Jaw" is the average score of the jaw's patches: lower means the object stands apart from the jaws.
The centring matters: without it DINOv3's patches all resemble each other at 0.6-0.9, because they share a
large common part, and the models cannot be compared. It also means these figures differ slightly from the
ones in side quest 13, which were not centred.

## Result: jaw's resemblance to the object

| Picture | DINOv2 ours, 140 | DINOv2 with registers, 140 | DINOv3, 160 | DINOv2 ours, 224 | DINOv3, 224 |
|---|---|---|---|---|---|
| Cube near the jaw | 0.50 | 0.56 | 0.64 | 0.42 | 0.47 |
| Hexagon near the jaw | 0.41 | 0.43 | 0.56 | 0.44 | 0.48 |
| Cube in the jaws | 0.52 | 0.63 | 0.67 | 0.55 | 0.60 |
| Hexagon in the jaws | 0.52 | 0.63 | 0.77 | 0.57 | 0.67 |

DINOv3 at 160 gives the same 10x10 grid as ours at 140.

- **DINOv3 does not separate the object from the jaws better. On this measure it is worse** at every
  picture and both sizes, most of all with the object in the grip.
- **DINOv3 is cleaner in other ways.** The object's own patches agree with each other more (0.90-0.97
  against 0.82-0.90), and the stray speckles that DINOv2 shows over the empty table at 224 are gone.
- **Registers change little** at 140, and the jaw figure is slightly higher.

## Reading
A newer frozen DINO gives a tidier picture of "there is a thing here" and does not give "the jaws are, or
are not, around it". That distinction is not something any of these frozen models hands over directly.
Four single pictures; one way of scoring; nothing here measures grasping. Planning time with DINOv3 was not
measured.
