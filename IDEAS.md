# Ideas not yet tried

A running list of experiments that look promising but have not been decided or run.
`DECISIONS.md` records what we chose; `archive/side_quests/` records what we measured;
this file records what we might do next and why the idea came up.

Each entry names the code and results it was thought up against, so the context is not lost
when the code moves on. When an idea is run, move its outcome to a side quest or a gate and
leave one line here pointing to it.

## Where we were when these came up

- **Date:** 2026-12-20. **Commit:** `4e05810` on `main`.
- **Model:** two 140 px pictures (overhead, wrist) through frozen DINOv2 ViT-S/14, a 1.78M head
  squeezing 2 x 384 x 10 x 10 patches to 512 numbers, six standardised joint angles stuck on
  the end, then a 3 x 512 MLP denoiser predicting 18 curve numbers.
- **Results so far (orange cube, 45 tries, 9 spots):** 12/45 learning only from the person,
  15/45 with approved network driving, 8/45 with approved driving plus the firm grip and the
  slow head.
- **What the failures look like:** the arm moves 2 to 3 times slower than its training data
  in every evaluation, hovers near the cube, closes early on nothing, or holds the cube over
  the tray without letting go. None of these is explained yet.
- **Paper for comparison:** 100% within 3.7k to 8k online steps, with a ResNet-34 trained
  from scratch, three cameras and batch 960.

## Ideas

### 1. Give the head the joint angles
- **Idea:** the head compresses 38,400 picture numbers to 512 without knowing where the arm
  is. Feed it the six joint angles so it can learn which patches matter for the current pose.
- **How it came up:** Daniel, 2026-12-20, while walking through how the 792 denoiser inputs
  are joined and noticing the joints skip the head entirely (`model.py`, `predict_chunks`).
- **Cost:** small change to `SpatialHead` (core, Daniel's); an offline held-out check first.
- **Risk:** more weight on the joints can make the policy lean on them and ignore the cameras.
- **Status:** not started.

### 2. Attention over the patches, with the joints as the query
- **Idea:** replace the fixed squeeze with attention: the joints (or a learned query) attend
  over the 200 patch tokens from both cameras. Optionally read a middle DINO layer as well as
  the last, since middle layers keep finer edges.
- **How it came up:** Daniel, 2026-12-19 and again 2026-12-20. A first sketch is in
  `archive/side_quests/11_attention_head`; its offline test has not been run.
- **Cost:** new head; a middle layer means re-extracting patches, since sessions store only
  the final layer.
- **Status:** sketch only.

### 3. Drive the arm while seeing only the DINO patches
- **Idea:** render the patches as colours and have Daniel do the pickup looking only at that,
  timed against the normal camera view. If a person can do it, the features carry enough.
- **How it came up:** Daniel, 2026-12-20, overnight thought.
- **Caveat:** the rendering shows 3 colours per patch where the network gets 384 numbers, so
  a failure is weaker evidence than a success.
- **Open choice:** a flag on the live script (logs times and mistakes) or a separate viewer.
- **Status:** waiting on that choice.

### 4. Read the grasp moment straight from the wrist patches
- **Idea:** offline, fit a tiny readout from frozen wrist patches to "where is the cube
  relative to the jaws" and "close now", for DINOv2 and DINOv3 at 140 and 224 px. Labels are
  already in the side quest 12 tables.
- **How it came up:** 2026-12-20, as the cheap first step toward idea 3.
- **Status:** not started. About an hour, no arm.

### 5. Larger picture for the wrist camera
- **Idea:** 224 px on the wrist view only.
- **Evidence:** side quest 13: the object's outline is sharper at 224 and 280, but in the
  grip neither size nor colour separates the object from the jaws.
- **Status:** not decided. Planning time at 224 not measured.

### 6. Swap DINOv2 for DINOv3
- **Evidence:** side quest 14: DINOv3 is cleaner but does not separate jaws from object any
  better. Unlikely to fix the grasp on its own.
- **Status:** parked.

### 7. The paper's own vision and batch size, trained in the cloud
- **Idea:** ResNet-34 from scratch at batch 960 on a rented GPU, everything else ours, to see
  whether frozen vision is what holds us back.
- **Status:** in progress on branch `cloud-baseline` in a separate session.

### 8. Stop training earlier
- **Idea:** cap a session near 10,000 gradient steps, or stop when held-out error stops
  falling. We take about 78,000 steps a session, so each frame is drawn about 3,000 times.
- **Evidence:** side quest 06: held-out error was flat after about 10,000 steps.
- **Status:** not decided.

### 9. One area, the paper's learning rule
- **Idea:** a session with the cube loosely placed in a single area, learning only from the
  person's steps in successful episodes, as the paper does.
- **Status:** not decided.

### 10. Take over for the final approach and grasp every episode
- **Idea:** only 14 to 17 s per session of learned close-range approach comes from the person
  (side quest 12). Deliberately demonstrate that part each episode.
- **Status:** not decided.

### 11. Leader follows the follower, with a foot pedal to take over
- **Idea:** the leader tracks the follower continuously so a takeover starts from the same
  pose with no jump; the paper uses a pedal.
- **How it came up:** Daniel, 2026-12-19. Deferred: "for now the interventions we're doing
  are fine".
- **Status:** deferred.

### 12. Repeat with the blue hexagon
- **Idea:** a session and evaluation on the hexagon layout (`config/layouts/hexagon_6_3.json`)
  to see whether orange-on-orange matters in practice.
- **Status:** not decided.

### 13. Reinforcement learning seeded by the demonstrations
- **Idea:** use the first demonstrations as a seed, then let the arm improve by trial. Three
  forms: (a) train in a simulated copy of the table and feed the simulated successes into the
  live buffer; (b) reinforcement learning on the real arm, seeded with demonstrations and
  corrected by takeovers, for the short stage-two push; (c) keep the network's own successful
  real episodes as training data, with success detected automatically (for example the
  adapter reporting a network link).
- **How it came up:** Daniel, 2026-12-28, after the Ethernet insertion scored 0 of 16 and the
  task was split in two (Gate 12, code `9a021bd`).
- **First read (not tested):** (a) is the hardest: a loose cable, soft jaws and a latch are
  poorly simulated, and simulated pictures do not look like the real cameras to DINOv2.
  (b) and (c) need no simulation; both need an automatic success signal and limits on how
  hard the arm may push while it explores.
- **Status:** not decided. Stage one comes first.
