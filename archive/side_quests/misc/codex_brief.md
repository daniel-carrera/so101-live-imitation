You are the visualizer for my SO-101 live imitation project. Please build ONE self-contained HTML page with exactly TWO system design diagrams. Save it in this thread's working folder and tell me the file path.

STYLE
- Visual reference only (colors, type, feel): ~/Documents/Robotics/live-imitation.html
- That reference has too many pages and too much information. Do not copy its length or its step-by-step walkthrough.
- One page, no multi-page navigation, no intro text, no fluff. Short labels, real numbers.
- Every diagram uses the same five lanes, left to right: INPUTS -> ASSUMPTIONS -> PROCESS -> STATE CHANGED -> OUTPUTS.
- The project code is at . (files: live_imitation/runtime.py, robot.py, model.py, buffer.py). Read it if useful. Do NOT edit anything in that folder.

DIAGRAM 1: ARCHITECTURE OF WHAT IS BUILT
Hardware: SO-101 leader + follower arms (Feetech STS3215 servos), front + wrist USB cameras, one M4 Max (128 GB) whose single GPU is shared by driving and training.
Two workers:
A) Control loop, 20 Hz (one tick = 50 ms). Each tick: read both arms + both cameras -> handle keys/voice -> pick mode -> send one command to the follower -> record the tick.
   Modes: AUTO (network drives, h=0); SYNCING (follower holds its last command while the leader glides to match it, h=0); HUMAN (follower copies leader 1:1, h=1).
   Every 4th tick in AUTO the policy is queried (5 Hz, about 10 ms): two 140x140 crops -> frozen DINOv2-Small -> 2 x 384 x 10 x 10 features -> SpatialHead (small CNN) -> 512 numbers; plus 6 normalized joint positions = 518-number observation -> denoiser MLP, 10 denoising steps -> 8 candidate chunks, each 5 commands x 6 joints.
   ChunkExecutor: skip slot 0, fade out the handoff mismatch (weights 0.6, 0.3, 0.1, 0), limit each step to 15 deg per tick, pick the lowest-acceleration candidate, send 4 commands. The next chunk is requested one tick early so the 10 ms of thinking is hidden.
B) Trainer thread, background, same GPU. Samples 256 examples -> masked DDPM loss (predict the noise added to my 5-command chunk; handback slots masked out) -> Adam, lr 3e-4, about 68 steps/s -> copies weights to the driving network every 5 steps. It pauses for each policy query. Median policy lag about 77 ms.
Data path: I press w (success) or f (fail). Every episode is saved to disk. Only ticks I drove (h=1) in successful episodes enter the replay buffer (capacity 16,000, on the GPU; DINO features cached at half precision).
State that changes: replay buffer; network weights (training copy and driving copy); normalization mean/std (locked after my first 2 successful episodes); executor queue and last command; control mode; session files on disk.
Assumptions: the first 2 demos cover my range of motion; frozen DINO features are enough; servos behave like springs so the arm always trails its command by a few degrees; everything in a tick fits in 50 ms; only my driving in successful episodes is a good label; nothing carries over between sessions.
Outputs: follower commands at 20 Hz; per-session episodes, checkpoint and summary.

DIAGRAM 2: THE JITTER (problem -> causes -> fixes -> what is still wrong)
Root idea: where the arm is told to go is not where it is. Example: to hold the lift joint at 24.7 deg against gravity the command sits near 20.5 deg.
Causes found, in order:
1. Quadratic smoothing of each 4-command plan overshot: a constant plan "1,1,1,1" became 0.71, 1.10, 1.16, 0.90. Removed.
2. Handback jolt: on handing control back, the code commanded the measured position instead of my last command. Typical jump 3.1 deg, worst 5.7 deg. Fixed by holding the last command (now 0 deg).
3. Handoff between plans: the network bases each plan mostly on where the arm IS (shift the measured position 1 deg and its next command shifts 0.6 to 0.95 deg). A moving arm lags, so each new plan starts behind the last command: last command 30 deg, arm at 27 deg, new plan starts about 28 deg -> jump back, then rebound, 5 times a second. Averaging the 8 candidates did not help (all 8 see the same lagging arm). Fixed by seam decay: add (last command - plan slot 0) to the plan, faded 0.6, 0.3, 0.1, 0.
4. What is left: commands still wander. When a joint is going nowhere its command travels about 4 deg per second back and forth, versus 0.6 deg when I drive.
Measured per live session, while the network drives (reversals per second):
| Session | Change | Command reversals over 0.3 deg | Arm reversals over 0.1 deg |
| 215617 | raw plans + handback fix | 17.6 | 2.7 |
| 221252 | average of 8 candidates | 15.1 | 3.1 |
| 223415 | seam decay | 9.1 | 1.6 |
| 225010 | servo acceleration 254 -> 40 | 8.0 | 0.3 |
| me driving | | about 0 | 0.1 |
Still wrong: lowering servo acceleration made the ARM smooth (0.3 vs my 0.1) but the COMMANDS wander as much as before, so the cause is hidden, not removed. The softer servo also makes the arm trail further behind (elbow gap, 95th percentile, 7.1 -> 10.3 deg). Taking over still jumps about 0.8 deg. Untested next option: smooth each command (sent = last + 0.5 x (target - last)); in an offline replay that cut command reversals over 0.3 deg from 6.5 to 0.8 per second.
Please show the 30 / 27 / 28 handoff example as a small before-and-after sketch inside diagram 2.
