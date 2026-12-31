# Collaboration Protocol — `so101-live-imitation`

This repo uses a hands-in-the-loop engineering workflow so Daniel retains full architectural, mechanical, and debugging mastery while using agents for speed and leverage.

## 4 Operating Rules
1. **Decision Gate Before Code (No Silent Choices):** Before implementing any module or architectural change, present 2-3 concrete options with explicit trade-offs (what each gains and gives up). Wait for Daniel's decision and rationale before writing code.
2. **Core by Daniel, Plumbing by Agent (with Fast First-Principles Transfer):**
   - **Daniel owns the critical core (~30-80 lines per module):** takeover clutch math, 20 Hz chunk timing/blending, spatial head & joint normalization choices, `h=1 & y=1` masking/sampling logic, and cooperative MPS scheduling. Either Daniel writes these or we step through them line-by-line together.
   - **Agent owns plumbing & verification, with zero black boxes:** OpenCV/serial boilerplate, CLI parsing, telemetry loggers, plotting/analysis scripts, and automated unit tests. Before writing a plumbing module, give a **60-second First-Principles Brief** (the 2-3 real-world failure modes it prevents); after writing it, do a **2-minute walkthrough of the ~15 load-bearing lines** so the transferable systems pattern sticks without slowing down delivery.
3. **Predict-First Debugging (Never Silently Patch):** When hardware, timing, or training breaks, inspect raw logs/metrics together first. Let Daniel state the hypothesis, isolate with a 1-variable test, and then apply the fix.
4. **Decision Log (`DECISIONS.md`):** After each milestone/gate, record a 4-bullet entry in `DECISIONS.md`: Problem/Trade-off, Options A vs. B, Choice + What We Gave Up, and Measured Before/After.

## Terminal Output
- **A status line redrawn in place must fit the terminal.** A line written with `\r` that is wider than the terminal wraps, cannot be redrawn, and scrolls forever. Keep such lines under 80 characters and clip them to `shutil.get_terminal_size().columns - 1` before writing. This has happened several times: check every new live readout.


## Servo and Horn Work
- **A horn or servo that has been off the arm has lost its zero.** Removing or re-mounting a horn, swapping a servo, or spinning one freely shifts what the joint reads (one spline tooth is 14.4 degrees). Re-zero that joint and confirm it reads its rest value before any command that powers the follower. On 30 Dec 2026 this step was skipped and the elbow servo burnt out in four minutes.
- **The agent raises it, unprompted.** If a servo or horn was touched at any point, including in an earlier session, say so before giving a run command, and do not assume the re-zero was done.
- **Do not rely on a servo protecting itself until it has been shown on the bench.** Register meanings and stock values taken from memory or from documents are hypotheses. `scripts/servo_bench.py` is the test; a limit or cut-out is only trusted once its log shows it trip.
- **Never leave a servo powered with nothing watching it.** Every script that enables torque switches it off on every exit.
