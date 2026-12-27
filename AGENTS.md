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
