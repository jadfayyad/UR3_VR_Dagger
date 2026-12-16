# UR3 VR-DAgger study, part 2: targeted corrections on the fast demonstrations (7 Dec 2026)

This report continues `study_summary_5_12.md`. It covers the new series built on the **fast demonstrations** (demo124+) and the test of one idea: **watch the policy a few times, find where it fails, and record a correction only for that part.** Robot results come from `experiments_cp.ods`. Operator times are measured from the ROS bags used for training.

## 1. Result in short

**Two short, targeted correction rounds solved the task at all 4 start positions.**
- **Hands-on time:** these two rounds took **63 s** of the operator's hands-on time.
- **Demonstrations:** adding **30 more demonstrations** (272 s of hands-on time, about 4× more) succeeded at only **1 of the 4** positions.

All models in this series share the **same training settings**, so the comparison is not confounded the way dagger_v5 off8 was in the 5 Dec report:
- same base demos
- offset 8
- same backend
- same evaluation protocol

## 2. Setup

**Task.** Pick the blue ball, bring it to the goal, and place it on the tube. Diffusion policy, 10,000 steps, action offset 8 (267 ms look-ahead), 10 DDIM steps.

**Base.** 35 fast demonstrations plus 5 validation demos (127, 139, 150, 162, 172). Every model uses the same validation demos and never trains on them. The fast demos have about **9 s** of active motion each, compared with 14.4 s for the earlier demos.

**Models compared:**

| Model | Training data | Trained model (`outputs/train/`) |
|---|---|---|
| 35d | 35 fast demos | `diffusion_ur3_clean_table_fast40_off8_run1` |
| 35d + 14d | 49 fast demos (sheet: "50d") | `diffusion_ur3_clean_table_fast55_off8_run1` |
| 35d + 30d | 65 fast demos (sheet: "65d") | `diffusion_ur3_clean_table_fast70_off8_run1` |
| 35d + c1 | 35d + 8 correction recordings (18 episodes, 1,400 frames) | `diffusion_ur3_clean_table_fast40_dagger_r1_off8_run1` |
| 35d + c1 + c2 | 35d + 8 + 7 correction recordings (31 episodes, 1,889 frames) | `diffusion_ur3_clean_table_fast40_dagger_r2_off8_run1` |

- **Where the extra demos come from:** the 14 demos in 35d + 14d are 188–207. The 30 demos in 35d + 30d are 188–229, so 35d + 30d contains all of 35d + 14d.
- **The correction counts are the actual recordings:**
  - round 1: bags_dagger demo99–106
  - round 2: demo107–110, 112–114
  - The sheet labels the correction columns "15c".

## 3. How the corrections were recorded (the new protocol)

In the first study (5 Dec), the operator watched every full policy run and took over when it went wrong. Most of the operator's time was spent watching.

This time the protocol was:
1. **Observe.** Run the current policy **3 times**, watch where it fails, and estimate in which direction it goes wrong.
2. **Record only that part.** Bring the arm to the situation where the policy fails, then record a short VR correction of exactly that segment. No full episodes are recorded, and the policy doesn't run during recording.
3. **Retrain and repeat** on the new policy.

| Round | Policy observed | Failure seen in the 3 observation runs | What was corrected |
|---|---|---|---|
| c1 | 35d | **Pick:** the grasp of the ball missed or was unstable | Approach and grasp of the ball |
| c2 | 35d + c1 | **Place:** the ball was not set correctly on the tube | Final approach and release on the tube |

## 4. Robot results

**Protocol:**
- **4 fixed start positions × 5 trials = 20 trials per policy.**
- The sheet holds **one result per position, the average of its 5 trials** (1 = the phase succeeded at that position).
- The table counts positions out of 4.

| Model | Pick | Bring | Place | **All 3 phases** |
|---|---|---|---|---|
| 35d | 1/4 | 4/4 | 0/4 | **0/4** |
| 35d + 14d | 1/4 | 4/4 | 3/4 | **1/4** |
| 35d + 30d | 4/4 | 4/4 | 1/4 | **1/4** |
| 35d + c1 | **4/4** | 4/4 | 2/4 | **2/4** |
| 35d + c1 + c2 | 4/4 | 4/4 | **4/4** | **4/4** |

Per position (pick / bring / place):

| Position | 35d | 35d + 14d | 35d + 30d | 35d + c1 | 35d + c1 + c2 |
|---|---|---|---|---|---|
| 1 | 0 / 1 / 0 | 1 / 1 / 1 | 1 / 1 / 0 | 1 / 1 / 1 | 1 / 1 / 1 |
| 2 | 1 / 1 / 0 | 0 / 1 / 1 | 1 / 1 / 1 | 1 / 1 / 0 | 1 / 1 / 1 |
| 3 | 0 / 1 / 0 | 0 / 1 / 1 | 1 / 1 / 0 | 1 / 1 / 1 | 1 / 1 / 1 |
| 4 | 0 / 1 / 0 | 0 / 1 / 0 | 1 / 1 / 0 | 1 / 1 / 0 | 1 / 1 / 1 |

**Reading:**
- **Each correction round fixed exactly the phase it targeted.**
  - **c1 targeted the pick:** pick went from 1/4 to 4/4 positions.
  - **c2 targeted the place:** place went from 2/4 to 4/4 positions.
  - The phases that weren't targeted stayed the same.
- **More demonstrations didn't solve the task.**
  - 14 extra demos helped the place, but the pick stayed at 1/4.
  - 30 extra demos fixed the pick, but the place dropped to 1/4.
  - Neither demo model got past 1/4 positions for the full task.
- **Only 35d + c1 + c2 succeeded at every position.**

## 5. Operator time

Measured from the bags used for training.
- **Demos:** active time, from the first to the last arm movement. For a demonstration this equals hands-on time.
- **Corrections:** hands-on time is the length of the converted correction windows (30 fps).
- **Observation:** the time spent watching the 3 runs per round was not measured. It is estimated at **3 × about 30 s = 90 s** per round.

### 5.1 Added per round

| Added data | Recordings | Recording time | Hands-on time |
|---|---|---|---|
| +14 demos (188–207) | 14 | 160 s | **131 s** (9.4 s each) |
| +30 demos (188–229) | 30 | 334 s | **272 s** (9.1 s each) |
| Correction round c1 (demo99–106) | 8 | 56 s | **47 s** (+ about 90 s observation) |
| Correction round c2 (demo107–110, 112–114) | 7 | 26 s | **16 s** (+ about 90 s observation) |

- **Wall-clock time for the corrections:** round c1 was recorded in about 3 minutes (21:07–21:10), and round c2 also in about 3 minutes (21:42–21:45).
- **The second round needed only 16 s of correction,** because only the place was left to fix.

### 5.2 Cumulative per model

The base is 35 demos × 9.0 s ≈ **313 s**. 34 of the 35 bags were measured (305 s); one base bag (demo136) was no longer on disk and is estimated at the mean.

| Model | Hands-on time | Presence time (incl. observation, estimated) | All 3 phases |
|---|---|---|---|
| 35d | 313 s (5.2 min) | 313 s | 0/4 |
| 35d + 14d | 444 s (7.4 min) | 444 s | 1/4 |
| 35d + 30d | 585 s (9.8 min) | 585 s | 1/4 |
| 35d + c1 | 360 s (6.0 min) | ≈ 450 s | 2/4 |
| **35d + c1 + c2** | **376 s (6.3 min)** | **≈ 540 s** | **4/4** |

**Reading:**
- **Hands-on time:** the corrections added **63 s** on top of the base, compared with **272 s** for 30 more demos. That is about **4.3× less** for a complete result instead of 1/4.
- **Even with the observation runs,** the correction branch (≈ 540 s) costs less than 35d + 30d (585 s).
- **This is the opposite of the 5 Dec study.** There, the corrections cost about 2× more presence time than the demonstrations, because the operator watched every full policy run. **Targeted recording removes that cost.**

## 6. Comparison with the first study (5 Dec)

| | First study (normal-pace demos) | This series (fast demos) |
|---|---|---|
| Correction protocol | Watch every full policy run, take over when it fails | Watch 3 runs, record only the failing part |
| Correction hands-on time | 347 s over 3 rounds | **63 s** over 2 rounds |
| Correction presence time | 1,596 s (as recorded) | ≈ 243 s (63 s + 2 × 90 s observation) |
| Fair settings across models | No (dagger_v5 off8 differs in offset, backend, DDIM) | **Yes** (all offset 8, same backend and evaluation) |
| Best demos-only result | 2 successful trials (v5) | 1/4 positions (35d + 14d, 35d + 30d) |
| Best corrections result | 11/13 (dagger_v5 off8) | **4/4 positions** (35d + c1 + c2) |

## 7. Time spent today

| Activity | Time |
|---|---|
| Correction recording | about 3 min per round, 2 rounds |
| Diffusion training (35d + c1, 35d + c1 + c2) | about 12 min each |
| Robot evaluation | 5 policies × 20 trials = 100 trials |

## 8. Limitations

1. **The sheet holds per-position averages, not the 20 individual trials.**
   - Success rates per trial can't be computed, and with 4 positions a significance test isn't meaningful.
   - The per-trial scores should be added to report rates out of 20 and run Fisher's exact test.
2. **The observation time is estimated** (3 × about 30 s per round), not measured.
3. **Phases are scored independently.** In some cells a later phase is 1 while the pick is 0 (for example 35d, positions 1, 3, 4), so the per-phase counts should be read with care. The all-3 column is not affected.
4. **The "35d" column has a 5th row** (0 / 1 / 0) that is not in the other columns. It was left out; it doesn't change the result.
5. **Targeted corrections need an operator who can see the failure.** This worked because the failures were repeatable, one phase at a time.
6. **One task and one scene,** and only 4 start positions.

## 9. Next steps

1. **Fill in the per-trial results** (20 per policy) in `experiments_cp.ods`, and time every trial.
2. **Measure the observation runs** in the next round (start and stop times), so presence time is measured instead of estimated.
3. **Test at new start positions** that were not used during observation or correction, to check that the corrections generalize.
