# UR3 VR-DAgger study: what we did, problems, time and results (as of 5 Dec 2026)

This report summarizes the whole demonstrations-vs-corrections study up to 5 Dec 2026: the setup, everything trained, the problems we hit and how they were fixed, the time spent and the results. The detailed statistics are in `effectiveness_analysis_5_12.md`. The new demonstrations demo124+ (demonstration round 3) are not included yet.

## 1. Goal and setup

**Goal.** A diffusion policy learns to pick a blue ball and place it on a tube with a UR3 arm. We compare two ways of spending operator time to improve it:

- **Demonstration branch:** record more full VR demonstrations (**d**).
- **Correction branch (DAgger):** run the current policy and, when it goes wrong, take over in VR and correct it (**c**). Only the corrected parts are used for training.

**Shared start.** Both branches start from the same **31 demonstrations**. All models use the same **5 validation demos** (47, 56, 64, 74, 85), which are never trained on.

**Pipeline**, for every round:

1. Record ROS bags. Demonstrations go to `data/bags_clean_table`, corrections to `data/bags_dagger`.
2. Check and convert each bag into a LeRobot episode.
3. Merge the episodes into a new dataset.
4. Train.
5. Evaluate on the robot (pick, bring to goal, place).

## 2. What was trained

**Diffusion:** 10,000 steps, batch 16, seed 42, **about 12 min each** on an RTX 4090.

| Dataset | Data | Diffusion model |
|---|---|---|
| v3 | 31d | `diffusion_ur3_clean_table_v3_run1` |
| v4 | 31d + 13d | `..._v4_run1` |
| v5 | 31d + 13d + 13d | `..._v5_run1` |
| dagger_v3 | 31d + 12c | `..._dagger_v3_run1` |
| dagger_v4 | 31d + 12c + 12c | `..._dagger_v4_run1`; offset 4: `..._dagger_v4_off4_run1`; offset 8: `..._dagger_v4_off8_run1` |
| dagger_v5 | 31d + 12c + 12c + 12c | offset 8: `..._dagger_v5_off8_run1` |

**Action offset ("look ahead").** Training actions are the measured gripper pose *k* frames later.
- **Original:** k = 1 (33 ms).
- **Faster variants:** k = 4 (133 ms) and k = 8 (267 ms), created with `scripts/relabel_actual_tcp.py` without re-recording.

## 3. Problems we hit and how they were solved

| Problem | Cause | Fix |
|---|---|---|
| Recordings failed or were unusable | servoJ fault, joint gap, lost Quest pose, a recording left running (8.7 GB) | Bad episodes listed and excluded; the backend and Quest app restarted |
| A correction episode couldn't be converted (demo47) | The operator never took over in VR, so it contained no correction | Excluded. Rule: press **v** at least once in every correction episode. |
| Main disk 100% full (4 GB free) | 265 GB of bags | Deleted all bags not used in any training dataset, plus the bad ones: about 136 GB freed |
| Comparison unbalanced after round 2 | The round 2 corrections were short (+2,308 frames vs +8,107 for the demos) | Documented; operator time measured per round (section 5) |
| VR stopped moving the robot (4 Dec) | Three things at once: (1) another AI agent left a modified backend image (`humble-telemetry`) and `.env` setting; (2) the Quest app paused, so there was no clock sync; (3) **MoveIt Servo with the KDL kinematics plugin produced joint commands above the RTDE velocity limit**, so the bridge locked with `INVALID_TRAJECTORY_RELEASE_TO_REARM` | Diagnosed step by step along the chain (clock, poses, targets, Servo, RTDE). **Permanent fix:** the KDL plugin was removed from `rtde_real.launch.py` (ur3-vr-teleoperation, branch `mj`) and the image rebuilt |
| Every policy command was rejected (174° error) | The wrist (wrist_3) was rotated by 180° compared to all demos. The gripper looks the same, but the safety check refuses a 180° jump. | Wrist turned back to about −0.2 rad; checked before every run |
| Policies much slower than the demos | Labels only 1 frame ahead, and the demos themselves were slow (median 3.4 cm/s) | Relabeled to offset 4, then 8. Faster DDIM sampling (30 → 10 steps) and the 3 cm safety clip were tested or ruled out: neither was the bottleneck. |

## 4. Results

### 4.1 Task success on the robot (all three phases in the same trial)

| Model | Data | All 3 phases | Pick / Bring / Place |
|---|---|---|---|
| v3 | 31d | 0/14 (0%) | 6 / 2 / 2 |
| v4 | 31d + 13d | 1/13 (8%) | 5 / 6 / 4 |
| v5 | 31d + 13d + 13d | 2 successful episodes (per-trial scores to be added) | |
| dagger_v3 | 31d + 12c | 2/14 (14%) | 10 / **13** / 3 |
| dagger_v4 | 31d + 12c + 12c | **6/14 (43%)** | 9 / 13 / 9 |
| dagger_v5 off8 | 31d + 12c + 12c + 12c | **11/13 (85%)** | 13 / 13 / 11 |

- **Extra demonstrations barely helped:** 0–2 successes.
- **Corrections fixed "bring to goal" first,** then the full task:
  - against the baseline: p = 0.016
  - against 31d + 13d: p = 0.077
  - "bring" alone against 31d + 13d: p = 0.013

  All are Fisher's exact test.
- **dagger_v5 off8 reached 85%,** but it also differs in action offset, backend and DDIM steps. See the limitations in section 7.

### 4.2 Speed

| | Time per episode |
|---|---|
| Demonstrations | about 18.5 s recorded (14.4 s of active motion) |
| dagger_v5 off8 policy | **32.4 s** (mean of 4 timed trials, SD 2.0) |
| Original policies (offset 1) | noticeably slower than offset 4/8 (not timed) |

- **Offset 4** was faster but not enough; **offset 8** gave the speed above.
- **10 instead of 30 DDIM steps** made almost no difference, so prediction time was not the limit.

## 5. Time effectiveness (operator effort)

Measured only on the bags used for training, with idle time at the start and end removed. **Active time** runs from the first to the last robot movement. **Hands-on time** is the time the operator actually moved the arm.

| | Episodes | Recording time | Active time | Hands-on time | Result |
|---|---|---|---|---|---|
| Demonstrations (2 rounds) | 26 | 516 s | 375 s | **375 s** | 1–2 successes (v4, v5) |
| Corrections (3 rounds) | 36 | 1,703 s | 1,596 s | **347 s** | 6/14 after 2 rounds; 11/13 after 3 rounds with offset 8 |

- **For about the same hands-on time (347 s vs 375 s), corrections gave a much larger improvement.**
- **The cost of corrections is supervision:** watching every policy run took about 4× more presence time (1,596 s vs 375 s).
- **If the operator only watches the first 2–3 runs per round** to learn where the policy fails, and then records only the corrections, the correction effort drops to about **577–688 s**. This is an estimate under an idealized protocol, not how the data was recorded.

### 5.1 Cumulative operator time per model

This table includes the 31 shared base demonstrations (448 s of active time). Only normal-pace data is counted; idle time is removed. For demonstrations, hands-on time and presence time are the same.

| Model | Data | Hands-on time (operator moves the arm) | Presence time (including watching the policy) | All 3 phases |
|---|---|---|---|---|
| v3 | 31d | 448 s (7.5 min) | 448 s | 0/14 |
| v4 | 31d + 13d | 636 s (10.6 min) | 636 s | 1/13 |
| v5 | 31d + 13d + 13d | 823 s (13.7 min) | 823 s | 2 successful |
| v6, table pace *(planned)* | 31d + 13d + 13d + 13d | ≈ 1,010 s (16.8 min) | ≈ 1,010 s | to measure |
| v6, fast demos *(planned)* | 31d + 13d + 13d + 13d fast | ≈ 940 s (15.7 min) | ≈ 940 s | to measure |
| dagger_v3 | 31d + 12c | 667 s (11.1 min) | 1,092 s (18.2 min) | 2/14 |
| dagger_v4 | 31d + 12c + 12c | 744 s (12.4 min) | 1,682 s (28.0 min) | 6/14 |
| dagger_v5 off8 | 31d + 12c + 12c + 12c | 795 s (13.3 min) | 2,043 s (34.1 min) | 11/13* |

The planned v6 rows are estimates:
- **Table pace:** 13 × 14.4 s, the mean active time of the earlier demonstrations.
- **Fast demos:** 13 × 9.0 s, the mean of the fast demonstrations recorded on 5 Dec.

\* dagger_v5 also differs in action offset (8), the backend fix and DDIM steps (10), so its result is not from the corrections alone.

**Added per round:**

| | Round 1 | Round 2 | Round 3 |
|---|---|---|---|
| Demonstrations | 188 s | 187 s | (≈ 188 s planned) |
| Corrections, hands-on | 219 s | 77 s | 51 s |
| Corrections, presence | 644 s | 590 s | 361 s |

**Reading the tables:**
- **For less hands-on time, corrections give much more:** dagger_v4 used 744 s for 6/14, while v5 used 823 s for about 2 successes.
- **Corrections get cheaper each round** (219 s, then 77 s, then 51 s of hands-on time) as the policy needs fewer and shorter corrections. A round of 13 demonstrations always costs about 188 s.
- **The cost of corrections is presence time,** about 2× that of the demonstration branch, because the operator watches the policy before taking over.

## 6. Time spent

| Activity | Time |
|---|---|
| Operator recording (training episodes only) | 516 s demos + 1,703 s corrections ≈ **37 min** |
| Diffusion training | about 12 min per model × 9 study models ≈ **1.8 h** GPU |
| Robot evaluation | about 13–14 trials per model, ≈ 30–60 s each plus reset |
| Debugging (VR / backend / wrist), 4–5 Dec | most of one working day |

Wall-clock recording time per session is longer than the operator time above, because of resets, bad takes and restarts.

## 7. Limitations

1. **dagger_v5 off8 is confounded with the offset, the backend fix and the DDIM steps.** The demonstration branch still needs the same settings (v5/v6 at offset 8) and must be evaluated in the same session.
2. **Small samples** (13–14 trials) and no fixed set of start positions.
3. **Some phase scores are inconsistent** (a later phase is 1 after an earlier 0).
4. **One task and one scene.**

## 8. Next steps

1. **Finish demonstration round 3 (demo124+):** 202–313 s of extra operator time, at the earlier demo pace (about 14 s of motion).
2. **Merge v6, relabel it to offset 8 and train** with the same settings as dagger_v5 off8.
3. **Final evaluation:** v6 off8 vs dagger_v5 off8, at least 20 trials each, fixed and alternated start positions, every trial timed.
4. **Housekeeping:**
   - commit the Servo fix
   - back up the training bags to an external drive
   - fill in the v5 trials in `experiments.ods`
