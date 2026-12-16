# Demonstrations vs DAgger corrections: effectiveness analysis (draft, 5 Dec 2026)

**Question:** does a diffusion pick-and-place policy on the UR3 improve more from extra VR **demonstrations** (d) or from VR **corrections** of the running policy (c, DAgger)? This note answers it in terms of task success and operator effort.

**Scope:** robot results from `experiments.ods` (screenshot of 5 Dec) plus the dagger_v5 off8 result reported on 5 Dec, and operator time measured from the training bags. **The new demonstrations demo124–142 (round 3 of the demo branch) are not included yet;** this section will be revised once they are recorded and evaluated.

Status: draft for internal review. Numbers marked *to confirm* need a check by the operator.

## 1. Models compared

All models use the same 31 baseline demonstrations and the same 5 validation demos (47, 56, 64, 74, 85). Policy type: diffusion.

| Model | Training data | Branch | Notes |
|---|---|---|---|
| v3 | 31d | baseline | |
| v4 | 31d + 13d | demonstrations, round 1 | |
| v5 | 31d + 13d + 13d | demonstrations, round 2 | |
| dagger_v3 | 31d + 12c | corrections, round 1 | corrections of v3 |
| dagger_v4 | 31d + 12c + 12c | corrections, round 2 | corrections of dagger_v3. The ods column is titled "31d + 13c + 13c"; the actual count is 12 + 12. |
| dagger_v5 off8 | 31d + 12c + 12c + 12c | corrections, round 3 | corrections of dagger_v4 off4. Actions relabeled 8 frames (267 ms) ahead; fixed backend; 10 DDIM steps. |

## 2. Robot results

A trial counts as a success only if all three phases succeed: **pick**, **bring to goal** and **place**.

| Model | Trials | Pick | Bring | Place | **All 3** |
|---|---|---|---|---|---|
| v3: 31d | 14 | 6 | 2 | 2 | **0/14 (0%)** |
| v4: 31d + 13d | 13 | 5 | 6 | 4 | **1/13 (8%)** |
| v5: 31d + 13d + 13d | *to confirm* | | | | **2 successful episodes;** the rest behaved about like 31d (operator note; per-trial scores not recorded) |
| dagger_v3: 31d + 12c | 14 | 10 | 13 | 3 | **2/14 (14%)** |
| dagger_v4: 31d + 12c + 12c | 14 | 9 | 13 | 9 | **6/14 (43%)** |
| dagger_v5 off8: 31d + 12c + 12c + 12c | 13 | 13 | 13 | 11 | **11/13 (85%)** |

The dagger_v5 off8 episode time is **32.4 s on average (SD 2.0) over 4 timed trials** (30.6, 35.1, 32.4, 31.3 s). The other 9 trials were not timed. For comparison, the demonstrations took about 20 s.

### Statistical tests (two-sided Fisher exact test, all-3 success)

| Comparison | p |
|---|---|
| dagger_v4 vs v3 | 0.016 |
| dagger_v4 vs v4 | 0.077 |
| dagger_v4 vs dagger_v3 | 0.21 |
| dagger_v3 vs v4 | 1.0 |
| dagger_v5 off8 vs dagger_v4 | 0.046 (confounded, see section 4) |
| Per phase: bring, dagger_v4 vs v4 | **0.013** |
| Per phase: pick, dagger_v4 vs v4 | 0.26 |
| Per phase: place, dagger_v4 vs v4 | 0.13 |

### Reading

- **Extra demonstrations barely changed the policy.** v3 → v4 → v5 stays at about 0–2 successful trials. The policy rarely gets past the pick.
- **Corrections first improved "bring to goal".** In round 1, bring rose from 6/13 (v4) to 13/14 (dagger_v3), but the full task did not yet succeed more often. That is consistent with the corrections being recorded where the policy failed: after the pick, on the way to the tube.
- **After the second correction round, full-task success went up to 43% (6/14).** This is significant against the baseline (p = 0.016) and is a trend against v4 (p = 0.077). The comparison with v5 needs the per-trial v5 scores.
- **The third round with offset 8 reached 85% (11/13),** but it differs from dagger_v4 in more than the data (section 4).

## 3. Operator effort

Measured from the bags used for training only. Bad and excluded recordings are not counted, and neither are the 31 shared baseline demos. **Active time** runs from the first to the last robot movement (more than 5 mm from the start or end pose), so idle time with the recorder left open is removed. **Hands-on time** is the time the operator actually controlled the arm, i.e. the converted correction windows.

| Branch | Episodes | Recording time | Active time | Hands-on time |
|---|---|---|---|---|
| Demonstrations R1 + R2 | 26 | 516 s | 375 s (14.4 s each) | 375 s |
| Corrections R1 | 12 | 695 s | 644 s | 219 s |
| Corrections R2 | 12 | 625 s | 590 s | 77 s |
| Corrections R3 | 12 | 383 s | 361 s | 51 s |
| **Corrections total** | 36 | 1,703 s | 1,596 s | **347 s** |

There are three ways to count the operator's effort for corrections:

| Accounting | Corrections | Demos | Demos needed to match |
|---|---|---|---|
| Hands-on only | 347 s | 375 s | 0 more (already equal) |
| Operator supervises 2 runs per round, then records only corrections (estimate) | 577 s | 375 s | about 14 more |
| Operator supervises 3 runs per round, then records only corrections (estimate) | 688 s | 375 s | about 22 more |
| Operator present for every full episode (as recorded) | 1,596 s | 375 s | about 85 more |

These figures assume 14.4 s of active time per demonstration, the average of the 26 training demos. The two rows marked "estimate" describe an idealized protocol: watch the first runs to learn where the policy fails, then record only the corrections. That is **not** how this data was recorded; it should be reported as an estimate.

**In short:** for about the same **hands-on** time (347 s vs 375 s), corrections gave a much larger gain than demonstrations. The price is supervision time, if the operator has to watch every policy run.

## 4. Limitations and confounds

1. **dagger_v5 off8 differs from the others in more than the data:**
   - action labels 8 frames ahead instead of 1
   - the backend Servo fix of 4 Dec (KDL kinematics plugin removed)
   - 10 instead of 30 DDIM steps

   Its 85% cannot be credited to the corrections alone. **A fair comparison needs the demonstration branch trained the same way (v5 or v6 at offset 8) and evaluated in the same session.**
2. **Small samples:** 13–14 trials per model, with no fixed set of start positions.
3. **Phase scoring is sometimes inconsistent:** in some trials a later phase is scored 1 after an earlier phase scored 0 (e.g. dagger_v4 trials 1, 12, 13). The all-3 metric is not affected. *To confirm:* whether these were re-grasps.
4. **v5 has no per-trial scores yet.**

## 5. Next steps

1. **Fill in the v5 trials** in `experiments.ods`, and confirm which dagger_v4 variant (offset 1 or 4) the "31d + 13c + 13c" column used.
2. **Finish the demonstration round 3** (demo124+, not included here):
   - **Target operator time:** 202–313 s more, depending on the accounting.
   - **Pace:** record at the earlier pace, about 14 s of motion per demo. The first new demos were faster (8.9 s).
3. **Train the demonstration counterpart with the same settings as dagger_v5 off8:** v6, relabeled to offset 8, on the same backend.
4. **Final evaluation:** v6 off8 vs dagger_v5 off8, at least 20 trials each, with a fixed and alternated set of start positions, phases scored in order, and every trial timed.
