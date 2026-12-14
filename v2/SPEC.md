# RFD-Bench v2.1: Robot Failure Diagnosis under physical faults and sim-to-sim engine gaps

Status: experimental pilot, v2.1 (12 Dec 2026, IST). Public release 14 Dec 2026. This document describes the task, the public data and the known shortcuts. The private split and the generator are not released (see "What is withheld" in the README).

## 1. Task
Given a robot episode's **logs** (a time-aligned telemetry table with commands, encoders, torques, object/base state and contact flags, some channels missing) and optionally **frames** (rendered views), the model picks the **single primary cause** of the observed failure or discrepancy from a fixed option list, or answers `insufficient_evidence`.

Two tracks share one answer format (one option letter):
- **F (fault diagnosis).** One deployed system and one episode. The question is why the success contract failed (or whether it did not fail). The contract is stated in every prompt.
- **G (sim-to-sim gap diagnosis).** Twin episodes with the same MJCF, the same dt and the same open-loop commands. One runs in a reference engine (MuJoCo C) and one in a candidate engine whose identity is hidden. The question is which engine-level difference explains the gap. This is the SIMPLER real-to-sim protocol (Li et al., CoRL 2024) applied sim-to-sim.

Scoring is exact-match accuracy on the letter; abstention is a scored option (it is the gold answer on some F rows).

## 2. Taxonomy
**F causes:** low_friction, heavy_payload, weak_actuator, hidden_obstacle, encoder_bias, no_failure, insufficient_evidence.

**G gap categories** (each is one engine-setting change in MuJoCo, emulating a kind of engine difference):

| Label | How a row intervenes |
|---|---|
| contact_stiffness_mismatch | direct-stiffness solref=(-k,-b), refsafe off (penalty vs implicit contacts) |
| contact_tuning_residual | softer solref timeconst 0.04-0.1 (mass-dependent contact tuning) |
| passive_dissipation_ignored | dof_damping = dof_frictionloss = 0 |
| effort_limit_ignored | actuator_forcelimited = 0 (the "tracking looks better" trap) |
| integrator_drift | Euler integrator, dt x1.5-2 |
| grasp_contact_model | friction-cone family flip, impratio 1 |
| no_gap | none, or a harmless solver-tolerance change (control) |

`insufficient_evidence` is offered in every G prompt as a distractor and is never the gold answer in G.

## 3. Case generation (causal interventions)
- **Engine and robots:** MuJoCo 3.17, CPU only. SO-101 arm (MuJoCo Menagerie, Apache-2.0) and an 8-DoF quadruped (Sesame MJCF).
- **F track (SO-101 pick-and-lift):** 9 scene families (lift amount x box friction) with jittered gripper-close time, lift start, lift duration and box mass. Each cause magnitude is calibrated per scene as the smallest grid value that makes the clean scene fail, then one step stronger; numerical blow-ups are rejected. 60% of rows carry a sub-threshold secondary fault (distractor). Every row is re-simulated: the nominal scene succeeds, the faulted run fails, removing only the primary fault succeeds, the primary alone still fails when a distractor is present, controls succeed, every run stays finite.
- **Abstention (F):** heavy-vs-weak twins under evidence mask D (all telemetry logged as NA except command streams and the contact switch). Mask D is also given to no_failure rows so the mask alone is not the label.
- **G track:** scenarios `so_pick`, `so_traj`, `ses_stand`, `ses_trot` with several variants per scenario; further scenarios are held out in the private split. One engine intervention per row, and 50% of rows also carry a harmless solver-tolerance distractor. Checks: the candidate gap is at least 1x the channel thresholds (below 1x for no_gap), and reverting only the labelled setting closes the gap. A **trap** flag marks rows where the candidate tracks commands better but has a worse task score or large state divergence.
- **N family (private only):** 26 traces from a real Newton 1.8 engine, with expert labels that are not single-intervention verified. Never released.

## 4. Splits (by family, never shared across splits)
| Track | train | val | test_public | test_private (not released) |
|---|---|---|---|---|
| F | 83 | 19 | 39 | 41 |
| G (MuJoCo emulation) | 19 | 13 | 39 | 18 |
| N (real engine) | - | - | - | 26 |

Public release = train + val + test_public = 212 rows (F 141, G 71). Gold letters and causes for all public splits, including test_public, are included (same convention as RFD-Bench v0, where the public test carries gold labels and a private test is held out).

## 5. Shortcut and leak controls (reference implementation in `reference/evalall_reference.py`)
Option-only (TF-IDF LR on the prompt with the evidence removed), length/NA-count, metadata, oracle-timing (uses a hidden earliest-divergence step; an upper bound), gold-position, final-row-only, frames-only (8x6 grayscale thumbnails into gradient boosting), abstain-twin hidden-cause recovery (leave-one-family-out), and a validator for duplicate ids, family overlap, orphan frames and banned strings. The reference script needs the private split to run in full; `code/validate_public.py` and `code/score.py` run on the public release alone.

## 6. Metrics
Row-level exact-match accuracy per track and split, abstention precision/recall, trap-row accuracy (G). Set-level paired metrics (Pearson r, Spearman rho, MMRV of the task score) were computed over small policy families in the pilot but are not part of the public scorer.

## 7. Positioning vs EmbodiVerse (arXiv 2612.04362, Dec 2026)
EmbodiVerse (Li et al.) has 1,000 tasks across 143 open-world embodiments and evaluates foundation models as closed-loop agents under hidden disruptions (missing model files, sensor perturbations, command delays, locked joints, range limits). RFD-Bench v2 is complementary: it measures post-hoc **attribution** ("which cause produced this failure or gap?") with causally verified labels, includes simulator-engine gaps as a cause class, scores abstention, and ships its shortcut audit. It is a small CPU-generated pilot, not a photoreal or large-scale benchmark.

## 8. Known issues (v2.1)
1. **F mask-only floor.** Mask D is a two-label bucket by construction (blackout => abstain or SUCCESS), so a mask-only probe has a floor of about .29 (300 simulated deals: .29 public, .27 private). Measured .308 / .268.
2. **G is easy for rules and features.** Hand rule .615 / .556, feature GB .667 / .611 (G only, public / private), leave-one-family-out feature GB .803 on the public rows.
3. **G oracle timing** (hidden earliest-divergence step) reaches .333 / .389 vs majority .154: timing carries information about the category.
4. **F final-row probe** reaches .590 / .659 and feature GB .564 / .537, so the full trajectory is not required for many F rows. Frames-only reaches .487 / .463 (leave-one-family-out .39) because post-lift frames are genuine physical evidence of the outcome.
5. **Small n.** Test splits have 39 public rows per track; all probe numbers have wide CIs (one row is 2.6 points).
6. **Emulation, not Newton.** G categories are MuJoCo-internal emulations of engine differences. Real-engine rows exist only in the private N family.
7. **Chaotic Sesame trot.** The pilot-amplitude trot is chaotic (a harmless solver change alone moves the gait past threshold); only a small-amplitude trot family is stable and is used.
8. **Non-bit-reproducible F generation** (rendering/simulation nondeterminism); the released F rows are the stored ones.
9. **Probe nondeterminism.** Re-running `evalall.py` changes the G metadata-probe numbers slightly (e.g. the G leave-one-family-out metadata number moved .225 to .239 and G+N metadata GB .154/.182 to .128/.205 between runs) because of Python hash randomisation in the metadata features; all other reported numbers were reproduced exactly.
10. **N labels** are expert labels, not single-intervention verified, and the real engine lacks torque and contact-force channels.

## 9. Leak fixes applied in v2.1 (from v2)
- F gold letters and A/B/C masks were cycled in generation order against the cause cycle; both are now dealt evenly per split and cause. Logger-truncation text no longer rules out abstention (same truncation distribution in mask D).
- G grasp-only families had a single grasp row each ("so_pick and early divergence => grasp"); the other six categories were added to each (+24 rows, all causal checks passed).
- On mask-D rows only the first two frames are released, because later frames recover the hidden cause of abstain rows.
