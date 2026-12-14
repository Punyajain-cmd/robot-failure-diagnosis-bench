
# RFD-Bench v2.1 (folder v2/): experimental physics pilot (NOT a production robotics benchmark)

**Status:** experimental v2.1 pilot (12 Dec 2026 build, public release 14 Dec 2026). Synthetic **MuJoCo** episodes (CPU only): an SO-101 arm pick-and-lift and an 8-DoF quadruped. This measures whether a model can read a telemetry table (plus a few frames) and attribute a failure or a sim-to-sim gap to a cause. It is **not** real-robot data and not a measure of real-world robot competence.

License: **CC-BY-4.0** (original synthetic data; same as [RFD-Bench v0](https://huggingface.co/datasets/punyajain/rfd-bench-v0)). Code: MIT. The SO-101 model comes from MuJoCo Menagerie (Apache-2.0).

Dataset on Hugging Face (with the 761 frame PNGs and Parquet files): https://huggingface.co/datasets/punyajain/rfd-bench-v2

## Task
Given the episode prompt (success contract or twin-engine description, a telemetry table with some channels missing, an outcome line) and optionally frames, choose **one option letter**: the primary cause, or *insufficient evidence*. Exact-match accuracy; abstention is a scored option.
- **F track (fault diagnosis):** one SO-101 episode. Causes: low_friction, heavy_payload, weak_actuator, hidden_obstacle, encoder_bias, no_failure, insufficient_evidence. Every row is re-simulated (nominal succeeds, faulted fails, repairing only the primary fault succeeds, distractor alone is harmless).
- **G track (sim-to-sim gap):** twin episodes, same MJCF, same commands, a reference engine vs a hidden candidate engine. Causes: contact_stiffness_mismatch, contact_tuning_residual, passive_dissipation_ignored, effort_limit_ignored, integrator_drift, grasp_contact_model, no_gap. Includes "tracking looks better" trap rows. The G categories are **MuJoCo-internal emulations** of engine differences.

See `SPEC.md` for the full design.

## Public release counts
| Split | F | G | Total |
|---|---|---|---|
| train | 83 | 19 | 102 |
| validation | 19 | 13 | 32 |
| test_public | 39 | 39 | 78 |
| **Total public** | **141** | **71** | **212** |

Frames: 761 PNG files (about 15 MB) are hosted on Hugging Face, not in this repo; each row lists relative paths under `frames/` ( abstain rows under all-NA telemetry keep only the first two frames).

**Gold answers are included for all public splits, including `test_public`**, following the v0 convention (v0's public test also carries gold labels). Scoring on the private test is not available in this release.

## What is withheld
- **test_private** (F 41, G 18) and the **N family** (26 traces from a real Newton 1.8 engine, expert-labelled): not released. They are held out so the benchmark can still be scored without contamination. Only `heldout_proof/private_test_MANIFEST.sha256` (row id + sha256 of the prompt text, 85 rows) is published as proof the private split exists.
- Labels, causal-check records and full telemetry of private rows, and frames of private rows.
- Hidden causes and simulator metadata of public rows (not in the files).
- The episode generator (it is deterministic, so releasing it would let anyone regenerate the private rows). It will be released if the private split is retired.
- Per-row model predictions.

## Known open shortcuts (honest audit, v2.1 numbers)
Accuracy of probes/baselines (train+val fit; chance .143). F is 39 public rows and 41 private rows; G-only is 39 public and 18 private rows, so each row is 2.6 to 5.6 points. From `aggregate_results/report.json`, `eval_subsets_v21.txt`, `subsets_v21.json`.

| F track | test_public | test_private |
|---|---|---|
| majority | .154 | .146 |
| option-only (TF-IDF LR) | .077 | .073 |
| gold-position | .154 | .122 |
| length | .256 | .293 |
| metadata | .308 | .244 |
| **mask-only** | **.308** | **.268** |
| oracle timing step (upper bound) | .154 | .293 |
| **final row only** | **.590** | **.659** |
| frames only (thumbnails) | .487 | .463 |
| hand rule | .333 | .390 |
| **feature gradient boosting** | **.564** | **.537** |
| feature LR | .487 | .366 |

Leave-one-family-out (public rows): feature GB .631, metadata GB .305, timing GB .149, length GB .319, frames-only .39.

| G track (MuJoCo emulation only) | test_public | test_private (G only, n=18) |
|---|---|---|
| majority | .154 | .167 |
| option-only | .103 | .333 |
| metadata / length | .128 / .128 | .167 / .167 |
| gold-position | .154 | .167 |
| mask-only | .154 | .111 |
| **oracle timing step (upper bound)** | **.333** | **.389** |
| **final row only** | **.538** | **.500** |
| **hand rule** | **.615** | **.556** |
| **feature gradient boosting** | **.667** | **.611** |
| feature LR | .385 | .333 |

G leave-one-family-out feature GB (public): .803. Of 53 trap rows (all splits, per report.json) the rule reader gets 26 right. On the private N family alone the rule reader gets .538 and feature GB .346.

**Open shortcuts, plainly:**
1. **F mask-only (.308 public / .268 private) is still above majority.** Mask D (all-NA logger blackout) is a two-label bucket by construction (abstain or SUCCESS), so the floor for this design is about .29; it cannot be fully removed without redesign.
2. **G oracle timing (.333 / .389 vs majority .154):** the hidden earliest-divergence step carries category information (it is an oracle upper bound, not visible to models).
3. **G is easy for hand rules and features** (rule .615 / .556, feature GB .667 / .611, LOFO .803). Do not read G accuracy as deep physical reasoning.
4. **F final-row (.590 / .659) and feature GB (.564 / .537)** show many F rows are solvable from the last telemetry row alone. Frames-only is .487 / .463 because post-lift frames genuinely show the outcome.
5. **Abstain twins:** hidden-cause leave-one-family-out recovery is .296 (n=27, chance .5), i.e. at or below chance, so the abstain label holds on these rows.
6. **Small n**, wide CIs; F generation is not bit-reproducible; the pilot-amplitude Sesame trot is chaotic (only a small-amplitude trot family is used); the G categories are emulations, and the N family (real engine) is private.
7. **Probe nondeterminism:** re-running the evaluation changes some G metadata-probe values by a few points (Python hash randomisation); the numbers above were reproduced exactly except those.

v2.1 fixed these v2 leaks: F gold-letter and mask cycling, logger-truncation text, G grasp-only singleton families, and late frames that revealed abstain-row causes (details in `SPEC.md` section 9).

## Files
| Path | What |
|---|---|
| `data/jsonl/{train,validation,test_public}.jsonl` | the 212 public rows (id, track, robot, scenario, family, split, mask, prompt, options [[letter, text], ...], frames, answer, cause) |
| `data/parquet/`, `frames/` | on Hugging Face only (viewer files and the 761 public frames) |
| `SPEC.md` | design, taxonomy, controls, known issues |
| `code/score.py`, `code/validate_public.py` | public scorer and validator |
| `reference/evalall_reference.py` | the probe/baseline script that produced the audit (needs the private split to run in full) |
| `aggregate_results/` | aggregate probe results only |
| `heldout_proof/` | sha256 manifest of the private rows |

## Related
- RFD-Bench v0 (text traces): https://huggingface.co/datasets/punyajain/rfd-bench-v0
- EmbodiVerse (arXiv 2612.04362): agent-adaptation benchmark under hidden disruptions; RFD-Bench v2 is complementary (post-hoc attribution, abstention, engine gaps as causes).
- SIMPLER (Li et al., CoRL 2024): the real-to-sim evaluation protocol applied sim-to-sim here.

© 2026 Punya Malaiya Jain.

## Quick start
```bash
cd v2
pip install -r ../requirements.txt
python code/validate_public.py --root .   # checks on the 212 public rows (frame checks need the HF frames/ folder)
python code/score.py --episodes data/jsonl/test_public.jsonl --pred preds.jsonl
```
Or download everything including frames: hf download punyajain/rfd-bench-v2 --repo-type dataset --local-dir rfd-bench-v2
