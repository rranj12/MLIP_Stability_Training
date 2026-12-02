# GemNet-T / naphthalene: Stage A vs Fu et al., and why the margin loss has not helped yet

Working notes from 2026-12-01, written for review. One pretrained model (seed 0, epoch-260 EMA,
sha256 `30ec6766…`), so every number below is from a single model.

## Summary

- **Stage A reproduces Fu et al. on accuracy and structure, and collapses early like theirs.**
  Force error 1.54 vs 1.5 meV/Å; all five Fu-style runs collapse between 7.4 and 25.8 ps
  (Fu: 8 ± 2 ps).
- **GemNet fails differently from SchNet.** There is no slow drift or twisting. A healthy-looking
  frame gets a force 10⁴–10⁸ times too large and the atoms are thrown apart in one 0.5 fs step.
  Hidden distortion is zero.
- **The first GemNet λ sweep (Langevin) was uninformative, for three measured reasons:** GemNet
  barely fails under Langevin (about 1.3 failures per 1,000 replica-ps), so mining found 0–5
  failure pairs per arm; the margin term was under 5% of the update at every λ tried; and the
  arms differed by 5 vs 6–10 failures out of 64 (p ≥ 0.17).
- **Mining and scoring now run under Nosé–Hoover in the Stage B backend**, validated against the
  Fu-style runs (60 of 64 Stage A replicas collapse within 40 ps, median 15 ps).
- **A corrected three-arm pilot (λ = 0, 30, 300) shows no benefit from the margin term.** λ = 30
  matches the control (median 15.7 vs 16.1 ps); λ = 300 is worse (10.5 ps, p = 0.001), even
  though its margin loss went to zero during training.
- **A different loss moved the spikes in a quick test:** an energy *ceiling* on the spike frame
  shrank spikes it was never trained on by 25–30×, with force error unchanged. No MD has been run
  with it yet.

## 1. Stage A vs Fu et al. (Fu protocol: Nosé–Hoover, 500 K, 0.5 fs, 5 runs, up to 300 ps)

| | Ours | Fu et al. |
|---|---|---|
| Force error, 10,000 test frames (meV/Å) | 1.54 | 1.5 |
| Time to collapse, mean ± SD (median), ps | 15.6 ± 7.3 (13.4) | 8 ± 2 |
| h(r) error, stable frames | 0.11 ± 0.02 | 0.13 ± 0.00 |
| Runs reaching 300 ps | 0 / 5 | — |

Per run (MD seed, test index): 7.4 ps (126, 6672), 11.2 (123, 857), 13.4 (125, 1428),
19.9 (127, 4367), 25.8 (124, 4385).

- No saved frame breaks the 0.5 Å bond rule (largest deviation < 0.2 Å). Each run ends when the
  simulator's temperature guard trips right after the spike, between two 50 fs snapshots; the
  collapse time is that stop time, which is also what the authors' notebook returns.
- The strict check at 0.5 Å never fires before a collapse.
- h(r) comes from 7–26 ps of data per run, so part of the error is under-sampling.

Data: `data/stageA_fu_hr.json`, `data/stageA_test_accuracy.json`.

## 2. What the failure is

Measured on a captured frame (bond deviation 0.07 Å, every pair inside the training range):

| | A real training frame | The frame before a blow-up |
|---|---|---|
| Energy (eV) | −10,490 | +752,622 |
| Largest force (eV/Å) | 3.4 | 60,904,164 |

- Reproduced in the pinned MDsim backend and the Stage B backend, single molecule, float64.
- Finite differences in float64 match the analytic force, so it is a real feature of the learned
  energy surface, and a very narrow one (0.01 Å changes the energy by hundreds of thousands of eV).
- Activations grow from about 8 to 1.1×10⁷ across the interaction blocks.
- It is still present in every Stage B model from the Langevin sweep, including λ = 100.

## 3. Why the Langevin sweep (campaign v5) said nothing

| Problem | Evidence |
|---|---|
| Too few failures to learn from | 0–5 pairs per arm over three cycles; λ = 100 trained 1,000 updates with none |
| Margin term negligible | λ·‖∇margin‖ / ‖∇labeled‖: < 10⁻⁵ for λ ≤ 0.1, 0.4% at 1, 1.6% at 10, 4% at 100 |
| Mined "bad" frames already high-energy | Stage A median gap 0.56 eV vs the 0.43 eV target; 13 of 24 pairs had any gradient |
| No power to compare arms | 5 / 64 (λ = 0) vs 6–10 / 64; best p = 0.17; five of seven arms share one early failure |

Data: `data/langevin_pilot_selection.json`, `data/langevin_pilot_margin_probe.json`.

## 4. Nosé–Hoover in the Stage B backend

`simulate.integrator: NoseHoover` with `simulate.ttime` now works for mining and tune scoring
(guarded rollouts only). The batched integrator is the same algorithm as the authors' (agreement
to 4×10⁻¹³ on a toy system). On the real Stage A model, 64 test-frame starts, bond rule 0.5 Å:

| Failed by | Stage B backend (64 replicas) | Fu-style runs (5) |
|---|---|---|
| 14 ps | 27 (42%) | 3 |
| 20 ps | 39 (61%) | 4 |
| 26 ps | 51 (80%) | 5 |
| 40 ps | 60 (94%) | 5 |

Median 15.0 ps vs 13.4 ps. 57 of 60 failures move atoms more than 2 Å in one step.
Differences from the Fu runs: starting velocities are rescaled to exactly 500 K, and a restarted
replica replays the same trajectory (no noise). Data: `data/nh_backend_validation.json`.

## 5. Nosé–Hoover pilot: λ = 0, 30, 300

Config `configs/sweep/gemnet_support_nh.yml`, campaign `naphthalene-nh-pilot-20261201-v1`.
Option 1 detector, 3 cycles × 500 updates, 128 mining replicas, 16 pairs and 8 labeled frames per
update, scoring on 64 tune starts for up to 40 ps under Nosé–Hoover (same starts and starting
velocities in every arm).

Training:

| λ | Pairs after cycles 1/2/3 | Margin loss at end of cycles 1/2/3 | Val force error (meV/Å) |
|---|---|---|---|
| 0 | 26 / 52 / 79 | not applied | 1.532 / 1.513 / 1.527 |
| 30 | 26 / 52 / 78 | 0.078 / 0.024 / 0.031 | 1.536 / 1.514 / 1.527 |
| 300 | 26 / 52 / 78 | 0.000 / 0.000 / 0.0001 | 1.618 / 1.547 / 1.539 |

Every mining cycle in every arm reached 20% failed replicas at 9–11 ps; about 80% of mined
failures are one-step blow-ups.

Scoring (failed of 64):

| λ | By 5 ps | 10 ps | 15 ps | 20 ps | 30 ps | 40 ps | Median (ps) |
|---|---|---|---|---|---|---|---|
| 0 | 1 | 13 | 30 | 44 | 61 | 63 | 16.1 |
| 30 | 2 | 12 | 31 | 40 | 58 | 63 | 15.7 |
| 300 | 4 | 29 | 42 | 54 | 63 | 63 | 10.5 |

| λ | Force error, tune (meV/Å) | Energy error (meV) | h(r) error | Hidden distortion | One-step blow-ups |
|---|---|---|---|---|---|
| 0 | 1.519 | 4.9 | 0.059 | 0 | 58 / 63 |
| 30 | 1.522 | 6.1 | 0.057 | 0 | 59 / 63 |
| 300 | 1.532 | 6.1 | 0.050 | 0 | 55 / 63 |

- **λ = 30 vs control:** no difference. 36 of 64 replicas outlast their control twin (sign test
  p = 0.38); failures by 10 ps are 12 vs 13.
- **λ = 300 vs control:** worse. Only 18 of 64 outlast their twin (p = 0.001), median paired
  difference −4.5 ps, failures by 10 ps 29 vs 13 (Fisher p = 0.005).
- **λ = 0 vs untrained:** 63 of 64 fail with a median of 16.1 ps, against 60 of 64 and 15.0 ps for
  Stage A in Section 4 (different start frames), so extra training alone changes nothing.
- The margin term was not too weak: at λ = 300 it was fully satisfied and force error stayed
  within 1% of the control at the end.
- Bond-only and combined failure times coincide in every arm; nothing twists.

The λ = 300 arm was preempted once before any update and restarted from the same weights, config
and seed. Because of that, the campaign driver marked the tune phase failed and did not write its
automatic selection; the comparison above was computed from each arm's `stability.npz`
(`data/nh_pilot/`). The h(r) values come from at most 40 ps per replica.

Not in this pilot: a bond-only margin arm, a Stage A arm on tune frames, 100 labeled frames per
update, more than one pretrained model, aspirin, and the 300 ps Fu-style test.

## 6. Ceiling-loss probe (no MD)

Loss: labeled loss + w · mean log1p(relu(E_spike − E_anchor − 2 eV)), w = 0.431 so the two
gradients start equal. Six spike frames, four trained and two held out, 300 updates.

| | Stage A | lr 1e-5 | lr 1e-4 |
|---|---|---|---|
| Three smaller trained spikes, max force (eV/Å) | 1.5e4–1.3e5 | 2.5–5.6 | 2.5–5.6 |
| Largest trained spike, max force | 5.8e8 | 1.1e6 | 4.5e4 |
| Held-out spikes, max force | 2.2e7, 6.1e7 | 1.0e6, 2.2e6 | 2.4e4, 1.7e5 |
| Val force error (meV/Å) | 1.544 | 1.534 | 1.690 |
| Val energy error (meV) | 5.0 | 5.1 | 26.4 |

It transfers to unseen spikes but does not finish the job, and lr 1e-4 overshoots into energy
holes. Five of the six frames come from the Fu-style runs, which start on test frames; no model
was kept. Data: `data/ceiling_probe.json`.

## 7. Code changes behind these results

- `src/mlipstab/mdsim_backend.py`, `src/mlipstab/md.py`: Nosé–Hoover rollout option; a restarted
  replica also gets its starting forces and thermostat state back.
- `scripts/gemnet_support.py`, `cloud/modal/gemnet_support.py`: `--template` for campaign prepare.
- `configs/sweep/gemnet_support_nh.yml`: the pilot.
- `scripts/fane_evaluate.py`: accepts a paused pretraining ledger. `cloud/modal/fane_training.py`:
  the evaluate entrypoint spawns detached.
- Tests: `tests/test_guarded_rollout.py`, `tests/test_gemnet_support.py`.

`scripts/` in this folder holds the one-off launchers and probes exactly as run. They were
launched from the repository root; two of them read their probe source from the git-ignored
`results/` tree, so treat them as a record rather than as entry points.

## 8. Open questions

- Does a ceiling term, mined under Nosé–Hoover from training starts, make simulations last longer?
- Does a larger labeled batch (Daniel used 100) change anything?
- Does any of this hold for a second pretrained model, or for aspirin?
