# GemNet-T: Stage A evaluation and Option 1 lambda sweep

This campaign uses the existing **original MD17 / Fu 10k** GemNet-T models for
naphthalene and aspirin. It does not start pretraining. Preparation refuses a
running training ledger; paused, completed and budget-exhausted runs are accepted.
Naphthalene's saved best is epoch 260; aspirin's best is resolved from its progress
file after the current extension stops. Neither molecule has additional pretrained
seeds, so this initial campaign uses **model seed 0 only**. Five MD trajectories
are replicas of that model, not five independently trained models.

## Fixed protocol

- Freeze the lowest-validation-error **EMA** checkpoint in a new campaign directory.
  Stage A, lambda = 0 and every positive lambda start from those identical weights.
  Stage B uses fresh AdamW moments: the saved raw optimizer is not paired with EMA.
  Its epsilon, weight decay and AMSGrad settings match the pretraining recipe;
  the Stage B learning rate is 1e-5.
- The loss remains `L_EF + lambda * L_margin`, with the existing 10 kT margin.
  No h(r) loss, restoring-force loss or StABlE pass is enabled.
- Option 1 changes failure collection: a bond failure **or any pair outside its
  training-distance range by more than 0.3 Å** is a failure. The bond threshold
  retains Daniel's training default: maximum training bond deviation + 0.05 Å.
  This is distinct from the 0.5 Å evaluation threshold.
- Preparation checks split overlap against the full raw MD17 coordinates and
  records raw-index membership for train/validation/test/tune. The tune split is
  1,000 unused frames, using the existing deterministic random holdout procedure.
  It is not a time-block holdout. Training uses all 9,500 NPZ frames, as Daniel's
  Stage B does; pinned upstream Stage A used 9,499 because of its loader behavior.
- Both training and selection detectors must flag zero train/validation/tune
  frames. A failure writes the audit and stops preparation; it never silently
  widens the buffer. Test frames are checked for overlap, **not used to choose
  the buffer or lambda**. The 0.3 Å buffer remains provisional for naphthalene.

The lambda grid is **0, 0.001, 0.01, 0.1, 1, 10, 100**, separately selected per
molecule. This is the repository's provisional GemNet bracket, not SchNet's tuned
grid: GemNet's supervised force loss has coefficient 1000 and uses L2MAE.

Every arm gets 3 cycles × 500 labeled updates, batches of 8 labeled frames and
8 failure pairs; 32 Langevin replicas per training rollout, up to 20 ps at 500 K.
Lambda = 0 still runs the rollouts and the full supervised budget. The validation
guardrail aborts at >15% worse force MAE than its starting model; an aborted arm
cannot win selection, and an aborted control blocks selection.

GemNet Langevin rollouts check the proposed positions **before every force call**
(0.5 fs), while retaining position snapshots every 50 fs. A failed proposal is
recorded at its actual step and that replica restarts from its initial state.
Training negatives are localized by bisection along the failed drift segment to
the valid/invalid boundary, with the same bond/support thresholds; their anchors
are retained from 500 integration steps earlier. Exact events are stored in
`failure_events.pt`, separately from uniformly sampled trajectories. Tune survival
and h(r) censoring use those events so a restart cannot masquerade as survival.
No force clipping, timestep change, or threshold relaxation is applied.

This handles the v4 crash: the frozen checkpoint produced a reproducible
~6.09e7 eV/Å force on a geometry that passed both training detectors. Its next
drift scattered one replica by ~1e5 Å, leaving no neighbors; GemNet's exception
formatter then accessed missing `Batch.id`. The spike reproduced with one molecule,
centered coordinates, nonperiodic graph construction, and float64. It remains a
model instability to measure, rather than being erased by the harness fix.

Selection uses 64 tune-start Langevin replicas, up to 100 ps at 500 K. Its
**combined** failure rule is bond deviation >0.5 Å, nonbonded collision, or any
pair outside its **training** range by >0.5 Å. This includes overly long pair
distances as well as collisions. Select the smallest lambda within one standard
error of the best failure fraction, subject to both force MAE and h(r) error within 5% of lambda = 0.
The h(r) tolerance is a predeclared experimental choice, not a Fu paper value.
Missing arms block selection. h(r), bond-only and support survival, and hidden
distortion are also saved. The inherited rMD17 dihedral indices are disabled.

## Stage A and final simulations

Use the pinned MDsim environment and the existing Fu evaluation script:
Nosé–Hoover, 500 K, 0.5 fs steps, 300 ps cap, positions every 50 fs. The five
predeclared `(MD seed, test index)` pairs are `(123,857)`, `(124,4385)`,
`(125,1428)`, `(126,6672)`, `(127,4367)`. Initial force MAE must be <0.25 eV/Å.
The seed order is inherited from the upstream simulator, including its model
initialization reseeding behavior.

The final phase measures energy/force MAE on all 10,000 test frames for Stage A,
control, and the winner. It then evaluates the selected lambda and lambda = 0 on those same five
starts. Stage A is evaluated alongside them, only after lambda selection. If lambda = 0 wins, it is
evaluated only once; do not describe it as a positive-margin improvement.

`report` uses Daniel's `fane_hr.py` for Fu-style h(r), time windows 0–10, 10–50,
50–150 and 150–300 ps when available, and strict pair checks at 0.3/0.5/1.0 Å.
These **final** strict ranges and h(r) references come from the full original MD17
trajectory, matching the SchNet report. They differ from the training-only ranges
used for hyperparameter selection. Report the bond and strict checks alongside
h(r), since the support detector is closely related to the training rule.

The smoke phase first obtains pinned MDsim forces on the first five **tune** frames,
then compares the modern Stage B backend (absolute tolerance 1e-4 eV/Å,
relative tolerance 0.5%). It measures validation accuracy, checks a finite nonzero
margin gradient on a synthetic distortion, and runs paired tiny Stage B jobs
(lambda 0 and 0.1, two replicas × 0.1 ps, five updates). These are implementation
checks, not evidence of improvement. Test evaluation follows lambda selection.

## Commands

The user authorized the naphthalene campaign on 2026-11-30. Attempts v1/v2 stopped
at smoke gates; v3 passed both tiny training runs and was stopped to include final
report corrections. No test metrics informed these corrections. Start the complete
chain with a unique attempt name:

```bash
/opt/anaconda3/envs/modal-env/bin/python -m modal run --detach \
  cloud/modal/gemnet_support.py --phase all \
  --molecule naphthalene --attempt naphthalene-support-20261130-v4 --job-hours 12
```

The detached remote chain is prepare → smoke → tune/selection → final → report.
Each phase queues the next only after success, with a separate 24-hour timeout.
A failed check stops the chain and preserves its artifacts. Each phase can also
be requested explicitly using its name; this does not advance automatically.
The optional standalone `stage-a` phase is not part of the chain.

GPU work uses A100-80GB throughout, without application-level retries (Modal may
still restart a preempted container). Every subprocess
inherits `NVIDIA_TF32_OVERRIDE=0` so the old and modern PyTorch environments use
consistent full FP32 arithmetic. Attempt v1 stopped at force parity; disabling
TF32 in both environments passed the original tolerance (maximum difference
0.000133 eV/Å versus 0.00270 previously). No lambda training ran in v1. `--job-hours`
caps each subprocess (default 6; maximum 23), not cumulative compute. At the
default cap the maximum is 4 GPU-hours for smoke, 42 for seven tune jobs, and
91 for final evaluation (one accuracy job and 15 trajectories: Stage A, control, positive winner;
only 10 if control wins). These are caps, not runtime predictions. The launched v4 allows 12 hours per long job (maximum 84 GPU-hours for tuning
and 181 for final evaluation); the scientific step counts remain unchanged.
Preparation and reporting use CPU containers. Logs are committed every minute. GPU work may
queue against the workspace quota; substantial queue delays can exhaust a phase.

## Artifacts and failures

On the `mlipstab` volume, everything is under
`results/gemnet_support/<attempt>/`:

- `manifest.json`: frozen model, source hashes, config hash and replica choices.
- `detector_audit.json`, `split_indices.npz`: false-alarm and split audit.
- `stage_a/`: copied EMA/config/scale file; pretraining files are never edited.
- `sweep.yml`, `sweep/selection.{json,md}`: resolved campaign and lambda decision.
- `final_accuracy.json`: full test energy/force MAE after selection is locked.
- `backend_check.json`: tune force parity, validation accuracy and synthetic gradient check.
- `phase_*.json`: phase status and next remote call ID.
- `jobs/**/job.json`, `stdout.log`: command, cap and completion/failure for each job.
- `fu_md/<variant>_seed0/rep*/`: trajectory, first-frame forces and failure results.
- `fu_md/hr.json`, `hr_curves.npz`: structural metrics from the final report phase.

Langevin tune metrics live under
`results/eval/gemnet_support/<attempt>/sweep/<molecule>_gemnet_t/tune/`.
Download artifacts with `modal volume get mlipstab <volume-relative-path> <destination>`.
Daniel's existing `report/schnet_results/scripts/compare.py <downloaded-hr.json>`
prints bond survival, strict survival, hidden distortion and h(r) side by side.

Each phase and job is write-once. A failed attempt is retained for diagnosis;
use a new attempt name for reruns instead of deleting or reusing trajectory files.
A killed container can leave `status: running`; its Modal call status is then the
authority. The files and offline tests do not establish GPU runtime readiness:
the data audit, backend parity check and smoke runs still need to pass on Modal.

On 2026-12-01 the user requested completion of **tune selection first**, with final
test evaluation afterward. Launch `prepare`, `smoke`, and `tune` as separate phases
for the replacement attempt; do not use the automatic `all` chain for this run.

At 05:12 PST, Modal preempted the v5 lambda=0.001 tune worker after training had
completed. Its automatic restart hit the write-once job directory, and the failed
shared driver canceled the six other evaluations. All seven 1,500-update Stage B
checkpoints survived. Recovery restarts each full tune evaluation with the same
checkpoint/config/seed in an independent detached app; interrupted trajectories
are archived under `*_preempted_20261201T1312`, never appended to or scored.
The position snapshots are diagnostic artifacts, not resumable integration states.
Recovery records are `jobs/tune_lam*_seed0_recovery1`; checkpoint hashes are checked
before and after evaluation. The original failed phase record is retained.
The launcher now collects all tune worker results before reporting any failure,
so future shared drivers do not cancel healthy siblings on the first exception.

The recovered v5 sweep completed on 2026-12-01 at about 09:55 PST and selected
**lambda=0**. All seven arms retained 1,500 training updates and completed
64 tune trajectories of 100 ps. Survivors for lambda 0, .001, .01, .1, 1, 10,
and 100 were 59, 55, 54, 54, 57, 57, and 58 respectively. Lambda=10 reduced
h(r) error by about 6.3% versus control but had more failures; lambda=1 exceeded
the 5% h(r) eligibility limit. No positive lambda wins the fixed selection rule.
`phase_tune_recovery.json` and `sweep/selection.json` record completion; the
original failed phase remains as provenance. Final testing was not started.
The local report and independent artifact audit are under
`results/gemnet_support_launch/v5_completed/`.
