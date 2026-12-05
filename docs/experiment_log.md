# Ongoing experiment log

> **Historical log of the GemNet-T work (2026-11-25 to 2026-12-01).** The "Current status" section
> below was last updated on 2026-11-26 and does not describe the final SchNet study. For the final
> method and results see the [README](../README.md) and
> [report/thermostat_results/](../report/thermostat_results/).

Last updated: 2026-11-26. Append dated entries as experiments finish; keep this
status summary current. This is the teammate handoff record. Detailed binaries,
logs and metrics live in ignored `results/` locally and on Modal volume `mlipstab`;
the essential decisions and results are recorded here so they can travel with Git.

## Current status

- **Correction resolved at the paper-table level:** the PDF attached to the October
  29, 2024 EIC revision retains GemNet-T/naphthalene **8 ± 2 ps**, force MAE
  **1.5 meV/Å**. Its supplement contains code/configs but no trained checkpoint,
  and differs from current GitHub (including energy-loss MSE versus MAE). Exact
  checkpoint/run provenance is still missing. No further compute is authorized.
- The capped original-MD17 one-epoch EMA checkpoint MD diagnostic completed:
  **20 ps, one trajectory, zero detected bond failures and zero failure pairs**.
  Largest saved-frame deviation **0.21695 Å**, below the benchmark's **0.5 Å**.
  Independent CPU trajectory/time/metric audit passed. Approximately **18.45 min
  GPU runner time / $0.77 GPU compute**. **No further training or sweep is authorized.**
- Paper-baseline replication configs are prepared and statically validated:
  [setup, cost scenarios and remaining prerequisites](fane_reproduction.md).
  Original MD17 data/environment preparation and the **single-epoch timing pilot
  completed**: 9,499 updates, **23.03 minutes GPU function time**, approximately
  **$0.96 GPU compute** including the failed import attempt (CPU/RAM extra).
  Validation force MAE: **17.64 meV/Å**. CPU checkpoint/ASE inference passed.
  All pilot apps are stopped. This is not a converged baseline or an MD result.
- Full sweeps have **not** been launched. Only bounded GemNet-T/naphthalene smoke
  tests are authorized so far. Aspirin and independent campaign seeds 0–2 remain unrun.
- GemNet-T uses the full 1,891,025-parameter architecture, not a reduced toy model.
- Seed-isolated pretraining, fixed update budgets, matching optimizer restoration,
  fixed GemNet scaling factors, checkpoint reload and short evaluation have passed.
- Progress logging and partial-trajectory persistence are **verified on GPU**, including
  post-timeout recovery. The earlier **rMD17 20 ps / 30-minute-capped** diagnostic preserved
  **19.155 ps per replica**, two replicas, **zero failures**. Timeout occurred before
  training or evaluation; **0/4 updates** were reached. App `ap-SSODGspmlyG82BVDbHHj6o`
  is confirmed stopped. Active margin on naturally collected failures remains
  **unverified**. A subsequent synthetic bond-distortion diagnostic verified the
  gradient direction and matched optimizer updates; its mixed-loss benefit at
  lambda 1 was negligible. Details and limitations are recorded below.
- Latest local suite: **60 tests passed**, including progress/partial-snapshot regressions.
  The subsequent distortion/loss/optimizer targeted check passed **17 tests**.
- Fixes, configs, tests and this handoff were committed and pushed as `6ffeab0` on
  `fix/margin-scale-and-bond-only-eval`. The final 20 ps diagnostic outcome below
  is included in a follow-up documentation commit. The new reproduction pilot is
  tracked in the entry below; full training and all sweeps remain prohibited.

## 2026-11-26 — Proposed supplement-based baseline budget (not authorized)

- User requested next steps and cost while awaiting the authors' weights; no launch
  is authorized. The author email remains an unsent draft on our side.
- We can prepare a supplement-based baseline from scratch with explicit **MSE
  energy loss**, original MD17, full GemNet-T, batch 1, force L2MAE weight 1000,
  energy weight 1, AdamW/scheduler/EMA settings as released. Do not resume the MAE
  pilot and describe it as training from scratch under the supplement recipe.
- Before execution, separately prepare/verify the supplement dependency pins,
  declare the source of missing scale JSONs, and preserve per-epoch checkpoints
  plus validation metrics. Predeclare model selection using validation, not the
  checkpoint with the earliest MD failure. Retain corrected coordinate handling
  in evaluation and disclose the source differences. No existing executable
  config or environment has been changed by this planning step.
- Proposed first gate: **up to 20 epochs or 8 GPU hours**, then a separately
  capped baseline check on five fixed held-out starts up to 20 ps each. Keep
  Stage B off. This is a learning-curve/short-MD pilot, not a converged paper
  reproduction or a test of our loss. Review validation progress before extending.
- Modal rates rechecked November 26 at https://modal.com/pricing. A100 80 GB,
  four requested CPU cores and 16 GiB RAM give a resource-rate estimate of
  **$2.814912/hour**. Actual billing includes startup/shutdown and may vary with
  resource usage; credits, storage and separate preparation are excluded.
  Extrapolating the existing 1,381.670-second epoch: 10 epochs **3.84 h / $10.80**;
  20 **7.68 h / $21.61**; 50 **19.19 h / $54.02**; 100 **38.38 h / $108.04**.
  Supplement-environment throughput is not measured; refresh timing before
  relying on these estimates. The 8-hour training cap is about **$22.52** of
  those resources, not a complete cloud-billing cap.
- Five 20-ps trajectories extrapolate to **1.54 h / $4.33** if all survive,
  suggesting an approximately **$30 initial planning allowance**, including
  modest overhead, subject to implementing separate runtime caps. Full five-by-
  300-ps evaluation could add **23.06 h / $64.91** if all survive. Evaluation
  speed can change with checkpoint/trajectory; these are estimates, not caps.
- Seven A100 days would cost roughly **$473** including these CPU/RAM resources;
  it is not equivalent to the paper's seven-day V100 budget. The paper's 2,000
  epoch maximum would extrapolate to **768 h / $2,161** absent early stopping,
  exceeding seven days and not representing a recommended or expected spend.
  No measured convergence curve supports a guaranteed final training cost yet.

## 2026-11-26 — Revision PDF and supplement obtained

- The user's revision-specific OpenReview links succeeded. Downloaded the
  October 29, 2024 EIC attachment PDF and ZIP; hashes and sources are recorded in
  [the revision audit](fane_reproduction.md#october-2024-revision-obtained-2026-11-26).
- **Table 3, page 8 retains GemNet-T/naphthalene 8 ± 2 ps and 1.5 meV/Å.**
  Text extraction and a rendered-page visual check agree. The older suggestion
  that the correction may have removed this reported result is now resolved:
  the revised publication retains it. This does not prove which MD17 runs were
  rerun or explain why our unmatched one-epoch checkpoint survived 20 ps.
- The document is materially revised: Table 8 Water-1k GemNet-T stability changed
  from 6 ± 7 to 391 ± 132 ps. Do not generalize that change to naphthalene.
- The supplement has 95 source/config files after excluding directory/macOS
  metadata entries, and no checkpoint, run logs, trajectories or scale JSONs.
  It lacks coordinate wrapping and defaults GemNet energy loss to MSE; current
  GitHub explicitly uses MAE. Dependency pins differ too. Both sources retain the
  checkpoint-selection ambiguity. The exact published run remains unidentified.
- Revised the unsent author request to ask for the actual evaluation weights and
  config, resolve source differences, and obtain the five initial conditions and
  failure times. No training, MD, cloud jobs or messages were launched/sent.
- The prior search entries below are historical; their PDF-access/unknown-table
  statements are superseded by this entry. No extra PDF upload is needed now.

## 2026-11-26 — Search for corrected paper and published checkpoint

- Rechecked public sources without launching compute. The corrected TMLR PDF
  remains behind OpenReview browser verification; **whether 8 +/- 2 ps survives
  the correction is still unknown**. Further paid runs remain on hold.
- GitHub API confirms upstream main unchanged, only one branch and no releases.
  Its only checkpoint files are the SchNet/water example. The linked Zenodo
  release supplies data, not an advertised naphthalene checkpoint. Inspected all
  11 public issue bodies; none provided the missing weights or corrected result.
- Recorded the released GemNet training recipe and the unresolved 2,000-paper /
  10,000-YAML epoch cap difference. The actual published model's training duration,
  seed, checkpoint identity and MD starts are still missing.
- Found and locally confirmed an additional upstream selection ambiguity:
  `update_best` saves on worsening force MAE as well as improvements. A dummy
  invocation of the parsed method confirmed the behavior; no model or dataset
  was loaded. This was not exercised by our one-epoch pilot's single validation,
  and is not evidence about the cause of the paper's 8 ps result. Code unchanged.
- Detailed source links are in [the reproduction audit](fane_reproduction.md#public-artifact-and-training-audit-2026-11-26).
  Prepared an author request, **not sent**. The useful
  user action is to obtain the latest TMLR PDF after normal browser verification;
  author clarification may still be needed for the checkpoint/run provenance.

## 2026-11-25 — Correction audit and gradient-check explanation

- Confirmed the official 2024 correction wraps periodic coordinates before
  neighbor-graph construction. Our upstream pin contains it. Access to the
  corrected OpenReview paper remains blocked, so whether the old GemNet-T
  naphthalene **8 +/- 2 ps** table entry changed is **not yet verified**.
- Recomputed a central finite difference from the saved synthetic GemNet
  diagnostic: **4.0830672**, versus autograd's **4.0834300**, a **0.0088863%**
  relative discrepancy. The negative-gradient perturbation lowered margin loss
  and increased the mean distorted-minus-anchor energy gap. This verifies local
  behavior at one point/direction/step size, not MD stability improvement.
- The synthetic diagnostic used the earlier rMD17 checkpoint and an enlarged
  active margin. Four matched mixed-loss updates at lambda 1 showed negligible
  benefit; natural failure-pair training remains unverified.
- Details, source links and limitations are in
  [the reproduction notes](fane_reproduction.md#numerical-evidence-from-the-saved-diagnostic).
  No experiment was launched. Daniel's message is draft-only; nothing was sent.

## 2026-11-25 — Capped MD on the original-MD17 pilot checkpoint

- User authorized a capped MD diagnostic before spending more on training. This
  evaluates the **one-epoch EMA checkpoint**, not the converged published model.
- One predeclared trajectory: requested seed 123, original-MD17 test index 857,
  upstream `OCPCalculator`, `NoseHoover` and `Simulator` initialization, 500 K,
  0.5 fs, `ttime=20`; up to **40,000 steps / 20 ps**, saved every 100 steps/0.05 ps.
  The authors' released implementation remains pinned and unmodified. The small
  runner adds observation, budget enforcement and early exit on measured bond failure.
- GPU hard cap **1,800 s**, internal wall stop **1,650 s**, no automatic retries;
  maximum GPU compute approximately **$1.25**, plus CPU/RAM. CPU reference preparation
  precedes GPU allocation; trajectory/log snapshots are committed every 30 seconds.
- `scripts/fane_md_smoke.py` prepares the full original MD17 reference from the
  official `md17_naphthalene.npz` URL, checks sample coordinates/labels and original
  frame IDs against the released LMDB splits, and records its SHA256. Reference
  lengths use all reference frames and the exact notebook periodic-distance helper.
  Topology uses the first simulation structure and the notebook's ASE NeighborList
  defaults. Failure is **max bonded deviation >0.5 Å**, at saved-frame cadence.
- Two metric regression tests passed: periodic boundaries/strict threshold/terminal
  failure detection, and maximum deviation across bonds against reference means. A CPU post-run audit
  will independently compare trajectory frames, bond records and thermodynamic times.
- Two upstream details are made explicit: calculator construction reseeds from the
  training config (seed 0), so we preserve the authors' initialization order and
  save actual initial momenta. The notebook loop omits the last saved frame; our
  detector includes it, and the audit reports the literal notebook value separately.
- This is a **shortened benchmark-protocol diagnostic**, not the paper's five
  trajectories up to 300 ps or a replication of its reported 8 ± 2 ps result.
  Environment/hardware/seed provenance and the 2024 code/paper correction caveats
  remain. No margin training is part of this run; if a bond failure occurs, save
  its frame and preceding saved frame for later investigation.
- **Result: no detected failure through 20.000 ps** (40,000 MD steps, 401 saved
  frames including the initial frame). This is a right-censored observation at
  the configured horizon, **not a failure time of 20 ps**. The largest measured
  bond deviation was **0.216945365 Å at 18.7 ps**, below 0.5 Å. No temperature
  guard/numerical error occurred, no failure-pair file was created, and **zero
  training/margin updates** were performed. Neither full training nor a sweep ran.
- Runner elapsed **1,106.792 s / 18.45 min**, below the 1,650 s internal and
  1,800 s hard caps. Rate-based GPU compute estimate **$0.7681**, excluding
  CPU/RAM, startup/shutdown, storage and credits; this is not an invoice.
- Independent CPU audit passed: all **401** trajectory frames match online bond
  records, step indices and thermo-log times agree, and the full-reference criterion
  detects no failure. The literal notebook loop also detects no failure; its
  numeric horizon value is 20 ps. Checkpoint SHA256 matches the original downloaded
  EMA artifact: `a4052ed4efc2ac6451655fa9cb4410e8a5e11c63ff891aac7836343f8782f9ae`.
- Original reference: **326,250 frames**, official file SHA256
  `8939b910d1e91870db7515baa9d49d23169fdf8108687c4c0659afe38a6f053d`.
  Cross-checks against original frame IDs, positions, atom identities, forces and
  energies in all three released splits passed. No extra full test-MAE pass was
  run; the 17.64 meV/Å number remains the earlier **validation** result.
- Artifacts on volume `mlipstab` and under ignored local `results/`:
  `results/reproduce/fane_gemnet_t_naphthalene/md_smoke_seed123_init857_20ps/`.
  Includes `atoms.traj`, `thermo.log`, `bond_progress.jsonl`, initial/final state,
  checkpoint/reference provenance, `result.json`, and `audit.json`.
  App: `ap-9Ye6V7M34Q53qG3zRA2OPj`.
- The client reported completion while a status snapshot still showed teardown
  containers. An explicit stop request confirmed the app had already stopped at
  **23:38:58 America/New_York**; final status is **stopped, zero tasks**. Entire app
  lifetime was 21 minutes including CPU preparation/audit, below the 30-minute GPU
  allowance. The $0.7681 estimate covers active runner time, not container overhead.
- Interpretation: this **did not reproduce the older paper's ~8 ps failure**.
  It tests the authors' MD recipe on our **one-epoch checkpoint**, one initial
  structure, and a shortened horizon. It does not establish the behavior of a
  converged model or an improvement from our loss. Hold off on additional paid
  training while reconciling the 2024 paper/code correction; more training is
  not guaranteed to produce failures. The user explicitly expressed concern
  about the project's assumed failure case; that uncertainty remains unresolved.

## 2026-11-25 — Original MD17 environment and one-epoch timing pilot

- Authorization: prepare the original MD17 naphthalene data and environment,
  then run exactly one GemNet-T epoch; at most one GPU hour, no full training or
  lambda sweep. This tests training throughput and checkpoint production. It
  performs **no MD simulation** and cannot reproduce the reported failure time.
- Added a separate Modal runner, `cloud/modal/fane_pilot.py`, and isolated-environment
  script, `scripts/fane_pilot.py`. They use pinned upstream MDsim, the authors'
  checksum-verified preprocessed release, batch size 1, seed 0 and standard loss.
- Data checks and a full-model energy/force backward pass run on CPU before GPU
  allocation. Initially the GPU function had no automatic retries and a hard
  3,600-second timeout, with a 3,450-second subprocess stop; the corrected attempt's
  reduced caps are recorded below. Logs and
  partial outputs are committed to the volume every 30 seconds.
- First image build was rejected because modern Modal no longer accepts Python
  3.9 as its host runtime; **zero GPU time** was used. The historical environment
  now runs in an isolated Python 3.9.23 environment within a Python 3.11 Modal host.
- Corrected an earlier documentation error: the upstream README specifies
  `pyg-nightly==2.0.5.dev20220418`. ASE master remains historically unpinned;
  the pilot explicitly selects ASE 3.22.1. Torch remains 1.11.0+cu113.
- CPU build checks resolved TensorBoard 2.9.1's protobuf requirement with
  protobuf 3.19.6, then caught missing `libcusparse.so.11`. Added NVIDIA's CUDA
  11.3 cuSPARSE 11.6.0.109 and cudart 11.3.109 runtime packages. Upstream imports
  pass without changing its model/training source; failed builds used no GPU.
- The first CPU download was stopped at approximately 40 MB/min. Confirmed
  Zenodo supports HTTP ranges and switched to eight disjoint ranges, checking
  each response range/length and the published MD5 of the entire assembled file.
  This preserves the authors' released data and avoids regenerating a different split.
- Data download/checksum and CPU model checks passed. Stored counts are
  9,500/500/10,000; upstream exposes **9,499/499/9,999** because the release's
  LMDB length is the last index. Preserved the original behavior and verified
  NPZ/LMDB sample agreement, finite arrays and the 1,891,025-parameter model's
  energy/force backward pass.
- The first GPU attempt failed during import, **before any optimizer update**:
  GPU runtime did not resolve cuSPARSE through the build's loader cache. Its
  recorded function work lasted 2.479 s. Added an explicit CUDA 11.3 library
  search path and retained that failed attempt under `pilot_seed0/`.
- The corrected attempt uses `pilot_seed0_retry1/`, a **3,300-second hard GPU cap**
  and 3,150-second subprocess stop. Reserved 300 seconds for the first failed
  invocation/startup, keeping the combined GPU allowance below one hour. No
  automatic retries; both attempts use seed 0 and only the second reaches training.
- **Completed:** exactly **one epoch / 9,499 updates**, batch 1, model seed 0,
  NVIDIA A100-SXM4-80GB. Upstream training+validation loop: **1,362.635 s**;
  training subprocess: **1,380.070 s**; successful GPU function: **1,381.670 s**.
  Successful + failed recorded GPU-function work totals **1,384.149 s / 23.07 min**,
  approximately **$0.9606 GPU-only** at $0.000694/s. These are measured code runtimes
  and rate-based estimates, not an invoice; container startup, CPU/RAM, storage and
  credits are separate. Cumulative GPU use stayed comfortably below the one-hour cap.
- EMA checkpoint validation on 499 examples: force MAE **0.017642864 eV/Å
  (17.642864 meV/Å)**, energy MAE **0.048213615 eV**. This is validation accuracy
  after one epoch, not the paper's final test result or evidence of convergence.
- Reloaded the EMA checkpoint through upstream `OCPCalculator` on **CPU** and
  predicted finite energy/forces for one test structure (18×3 forces). All saved
  raw optimizer tensors were finite and all state step counters were **9,499**.
  **0 MD steps; 0 margin updates; no full training or sweep.**
- Artifacts: volume `mlipstab`,
  `results/reproduce/fane_gemnet_t_naphthalene/pilot_seed0_retry1/` (same relative
  path under ignored local `results/`). Includes raw optimizer checkpoint, EMA
  checkpoint, resolved configs, pip freeze, GPU identity, complete train log,
  `result.json` and `cpu_checkpoint_verification.json`. Data provenance/validation
  are under `data/forces_not_enough/md17/naphthalene/10k/` on the volume.
- Training app `ap-6Z5bqxkgwjrM0ZVsRCTJBk`, CPU verification app
  `ap-rpHM9Qu10g0XtfaQ62YLDc`, and all setup/failed apps are **stopped, 0 tasks**.
- Verification: actual upstream one-epoch GPU train/validation, CPU reload and
  single-point ASE inference, Python compilation, cap/one-epoch/CPU-only-verification
  configuration checks and `git diff --check`. Existing unrelated tests were not rerun.
- Measured planning scale: roughly **38 hours / $95 GPU compute per 100 epochs**
  at this pace, before CPU/RAM. This does not predict epochs to convergence.
  Full training and MD evaluation need a separate budget/authorization.
- Replication status: training protocol closely matched; **MD simulation not run**.
  Later MD is configured for the authors' 500 K Nosé–Hoover, 0.5 fs, five test starts
  and 300 ps horizon. Full-reference bond means and the audited failure-metric runner
  still need preparation. Python patch/ASE/hardware/seed provenance and the 2024
  corrected-code versus older-paper result remain disclosed differences.

## 2026-11-25 — Proposed training budget after timing pilot (not authorized)

- **On hold after the capped MD result above:** the 20-ps diagnostic produced no
  failures. Reconcile the paper/code correction before acting on this proposal.
- User requested an estimate/recommendation only; **do not launch**. No new
  training, simulation or sweep was started, and no execution config was changed.
- At approximately 23 minutes/epoch, one model/seed costs about $2.81/hour with
  the same A100 80 GB, four CPU cores and 16 GiB RAM allocation, using current
  [Modal rates](https://modal.com/pricing). Before credits, storage and overhead:
  20 epochs ≈7.7 h/$22; 50 ≈19.2 h/$54; 100 ≈38.3 h/$108; 200 ≈76.7 h/$216.
  MD evaluation is additional and its matching-protocol throughput is unmeasured.
- Recommendation: an **8-GPU-hour first block**, with approximately **$25** reserved;
  review validation MAE and learning-rate history, then consider extensions up to
  **48 GPU hours total / approximately $140**, roughly 125 epochs at this pace.
  These are proposed spending limits, not a convergence forecast or authorization.
- Preserve the original optimizer, EMA and LR schedule and resume the matching
  raw training checkpoint. Judge progress on validation, allowing LR reductions
  to work; do not select checkpoints by whether they fail quickly in MD. Select
  the EMA checkpoint by validation before final held-out test/MD evaluation.
- One epoch's 17.64 meV/Å validation MAE does not establish how long it takes to
  approach the older paper's 1.5 meV/Å final **test** result. Neither 100 nor 200
  epochs is guaranteed sufficient. Seven days on this allocation would be about
  $473 including requested CPU/RAM, and is not the same hardware budget as seven
  V100 days. Reconcile the corrected paper/code version before a larger commitment
  or a strict replication claim. A class-project comparison can proceed with a
  disclosed training budget, but that alone does not reproduce the paper's baseline.

## 2026-11-25 — Repository and experiment direction

1. Pulled/merged main into `fix/margin-scale-and-bond-only-eval`; local merge commit
   `e961c22`. Preserved work on the current branch.
2. Reviewed the codebase around the user's research question: force accuracy versus
   MD stability, with “Forces Are Not Enough” as a motivating paper supplied locally.
   A smoke test is an execution check, not evidence of a paper-level improvement.
3. Selected GemNet-T on rMD17 naphthalene and aspirin for the next configured studies.
   Lambda selection is per molecule; the current code/config does not establish a
   transferable optimum across molecules.

## 2026-11-25 — Control budget, seeds and sweep preparation

- Stage B gained `fixed_budget`: lambda zero and nonzero arms receive the same
  planned number of updates, including supervised updates when the failure buffer
  is empty. Low failure fraction or a satisfied margin no longer ends a fixed-budget run.
- The validation-force-MAE guardrail can still stop a run and restore the previous
  cycle's weights. Histories distinguish planned, attempted and retained updates.
  Guardrail-aborted candidates are excluded; an aborted zero-lambda control blocks selection.
- `TRAIN_SEED` and Modal `--seed` isolate Stage A outputs. Sweep paths resolve
  `seed{seed}`, and the backend checks the recorded seed rather than silently sharing
  one model across seeds. Dataset splits stay fixed across model seeds.
- `configs/sweep/gemnet_t.yml`: naphthalene and aspirin, lambdas
  `0, .001, .01, .1, 1, 10, 100`; tuning seeds 0/1, final seeds 0/1/2;
  3 × 500 Stage B updates per candidate; per-system, bond-only selection.
  This is a provisional grid, not a calibrated recommendation.
- Detailed protocol and future commands: [lambda_sweeps.md](lambda_sweeps.md).
  No sweep was started.

## 2026-11-25 — First real GPU smoke

- Seed `20261125`, A100, real rMD17 naphthalene; one Stage A epoch, 950 train frames,
  batch size 8; lambda 0 and 1, each 2 cycles × 2 updates; 2-replica short evaluation.
- Both arms retained four updates. The failure buffer grew from 2 to 4 pairs and
  finite margin losses were recorded, but optimizer continuation was **not** valid:
  upstream `best_checkpoint.pt` lacked optimizer state, so the backend reset AdamW.
- The first A10G/L4 requests stayed queued and were canceled; completed jobs used A100.
- Local detailed report: `results/smoke/gemnet_t_naphthalene_20261125/README.md`.
- Completed Modal apps: Stage A `ap-T5PG2GLqRkE1fzzUPM3Axm`, margin
  `ap-PdK37QxMjtw1M7Co2lgYiu`, control `ap-uHl8pTYhFAQNZbjU4juadd`.

## 2026-11-25 — Optimizer and frozen-parameter fixes

- Upstream best weights are EMA weights; a latest/raw optimizer is not an exact
  continuation of those weights. `scripts/pretrain_mdsim.py` wraps upstream saving
  without editing the submodule: preserve the EMA export, additionally save
  `best_training_checkpoint.pt` with raw weights and optimizer at the same selected step.
- Our backend uses this raw checkpoint consistently for baseline and Stage B when
  present. Step selection still uses upstream EMA validation. It reconstructs exact
  optimizer parameter groups/order and settings, then applies the Stage B LR.
- Missing/mismatched optimizer checkpoints now raise rather than silently reset.
  Legacy runs need new pretraining or explicit `reuse_stage_a_state: false`.
  NequIP reuse is rejected because its latest trainer state is not guaranteed to
  match the best weights; explicit fresh state is still possible.
- A rerun exposed unconditional unfreezing of GemNet's 17 fixed scaling factors.
  MDsim constructor freeze flags are now preserved.
- New Stage A seed `20261126`: one epoch / 119 updates, 121 initialized AdamW states
  with finite nonzero moments. Final lambda-0 and lambda-1 tests restored all 121
  states at step 119 and finished at step 123, without creating scaling-factor states.
  Downloaded checkpoints confirmed all 17 scales unchanged and model weights updated.
- Both final tests retained all four updates; checkpoint reload and evaluation passed.
  All 57 CPU tests passed, including exact resumed-versus-uninterrupted update equality.
- **Limitation:** no failures occurred in these 0.1 ps rollouts. The lambda-1 arm
  therefore used only supervised loss; active margin training with the repaired
  optimizer remained unverified.
- Local report/evidence: `results/smoke/gemnet_t_naphthalene_optimizer_20261125/`.
  Only `*_verified` arms include the freeze fix; plain control/margin files are diagnostic.
- Completed apps: [Stage A](https://modal.com/apps/rishabh12ranjan/main/ap-OaxmuY9yjg884eZYg1tomm),
  [final control](https://modal.com/apps/rishabh12ranjan/main/ap-MZENCjIlqt6NHBhsf9PBjF),
  [final margin](https://modal.com/apps/rishabh12ranjan/main/ap-Fr3IoUTz6RwB8KRrTx4yzG).

## 2026-11-25 — Longer active-margin smoke (timed out; incomplete)

Purpose: collect a genuine model-generated failure and exercise the real margin
loss with the corrected optimizer, with a tiny update budget and bounded runtime.

- Reuse Stage A seed `20261126`; no new pretraining. One A100 GPU job, lambda 1 only.
- One cycle × four updates, labeled/pair batch sizes 2, AdamW LR `1e-5`, fixed budget.
- Two replicas at 500 K, 0.5 fs timestep, up to **10 ps** collection. Check bonds every
  2 integration steps and stop when at least one of the two replicas fails.
- Preserve the automatically calibrated bond threshold (~0.21618 Å), physical
  temperature, and default 500-step anchor lag. Do not manufacture failures by
  changing thresholds or temperature.
- Short post-training evaluation: two tune replicas, 0.1 ps, save every 5 fs,
  tune accuracy/reference, no NVE. This is not the production stability evaluation.
- `MLIP_RUN_TIMEOUT_S=600` sets the Modal function execution timeout; retries are
  disabled. The cap applies to training plus evaluation, excluding scheduling/build
  time, with possible shutdown grace. Do not extend it automatically if no failure is found.
- Estimate: 5–15 minutes wall time; approximately $0.20–$0.50 compute, with minor
  startup/storage overhead. [Modal pricing](https://modal.com/pricing), checked
  2026-11-25: A100 40 GB $0.000583/s, 80 GB $0.000694/s. GPU execution at the
  600-second limit is $0.35–$0.42 before CPU/RAM/startup/credits; this is not an invoice.
- Verification: nonempty failure buffer, finite positive `l_stab`, four retained
  updates, 121 optimizer states advanced from 119 to 123, unchanged 17 scaling
  factors, finite checkpoint and evaluation. Stop and report any unmet condition.
- Artifact root: `results/smoke/gemnet_t_naphthalene_active_margin_20261125/`.
  [Modal run ap-Pivm4HfQOHZ5Jdn10M3IdB](https://modal.com/apps/rishabh12ranjan/main/ap-Pivm4HfQOHZ5Jdn10M3IdB).
  Submitted approximately 17:42 UTC. Local capture: `/tmp/mlip_active_margin_smoke.log`.

Exact submitted options (local `python` was `/opt/anaconda3/envs/modal-env/bin/python`):

```bash
MLIP_GPU=A100 MLIP_RUN_TIMEOUT_S=600 python -m modal run --detach cloud/modal/app.py::main \
  --molecule naphthalene --model gemnet_t --seed 20261126 --steps margin,eval \
  --margin-overrides='{simulate: {n_replicas: 2, max_ps: 10.0, check_every_steps: 2, end_phase_fail_frac: 0.5}, stage_b: {n_cycles: 1, steps_per_cycle: 4, fixed_budget: true, batch_labeled: 2, batch_pairs: 2, lam: 1.0}, optim: {name: AdamW, lr: 1.0e-5}, results_dir: results/smoke/gemnet_t_naphthalene_active_margin_20261125}' \
  --checkpoint results/smoke/gemnet_t_naphthalene_active_margin_20261125/naphthalene_gemnet_t_seed20261126/ckpt.pt \
  --eval-ps 0.1 --tag smoke_gemnet_t_naphthalene_active_margin_20261125 \
  --eval-overrides='{data: {start_split: tune}, accuracy: {split: tune}, observables: {reference_split: tune}, simulate: {n_replicas: 2, save_every_fs: 5}, nve: null}'
```

Do not rerun into the same output paths; use a fresh tag/root to retain evidence.

### Observed result

- A100-SXM4-40GB execution started at **17:42:29 UTC**; Modal canceled the input at
  **17:52:29 UTC** on the configured **600-second timeout**. App shutdown was confirmed
  at **17:52:31 UTC**. A subsequent explicit stop request returned “App is already stopped.”
- Submission-to-stop was approximately **10 minutes 20 seconds**, excluding local setup.
- The matched checkpoint and all **121 AdamW states at step 119** loaded successfully.
- The job remained inside its first failure-collection rollout. It returned no
  failure-pair batch, reached **zero of the four planned optimizer updates**, and
  did not run evaluation. This is **not an active-margin pass**.
- Read-only volume checks found no training `history.json` or evaluation `metrics.json`.
  The loop currently emits no intra-rollout step progress and saves no partial
  trajectory, so the simulated duration reached is unknown. Do **not** interpret this
  as demonstrated 10 ps survival or as a numerical failure; the only observed error
  was the configured timeout.
- GPU execution cost estimate: **$0.3498** (600 × $0.000583). Allow approximately
  **$0.40–$0.50 total** for CPU/RAM/startup/termination overhead, before credits.
  These are estimates from published prices, not an account billing receipt.
- Local durable evidence: `results/smoke/gemnet_t_naphthalene_active_margin_20261125/`
  contains `run.log`, `summary.json`, `artifact_status.json` and `README.md`.
- No retry, new pretraining, lambda-zero run or full sweep was launched.
- This step's code change was limited to the single-run Modal timeout environment
  setting and disabled retries; the training/model code was unchanged. The capped
  Modal app imported successfully locally, and `git diff --check` passed.
- Next bounded diagnostic should first add MD-step progress and partial trajectory
  saving. It must explicitly distinguish an active-margin plumbing check from a
  natural-failure stability benchmark. No additional GPU attempt is authorized by
  this log alone.

## 2026-11-25 — Progress and partial-trajectory rerun (completed: persistence verified; collection timed out)

New user authorization: add rollout progress and partial saving, then rerun one
capped smoke test. The four-update budget and no-full-sweep constraint remain.

Changes:

- `simulate.progress_every_s: 30` enables Stage B diagnostics. Logging reports MD
  step, requested steps, simulated ps, elapsed seconds, average steps/second,
  failed replicas, frame count, and whether collection finished.
- A cycle's `rollouts/cycle000/trajectory.pt` is atomically replaced at each report.
  It contains CPU positions (Å), explicit frame-step indices, cumulative failed
  flags and progress metadata. Frame zero and pre-reset failure frames are retained.
  `progress.jsonl` retains the event history. These are diagnostic snapshots,
  **not restart checkpoints**: velocities/RNG/integrator state are not included.
- `run_started.json` records resolved config, initial optimizer state summary and
  bond/atomic topology before collection, even if the training phase is never reached.
- The single-run Modal subprocess runner commits the volume every 30 seconds during Stage B,
  and commits again on exit. Thus evidence survives a timeout; the last committed
  snapshot can lag the last completed MD step by roughly one save-plus-commit interval
  (about 60 seconds), or longer if a single MD step/commit stalls.
- A partial write leaves the previous complete `trajectory.pt` intact. Logging is
  opt-in and uses no random sampling, so it does not alter the trajectory/seed.
- Tests cover trajectory equivalence and failure-frame retention, a simulated
  interruption with periodic saving, and interruption during an atomic write.

Rerun protocol: same full GemNet-T / rMD17 naphthalene, same Stage A seed 20261126,
same 500 K, calibrated bond threshold, two replicas, up to 10 ps, stop at first
failed replica. One cycle × four lambda-1 updates; AdamW LR 1e-5; 0.1 ps tune
evaluation if training finishes. One A100 invocation, timeout 600 seconds, no
retries or automatic budget extension. Only the logging/persistence changes differ.

Fresh artifact root: `results/smoke/gemnet_t_naphthalene_progress_20261125/`.
Local stdout capture: `/tmp/mlip_progress_smoke.log`.
[Modal run ap-7xjXd3YijCm5Yb125BZqr3](https://modal.com/apps/rishabh12ranjan/main/ap-7xjXd3YijCm5Yb125BZqr3).
Submitted November 25 at approximately **7:42:50 p.m. EST**. Assigned A100 80 GB.
Local suite: **60 passed in 27.66 seconds**; capped Modal app import succeeded.

Exact command (the local interpreter was `/opt/anaconda3/envs/modal-env/bin/python`):

```bash
MLIP_GPU=A100 MLIP_RUN_TIMEOUT_S=600 python -m modal run --detach cloud/modal/app.py::main \
  --molecule naphthalene --model gemnet_t --seed 20261126 --steps margin,eval \
  --margin-overrides='{simulate: {n_replicas: 2, max_ps: 10.0, check_every_steps: 2, end_phase_fail_frac: 0.5, progress_every_s: 30}, stage_b: {n_cycles: 1, steps_per_cycle: 4, fixed_budget: true, batch_labeled: 2, batch_pairs: 2, lam: 1.0}, optim: {name: AdamW, lr: 1.0e-5}, results_dir: results/smoke/gemnet_t_naphthalene_progress_20261125}' \
  --checkpoint results/smoke/gemnet_t_naphthalene_progress_20261125/naphthalene_gemnet_t_seed20261126/ckpt.pt \
  --eval-ps 0.1 --tag smoke_gemnet_t_naphthalene_progress_20261125 \
  --eval-overrides='{data: {start_split: tune}, accuracy: {split: tune}, observables: {reference_split: tune}, simulate: {n_replicas: 2, save_every_fs: 5}, nve: null}'
```

Use fresh output names for future attempts.

Live verification (while the GPU job was still running): downloaded and loaded the
committed snapshot at **step 1,610 / 0.805 ps / 60.10 seconds**. It contained 806
frames × 2 replicas × 18 atoms × 3 coordinates, all finite, with correct frame-step
indices. Maximum bond deviations were **0.11477 Å** and **0.14180 Å**, below the
**0.21618 Å** threshold; re-extraction found no failure pairs. This verifies periodic
volume persistence before process completion, not merely local file creation.
Measured throughput was ~26.8 steps/s; a full 20,000-step / 10 ps collection would
take ~12.4 minutes at that rate, exceeding the existing 10-minute execution cap.

### Final result

- **Logging and partial persistence verified. Active margin still unverified.**
- The 600-second timeout canceled collection at **7:53:08 p.m. EST** on November 25,
  following a **7:43:08 p.m. EST** start. App shutdown was confirmed at **7:53:09 p.m.**;
  an explicit stop request returned “App is already stopped.” No retry was started.
- Downloaded the final committed snapshot **after shutdown**: step **15,142**, saved
  duration **7.571 ps**, **7,572 frames × 2 replicas × 18 atoms × 3 coordinates**.
  It matches the last of **20 progress reports** and contains only finite coordinates.
  Its first 806 frames exactly match the earlier live download.
- Independent CPU bond-deviation calculation and failure-pair extraction found
  **zero failures**. Largest deviations were **0.161408 Å** and **0.165382 Å**, below
  **0.216182 Å**. The requested 10 ps was not completed; only the saved interval is established.
- Initial optimizer restoration remained correct: **121 states at step 119**.
  Collection never returned; **zero of four planned updates** were reached, and
  evaluation did not start. No final history or evaluation metrics were present.
- Measured throughput at the last snapshot: **26.518 steps/second**. A full 10 ps /
  20,000-step collection at that rate requires approximately **12.57 minutes**,
  plus setup/training/evaluation. The observed issue was an insufficient execution
  budget for that horizon, not an observed stall. Longer collection would not
  guarantee a failure or validate a stability improvement.
- The last snapshot was saved at about 571 seconds into collection. The 600-second
  function budget also includes setup/validation; the exact unsaved final step is
  unknown. Steps after the last snapshot are not claimed or reconstructed.
- Estimated GPU execution cost: **$0.4164** on A100 80 GB, plus CPU/RAM/startup overhead,
  before credits. This is an estimate from the pricing reference above, not an invoice.
- Local evidence: `results/smoke/gemnet_t_naphthalene_progress_20261125/` contains
  final and live snapshots, metadata, progress JSONL, verification JSON, logs and
  `bond_deviation.png`. A detailed local `README.md` explains interpretation and paths.
- Remote volume: `mlipstab`, under the artifact root above plus
  `naphthalene_gemnet_t_seed20261126/`; snapshots are in `rollouts/cycle000/`.
- **60 tests passed**. The capped Modal app import and `git diff --check` passed.
  No full sweep, additional pretraining, new lambda-zero job, or budget extension ran.

## 2026-11-25 — Literature check: GemNet-T / naphthalene

Checked the user's `~/Downloads/forces_are_not_enough.pdf` against the
[arXiv v2 paper](https://arxiv.org/pdf/2210.07237v2). Table 3 (printed page 8)
reports naphthalene GemNet-T force MAE **1.5 meV/Å** and stability **8 ± 2 ps**
(mean ± standard deviation over five simulations). GemNet-dT is a separate
variant, with **25 ± 10 ps** stability and **1.9 meV/Å** force MAE.

Protocol in Section 4 / Table 1 and the failure definition in Section 5:

- Original MD17; 9,500 training, 500 validation, 10,000 force-test configurations.
- Five randomly sampled test starting configurations; 500 K, Nosé–Hoover,
  0.5 fs timestep, no periodic boundaries for MD17.
- Planned horizon **300 ps / 600,000 steps per trajectory**, with stability
  measured until failure or the horizon. Eight ps is observed time to failure,
  not the planned simulation length or GPU wall-clock runtime.
- Failure: any bond deviates by more than **0.5 Å** from its mean equilibrium length.
- Appendix B / Table 7: GemNet-T/dT MD17 batch size 1, initial learning rate 0.001.
  Training stops at the first of 2,000 epochs, seven days on V100, or learning rate
  below 1e-6; these are limits, not an exact naphthalene checkpoint training duration.

Our smoke is not a replication: rMD17 with 950/50 train/validation structures,
one Stage A epoch, two training-set starts, Langevin dynamics, and an automatic
training-collection threshold of 0.216182 Å. Temperature and timestep match.
The 7.571 ps retained interval without failures cannot establish improved stability
or contradict the paper. No failure pairs also means active-margin training remains
unverified. The separate evaluation threshold is 0.5 Å; that evaluation did not run.

Version caveat: the [authors' repository](https://github.com/kyonofx/MDsim)
announces an October 29, 2024 code/paper correction linked to
[periodic-coordinate wrapping](https://github.com/facebookresearch/fairchem/pull/783).
The current [TMLR PDF](https://openreview.net/pdf?id=A8pqQipwkt) was inaccessible
to this check (browser verification / public API HTTP 403). Consequently the
numbers above are explicitly verified for the downloaded / arXiv v2 version;
we have not confirmed whether the updated table differs. Do not silently treat
them as verified against the corrected manuscript. MD17 is nonperiodic, but that
alone is not proof that its reported results were unchanged.

Documentation only: no new GPU run or full sweep launched during this check.

## Before a full campaign

- Logging and persistence are now verified. Choose a separately bounded failure-collection
  diagnostic before claiming active-margin verification; account for the measured
  throughput and the lack of failures in these two 500 K trajectories.
- Smoke results cannot select lambda or establish a force/stability improvement.
- Independent adequate Stage A training for the campaign seeds, aspirin validation,
  and production-sized rollout/batch/resource checks remain outstanding.
- Obtain explicit authorization before starting the full sweep.

## 2026-11-25 — Authorized 20 ps failure-collection smoke

User requested GemNet-T / naphthalene for up to 20 ps or the first failure pairs,
then tiny margin updates, a runtime cap, and ongoing monitoring; no full sweep.
Plan: reuse matched Stage A model/AdamW checkpoint, seed 20261126; two replicas,
500 K Langevin, 0.5 fs timestep, existing automatic threshold. Start fresh because
saved position snapshots lack velocity/RNG state. Stop at the first failed replica
(0.5 of two), or 40,000 MD steps / 20 ps. One cycle, at most four updates with
lambda 1, LR 1e-5, labeled/pair batches 2. `fixed_budget: false` skips updates if
no failure pairs; `stab_loss_tol: 0` permits all four updates when pairs exist,
subject to the existing accuracy guardrail. Follow with 0.1 ps tune evaluation.
Hard function timeout: 1,800 seconds, A100, retries zero. Previous throughput
suggests ~25 minutes for collection; runtime includes loading and subsequent work.
Exact invocation: `results/smoke/gemnet_t_naphthalene_20ps_20261125/launch.sh`.
Progress every 30 seconds; partial trajectories committed periodically. Verify
failure pairs independently from saved coordinates, nonzero finite margin loss
if present, and restored optimizer step progression. No failure is guaranteed:
the paper's 8 ± 2 ps is an average under a different training/simulation protocol.

Launch confirmed: https://modal.com/apps/rishabh12ranjan/main/ap-SSODGspmlyG82BVDbHHj6o
Actual allocation is **A100-SXM4-40GB** (the generic `A100` request does not fix
memory size), unlike the preceding 80 GB allocation. Initial optimizer restoration:
121 states, all at step 119, LR 1e-5. First minute: 0.671 ps, zero failures,
22.31 steps/s. At this initial rate the 20 ps horizon alone takes ~29.9 minutes;
the 30-minute function cap may stop it earlier once setup is included. The cap
will not be extended automatically.

Research interpretation discussed with user while the run executes: SchNet is a
potential cheaper pipeline diagnostic, but is not an automatic remedy for a lack
of failures. The downloaded paper reports SchNet/naphthalene 18 ± 2 ps versus
GemNet-T/naphthalene 8 ± 2 ps. Current Stage A is only one epoch / 119 updates,
so scientific model selection should follow a properly trained baseline, force-MAE
verification and repeated rollouts under a consistent evaluation protocol.
No model switch or additional job was authorized or launched in this discussion.

### Reproducible command for the active 20 ps smoke

The local `results/` directory is ignored by Git; the exact command is included
here for the teammate handoff. It launches one capped diagnostic, not a sweep.

```bash
MLIP_GPU=A100 MLIP_RUN_TIMEOUT_S=1800 /opt/anaconda3/envs/modal-env/bin/python -m modal run --detach cloud/modal/app.py::main \
  --molecule naphthalene --model gemnet_t --seed 20261126 --steps margin,eval \
  --margin-overrides='{simulate: {n_replicas: 2, max_ps: 20.0, check_every_steps: 2, end_phase_fail_frac: 0.5, progress_every_s: 30}, stage_b: {n_cycles: 1, steps_per_cycle: 4, fixed_budget: false, stab_loss_tol: 0.0, batch_labeled: 2, batch_pairs: 2, lam: 1.0}, optim: {name: AdamW, lr: 1.0e-5}, results_dir: results/smoke/gemnet_t_naphthalene_20ps_20261125}' \
  --checkpoint results/smoke/gemnet_t_naphthalene_20ps_20261125/naphthalene_gemnet_t_seed20261126/ckpt.pt \
  --eval-ps 0.1 --tag smoke_gemnet_t_naphthalene_20ps_20261125 \
  --eval-overrides='{data: {start_split: tune}, accuracy: {split: tune}, observables: {reference_split: tune}, simulate: {n_replicas: 2, save_every_fs: 5}, nve: null}'
```

### Final 20 ps diagnostic result — verified after shutdown

- **No failure pairs; active margin remains unverified.** The 1,800-second function
  timeout canceled collection at **20:55:49 EST**. The final committed snapshot is
  step **38,310 / 19.155 ps per replica**, not the full requested 20 ps. It contains
  **19,156 frames × 2 replicas × 18 atoms × 3 coordinates**. Unsaved steps are unknown.
- Independent CPU checks found all coordinates finite and **zero failure pairs**.
  Maximum bond deviations: **0.162823 Å** and **0.165451 Å**, below the existing
  **0.216182 Å** collection threshold; no events at the paper's 0.5 Å threshold either.
- **60 progress records**; the 5.573 ps live snapshot exactly matches the corresponding
  prefix of the final trajectory. Progress was steady at ~21.594 steps/s; this was
  not a stalled run. Twenty ps alone would take ~30.87 minutes at that rate, before
  setup or training. The slower 40 GB allocation explains why the hard cap won.
- **0/4 optimizer updates** were reached. No final `history.json` or `ckpt.pt` was
  present under the run directory; evaluation never started. Initial optimizer
  restoration was correct: 121 AdamW states at step 119, LR 1e-5.
- The function timeout left an app container briefly present. Explicitly stopped
  only this app and verified **state stopped, zero tasks, 20:57:03 EST**. The execution
  cap does not remove container shutdown overhead. No retry, new job, model switch,
  additional pretraining or full sweep was launched.
- GPU execution estimate: **$1.0494** for 1,800 seconds at the previously checked
  A100 40 GB rate of $0.000583/s. Excludes CPU/RAM, startup/shutdown overhead and
  credits; not an invoice.
- Local evidence: `results/smoke/gemnet_t_naphthalene_20ps_20261125/` contains
  final/live trajectories, metadata, progress, verification JSON, remote-file listing,
  logs, exact launch command, read-only CPU verification script, README and bond plot.
  Binaries stay outside Git; essential findings and the command are recorded here.
- Re-ran the local suite before sharing the code: **60 tests passed in 26.93 s**.
  No application code was changed during this diagnostic.

### Research direction discussed after the negative result

The user needs a class-project demonstration and asked about deliberately eliciting
failures. A transparent, controlled stress test is a possible next experiment;
no such test has been launched or claimed successful.

1. Controlled bond distortions can check that the margin loss raises distorted
   structures' energies relative to valid anchors. This is a mechanism/gradient
   check, not evidence of better MD trajectories.
2. A higher-temperature or other predeclared challenge can test actual stability
   improvement. Pilot the challenge using the baseline, freeze the settings before
   comparing methods, and evaluate on separate trajectories/starts/seeds. Compare
   with lambda zero under equal update budgets; report force MAE and failures,
   including ordinary-condition evaluation. Keep the criterion identical across arms.
3. A paper reproduction requires a comparably trained baseline and matching data
   and simulation protocol. The present one-epoch rMD17/Langevin smoke is not that.

A lack of baseline failures limits measurable improvement over the chosen horizon.
It neither validates nor disproves the proposed loss. Do not infer improved accuracy
or dynamics merely from intact bonds, or count synthetic distortion checks as natural
rollout failures. Establish baseline suitability before another expensive failure
search; the existing sweep configs remain provisional and unlaunched.

## 2026-11-25 — Controlled bond-distortion diagnostic (authorized)

User requested a cheap, capped mechanism check before any stress rollout or sweep.
New `scripts/check_bond_distortion.py` uses the existing matched GemNet-T/naphthalene
Stage A checkpoint (seed 20261126). First C-H bond; first two training and first two
validation frames; hydrogen moved along the bond to equilibrium length ±0.30 Å.
Four fixed synthetic pairs per split; validate that anchors are below the existing
0.216182 Å threshold and distorted structures above it. No MD failure is claimed.

Predeclared checks:

- Record default 10 kT loss and energy gaps first.
- Diagnostic margin is max(10 kT, largest initial training-pair gap + 2 kT), frozen
  before updates. This deliberately tests the active-loss regime if the production
  margin is already satisfied; it is not a selected campaign hyperparameter.
- Compute parameter gradients and compare ±1e-3 normalized-gradient perturbations.
  Descent should lower the loss and raise the distorted-versus-anchor energy gap.
  Restore the exact initial weights after these temporary probes.
- Two arms from identical weights and matched AdamW state: lambda 0 and lambda 1,
  four updates each, LR 1e-5, same labeled batches, gradient clipping 1.0. Record
  full loss, margin loss, gradients, energy gaps and validation force MAE. Separate
  validation distortions are diagnostic holdout structures, not a final test set.
- Verify optimizer steps 119→123 in both arms and unchanged frozen parameters.
  Report any absence of gap improvement instead of tuning the test after seeing it.
- Never overwrite production checkpoints. Eight optimizer updates total, no MD,
  no new pretraining, no lambda sweep. CPU tests: 17 passed (2.80 seconds).
- Modal `bond_distortion_check` is a single A100 function with **300-second timeout,
  zero retries** and periodic volume commits. Generic A100 allocation may be 40/80GB.
  Execution-cost ceiling at previously checked rates: ~$0.175–$0.208 GPU only,
  excluding startup/shutdown, CPU/RAM and credits; this is not an invoice.

Exact launch (local interpreter may differ):

```bash
python -m modal run --timestamps cloud/modal/app.py::bond_distortion_check
```

Artifacts: `results/smoke/gemnet_t_naphthalene_distortion_20261125/`.

### Distortion diagnostic result — mechanism passed, efficacy not established

App: https://modal.com/apps/rishabh12ranjan/main/ap-53tDEev7KkuA0roqwmfChZ
A100-SXM4-80GB; app created **21:02:46 EST**, script completed in **9.20 seconds**,
app stopped **21:03:14 EST**, zero remaining tasks. Five-minute cap was not approached.
Rough GPU component is on the order of one to two cents at the previously checked
rate, excluding CPU/RAM and overhead; no billing receipt was consulted.

- Fixed C0–H10 target lengths: **1.400652 Å / 0.800652 Å** (equilibrium ±0.30 Å),
  four train pairs and four validation pairs. Only H moved; anchors and other atoms
  were preserved. These are synthetic violations of our collection threshold,
  not naturally occurring failures or the paper's 0.5 Å instability events.
- Baseline mean training-pair energy gap: **1.271212 eV**. Normal 10 kT margin:
  **0.430867 eV**. Normal margin loss: **2.34e-8 eV**, already essentially saturated.
  A geometric threshold violation does not necessarily have too little energy
  relative to its anchor; this loss penalizes the latter.
- Explicit diagnostic margin: **1.611350 eV**, determined from initial training
  gaps by the predeclared rule. This is a mechanism-test setting, not a production
  recommendation or result from a lambda sweep.
- Finite nonzero parameter-gradient norm: **4.08343**. A temporary normalized
  descent perturbation reduced diagnostic loss **0.342583 → 0.338516 eV** and
  increased mean gap **1.271212 → 1.275649 eV**. Opposite-direction perturbation
  increased loss to **0.346682 eV**. Weights were reset before both training arms.
- Lambda-zero and lambda-one arms each restored **121 AdamW states at step 119**,
  performed four updates and ended at **123**. Frozen parameters stayed unchanged.
  All losses/gradient norms were finite; no campaign checkpoint was overwritten.
- Combined training did **not** raise the mean gap above baseline: control final
  **1.267482 eV**, margin final **1.267484 eV**. Margin-minus-control difference:
  **2.03e-6 eV** (train) and **8.34e-7 eV** (validation). These tiny differences are
  near numerical variability and are not meaningful improvement evidence.
- Validation force MAE: baseline **0.370468 eV/Å**, control **0.376813203 eV/Å**,
  margin **0.376813230 eV/Å**. The two arms are effectively identical at this scale;
  both worsened slightly after these few supervised updates. Labeled losses were
  ~714–853 while the weighted diagnostic margin term was ~0.34, consistent with
  a weak margin contribution at lambda 1. Loss values alone are not gradient ratios.
- Independently downloaded report and pairs; CPU recomputation verified geometry,
  softplus loss values, update counts and reported optimizer continuation.
- Corrected the derivative sign in the margin-loss **docstring**: gradient is
  sigmoid × (dU_anchor − dU_distorted). The implemented loss was already correct.
- No MD, new pretraining, production checkpoint replacement, or sweep ran.

Interpretation: the margin gradient has the intended direction on real GemNet-T
parameters and the restored optimizer executes with active synthetic pairs. This
is a functional diagnostic, not proof of improved dynamics or adequate weighting
against the supervised objective. Natural-failure Stage B still needs validation.

### Concrete paper-reproduction route and unresolved details

Primary sources checked on November 25:

- [Authors' repository](https://github.com/kyonofx/MDsim), including recursive file
  inventory and issue listings. The distributed example checkpoint is SchNet/water;
  no GemNet-T/naphthalene checkpoint was found in those published listings.
- [Zenodo dataset](https://zenodo.org/records/7196767) describes preprocessed data;
  its three listed files are `mdsim_data.tar.gz` (7.28 GB), `alanine_dipeptide.npy`,
  and `water.npy`. We inspected metadata only, not the large archive's contents.
- [Original preprocessing](https://github.com/kyonofx/MDsim/blob/main/preprocessing/md17.py):
  MD17, 9,500 training / 500 validation / 10,000 test; split random state 123.
- [Naphthalene simulation config](https://github.com/kyonofx/MDsim/blob/main/configs/simulate/naphthalene.yml):
  test starts, default seed 123, 500 K, NoseHoover, timestep 0.5 fs, `ttime: 20`,
  600,000 steps, save every 100 steps. A five-trajectory benchmark needs separate
  starts/seeds; the config's single default seed is not the full five-run specification.
- [GemNet-T config](https://github.com/kyonofx/MDsim/blob/main/configs/md17/gemnet-T.yml):
  batch 1, initial LR .001, AdamW, force coefficient 1000, energy coefficient 1,
  EMA .999. Source currently says `max_epochs: 10000`; the downloaded paper's
  Table 7 says 2,000 for MD17. Resolve/version this discrepancy before claiming
  exact replication. Current backend prefers matched raw weights; paper-style
  evaluation may instead use the upstream EMA export. Preserve the distinction.

A sensible reproduction uses the authors' released data/split, model and training
protocol (or their exact checkpoint if obtained), verifies force MAE, then runs
five independent test trajectories with the published thermostat and failure
criterion. Aim to reproduce a distribution of outcomes, not guarantee failure at
exactly 8 ps. The paper's 2024 correction remains an additional version-check item
as documented above. No reproduction training or large download was started.

We cannot yet identify which checkpoint/data/integrator difference caused the
absence of failures in our smoke. Architecture alone does not determine the
learned energy surface or failure time. The smoke checkpoint's validation force
MAE is ~370 meV/Å; the downloaded paper reports 1.5 meV/Å for its GemNet-T naphthalene
model on a different MD17 test set. These are not matched evaluations, but they
underscore that we have not recreated the paper's trained baseline.

## 2026-11-25 — Paper-baseline configs and cost estimate (no launch)

User requested GemNet-T/naphthalene replication preparation, time/cost estimates,
and clarification of the margin-gradient result. Explicit instruction: **do not launch**.

Prepared `configs/reproduce/fane_gemnet_t_naphthalene/{train,simulate,protocol}.yml`
and [the reproduction handoff](fane_reproduction.md). Configs target pinned authors'
MDsim commit `61ca2cfba373fd374343592556789fa30fbe3b56`, not the current StABlE
wrappers. Original MD17 paths are isolated under `/vol/data/forces_not_enough/`.
Training uses the 9,500/500 split, batch 1, full GemNet-T, original optimizer/loss/
scheduler settings and EMA checkpoint. Paper epoch limit 2,000 takes precedence
over the released YAML's 10,000; discrepancy is explicit. Simulation uses the
published 500 K NoseHoover / 0.5 fs / ttime 20 / 600,000-step protocol. Five test
starts/seeds are predeclared local choices, not claimed to be the paper's exact seeds.
No margin term is included in this baseline.

Further source audit corrected an important reproduction detail: the MD17 section
of `observable.ipynb` builds connectivity from the first simulated frame using
ASE natural cutoffs and computes equilibrium mean lengths over the **full original
MD17 reference trajectory**, not just training data. It uses 30 Å periodic distances
and a 0.5 Å criterion. Native simulator `early_stop` instead indicates a temperature
outside 0.1–100,000 K. The manifest records the original metric; a validated analysis
step is still needed before the complete reproduction pipeline can be called ready.
The existing rMD17 `evaluate.py` must not be used as though it supported NoseHoover.

Validation was CPU/configuration-only: loaded configs through the pinned upstream
pure config parser and argparse logic; all **26 model fields match**, optimizer
fields match except the documented paper epoch cap, simulation fields match except
isolated paths, expected checkpoint path resolves, and five seeds/starts are distinct
and valid. `git diff --check` passed. No model was initialized, no data downloaded,
and no Modal function, timing pilot, training or sweep was invoked.

Cost reference rechecked at https://modal.com/pricing on November 25:
A100 80 GB **$2.4984/hour**, 40 GB **$2.0988/hour**, GPU only. Illustrative durations:
24 h = **$59.96 / $50.37**; 72 h = **$179.88 / $151.11**; 168 h = **$419.73 / $352.60**
(80 / 40 GB respectively), before CPU/RAM, storage, overhead and credits.
These are budget scenarios, not a measured convergence forecast. Batch-size-1
throughput and epochs-to-convergence are unknown. The old 12.15-second smoke epoch
used batch 8 and only 950 frames. Paper setup is roughly 9,500 updates per epoch,
up to 19 million for 2,000 epochs; training may take days. The seven-day trainer
limit is checked at epoch boundaries and is not a cloud spending cap. A separately
authorized timing pilot and bounded execution plan should precede a full launch.

Clarification: the prior gradient probe tested **our same kT-scaled softplus margin
loss**, with a larger diagnostic target margin m so its penalty was active on the
synthetic pairs. Descent increased U(distorted)−U(anchor); the formula and production
defaults were not changed. Mixed energy/force-plus-margin updates at lambda 1 showed
negligible benefit, so this is not evidence of improved MD stability.

## 2026-11-26 — Resumable GemNet baseline and failure diagnostics prepared

User authorized implementation and local verification, explicitly **no training
launch**. No Modal function, image build, remote preparation, evaluation or training
was started. The original-MD17 one-epoch pilot and 20 ps trajectory are documented
in `docs/fane_reproduction.md`; this work did not change those artifacts.

- Added `cloud/modal/fane_training.py` and `scripts/fane_training.py`. The new
  seed-0 run is isolated under `full_seed0/`. It requires an explicit 2–168-hour
  allocation, chains 23-hour segments, retains a cumulative reservation ledger,
  charges interrupted allocations conservatively, and has no automatic retries.
  Explicit recovery keeps the original budget and rejects stale dispatches.
- Verified the native trainer writes its checkpoint before validation/scheduling
  and omits elapsed time. Our adapter leaves the upstream loop intact and saves
  raw/EMA pairs after scheduling at complete epoch boundaries, adding RNG and
  elapsed time. Resume never uses the upstream pre-scheduler checkpoint. Each
  epoch is retained, and the true minimum-validation-force-MAE EMA is selected
  across segments independently of the buggy upstream `update_best` output.
- Added training-only threshold calibration: effective upstream training count
  9,499, maximum, p99.9 of frame maxima and all individual-bond deviations,
  maximum frame/bond, and headroom to the 0.5 Å evaluation threshold. The rule
  remains max + 0.05 Å; no clipping or calibration on validation/test frames.
  Actual original-MD17 threshold computation runs in the future CPU preparation
  phase because those arrays are on the volume, not this local workspace.
- Added a separate full-baseline evaluation entrypoint for each of the five
  predeclared starts, with the selected EMA frozen across the set. It is never
  started by training. The paper metric still checks saved 100-step frames.
  Every-step diagnostics save 50 preceding steps plus the trigger, including
  positions, velocities, momenta, energies, forces, max force, and signed bond
  projection. Early collection and full-step 0.5 Å events are labeled separately;
  terminal windows are retained without changing MD integration or termination.
- Local verification: source/config/scale preflight and Python-3.9 syntax passed;
  Modal 1.4.2 imports and launch CLI help resolve without server calls. The CPU
  suite passed **70 tests**, with five SDK tests skipped in that interpreter.
  All **five SDK orchestration tests passed separately** using mocked subprocess,
  volume, spawning and termination calls. A subsequent training-count calibration
  regression also passed (diagnostic suite: four tests). `git diff --check` passed.
- The actual pinned trainer's train/save/load/update_best methods were exercised
  on a small CPU model: uninterrupted and segmented runs matched weights,
  AdamW, scheduler, EMA and RNG exactly, including a worsening-validation case.
  The pinned Nosé–Hoover integrator was exercised with an ASE harmonic calculator:
  recording preserved positions, momenta, thermostat state and calculator-call
  counts exactly. These are local functional tests, **not a new real-GemNet GPU
  continuation test or remotely built full-run image**.

Launch/recovery/evaluation commands and the remaining paid-launch decision are in
`docs/fane_reproduction.md`. No scientific training configuration was changed.

## 2026-11-26 — Full GemNet/naphthalene baseline launched (168-hour cap)

User authorized the full training run with the paper's stopping rules and asked
for monitoring. Deadline interpreted as the end of Friday, December 4, Eastern.
A full seven-day allowance starting Thursday evening leaves approximately one day
for subsequent evaluation; no guarantee of convergence or margin-training time.

- Data split confirmed from the authors' checksum-verified 7.28 GB Zenodo release,
  not a new split: original MD17 naphthalene, stored 9,500 / 500 / 10,000 records.
  The pinned upstream loader exposes 9,499 / 499 / 9,999. Its off-by-one behavior
  is preserved. Source preprocessing uses random state 123 for both split calls.
- First app `ap-0WZ8nAfzsJlU2h8YRvfSzC` failed during CPU container import because
  the flattened Modal entrypoint lacked the `cloud` namespace package. No GPU
  training started. Stopped this app and confirmed stopped/zero tasks.
- Fixed packaging by explicitly mounting the pilot module and training helpers at
  their import paths. Container-layout import regression plus all six offline SDK
  tests pass. The scientific config and training adapter were not changed.
- Successful app: https://modal.com/apps/rishabh12ranjan/main/ap-0jyd3LyQIxiqZC9jjZ6Zfz
  created 21:30:25 EST. First training call `fc-01M8DDE6YQNGBS1W26JN01FY97`.
  Exact command: `/opt/anaconda3/envs/modal-env/bin/python -m modal run --detach
  cloud/modal/fane_training.py::main --budget-hours 168`.
- Ledger confirms `budget_s: 604800`, `status: running`, first segment reservation
  `charged_s: 82800`. This is a 23-hour reservation, not elapsed usage or a bill.
- CPU preparation computed the original-MD17 threshold: max 0.200099380 Å,
  p99.9 of frame maxima 0.170870301 Å, p99.9 of individual bond deviations
  0.130491023 Å; auto threshold 0.250099380 Å, below the 0.5 Å evaluation threshold.
  Uses 9,499 effective training frames and 19 bonds; maximum was training record
  1996, bond (3,4). No validation/test data enter this calculation.
- GPU log confirms GemNet-T's 1,891,025 parameters loaded and at least 600 optimizer
  updates completed with finite losses by 21:31:51 EST. LR remains 0.001 as configured.
  First-epoch validation and checkpoint verification are not yet available.
- A read-only local watcher checks volume ledger, epoch progress and log snapshots
  once per minute. It never launches, retries or stops a job. Local artifacts:
  `results/reproduce/fane_gemnet_t_naphthalene/full_seed0/` (ignored by Git).
  Evaluation remains separate and has not been launched.

### First full-run epoch verified

- Completed at **21:46:35 EST**: 9,499 updates, **944.245 s / 15.74 min**.
  Validation force MAE **16.974538 meV/Å**, energy MAE **0.02066046 eV**.
  LR remains 0.001. This is a first-epoch result, not convergence or the final test metric.
- Downloaded `epoch0001/resume.pt` and `epoch0001/ema.pt` while training continued.
  Independent local CPU audit passed: finite raw/EMA weights and optimizer tensors;
  all 121 optimizer states at step 9,499; scheduler at epoch 1; elapsed time agrees
  with continuation metadata; CPU/Python/NumPy and one CUDA RNG state stored;
  raw/EMA validation metrics agree; saved training-adapter hash matches source.
- Evidence: local `full_seed0/epoch0001_verification.json`, alongside the downloaded
  checkpoint pair, progress ledger, threshold summary and current segment log.
  Epoch 2 is running. The once-per-minute watcher remains read-only.

### Deadline and 24-hour review agreed

- User confirmed the deadline is the end of Friday, December 4, Eastern, and
  wants time reserved for evaluation, analysis and writing.
- User chose a **review at 24 hours**, not a hard 24-hour cutoff. Review is due
  approximately **Friday, November 27, 21:30 EST**. Assess recent validation-force
  improvements and remaining project time before deciding whether to continue.
  Native stopping rules and the existing 168-hour ceiling remain unchanged.
- First six validation-force errors (meV/Å): 16.9745, 11.5963, 10.2990, 8.7245,
  7.6769, 7.3766. All improved; LR remains 0.001. These are validation results,
  not the paper's test metric, and do not yet establish simulation stability.

### First automatic GPU continuation verified (November 27 evening)

- Segment 0 completed epoch 85 after 78,908.081 training seconds. The launcher
  automatically dispatched segment 1, call `fc-01M8FRPXYG7DY7HXYATSESXZBY`.
  Its log confirms loading `epoch0085/resume.pt` at 19:26:19 EST and continuing
  optimizer updates beyond step 807,415. No manual training changes were made.
- Downloaded and inspected that resume checkpoint: all optimizer step counters
  equal 807,415, finite model weights, scheduler epoch 85, learning rate 0.0008,
  four non-improving epochs, best validation force MAE 2.949541 meV/Å at epoch 81.
  Local evidence is `full_seed0/epoch0085_verification.json` and segment logs.
- First automatic LR reduction occurred after epoch 59 (0.001 to 0.0008);
  epoch 60 improved validation force MAE from the previous best 3.683219 to
  3.333580 meV/Å. User later requested another reduction, then explicitly chose
  to let the existing scheduler decide. Epoch 81 improved and reset patience,
  so no second reduction had occurred by epoch 85.
- Budget remains 604,800 seconds. Ledger after dispatch reserves 161,844.188
  seconds: 79,044.188 charged for the completed segment plus the new 82,800-second
  reservation. This reservation is not actual elapsed runtime or a bill.
- The 24-hour review remains November 27 at approximately 21:30 EST; it is a
  review point, not an automatic stop. Full-baseline MD evaluation has not run.

### 24-hour review (November 27, 21:30 EST)

- Epoch 94 completed after 23.9663 recorded training hours, with new best
  validation force MAE **2.628707 meV/Å**. The last four values were 2.715500,
  2.671453, 2.643780 and 2.628707 meV/Å. No simulation-failure result exists yet.
- Second native LR reduction occurred after epoch 87: 0.0008 to 0.00064.
  Best validation error improved approximately 10.9% from epoch 81's 2.949541
  meV/Å over the last roughly three hours. Native stopping criteria are unmet.
- Saved a complete 94-epoch history and review plot locally:
  `full_seed0/validation_history.json`, `validation_history.csv`, and
  `training_review_24h.png`. The plot shows validation error, not test error.
- Presented the agreed review and recommended another six hours followed by
  review, with stopping and retaining the best checkpoint as the alternative.
  Decision is pending; training continues under its previously authorized cap.

### Review decision: two more hours

- At November 27, approximately 22:38 EST, user chose "a couple more hours"
  and clarified that they were considering a smaller learning rate. Agreed to
  review again around **November 28, 00:40 EST**, roughly 27 hours after launch.
- Current best validation force MAE is 2.619653 meV/Å (epoch 96); epoch 98 is
  complete and the live learning rate is 0.00064. Retain the native scheduler;
  its next reduction is to 0.000512 if the plateau persists. No manual override
  or new training launch was made, and the original budget ceiling is unchanged.

### Training paused; best checkpoint preserved (November 29, 11:14 EST)

- User explicitly requested pausing training, saving the best checkpoint, and
  withholding all evaluation. Stopped app `ap-0jyd3LyQIxiqZC9jjZ6Zfz`; Modal
  confirmed state `stopped` with zero tasks at 11:14:08 EST. No tests or MD
  evaluation were launched.
- Final published progress is epoch 261, step 2,479,239, after 222,061.483
  training seconds (61.6837 hours). Best validation force MAE is **1.626182
  meV/Å**, selected at epoch 260. Learning rate is 0.0001073741824 after ten
  native scheduler reductions; no manual rate changes occurred.
- Both epoch 260 raw/resume and EMA checkpoints, plus the latest epoch 261
  resume checkpoint, remain on volume `mlipstab` and were downloaded to
  `results/reproduce/fane_gemnet_t_naphthalene/full_seed0/`. Verified finite
  weights and optimizer tensors, all 121 optimizer step counters, scheduler
  epochs, RNG state, provenance identity, and best-checkpoint metric agreement.
  SHA-256 checksums and details are in `full_seed0/pause_verification.json`.
- Recorded the remote budget ledger as `paused` with reason
  `user_requested_pause_before_evaluation`. Preserved the 604,800-second cap,
  `next_segment=3`, and conservative charged reservation 241,266.686 seconds;
  this reservation is not actual runtime or billing. Resuming requires an
  explicit action and retains that original cumulative budget. An incomplete
  epoch at cancellation is discarded; continuation uses complete epoch 261.
- This is a time-limited baseline using the authors' recipe, not a run that
  reached their stopping conditions. Test-set error and stability remain
  unmeasured. No training or evaluation should restart without user direction.

### GemNet-T aspirin recipe prepared (November 29)

- User requested aspirin pretraining with the same paper recipe as naphthalene.
  Added `configs/reproduce/fane_gemnet_t_aspirin/train.yml`; only the molecule
  differs from the naphthalene YAML. Verified model and optimizer/scheduler
  against pinned upstream MDsim, with the existing paper cap of 2,000 epochs.
- Extended the resumable launcher with `--molecule aspirin`, isolated output,
  CPU data preparation from the checksum-verified authors' original-MD17 release,
  and molecule-preserving continuation. The core continuation script is unchanged.
- Nine offline launcher tests and four pinned-trainer continuation tests passed.
  Local modern Torch needed `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` to read its own
  generated test checkpoints with the pinned Torch 1.11 loading semantics.
- Aspirin data was absent from the remote original-MD17 location when inspected.
  Download, remote data validation and first GPU epoch remain pending launch.
  No aspirin compute allocation has been chosen; no training or evaluation was
  launched. Naphthalene remains paused. See `docs/fane_aspirin_pretraining.md`.

### Aspirin launch authorized and dispatched (November 29, evening EST)

- User authorized launching GemNet-T aspirin in the existing Modal workspace,
  chose approximately 24 hours, and requested checks after every epoch with brief
  updates. Use the native paper scheduler; no discretionary LR overrides.
- Dispatched `cloud/modal/fane_training.py::main --molecule aspirin --budget-hours 24`.
  App: `ap-oy1DGMGZlthmBpLUkZNT3F`, workspace `rishabh12ranjan`, volume `mlipstab`.
  CPU archive preparation is underway. GPU training has not yet been verified.
- Local read-only watcher polls every 60 seconds, records all completed-epoch
  validation MAEs/LRs, validation loss and mean logged training loss, and reports
  new epochs, LR changes and failures. Logs are under the ignored aspirin
  `full_seed0` directory. Naphthalene remains paused; no MD evaluation is launched.

### Aspirin data verified; GPU updates running (November 29, 22:53 EST)

- Full authors' archive MD5 matched. Aspirin composition, finite coordinates/labels,
  LMDB/NPZ sample agreement, and all stored/effective split counts passed.
- GPU call `fc-01M8N9A4YFXCGZ2PFXHNK15C5K` is running; first logged optimizer
  update at step 200 has finite metrics and LR 0.001. No complete validation
  epoch yet. Budget is 86,400 seconds; the initial 82,800-second reservation is
  conservative accounting, not actual elapsed time or a charge already incurred.

### Aspirin first epoch verified (November 29, approximately 23:09 EST)

- Epoch 1 completed after 997.124 seconds (16.62 minutes), 9,499 updates.
  Validation force MAE: 34.203178 meV/Å; energy MAE: 0.02215368 eV;
  validation weighted loss: 68.3898. LR remains 0.001.
- Raw/resume and EMA checkpoints downloaded and verified: finite weights and
  optimizer tensors; all 121 optimizer states at step 9,499; scheduler at epoch 1
  with factor 0.8/patience 5 and zero bad epochs; Python/NumPy/Torch/CUDA RNG state,
  cumulative elapsed time and matching continuation-code identity present.
- Verification and SHA256s: local ignored `full_seed0/epoch0001_verification.json`.
  Epoch 2 is running. Training and native scheduling continue remotely even if
  the laptop sleeps; local monitoring/chat updates may pause until it returns.

### Aspirin first ten epochs (November 30, approximately 01:33 EST)

- All ten validation force MAEs improved: 34.2032, 25.0083, 21.5134, 18.6401,
  17.0044, 15.9718, 15.1597, 14.1866, 13.6343, 13.4060 meV/Å.
- Epoch 10 completed after 9,649.279 seconds (2.6804 training hours).
  Validation weighted loss is 26.8678; mean logged training loss is 72.4574.
  The loss curves remain downward, with no nonfinite metrics detected.
- Native LR remains 0.001; there have been no scheduler reductions or manual
  overrides. The run continues within its 24-hour cumulative cap.
- Read-only monitoring retains JSON/CSV history and `training_curves.png` under
  the local ignored aspirin `full_seed0` directory. These are validation results,
  not test-set results. The paper's aspirin GemNet-T test reference is 3.3 meV/Å
  (revised PDF Table 3, page 8); its final combined training loss is not reported.

### Aspirin twenty-epoch review (November 30, approximately 04:01 EST)

- Epoch 20 completed after 18,512.943 training seconds (5.1425 hours), with new
  best validation force MAE 10.513594 meV/Å and validation weighted loss 21.0716.
  Mean logged training loss is 56.1106; both loss curves continue downward.
- Every completed validation so far has improved. Epoch 18 was nearly flat
  (10.9675 to 10.9576 meV/Å), but still exceeded the native relative-improvement
  threshold; subsequent epochs improved again. LR remains 0.001, with no manual
  overrides or native reductions. No nonfinite metrics have been detected.
- Training remains active under the 24-hour cap; best/latest checkpoint paths
  are published in the remote progress ledger. No test-set or MD evaluation ran.

### Aspirin forty-epoch review (November 30, morning EST)

- Epoch 40 completed after 36,975.172 training seconds (10.2709 hours).
  Best validation force MAE is 8.500006 meV/Å at epoch 39; epoch 40 is
  8.610241 meV/Å. The best checkpoint pointer correctly remains at epoch 39.
- Validation weighted loss is 17.2220; mean logged training loss is 45.3255.
  Both curves continue downward overall, with small validation fluctuations.
  No nonfinite metrics are present. LR remains 0.001, with one consecutive
  non-improving epoch and no manual overrides or scheduler reductions.
- Local connectivity interrupted monitoring during travel; remote training
  continued and the watcher recovered all completed epoch records through 40.
  The 24-hour cap is unchanged.

### Aspirin first scheduled LR reduction (November 30, afternoon EST)

- Epochs 61–66 did not beat epoch 60's 7.577309 meV/Å validation force MAE.
  The native ReduceLROnPlateau scheduler reduced LR from 0.001 to 0.0008
  after epoch 66, exactly matching factor 0.8 and patience 5. No manual
  override was applied.
- The next validation improved to 6.935758 meV/Å at epoch 67; the best through
  epoch 72 is 6.598236 meV/Å at epoch 71. Epoch 72 is 6.626798 meV/Å,
  with validation weighted loss 13.2832 and mean logged training loss 31.6809.
  Both losses dropped after the LR reduction; no nonfinite metrics are present.
- Epoch 72 completed after 65,957.874 training seconds (18.3216 hours).
  Monitoring recovered intervening records following local connectivity gaps;
  remote training and checkpointing continued under the unchanged 24-hour cap.

### Aspirin allocation completed and verified (November 30, 21:49 EST)

- Finished 90 epochs / 854,910 updates, with final and best validation force MAE
  5.764916 meV/Å. Validation energy MAE is 0.00549537 eV; weighted validation
  loss is 11.5446 and mean logged training loss is 25.2213. No test/MD evaluation
  was launched. The curves show further improvement after both LR reductions.
- Native scheduler reductions occurred after epochs 66 and 86, to 0.0008 and
  0.00064 respectively. Both followed six non-improving validations. Replaying
  all 90 metrics reproduces every logged LR; final scheduler bad-epoch count is 0.
- Segment 1 resumed from epoch 87 with full state. Final accounting is
  82,850.989 seconds / 23.0142 hours against the 24-hour cap; actual recorded
  training is 82,579.234 seconds / 22.9387 hours. The remaining 3,549 seconds
  cannot satisfy the conservative next-epoch allowance plus overhead, so status
  is `budget_exhausted`. Modal app is stopped with zero tasks.
- Downloaded epoch 90 raw/resume and EMA checkpoints and verified finite model,
  EMA and optimizer tensors, all 121 optimizer states at update 854,910,
  scheduler epoch/settings, RNG state, metrics, elapsed time and code identity.
  Verification and SHA256s are in local `full_seed0/final_verification.json`.
- Consolidated both remote segment logs into complete 90-epoch JSON/CSV history
  and refreshed the loss plot. This recovers epoch 87, which the live watcher
  missed in its history when the current-segment pointer advanced between polls;
  epoch 87 was reviewed directly from the progress ledger during monitoring.

### Aspirin 12-hour extension authorized (November 30, 20:13 PST)

- User requested 12 more overnight hours. Added an explicit extension entrypoint
  that accepts only a budget-exhausted run at the specified epoch, verifies the
  unchanged source/config identity and checkpoint presence, and audits the budget
  change. The shared trainer and scientific settings remain unchanged.
- Added 43,200 seconds to the previously accounted 82,850.989 seconds, for a new
  cumulative cap of 126,050.989 seconds. Unused reserve from the first allocation
  is not added on top. The complete-epoch safety allowance still applies.
- Eleven offline launcher tests passed, covering extension accounting, unchanged
  checkpoint metadata, duplicate extension rejection, epoch/identity mismatch,
  missing checkpoint, and cumulative-cap enforcement.
- Dispatched extension app `ap-fSyK8No6aXyXTmYgVsWnKW`, call
  `fc-01M8QWXVB4AANQ9HQTPDHEVPJS`, in workspace `rishabh12ranjan`, from epoch 90
  at LR 0.00064. Remote budget status is running; GPU updates resumed at
  approximately 20:14 PST with finite loss and the expected LR/step count.
- Restarted the read-only epoch watcher with existing history retained and
  completed-segment tail recovery, addressing the prior epoch-87 polling gap.

### Aspirin extension reaches epoch 100 (December 1, approximately 00:02 PST)

- All ten resumed epochs (91–100) improved validation force MAE. Epoch 100 is
  a new best at 5.492010 meV/Å, versus 5.764916 at the start of the extension.
  Validation weighted loss is 10.9874; mean logged training loss is 24.7745.
- Additional recorded training is 13,710.538 seconds (3.8085 hours), with
  cumulative training 96,289.772 seconds. LR remains 0.00064 with no plateau
  reduction or manual override during the extension so far.
- Complete epoch history and the loss plot are refreshed locally. The run is
  still active within the authorized additional 12-hour allocation.

### Aspirin overnight extension completed (December 1, 07:16 PST)

- Finished at epoch 122 / 1,158,878 updates with a new best validation force MAE
  5.080220 meV/Å, 11.88% below epoch 90's 5.764916. Final validation energy MAE
  is 0.00697880 eV; weighted loss is 10.1801, with mean logged training loss
  20.2979. These are validation metrics; no test/MD evaluation was launched here.
- Epochs 116–121 did not beat epoch 115's 5.325806 meV/Å. The native scheduler
  reduced LR from 0.00064 to 0.000512 after epoch 121; epoch 122 then improved
  sharply. Replaying all 122 epoch metrics reproduces every recorded LR and the
  final zero bad-epoch count. No manual LR overrides were applied.
- Added 32 epochs / 39,659.326 training seconds (11.0165 hours), for cumulative
  training of 122,238.560 seconds (33.9552 hours). Extension accounting used
  11.0557 of the 12 authorized hours. Total accounted time is 122,651.559 seconds
  against the extended 126,050.989-second cap. The remaining 3,399 seconds are
  below the conservative next-epoch allowance plus overhead; `budget_exhausted`.
- App `ap-fSyK8No6aXyXTmYgVsWnKW` is stopped with zero tasks. Downloaded epoch
  122 raw/resume and EMA checkpoints; verified finite tensors, all 121 optimizer
  states at update 1,158,878, scheduler settings/state, RNG, metrics, elapsed
  time and unchanged trainer identity. SHA256s and verification are in local
  `full_seed0/extension_final_verification.json`.
- Complete 122-epoch JSON/CSV history and the loss plot are refreshed locally.
  Both checkpoints remain in the same `mlipstab` volume and aspirin run directory.

### Aspirin five-hour extension authorized (December 1, 12:59 PST)

- User requested five more hours. Dispatched the existing tested extension
  entrypoint with `--additional-hours 5 --from-epoch 122 --molecule aspirin`.
  Source/config identity and stopped-budget/checkpoint checks passed remotely.
- Added 18,000 seconds to the accounted 122,651.559 seconds for a cumulative cap
  of 140,651.559 seconds. The prior unused reserve is not rolled into extra
  compute. The conservative complete-epoch stopping guard remains unchanged.
- App `ap-vzizZGMaGN3OzWgEECbjp9`, training call
  `fc-01M8SPFB2FK735KWKM03H5T73Q`, same workspace/volume/output directory.
  Resume is from verified epoch 122 with LR 0.000512 and optimizer/scheduler/RNG
  state intact. The remote ledger is running; the epoch watcher is active.

### Aspirin five-hour extension completed (December 1, 17:02 PST)

- Finished at epoch 134 / 1,272,866 updates. Best validation force MAE is
  4.792691 meV/Å at epoch 132, a 5.66% reduction from the prior 5.080220.
  Latest validation force MAE is 4.815595 meV/Å; weighted validation loss is
  9.6246 and mean logged training loss is 19.1875.
- Added 12 epochs / 14,488.501 training seconds (4.0246 hours), with cumulative
  training 136,727.061 seconds (37.9797 hours). Accounting used 4.0644 of the
  five authorized hours. Total accounted time is 137,283.551 seconds against
  the 140,651.559-second cap; the 3,368 seconds remaining are below the
  conservative next-epoch allowance plus overhead. Status: `budget_exhausted`.
- LR stayed at 0.000512 throughout this extension. Replay of all 134 validation
  metrics matches the native scheduler; final bad-epoch count is 2. No manual
  LR override was applied. No test/MD evaluation was launched here.
- App `ap-vzizZGMaGN3OzWgEECbjp9` stopped with zero tasks. Best epoch 132 and
  latest epoch 134 raw/EMA checkpoints were downloaded and verified: finite
  model/optimizer/EMA tensors, complete optimizer steps and RNG, matching
  scheduler/progress/metrics and unchanged continuation-code identity.
- Checksums and verification are in local
  `full_seed0/extension_20261201_final_verification.json`; complete JSON/CSV
  history and `training_curves.png` were refreshed. Resume from epoch 134 for
  further training; epoch 132 is the selected inference checkpoint.

### Aspirin second five-hour extension authorized (December 1, 17:13 PST)

- User requested another five hours immediately. Launched the existing extension
  entrypoint from verified epoch 134 with the full optimizer/scheduler/RNG state
  and LR 0.000512. No recipe or training-code changes were made.
- Added 18,000 seconds to accounted usage 137,283.551 seconds, for cumulative
  cap 155,283.551 seconds; prior unused reserve is not rolled over. The existing
  complete-epoch stopping guard is retained.
- App `ap-fw2PYVUoHHUBrjMT7JprEo`, call `fc-01M8T4ZN1HT43GH05QHYJ0FYWP`,
  same Modal workspace, volume and run directory. Epoch watcher restarted.

### Aspirin paused at user request (December 1, 21:16 PST)

- User requested an immediate stop. Stopped app `ap-fw2PYVUoHHUBrjMT7JprEo`;
  Modal confirms stopped with zero tasks. Epoch 144 was interrupted; the latest
  complete and best checkpoint is epoch 143, validation force MAE 4.735419 meV/Å.
- Saved training time is 150,252.176 seconds (41.7367 hours), including 3.7570
  additional complete-epoch hours since epoch 134. LR remains 0.000512; scheduler
  bad-epoch count is 0. Unsaved partial-epoch work is not included in that time.
- Marked the remote ledger `paused` with `stop_reason: user_requested` only
  after verifying app shutdown. Preserved the full interrupted segment reservation
  (155,283.551 cumulative seconds) rather than claiming unverified unused time.
  This ledger reservation is not a measurement of actual billed usage.
- Downloaded and verified epoch 143 raw/EMA checkpoints: finite weights and
  optimizer/EMA tensors, optimizer steps 1,358,357, scheduler epoch/settings,
  RNG, validation metric and continuation metadata. Verification/checksums:
  local `full_seed0/pause_epoch0143_verification.json`. Refreshed the loss plot.
- Resume source is `epoch0143/resume.pt`; further compute requires explicit
  user authorization and budget handling for the paused allocation.
