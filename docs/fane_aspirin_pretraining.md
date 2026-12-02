# GemNet-T aspirin pretraining

**Current status:** paused at the user's request December 1 at 21:16 PST.
App [ap-fw2PYVUoHHUBrjMT7JprEo](https://modal.com/apps/rishabh12ranjan/main/ap-fw2PYVUoHHUBrjMT7JprEo)
is stopped with zero tasks. Latest complete and best checkpoint is epoch 143:
**4.735419 meV/Å** validation force MAE, LR 0.000512, and 41.74 cumulative
training hours. The incomplete epoch 144 was interrupted; resume from
`checkpoints/epoch0143/resume.pt` in the aspirin run directory.
Raw/EMA checkpoints were downloaded and verified; the report is local
`results/reproduce/fane_gemnet_t_aspirin/full_seed0/pause_epoch0143_verification.json`.
The interrupted segment retains its full reservation conservatively. Ledger
status is `paused`; further training needs an explicit authorized budget update.

The preceding five-hour allocation finished December 1 at approximately
17:02 PST at epoch 134. Best validation force MAE is **4.792691 meV/Å at epoch
132**; latest is 4.815595 at epoch 134. It added 12 epochs and 4.02 training hours
within the five-hour cap. Cumulative training is 37.98 hours; LR remains 0.000512.
The app is stopped with zero tasks:
[ap-vzizZGMaGN3OzWgEECbjp9](https://modal.com/apps/rishabh12ranjan/main/ap-vzizZGMaGN3OzWgEECbjp9).
The complete-epoch reserve stopped training before the remaining budget could
be overrun. Best and latest raw/EMA checkpoints were downloaded and verified.

The preceding user-authorized overnight extension finished December 1
at approximately 07:16 PST, at epoch 122 with best validation force MAE
**5.080220 meV/Å**. It added 32 epochs and 11.02 training hours within the
12-hour cap; cumulative training is 33.96 hours. The app is stopped with zero tasks.
Extension app: [ap-fSyK8No6aXyXTmYgVsWnKW](https://modal.com/apps/rishabh12ranjan/main/ap-fSyK8No6aXyXTmYgVsWnKW).
It continued from epoch 90 with the same optimizer/scheduler/RNG state. The native
scheduler reduced LR to 0.000512 after epoch 121; epoch 122 then set the new best.

The initial run finished November 30, 2026 at approximately 21:49 EST, within
its **24-hour cumulative GPU-container cap**: 90 epochs, 22.94 training hours,
and best validation force MAE **5.764916 meV/Å** at epoch 90.
App: [ap-oy1DGMGZlthmBpLUkZNT3F](https://modal.com/apps/rishabh12ranjan/main/ap-oy1DGMGZlthmBpLUkZNT3F).
That initial app stopped with zero tasks. Its final raw/EMA checkpoints were downloaded
and verified. This repeats the original-MD17
naphthalene recipe in [the reproduction audit](fane_reproduction.md), starting
fresh with model seed 0. The only difference between the two training YAMLs is
`dataset.molecule: aspirin`. Naphthalene remains paused.

| Setting | Value |
| --- | --- |
| Data | Authors' original MD17 10k release, 9,500 train / 500 validation / 10,000 test |
| Effective upstream loader counts | 9,499 / 499 / 9,999; preserve released length behavior |
| Model | GemNet-T, 4 blocks, atom/edge embeddings 128, cutoff 5 Å, max 50 neighbors |
| Forces | Energy gradients (`direct_forces: false`) |
| Batch size | 1 |
| Optimizer | AdamW, initial LR 0.001, epsilon 1e-7, weight decay 2e-6, AMSGrad |
| Loss | Energy MAE × 1 + force L2MAE × 1000 |
| LR schedule | ReduceLROnPlateau, factor 0.8, patience 5, minimum LR 1e-6 |
| Regularization | EMA 0.999; gradient clipping 10 |
| Scientific stopping rules | 2,000 epochs, 604,800 training seconds, or LR ≤ 1e-6 |
| Compute | Same isolated Python 3.9 / Torch 1.11 / CUDA 11.3 image; A100-80GB |

The source is [MDsim commit 61ca2cf](https://github.com/kyonofx/MDsim/tree/61ca2cfba373fd374343592556789fa30fbe3b56).
As with naphthalene, the epoch cap follows paper Table 7 (2,000), rather than
the released YAML's 10,000. The paper used V100 hardware. The attached supplement
and current GitHub differ on energy loss and some implementation details; this
uses the same pinned GitHub MAE recipe as our naphthalene run. It reproduces the
documented recipe, not an authenticated historical checkpoint.

LR reductions follow aspirin's validation metric, so their epoch numbers will
not match naphthalene's. Naphthalene stopped at user request after 261 epochs;
that is not an aspirin epoch target.

## Launch and resume

The launcher requires an explicit cumulative allocation of 2–168 GPU-container
hours. The user authorized 24 hours for aspirin. The following command was executed;
do not launch a duplicate:

```bash
/opt/anaconda3/envs/modal-env/bin/python -m modal run --detach \
  cloud/modal/fane_training.py::main --molecule aspirin --budget-hours 24
```

For interrupted runs, recovery uses `--resume` and the original `--budget-hours`.
An exhausted allocation requires a separately authorized extension. The November
30 extension was launched with:

```bash
/opt/anaconda3/envs/modal-env/bin/python -m modal run --detach \
  cloud/modal/fane_training.py::extend --molecule aspirin \
  --additional-hours 12 --from-epoch 90
```

Do not repeat that launch. Extension preparation checks stopped-budget status,
expected epoch, source/config identity and checkpoint presence, and records the
old/new allocation in the budget ledger. The shared training code is unchanged.
The launcher retains the existing 23-hour
segments, conservative budget accounting,
complete-epoch raw/EMA checkpoints, optimizer/scheduler/RNG continuation, and
best-checkpoint selection by lowest validation force MAE.

CPU preparation downloads the authors' archive, verifies MD5 before extraction,
then checks the aspirin composition (C9H8O4), split sizes, finite labels, sampled
LMDB/NPZ agreement and upstream loader lengths. Data lives under
`/vol/data/forces_not_enough/md17/aspirin/10k`. Training output is isolated under
`/vol/results/reproduce/fane_gemnet_t_aspirin/full_seed0` on volume `mlipstab`.

No MD evaluation is started automatically. The existing `evaluate` entrypoint
still targets naphthalene; aspirin evaluation is outside this pretraining setup.

## Verification through epoch 134

Offline launcher tests cover aspirin config/output routing, preparation before
training, continuation dispatch, duplicate-run refusal, and recipe equality.
The shared trainer is unchanged, preserving naphthalene's continuation identity.
Actual aspirin archive validation and final checkpoint verification passed.
The saved raw/EMA weights and optimizer tensors are finite; all 121 optimizer
states in the latest checkpoint are at update 1,272,866. Scheduler epoch 134,
RNG state, elapsed time,
validation metrics and continuation hash match the final progress record.

All 134 epoch records were consolidated from four segment logs, including epoch
87 at the segment transition. Replaying the native plateau rule matches every
recorded LR: 0.001 initially, 0.0008 after epoch 66, 0.00064 after epoch 86,
and 0.000512 after epoch 121. Each reduction followed six consecutive
non-improving validations. No manual LR changes were made. Final validation
weighted loss is 9.6246; mean logged training loss is 19.1875. These are
validation results, not test-set results.

The budget ledger accounts for 137,283.551 seconds (38.1343 hours), including
overhead, against the extended 140,651.559-second cap. The remaining 3,368 seconds were below
the conservative next-epoch allowance plus overhead, so the run stopped cleanly.
Training time recorded in the checkpoint is 136,727.061 seconds (37.9797 hours).
The latest extension added 14,488.501 training seconds (4.0246 hours) and used
4.0644 accounted hours of its five-hour allocation.

The selected checkpoint is
`/vol/results/reproduce/fane_gemnet_t_aspirin/full_seed0/md17-aspirin_10k_gemnet_t_seed0/checkpoints/epoch0132/ema.pt`
on Modal volume `mlipstab`. Continue training from `epoch0134/resume.pt` in the
same checkpoints directory to retain the latest optimizer/scheduler/RNG state.
Local copies, complete JSON/CSV history, `training_curves.png`, and
`extension_20261201_final_verification.json` are under the ignored
`results/reproduce/fane_gemnet_t_aspirin/full_seed0/` directory.

Verification: eleven offline launcher tests (including extension accounting and
rejection of invalid/duplicate extensions) and four pinned-trainer continuation
tests passed. The latter used the local modern Torch interpreter with
`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` for its own generated test checkpoints,
matching Torch 1.11's loading behavior. A direct comparison with the pinned
upstream YAML confirmed identical model and optimizer/scheduler settings except
the documented 2,000-epoch paper cap.
