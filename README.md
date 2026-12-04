# Free to ROAM: stability training for machine-learned molecular dynamics

Code and results for the CS230 (Fall 2026) final project *Free to ROAM: Rollout Out-of-Distribution
Anchored Margins for Stable Machine-Learned Molecular Dynamics*, by Daniel Argento, Hubert Lu and
Rishabh Ranjan.

A machine-learned interatomic potential can have low force error and still drive a molecular
dynamics simulation into unphysical states. This repository adds a second training stage that
targets that failure. Stage A is ordinary energy and force training of a SchNet model. In Stage B we
run short simulations with that model, collect the first frame at which each one becomes unhealthy,
and fine-tune with a margin loss, **ROAM**, that lifts the energy of that frame at least 10 k_BT
above an earlier, healthy frame of the same trajectory. For ROAM a frame is unhealthy when a bond
is stretched or compressed past a threshold. On MD17 aspirin and naphthalene, ROAM extends the mean
time before a bond fails from 23–63 ps to 131–241 ps while force error rises by less than 5%, but
for 72–83% of that time the molecule keeps its bonds and is distorted in ways the bond criterion
cannot see. **ROAM+** also counts a frame as unhealthy when any pair of atoms is more than 0.3 Å
outside the range of distances it takes in the training data. In three of four settings it keeps
simulations physically valid two to four times longer than the control.

```
L = L_EF + λ · k_BT · mean softplus( (m − [U(x_unhealthy) − U(x_anchor)]) / k_BT ),   m = 10 k_BT,  T = 500 K
```

## Results

The final results are in [report/thermostat_results/](report/thermostat_results/): per-run scores,
the survival figure and a write-up. [report/README.md](report/README.md) indexes the other result
folders (StABlE comparison, GemNet-T pilot, milestone).

The stability and h(r) columns of the main results table can be rebuilt from the committed per-run
scores. This needs only Python and numpy:

```bash
python report/schnet_results/scripts/compare.py report/thermostat_results/data/hr_aspirin.json
python report/schnet_results/scripts/compare.py report/thermostat_results/data/hr_naphthalene.json
python report/thermostat_results/scripts/build_fig.py     # rewrites figures/survival.{pdf,png}; needs matplotlib
```

Each output row is one variant: three models (trained from Stage A seeds 0 to 2), each tested from
five fixed starting frames, so 15 simulations of up to 300 ps.

| Row in the report | Variant in the data |
|---|---|
| Stage A | `stageA` |
| Control (Stage B with λ = 0), Stage B simulations under Langevin / Nosé–Hoover | `lam0` / `nh_lam0` |
| ROAM at the selected λ, Langevin | `lam0.001` (aspirin), `lam0.003` (naphthalene) |
| ROAM+ at the selected λ, Langevin | `support` |
| ROAM at the selected λ, Nosé–Hoover | `nh_margin_lam0.003` |
| ROAM+ at the selected λ, Nosé–Hoover | `nh_support_lam0.003` |
| ROAM / ROAM+ at λ = 0.01, Nosé–Hoover | `nh_margin` / `nh_support` |

| Column | Meaning |
|---|---|
| `bond_mean`, `bond_300` | Bond rule of Fu et al. (a bond more than 0.5 Å from its mean length): mean time to the first failure in ps, and the number of runs with no failure in 300 ps |
| `strict_med`, `strict_300` | Strict check (any atom pair more than 0.5 Å outside the range it takes in the original MD17 trajectory): median time to the first failure in ps, and the number of runs with none |
| `hidden%` | Share of the time before a bond failure that came after the strict check had already failed |
| `hr_all`, `hr_0-10` | Error of the distribution of interatomic distances h(r), over the whole run and over its first 10 ps |

Force errors are not in these files. They come from the tuning-frame evaluations (step 5 below).

## Names in the code

The method names were chosen late, so the code uses earlier ones:

| Report | Code, configs and result names |
|---|---|
| ROAM | "margin" or "plain margin"; `detect.pair_margin: null` |
| ROAM+ | "Option 1" or "support"; `detect.pair_margin: 0.3` |
| Fu et al. baseline, data and 300 ps test | `fane` prefix ("Forces are Not Enough"), `_fu` suffix |
| Stage B simulations under Nosé–Hoover | `nh` |
| Tuning frames | `tune` split |
| Bond rule, strict check | `bond_only`, `bond_failure_ps`; `strict_failure_ps` |

## Repository layout

```
src/mlipstab/                 the method as a library
  losses/margin.py              ROAM loss (margin_loss)
  detect.py                     unhealthy-frame checks: bond rule (bond_deviation), pair-range rule of ROAM+ (out_of_support)
  train/stage_b.py              Stage B loop: simulate, collect pairs of frames, fine-tune, check force error
  md.py, mdsim_backend.py       batched MD with checks during the run; glue to the MDsim models in StABlE-Training
  buffer.py, losses/anchors.py  buffer of (unhealthy, anchor) frame pairs; choices of anchor frame
  data/, eval/                  bond lists, tuning split, survival statistics, observables
scripts/
  fane_train.py                 Stage A with the code and settings of Fu et al.
  train_stability.py            Stage B for one molecule, λ and seed
  sweep_lambda.py               λ sweep: Stage B and scoring for every (λ, seed), then selection
  evaluate.py                   evaluation of one checkpoint: force error and simulations (scores the tuning frames)
  fane_md.py, fane_md_smoke.py  one 300 ps test simulation; shared constants and bond check
  fane_hr.py                    h(r) error and strict check of finished test simulations
cloud/modal/                  launchers (all training and simulation ran on Modal)
  fane_train.py                 Stage A
  app.py                        Stage B, λ sweeps, selection, follow-up runs
  fane_md.py                    300 ps tests, summaries, h(r) report
  options.py                    StABlE comparison
  fane_pilot.py                 pinned MDsim environment used by the fane_* launchers
configs/                      see configs/README.md
report/                       results: per-run data, figures, write-ups (report/README.md)
docs/                         working notes (docs/README.md)
tests/                        CPU unit tests
third_party/StABlE-Training   pinned submodule: MDsim models and integrators, StABlE
data/                         not tracked; layout in data/README.md
```

The other scripts and launchers belong to the GemNet-T baseline reproduction and pilot
(`fane_pilot.py`, `fane_prepare_aspirin.py`, `fane_training.py`, `fane_evaluate.py`,
`fane_diagnostics.py`, `gemnet_*.py`, `check_bond_distortion.py`), to StABlE (`run_stable.sh`,
`stable_from_margin.py`) and to the earlier rMD17/MD22 pipeline (`prepare_*.py`, `pretrain.sh`,
`pretrain_mdsim.py`).

## Setup

```bash
git clone --recursive https://github.com/rranj12/MLIP_Stability_Training.git
cd MLIP_Stability_Training
mamba env create -f environment.yml && conda activate mlipstab
python -m pytest              # CPU unit tests; the launcher tests are skipped unless modal is installed
```

Training and simulation run on [Modal](https://modal.com). The launchers need the `modal` Python
package (`pip install modal`; it is not in `environment.yml`) and a Modal account. To choose a
workspace, use `modal profile activate <workspace>`, or put `MODAL_PROFILE=<workspace>` in front of
a command. Each launcher builds its own container image, and data and results live on a Modal volume
named `mlipstab`. `cloud/modal/app.py` creates the volume on first use, but the `fane_*` launchers
expect it to exist, so create it once with Modal's command `modal volume create mlipstab`.
`MLIP_GPU=A100` in front of a command changes the GPU type.

## Reproducing the results

Paths below are on the `mlipstab` volume. Every step skips work that is already finished, so a
command can be rerun after a failure. Measured compute time is in
[report/compute/](report/compute/).

### 1. Stage A: SchNet with the protocol of Fu et al.

```bash
modal run --detach cloud/modal/fane_train.py::main --model schnet --molecule aspirin,naphthalene --seeds 0,1,2
```

This unpacks the authors' MD17 archive (9,500 training, 500 validation and 10,000 test frames per
molecule), trains with `configs/reproduce/fane_schnet_naphthalene/train.yml` (the molecule is
replaced at launch) and links each finished run as
`results/checkpoints/fane_seed<seed>/schnet/md17-<molecule>_10k_schnet`. Add `ethanol` to the list
to run the ethanol sweeps of step 2.

### 2. Stage B and the selection of λ

There is one sweep per molecule and Stage B thermostat. A sweep trains ROAM for every λ on its
grid, including the λ = 0 control, from Stage A seeds 0 and 1. It scores each model on 1,000 tuning
frames that are in no other split: force error on those frames, and the fraction of 100 ps
simulations started from them that break the bond rule. Then it applies the selection rule: discard
every λ whose force error is more than 5% above the control's, find the lowest failure fraction
among the rest, and take the smallest λ within one standard error of it.

```bash
# Stage B simulations under Langevin
modal run --detach cloud/modal/app.py::sweep --config configs/sweep/aspirin.yml --phase tune
modal run --detach cloud/modal/app.py::sweep --config configs/sweep/naphthalene.yml --phase tune
# Stage B simulations under Nosé–Hoover
modal run --detach cloud/modal/app.py::sweep --config configs/sweep/schnet_nh_aspirin_margin.yml --phase tune
modal run --detach cloud/modal/app.py::sweep --config configs/sweep/schnet_nh_naphthalene_margin.yml --phase tune
```

The selection is written to `results/sweeps/<sweep name>/selection.md` and `selection.json`, and
`modal run cloud/modal/app.py::select --config <config>` recomputes it. The selected values were
λ = 0.001 for aspirin under Langevin and λ = 0.003 in the other three settings. The ethanol sweeps
(`configs/sweep/ethanol_fu.yml`, `configs/sweep/schnet_nh_ethanol_margin.yml`) select λ = 0, so
nothing further is trained for ethanol.

### 3. ROAM+ and the third seed at the selected λ

The test uses three seeds, and the sweep trained two. Train seed 2 of the control (λ = 0) and of
ROAM at the selected λ, and seeds 0 to 2 of ROAM+ at the selected λ. `--items` takes `λ:seed`
pairs. For aspirin under Langevin:

```bash
modal run --detach cloud/modal/app.py::runs --config configs/sweep/aspirin.yml \
    --system aspirin_schnet --items 0:2,0.001:2
modal run --detach cloud/modal/app.py::runs --config configs/sweep/aspirin_support.yml \
    --system aspirin_schnet --items 0.001:0,0.001:1,0.001:2
```

The other three settings use the same two commands with their own configs, which are listed in
[configs/README.md](configs/README.md). Each run writes
`results/sweeps/<sweep name>/<molecule>_schnet/train/lam<λ>/<molecule>_schnet_seed<seed>/ckpt.pt`.

### 4. The 300 ps test

The protocol of Fu et al.: Nosé–Hoover at 500 K, 0.5 fs steps, up to 300 ps, from five fixed test
frames per model (`evaluation.replicas` in `configs/reproduce/fane_gemnet_t_naphthalene/protocol.yml`).

```bash
# Stage A, plus the control and ROAM from the Langevin sweep, seeds 0 to 2
modal run --detach cloud/modal/fane_md.py::main --molecule aspirin --seeds 0,1,2 \
    --lams 0,0.001 --sweep aspirin_fu
# any other checkpoint: --extra <variant>=<path with {seed}>, here ROAM+ from the Langevin setting
modal run --detach cloud/modal/fane_md.py::main --molecule aspirin --seeds 0,1,2 \
    --extra "support=/vol/results/sweeps/aspirin_support/aspirin_schnet/train/lam0.001/aspirin_schnet_seed{seed}/ckpt.pt"
```

Models trained under Nosé–Hoover are passed through `--extra` in the same way, separated by commas.
For aspirin, with `S=/vol/results/sweeps`:

| Variant | Checkpoint |
|---|---|
| `nh_lam0` | `$S/schnet_nh_aspirin_margin/aspirin_schnet/train/lam0/aspirin_schnet_seed{seed}/ckpt.pt` |
| `nh_margin_lam0.003` | `$S/schnet_nh_aspirin_margin/aspirin_schnet/train/lam0.003/aspirin_schnet_seed{seed}/ckpt.pt` |
| `nh_support_lam0.003` | `$S/schnet_nh_aspirin/aspirin_schnet/train/lam0.003/aspirin_schnet_seed{seed}/ckpt.pt` |

Each simulation writes
`results/fu_md/<molecule>_schnet/<variant>_seed<seed>/rep<start seed>_init<frame>/result.json`.

For the Nosé–Hoover settings, `modal run --detach cloud/modal/app.py::followups --kind nh` runs
steps 3 and 4 for aspirin and naphthalene without a local machine: it waits for the selection,
trains ROAM and ROAM+ at the selected λ, and starts their tests. It calls the test launcher as a
deployed Modal app (`fane-md17-md`, defined in `cloud/modal/fane_md.py`). It does not cover the
Nosé–Hoover control (`nh_lam0`), which is trained and tested with the commands above.

### 5. Scoring

```bash
modal run cloud/modal/fane_md.py::check --molecule aspirin          # lists incomplete trajectories
modal run cloud/modal/fane_md.py::report --molecule aspirin         # bond-rule survival per variant
modal run cloud/modal/fane_md.py::hr_report --molecules aspirin,naphthalene   # h(r) error and strict check
modal volume get mlipstab results/fu_md/aspirin_schnet/hr.json .
python report/schnet_results/scripts/compare.py hr.json
```

`hr.json` is the file committed as `report/thermostat_results/data/hr_<molecule>.json`. The force
error on the tuning frames is in
`results/eval/sweeps/<sweep name>/<molecule>_schnet/tune/lam<λ>_seed<seed>/metrics.json`.

## Other experiments

- **StABlE comparison** (appendix of the report): `modal run --detach cloud/modal/options.py::main`
  trains the variants, including unmodified StABlE started from a ROAM model
  (`scripts/stable_from_margin.py`). Scores are in `report/schnet_results/data/hr_aspirin_options.json`.
- **GemNet-T pilot** (appendix of the report): [docs/gemnet_support.md](docs/gemnet_support.md) and
  [report/gemnet_results/](report/gemnet_results/).
- **Milestone** (SchNet on rMD17 ethanol): [report/milestone/](report/milestone/).
- Implemented but not part of the reported results: the CRMSE baseline
  (`src/mlipstab/losses/crmse.py`, `configs/crmse/`), a variant with StABlE's h(r) term
  (`src/mlipstab/losses/observable.py`), and the NequIP and MD22 paths of the rMD17 pipeline.

The milestone used an earlier pipeline on rMD17 that also runs on a local GPU:

```bash
python scripts/prepare_rmd17.py --molecule aspirin --reference same
scripts/pretrain.sh schnet aspirin                             # Stage A with StABlE's pretraining code
scripts/run_stable.sh configs/stable/aspirin_schnet_train.yml  # StABlE baseline
python scripts/train_stability.py --config configs/margin/aspirin_schnet.yml
python scripts/evaluate.py --config configs/eval/rmd17_500K.yml \
    --molecule aspirin --model schnet --checkpoint <ckpt> --tag margin_seed0
```

## Attribution

Built on [StABlE-Training](https://github.com/ASK-Berkeley/StABlE-Training) (Raja et al., TMLR 2025),
which builds on [MDsim](https://github.com/kyonofx/MDsim) (Fu et al., arXiv:2210.07237). StABlE has
no license file, so it is included as an unmodified, pinned submodule and not copied. Stage A and
the 300 ps test use MDsim at commit `61ca2cf`. Data: MD17 (Chmiela et al., 2017) with the splits of
Fu et al. (Zenodo record 7196767); the earlier pipeline uses rMD17 (Christensen and von Lilienfeld,
2020) and MD22 (Chmiela et al., 2023). CRMSE (Tzivrailis et al., arXiv:2606.31660) is reimplemented
from the paper.
