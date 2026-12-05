<h1 align="center">Free to ROAM</h1>

<p align="center">
  <b>Rollout Out-of-Distribution Anchored Margins for Stable Machine-Learned Molecular Dynamics</b>
</p>

<p align="center">
  Daniel Argento &nbsp;·&nbsp; Hubert Lu &nbsp;·&nbsp; Rishabh Ranjan<br>
  Stanford University &nbsp;·&nbsp; CS230: Deep Learning, Fall 2026
</p>

<p align="center">
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#method">Method</a> &nbsp;·&nbsp;
  <a href="#getting-started">Getting started</a> &nbsp;·&nbsp;
  <a href="#reproducing-the-results">Reproduction</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10-3776AB?logo=python&logoColor=white" alt="Python 3.10">
  <img src="https://img.shields.io/badge/PyTorch-2.3-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.3">
  <img src="https://img.shields.io/badge/data-MD17-4C9A6A" alt="MD17">
</p>

---

Machine-learned interatomic potentials (MLIPs) make molecular dynamics fast, but a model with low
force error can still drive a simulation into unphysical states. This repository contains the code
and results for **ROAM**, a second training stage that targets this failure directly. We run short
simulations with a pretrained model, collect the first frame at which each one becomes unhealthy,
and fine-tune with a margin loss that lifts the energy of that frame at least 10 k<sub>B</sub>T
above an earlier, healthy frame of the same trajectory.

<p align="center">
  <img src="assets/survival.png" width="92%" alt="Survival time of every 300 ps test simulation, by the bond rule and by the strict check, for aspirin and naphthalene">
</p>
<p align="center">
  <sub>Survival time of every 300 ps test simulation. Open circles use the bond rule of Fu et al. and filled squares
  use our strict check. L and NH denote Stage B simulations under Langevin and Nosé–Hoover.</sub>
</p>

## Results

SchNet on MD17 aspirin and naphthalene, tested with the protocol of Fu et al. (300 ps, 500 K,
Nosé–Hoover, 15 simulations per model). The control is Stage B with λ = 0, which receives the same
updates without the margin term.

| Molecule | Stage B thermostat | Model | Force MAE ↓ | Bond rule ↑ | Strict check ↑ | Hidden distortion ↓ | h(r) error ↓ |
|---|---|---|:-:|:-:|:-:|:-:|:-:|
| Aspirin | Langevin | Control | 36.7 | 48 (0) | 41 | 22% | 0.06 |
| | | ROAM | 38.1 | 221 (9) | 37 | 83% | 0.09 |
| | | ROAM+ | 37.6 | 190 (6) | 90 | 40% | 0.04 |
| Aspirin | Nosé–Hoover | Control | 36.8 | 63 (0) | 41 | 19% | 0.06 |
| | | ROAM | 37.8 | 157 (4) | 36 | 74% | 0.10 |
| | | ROAM+ | 37.1 | 122 (1) | 84 | 15% | 0.04 |
| Naphthalene | Langevin | Control | 22.0 | 23 (0) | 20 | 2% | 0.09 |
| | | ROAM | 23.0 | 131 (3) | 33 | 72% | 0.16 |
| | | ROAM+ | 24.3 | 161 (5) | 86 | 23% | 0.11 |
| Naphthalene | Nosé–Hoover | Control | 22.6 | 26 (0) | 21 | 1% | 0.10 |
| | | ROAM | 23.3 | 241 (9) | 32 | 79% | 0.13 |
| | | ROAM+ | 22.7 | 27 (0) | 22 | 2% | 0.10 |

<sub>Force MAE in meV/Å on the tuning frames. Bond rule is the mean time in ps before any bond is more than 0.5 Å
from its reference length, with the number of simulations that reach 300 ps in parentheses. Strict check is the
median time in ps before any pair of atoms, bonded or not, is more than 0.5 Å outside its reference range. Hidden
distortion is the share of bond-rule survival time that comes after the strict check has failed.</sub>

What the table shows:

- **ROAM** extends mean bond-rule survival from 23–63 ps to 131–241 ps, and force error rises by
  less than 5%. Most of that added time is spent in distorted states that the bond rule cannot see.
- **ROAM+** widens the definition of an unhealthy frame. In three of the four settings it keeps
  simulations valid under the strict check two to four times longer than the control.
- In the fourth setting, naphthalene with Stage B under Nosé–Hoover, ROAM+ at the λ selected for
  ROAM is no different from the control. At λ = 0.01 it reaches a strict-check median of 93 ps.

The study covers one architecture and two unstable molecules. We see these results as a step in the
right direction and not as a solved problem. Ethanol is already stable under SchNet, and the
selection procedure returned λ = 0 for it, so no ROAM model was trained for ethanol.

## Method

Stage A is ordinary energy and force training. Stage B adds one term to that loss:

```math
\mathcal{L}(\theta) = \mathcal{L}_{EF}(\theta) + \lambda \, \frac{k_B T}{|\mathcal{B}|} \sum_{(x^-,\,x^0) \in \mathcal{B}} \mathrm{softplus}\!\left( \frac{m - \left[ U_\theta(x^-) - U_\theta(x^0) \right]}{k_B T} \right)
```

Here x<sup>−</sup> is the first unhealthy frame of a simulation run with the current model, and
x<sup>0</sup> is its anchor, the frame of the same trajectory 250 fs earlier. The margin is
m = 10 k<sub>B</sub>T at T = 500 K. Gradients flow through both energies, so a constant shift of all
energies cancels, and the softplus lets the penalty fade once the unhealthy frame is far enough
uphill.

| | A frame is unhealthy when |
|---|---|
| **ROAM** | a bond deviates from its reference length by more than the largest deviation in the training frames plus 0.05 Å |
| **ROAM+** | the ROAM condition holds, or any pair of atoms is more than 0.3 Å outside the range of distances it takes in the training frames |

The weight λ is chosen per molecule on 1,000 tuning frames that no other split uses. We discard
every λ whose force MAE is more than 5% above the λ = 0 control, then take the lowest bond-failure
fraction among the rest, or the smallest λ within one standard error of it.

| Selected λ | Langevin | Nosé–Hoover |
|---|:-:|:-:|
| Aspirin | 0.001 | 0.003 |
| Naphthalene | 0.003 | 0.003 |
| Ethanol | 0 | 0 |

## Getting started

```bash
git clone --recursive https://github.com/rranj12/MLIP_Stability_Training.git
cd MLIP_Stability_Training
mamba env create -f environment.yml && conda activate mlipstab
python -m pytest        # CPU unit tests
```

The stability and h(r) columns of the results table can be rebuilt from the per-run scores
committed in this repository. This needs only Python and numpy.

```bash
python report/schnet_results/scripts/compare.py report/thermostat_results/data/hr_aspirin.json
python report/schnet_results/scripts/compare.py report/thermostat_results/data/hr_naphthalene.json
```

Each output row is one model variant, with 15 simulations of up to 300 ps (three seeds, five fixed
starting frames).

| Row in the results | Variant in the data |
|---|---|
| Stage A | `stageA` |
| Control, Langevin / Nosé–Hoover | `lam0` / `nh_lam0` |
| ROAM, Langevin | `lam0.001` (aspirin), `lam0.003` (naphthalene) |
| ROAM+, Langevin | `support` |
| ROAM, Nosé–Hoover | `nh_margin_lam0.003` |
| ROAM+, Nosé–Hoover | `nh_support_lam0.003` |
| ROAM / ROAM+ at λ = 0.01, Nosé–Hoover | `nh_margin` / `nh_support` |

| Column | Meaning |
|---|---|
| `bond_mean`, `bond_300` | Bond rule: mean time to the first failure in ps, and the number of runs with no failure in 300 ps |
| `strict_med`, `strict_300` | Strict check: median time to the first failure in ps, and the number of runs with none |
| `hidden%` | Hidden distortion |
| `hr_all`, `hr_0-10` | h(r) error over the whole run and over its first 10 ps |

Force errors were measured on the tuning frames during the sweeps. They are quoted in
[report/thermostat_results/thermostat_results.tex](report/thermostat_results/thermostat_results.tex)
and are not part of the committed per-run files.

## Repository layout

```
src/mlipstab/                  the method as a library
  losses/margin.py               ROAM loss
  detect.py                      unhealthy-frame checks: bond rule and the pair-range rule of ROAM+
  train/stage_b.py               Stage B loop: simulate, collect frame pairs, fine-tune, check force error
  md.py, mdsim_backend.py        batched MD with checks during the run, and the glue to the MDsim models
  buffer.py, losses/anchors.py   replay buffer of (unhealthy, anchor) pairs, and the anchor choices
  data/, eval/                   bond lists, tuning split, survival statistics, observables
scripts/
  fane_train.py                  Stage A with the code and settings of Fu et al.
  train_stability.py             Stage B for one molecule, λ and seed
  sweep_lambda.py                λ sweep: Stage B and scoring for every (λ, seed), then selection
  evaluate.py                    force error and tuning simulations of one checkpoint
  fane_md.py                     one 300 ps test simulation
  fane_hr.py                     h(r) error and strict check of finished test simulations
cloud/modal/                   launchers (all training and simulation ran on Modal)
configs/                       experiment configs, indexed in configs/README.md
report/                        results: per-run data, figures and write-ups, indexed in report/README.md
docs/                          working notes, indexed in docs/README.md
tests/                         CPU unit tests
third_party/StABlE-Training    pinned submodule: MDsim models and integrators, StABlE
```

The method was named late in the project, so the code uses earlier names.

| Paper | Code, configs and result tags |
|---|---|
| ROAM | "margin" or "plain margin", `detect.pair_margin: null` |
| ROAM+ | "Option 1" or "support", `detect.pair_margin: 0.3` |
| Baseline, data and 300 ps test of Fu et al. | `fane` prefix ("Forces are Not Enough"), `_fu` suffix |
| Stage B simulations under Nosé–Hoover | `nh` |
| Tuning frames | `tune` split |
| Bond rule, strict check | `bond_failure_ps`, `strict_failure_ps` |

## Reproducing the results

Training and simulation run on [Modal](https://modal.com). The launchers need the `modal` Python
package (`pip install modal`) and a Modal account. Data and results live on a Modal volume named
`mlipstab`, which you create once with `modal volume create mlipstab`. Paths below are on that
volume. Every step skips work that is already finished, so a command can be rerun after a failure.
Measured compute time is in [report/compute/](report/compute/).

<details>
<summary><b>1. Stage A: SchNet with the protocol of Fu et al.</b></summary>

```bash
modal run --detach cloud/modal/fane_train.py::main --model schnet --molecule aspirin,naphthalene --seeds 0,1,2
```

This unpacks the MD17 archive of Fu et al. (9,500 training, 500 validation and 10,000 test frames
per molecule) and trains with `configs/reproduce/fane_schnet_naphthalene/train.yml`, in which the
molecule is replaced at launch. Checkpoints go to `results/checkpoints/fane_seed<seed>/`. One model
takes about an hour on an A10G GPU.

</details>

<details>
<summary><b>2. Stage B sweeps and the selection of λ</b></summary>

There is one sweep per molecule and Stage B thermostat. A sweep trains ROAM for every λ on its
grid, including the λ = 0 control, from Stage A seeds 0 and 1. It then scores each model on the
tuning frames and applies the selection described under [Method](#method).

```bash
# Stage B simulations under Langevin
modal run --detach cloud/modal/app.py::sweep --config configs/sweep/aspirin.yml --phase tune
modal run --detach cloud/modal/app.py::sweep --config configs/sweep/naphthalene.yml --phase tune
# Stage B simulations under Nosé–Hoover
modal run --detach cloud/modal/app.py::sweep --config configs/sweep/schnet_nh_aspirin_margin.yml --phase tune
modal run --detach cloud/modal/app.py::sweep --config configs/sweep/schnet_nh_naphthalene_margin.yml --phase tune
```

The selection is written to `results/sweeps/<sweep name>/selection.json`, and
`modal run cloud/modal/app.py::select --config <config>` recomputes it. The ethanol sweeps are
`configs/sweep/ethanol_fu.yml` and `configs/sweep/schnet_nh_ethanol_margin.yml`.

</details>

<details>
<summary><b>3. ROAM+ and the third seed at the selected λ</b></summary>

The test uses three seeds and the sweep trains two. This step trains seed 2 of the control and of
ROAM, and seeds 0 to 2 of ROAM+. `--items` takes `λ:seed` pairs. For aspirin under Langevin:

```bash
modal run --detach cloud/modal/app.py::runs --config configs/sweep/aspirin.yml \
    --system aspirin_schnet --items 0:2,0.001:2
modal run --detach cloud/modal/app.py::runs --config configs/sweep/aspirin_support.yml \
    --system aspirin_schnet --items 0.001:0,0.001:1,0.001:2
```

The other three settings use the same two commands with the configs listed in
[configs/README.md](configs/README.md). Each run writes
`results/sweeps/<sweep name>/<molecule>_schnet/train/lam<λ>/<molecule>_schnet_seed<seed>/ckpt.pt`.

</details>

<details>
<summary><b>4. The 300 ps test</b></summary>

The protocol of Fu et al.: Nosé–Hoover at 500 K, 0.5 fs steps, up to 300 ps, from five fixed test
frames per model.

```bash
# Stage A, plus the control and ROAM from the Langevin sweep
modal run --detach cloud/modal/fane_md.py::main --molecule aspirin --seeds 0,1,2 \
    --lams 0,0.001 --sweep aspirin_fu
# any other checkpoint is passed as --extra <variant>=<path with {seed}>, here ROAM+ under Langevin
modal run --detach cloud/modal/fane_md.py::main --molecule aspirin --seeds 0,1,2 \
    --extra "support=/vol/results/sweeps/aspirin_support/aspirin_schnet/train/lam0.001/aspirin_schnet_seed{seed}/ckpt.pt"
```

Each simulation writes
`results/fu_md/<molecule>_schnet/<variant>_seed<seed>/rep<start seed>_init<frame>/result.json`.
For the Nosé–Hoover settings, `modal run --detach cloud/modal/app.py::followups --kind nh` runs
steps 3 and 4 for ROAM and ROAM+ on aspirin and naphthalene in one go.

</details>

<details>
<summary><b>5. Scoring</b></summary>

```bash
modal run cloud/modal/fane_md.py::check --molecule aspirin                    # lists incomplete trajectories
modal run cloud/modal/fane_md.py::report --molecule aspirin                   # bond-rule survival per variant
modal run cloud/modal/fane_md.py::hr_report --molecules aspirin,naphthalene   # h(r) error and strict check
modal volume get mlipstab results/fu_md/aspirin_schnet/hr.json .
python report/schnet_results/scripts/compare.py hr.json
```

`hr.json` is the file committed as `report/thermostat_results/data/hr_<molecule>.json`.

</details>

## Further experiments

| Experiment | Where |
|---|---|
| Preliminary comparison with StABlE on aspirin | `cloud/modal/options.py`, scores in `report/schnet_results/data/hr_aspirin_options.json` |
| GemNet-T pilot on naphthalene | [report/gemnet_results/](report/gemnet_results/), [docs/gemnet_support.md](docs/gemnet_support.md) |
| Course milestone, SchNet on rMD17 ethanol | [report/milestone/](report/milestone/) |

The repository also holds code that the reported results do not use: a reimplementation of CRMSE
(`src/mlipstab/losses/crmse.py`), a variant with the h(r) term of StABlE
(`src/mlipstab/losses/observable.py`), and the rMD17, MD22 and NequIP paths of the milestone
pipeline (`scripts/prepare_*.py`, `scripts/pretrain.sh`).

## Citation

```bibtex
@misc{argento2026roam,
  title        = {Free to {ROAM}: Rollout Out-of-Distribution Anchored Margins for Stable Machine-Learned Molecular Dynamics},
  author       = {Argento, Daniel and Lu, Hubert and Ranjan, Rishabh},
  year         = {2026},
  howpublished = {CS230: Deep Learning final project, Stanford University},
  url          = {https://github.com/rranj12/MLIP_Stability_Training}
}
```

## Acknowledgments

This project builds on [StABlE-Training](https://github.com/ASK-Berkeley/StABlE-Training) (Raja et
al., TMLR 2025), which builds on [MDsim](https://github.com/kyonofx/MDsim) (Fu et al., TMLR 2023).
StABlE-Training has no license file, so it is included as an unmodified, pinned submodule and not
copied. Stage A and the 300 ps test use MDsim at commit `61ca2cf`.

Data: MD17 (Chmiela et al., 2017) with the splits of Fu et al. (Zenodo record 7196767). The
milestone pipeline uses rMD17 (Christensen and von Lilienfeld, 2020) and MD22 (Chmiela et al.,
2023). CRMSE (Tzivrailis et al., arXiv:2606.31660) is reimplemented from the paper.
