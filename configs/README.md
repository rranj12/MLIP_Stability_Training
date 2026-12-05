# configs/

Configs are YAML files. An `includes:` key is resolved relative to the including file
(`mlipstab.config.load_config`), so most files are a few overrides on top of a base.

The paper and the configs use different names for the same things:

| Paper | Configs, code and result tags |
|---|---|
| ROAM | "margin" or "plain margin", `detect.pair_margin: null` |
| ROAM+ | "Option 1" or "support", `detect.pair_margin: 0.3` |
| Data, training settings and 300 ps test of Fu et al. | `fane` prefix ("Forces are Not Enough"), `_fu` suffix |
| Stage B simulations under Nosé–Hoover | `nh` |

## Final study (SchNet on aspirin, naphthalene and ethanol)

| Step | Stage B thermostat | Config | Sweep name (folder under `results/sweeps/`) |
|---|---|---|---|
| Stage A training | | `reproduce/fane_schnet_naphthalene/train.yml` (the molecule is replaced at launch) | |
| ROAM λ sweep, which selects λ | Langevin | `sweep/aspirin.yml`, `sweep/naphthalene.yml`, `sweep/ethanol_fu.yml` | `aspirin_fu`, `naphthalene_fu`, `ethanol_fu` |
| ROAM+ at the selected λ | Langevin | `sweep/<molecule>_support.yml` | `<molecule>_support` |
| ROAM λ sweep, which selects λ | Nosé–Hoover | `sweep/schnet_nh_<molecule>_margin.yml` | `schnet_nh_<molecule>_margin` |
| ROAM+ at the selected λ | Nosé–Hoover | `sweep/schnet_nh_<molecule>.yml` | `schnet_nh_<molecule>` |
| 300 ps test, five fixed starting frames | | `reproduce/fane_gemnet_t_naphthalene/protocol.yml`, key `evaluation.replicas` | |

Ethanol selected λ = 0 under both thermostats, so no ROAM or ROAM+ model was trained for it.

`sweep/lambda.yml` holds the λ grid, the selection rule and the fixed Stage B budget. `sweep/naphthalene.yml`
includes it and adds the MD17 data of Fu et al. and the Stage A checkpoints. Every other sweep config above
includes `sweep/naphthalene.yml` directly or indirectly. `margin/base.yml` holds the Stage B defaults, and
`eval/rmd17_500K.yml` the evaluation that scores each run on the tuning frames during selection.

Two names need care. `sweep/aspirin.yml` and `sweep/naphthalene.yml` carry the sweep names `aspirin_fu` and
`naphthalene_fu`. The SchNet tests read their starting frames from the GemNet-T protocol file listed above.
The names were kept because run outputs on the Modal volume are stored under them.

## Other configs

| Config | What it is |
|---|---|
| `sweep/schnet_nh.yml` | Base of the Nosé–Hoover SchNet sweeps |
| `sweep/schnet_nh_smoke.yml` | Small end-to-end check of the Nosé–Hoover sweep |
| `sweep/aspirin_hr0.3.yml`, `sweep/aspirin_hr1.yml` | ROAM plus the h(r) term of StABlE ("Option 2"), part of the StABlE comparison |
| `sweep/gemnet_support.yml`, `sweep/gemnet_support_nh.yml` | GemNet-T pilot |
| `sweep/gemnet_t.yml` | GemNet-T λ sweep on rMD17 ([notes](../docs/lambda_sweeps.md)) |
| `reproduce/fane_gemnet_t_*/` | GemNet-T baseline reproduction |
| `margin/aspirin_schnet.yml`, `margin/aspirin_gemnet_t.yml`, `margin/md22.yml` | Single Stage B runs outside a sweep, on rMD17 or MD22 data |
| `eval/md22_500K.yml` | Evaluation protocol for MD22 molecules |
| `stable/aspirin_schnet_train.yml` | StABlE on rMD17, in StABlE's own config format |
| `crmse/base.yml` | Settings for CRMSE, reimplemented from the paper |
