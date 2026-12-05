# configs/

Configs are YAML files. An `includes:` key is resolved relative to the including file
(`mlipstab.config.load_config`), so most files are a few overrides on top of a base.

The report and the code use different names for the same things:

| Report | Configs, code and result tags |
|---|---|
| ROAM | "margin" or "plain margin": `detect.pair_margin: null` |
| ROAM+ | "Option 1" or "support": `detect.pair_margin: 0.3` |
| Fu et al. data, training settings and 300 ps test | `fane` prefix ("Forces are Not Enough"), `_fu` suffix |
| Stage B simulations under Nosé–Hoover | `nh` |

## Final study (SchNet on aspirin, naphthalene and ethanol)

| Step | Stage B thermostat | Config | Sweep `name` = folder under `results/sweeps/` |
|---|---|---|---|
| Stage A training | | `reproduce/fane_schnet_naphthalene/train.yml` (the molecule is replaced at launch) | |
| ROAM λ sweep, selects λ | Langevin | `sweep/aspirin.yml`, `sweep/naphthalene.yml`, `sweep/ethanol_fu.yml` | `aspirin_fu`, `naphthalene_fu`, `ethanol_fu` |
| ROAM+ at the selected λ | Langevin | `sweep/<molecule>_support.yml` | `<molecule>_support` |
| ROAM λ sweep, selects λ | Nosé–Hoover | `sweep/schnet_nh_<molecule>_margin.yml` | `schnet_nh_<molecule>_margin` |
| ROAM+ at the selected λ | Nosé–Hoover | `sweep/schnet_nh_<molecule>.yml` | `schnet_nh_<molecule>` |
| 300 ps test, the five fixed starts | | `reproduce/fane_gemnet_t_naphthalene/protocol.yml`, key `evaluation.replicas` | |

Ethanol selected λ = 0 under both thermostats, so no ROAM or ROAM+ model was trained for it.

Include chain: `sweep/lambda.yml` (λ grid, selection rule, fixed Stage B budget) is included by
`sweep/naphthalene.yml` (Fu et al.'s MD17 data, Stage A checkpoints), which every other sweep config
above includes directly or indirectly. `margin/base.yml` holds the Stage B defaults, and
`eval/rmd17_500K.yml` the evaluation that scores each run on the tuning frames during selection.

Two names are easy to trip over:

- `sweep/aspirin.yml` and `sweep/naphthalene.yml` have the sweep names `aspirin_fu` and
  `naphthalene_fu`, while the ethanol file is itself called `ethanol_fu.yml`.
- `reproduce/fane_gemnet_t_naphthalene/protocol.yml` is the manifest of the GemNet-T reproduction,
  but the SchNet tests also read their five starting frames and seeds from it.

These names were kept: run outputs on the Modal volume are stored under them, and the launchers in
`cloud/modal/` build paths from them.

## Everything else

| Config | What it is | In the final results |
|---|---|---|
| `sweep/schnet_nh.yml` | Base of the Nosé–Hoover SchNet sweeps | yes, by inclusion |
| `sweep/schnet_nh_smoke.yml` | Small end-to-end check of the Nosé–Hoover sweep | no |
| `sweep/aspirin_hr0.3.yml`, `sweep/aspirin_hr1.yml` | "Option 2": ROAM plus StABlE's h(r) term | no |
| `sweep/gemnet_support.yml`, `sweep/gemnet_support_nh.yml` | Templates for the GemNet-T pilot | pilot only |
| `sweep/gemnet_t.yml` | GemNet-T λ sweep on rMD17 ([notes](../docs/lambda_sweeps.md)) | no |
| `reproduce/fane_gemnet_t_*/` | GemNet-T baseline reproduction: training configs, upstream simulation config, manifest | pilot only |
| `margin/aspirin_schnet.yml`, `margin/aspirin_gemnet_t.yml`, `margin/md22.yml` | Single Stage B runs outside a sweep, on rMD17 or MD22 data | no |
| `eval/md22_500K.yml` | Evaluation protocol for MD22 molecules | no |
| `stable/aspirin_schnet_train.yml` | StABlE baseline on rMD17, in StABlE's own config format | no |
| `crmse/base.yml` | Settings for the CRMSE baseline, reimplemented from the paper | no |
