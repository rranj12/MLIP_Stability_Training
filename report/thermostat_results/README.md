# Final results: SchNet, final configuration

These are the results reported in the course paper (Tables 3, 5, 7 and 8 and the per-run survival figure).
Write-up with force errors: [thermostat_results.pdf](thermostat_results.pdf) (source `thermostat_results.tex`).

This folder was written before the method was named. "Plain margin" is **ROAM** and "Option 1" is **ROAM+**.

## Final configuration
- **Model / data:** SchNet; aspirin, naphthalene, ethanol; Fu et al.'s MD17 splits (9,500 / 500 / 10,000).
- **Stage A:** Fu's MDsim SchNet, Stage A seeds 0–2 (`results/checkpoints/fane_seed{0,1,2}` on the Modal volume).
- **Stage B:** 3 cycles × 500 updates, margin 10 kT, weight λ.
- **Two margin versions:**
  - *Plain margin:* penalizes bond failures only (`detect.pair_margin: null`).
  - *Option 1:* also penalizes any atom pair > 0.3 Å outside its training range (`detect.pair_margin: 0.3`).
- **λ rule (same for every molecule and thermostat, no judgment):** sweep the *plain margin* over λ;
  keep λ whose force error is within 5% of the λ = 0 control; pick the lowest bond-failure fraction, then the
  smallest λ within 1 SE of it. Option 1 is then trained at that λ.
- **Training thermostats:** Langevin and Nosé–Hoover (both reported).
- **Test (all rows):** Fu et al.'s protocol — Nosé–Hoover, 500 K, 300 ps, 5 starts × 3 seeds = 15 runs.
- **Metrics:** force error, bond rule (Fu), strict check (any pair > 0.5 Å outside range), hidden distortion, h(r) error.

## Selected λ
| | Langevin | Nosé–Hoover |
|---|---|---|
| Aspirin | 0.001 | 0.003 |
| Naphthalene | 0.003 | 0.003 |
| Ethanol | 0 (already stable, nothing to train) | 0 |

The λ = 0.01 rows are extra comparison points (excluded for the plain margin by the 5% force limit), not selected values.
They exist for Nosé–Hoover training only. The matching Langevin rows are not part of the reported results;
`modal run --detach cloud/modal/app.py::followups --kind langevin_lam0.01` trains and tests them.

## Configs
| Arm | Langevin | Nosé–Hoover |
|---|---|---|
| Plain-margin λ sweep (selects λ) | `configs/sweep/{aspirin,naphthalene}.yml`, `ethanol_fu.yml` | `configs/sweep/schnet_nh_<molecule>_margin.yml` |
| Option 1 at selected λ | `configs/sweep/{aspirin,naphthalene,ethanol}_support.yml` | `configs/sweep/schnet_nh_<molecule>.yml` |

Launchers: `cloud/modal/app.py` (`followup`, `followups`, `select`), Fu tests `cloud/modal/fane_md.py` (`launch`, `check`, `hr_report`).

## Files
- `data/hr_{aspirin,naphthalene}.json` — per-run scores behind both tables (all rows n = 15).
- `figures/survival.{pdf,png}` — built by `scripts/build_fig.py`.
- Score a results file with `python3 report/schnet_results/scripts/compare.py <hr json>`.
