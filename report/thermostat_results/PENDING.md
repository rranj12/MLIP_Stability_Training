# Still running: Langevin λ = 0.01 (as of Dec 3, 2026, ~9 pm PT)

Everything else in `thermostat_results.pdf` is final (all rows use the full 15 test runs).

## What is running
The two Langevin λ = 0.01 rows, so the λ = 0.01 thermostat comparison is two-sided
(today the PDF has λ = 0.01 only for Nosé–Hoover training, and lists this as a limitation).

| Molecule | Arm | Training | Force-error eval | Fu 300 ps tests (5 starts × 3 seeds) |
|---|---|---|---|---|
| Aspirin | Plain margin, λ = 0.01 | done (seeds 0–2) | running (seeds 0–1 done earlier) | queued |
| Aspirin | Option 1, λ = 0.01 | done (seeds 0–2) | running | queued |
| Naphthalene | Plain margin, λ = 0.01 | done (seeds 0–2) | running (seeds 0–1 done earlier) | queued |
| Naphthalene | Option 1, λ = 0.01 | done (seeds 0–2) | running | queued |

- Launched with `modal run --detach cloud/modal/app.py::followups --kind langevin_lam0.01`
  (`followup("langevin_lam0.01", molecule)` in `cloud/modal/app.py`).
- Trained under Langevin, tested under Fu's protocol (Nosé–Hoover, 500 K, 300 ps), like every other row.
- Test outputs land on the Modal volume `mlipstab` under
  `results/fu_md/<molecule>_schnet/{lam0.01,support_lam0.01}_seed{0,1,2}/`.

## To finish (when all 60 test runs have `result.json`)
1. Check for incomplete trajectories: `modal run cloud/modal/fane_md.py::check --molecule <molecule>`
   (re-run any it lists with `--quarantine`, then relaunch the same `followups` command; finished work is skipped).
2. Score: `modal run cloud/modal/fane_md.py::hr_report --molecules aspirin,naphthalene --variants stageA,lam0,lam0.01,support_lam0.01 --out-name hr_l01.json`,
   then `python3 report/schnet_results/scripts/compare.py <downloaded hr_l01.json>`.
3. Add a "Langevin, λ = 0.01" margin row and Option 1 row to both tables in `thermostat_results.tex`
   (force error from `results/eval/sweeps/<molecule>_{fu,support}/<molecule>_schnet/tune/lam0.01_seed*/metrics.json`),
   update the Langevin vs. Nosé–Hoover bullets, drop the "one-sided" limitation, rebuild with `tectonic`, push.

If the run stops early, the usual cause is the Modal spend limit; raise it and relaunch the same command.
