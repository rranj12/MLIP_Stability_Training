# docs/

Working notes written while the project was running. They record decisions, checks and dead ends.
None of them is needed to reproduce the final results, which are described in the top-level
[README](../README.md) and in [report/thermostat_results/](../report/thermostat_results/).

| File | What it covers | Status |
|---|---|---|
| [design_notes.md](design_notes.md) | How the margin loss (ROAM) differs from StABlE and CRMSE, and the reasons for the softplus scale, the anchor choice and the detection threshold | Current for the loss. The threshold measurements are from rMD17 ethanol (milestone). |
| [gemnet_support.md](gemnet_support.md) | GemNet-T pilot: protocol for evaluating Stage A and sweeping λ with the ROAM+ detector ("Option 1") | Pilot only. Results: [report/gemnet_results/](../report/gemnet_results/) |
| [fane_reproduction.md](fane_reproduction.md) | Reproducing the GemNet-T / naphthalene baseline of Fu et al.: environment, data, launcher, audit of the paper's revisions | Training paused on 2026-11-29 |
| [fane_aspirin_pretraining.md](fane_aspirin_pretraining.md) | GemNet-T / aspirin pretraining log | Paused on 2026-12-01, not evaluated for stability |
| [lambda_sweeps.md](lambda_sweeps.md) | Plan for GemNet-T λ sweeps on rMD17 (`configs/sweep/gemnet_t.yml`) | Planned; the experiment log records it as not launched |
| [experiment_log.md](experiment_log.md) | Dated log of the GemNet-T work, 2026-11-25 to 2026-12-01 | Historical. Its "Current status" section was last updated on 2026-11-26. |

`fane` in file and config names stands for Fu et al., "Forces are Not Enough", whose data splits,
training settings and 300 ps test this project reproduces.
