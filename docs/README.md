# docs/

Working notes written while the project was running. They record decisions, checks and dead ends.
None of them is needed to reproduce the final results, which are described in the top-level
[README](../README.md) and in [report/thermostat_results/](../report/thermostat_results/).

| File | What it covers |
|---|---|
| [design_notes.md](design_notes.md) | How the ROAM loss differs from StABlE and CRMSE, and the reasons for the softplus scale, the anchor choice and the detection threshold. The threshold measurements are from the milestone (rMD17 ethanol). |
| [gemnet_support.md](gemnet_support.md) | GemNet-T pilot: how Stage A was evaluated and how λ was swept with the ROAM+ definition ("Option 1"). Results are in [report/gemnet_results/](../report/gemnet_results/). |
| [fane_reproduction.md](fane_reproduction.md) | Reproduction of the GemNet-T naphthalene baseline of Fu et al.: environment, data, launcher and an audit of the paper's revisions. |
| [fane_aspirin_pretraining.md](fane_aspirin_pretraining.md) | Log of the GemNet-T aspirin pretraining. |
| [lambda_sweeps.md](lambda_sweeps.md) | Design of a GemNet-T λ sweep on rMD17 (`configs/sweep/gemnet_t.yml`), written before the pilot. |
| [experiment_log.md](experiment_log.md) | Dated log of the GemNet-T work, 2026-11-25 to 2026-12-01. |

`fane` in file and config names stands for Fu et al., "Forces are Not Enough", whose data splits,
training settings and 300 ps test this project follows.
