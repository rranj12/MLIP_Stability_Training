# Reports

| Folder | Status | What it is |
|---|---|---|
| **[thermostat_results/](thermostat_results/)** | **FINAL — use for the paper** | SchNet on aspirin, naphthalene, ethanol. Final λ rule, plain margin (ROAM) vs. Option 1 (ROAM+), Langevin vs. Nosé–Hoover training, Fu's 300 ps test, five metrics. Source of the main results table, the λ = 0.01 table and the per-run survival figure of the course report. |
| [schnet_results/](schnet_results/) | Superseded | Earlier SchNet analysis (λ chosen with an h(r) gate). Its `scripts/compare.py` is still used to score the final results, and `data/hr_aspirin_options.json` holds the StABlE comparison in the appendix of the course report. |
| [gemnet_results/](gemnet_results/) | Exploratory, not in final results | GemNet-T pilot notes (summarized in the appendix of the course report). The final study is SchNet only. |
| [milestone/](milestone/) | Course milestone | Milestone write-up (SchNet on ethanol, rMD17), with its notes, data, figures and the script that builds them. |
| [handoff/](handoff/) | Working notes | Handoff between partners. |
| [compute/](compute/) | Supporting | Compute-time accounting. |

`context/` is local only and never pushed.

The stability and h(r) columns of the tables can be rebuilt from the committed per-run data with numpy alone,
from the repository root (force errors come from the tuning-frame evaluations on the Modal volume):

```bash
python report/schnet_results/scripts/compare.py report/thermostat_results/data/hr_aspirin.json
python report/schnet_results/scripts/compare.py report/thermostat_results/data/hr_naphthalene.json
python report/schnet_results/scripts/compare.py report/schnet_results/data/hr_aspirin_options.json   # StABlE comparison
```

The top-level [README](../README.md) maps the variant names in the output to the names used in the report.
