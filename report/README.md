# Reports

The top-level [README](../README.md) maps the names used here ("plain margin", "Option 1", variant tags) to
the names in the paper (ROAM, ROAM+).

| Folder | Status | What it is |
|---|---|---|
| **[thermostat_results/](thermostat_results/)** | **Final results** | SchNet on aspirin, naphthalene and ethanol. ROAM and ROAM+ with Stage B under Langevin and Nosé–Hoover, the 300 ps test of Fu et al., five metrics. Source of Tables 3, 5, 7 and 8 and of the per-run survival figure in the paper. |
| [schnet_results/](schnet_results/) | Earlier analysis | SchNet analysis with an earlier λ selection. `scripts/compare.py` is the scorer used for the final tables, and `data/hr_aspirin_options.json` holds the StABlE comparison in Appendix D of the paper. |
| [gemnet_results/](gemnet_results/) | Pilot | GemNet-T pilot, summarized in Appendix C of the paper. The main study is SchNet only. |
| [milestone/](milestone/) | Course milestone | Milestone write-up (SchNet on rMD17 ethanol), with its notes, data, figures and the script that builds them. |
| [compute/](compute/) | Supporting | Measured compute time per molecule and stage. |
| [handoff/](handoff/) | Working notes | Step-by-step guide to the project written for the team. |

The stability and h(r) columns of the tables can be rebuilt from the committed per-run data with numpy alone,
from the repository root:

```bash
python report/schnet_results/scripts/compare.py report/thermostat_results/data/hr_aspirin.json
python report/schnet_results/scripts/compare.py report/thermostat_results/data/hr_naphthalene.json
python report/schnet_results/scripts/compare.py report/schnet_results/data/hr_aspirin_options.json   # StABlE comparison
```
