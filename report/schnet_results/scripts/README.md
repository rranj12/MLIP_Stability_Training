# Report analysis scripts

Inputs in `../data/` are copies of `results/fu_md/<molecule>_schnet/hr*.json` and `hr_curves*.npz` from the Modal
volume, written by `scripts/fane_hr.py` (via `cloud/modal/fane_md.py::hr_report`).

| Script | Makes | Run |
|---|---|---|
| `build_figs.py` | figures 1-3 (`stageA_vs_fu.pdf`, `margin_bond_vs_strict.pdf`, `hr.pdf`) | `python build_figs.py ../data ../figures` |
| `compare.py` | Section 6 table (bond rule, strict check, hidden distortion, h(r)) | `python compare.py ../data/hr_aspirin_options.json` |
| `options_fig.py` | Section 6 figure (`options.pdf`) | `python options_fig.py ../data/hr_aspirin_options.json ../figures/options.pdf` |
| `stable_summary.py` | StABlE training summary (learning epochs, force MAE, observable loss) | `python stable_summary.py <dir of StABlE tfevents files renamed *.tfev>` |
| `tfev.py` | minimal TensorBoard scalar reader used by `stable_summary.py` | |
