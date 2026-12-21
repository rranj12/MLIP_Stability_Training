# Does ROAM+ preserve aspirin's conformations?

Research handoff for Daniel and his agent · 20 December 2026 · Code reviewed at `f0beae2`

**Start with the existing aspirin trajectories and checkpoints.** Compare the shapes SchNet visits with the energies it assigns to those shapes. Bring back one figure, a paired results table and a recommendation on whether to test a new loss. The reference-data checks below are complete. The learned-model comparisons and training pilot are proposed work.

## Why this question matters

ROAM penalizes bond failures. ROAM+ also flags any atom pair more than 0.3 Å outside its training range. Both train toward a relative energy gap of 10 kBT between a failed snapshot and an earlier anchor. For aspirin with Langevin training, the archived median time to strict failure rose from about 37 ps with ROAM to 90 ps with ROAM+. The strict evaluation uses a 0.5 Å pair tolerance. Training and evaluation therefore reward closely related behavior. [Final protocol](../report/thermostat_results/README.md) · [Results](../report/thermostat_results/thermostat_results.pdf)

A **torsion** measures how two parts of a molecule twist around a bond. Its **distribution** records how much time the molecule spends at each angle. **Transition frequency** measures how often it moves between distinct conformations. Two trajectories can each spend half their time in A and half in B, even if one switches once and the other switches twenty times.

**Artificial trapping** occurs when the learned potential makes a legitimate shape too hard to leave. A trapped molecule can keep its bonds and pass every distance check. A naturally slow rotation or short simulation can look similar. The current results leave all three explanations open.

One plausible mechanism is an undersampled but legitimate configuration being penalized. Another is the model lowering an already distorted anchor to satisfy the margin. The aggregate distance histogram h(r) can hide a change in one rotating group. A torsion gives us a targeted way to test these hypotheses.

- Fu et al. found that learned potentials missed transition regions in alanine dipeptide and recovered an inaccurate free-energy surface. [Section 7 and Figure 5](https://arxiv.org/pdf/2210.07237)
- CRMSE reports aspirin ester torsion errors and improvement after contrastive training. Its Monte Carlo samples inform equilibrium comparisons. Physical transition rates require time-resolved dynamics. [Figure 13](https://arxiv.org/pdf/2606.31660)
- A study of flexible molecules found incomplete conformer coverage in rMD17. Our experiments use the original Fu MD17 split, so check coverage directly. [Chemical Science, 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11323334/)

## What we verified on Fu MD17

All indices below are **zero-based** for the 21-atom aspirin ordering in the Fu files. Verify the atom ordering and bonds before applying them to another dataset. Angles wrap at ±180°. The percentiles describe this particular angle convention.

| Torsion | Atom indices | Training 5th–95th percentiles | Use |
|---|---|---|---|
| Ring–ester | 5, 6, 12, 11 | −141.1° to +128.4° | Primary diagnostic with two populated angular regions |
| Internal ester | 6, 12, 11, 8 | −28.8° to +26.5° | Independent check within a narrower range |
| Ring–carboxyl | 6, 5, 10, 7 | −162.4° to +166.3° | Independent check accounting for angle wraparound |

For the ring–ester torsion the 9,500 training frames give these counts in consecutive 30° bins starting at −180°.

```text
250  1222  2282  1841  563  30  20  302  1211  1088  575  116
```

The 0.3 Å pair rule flagged **0/500 validation** and **0/1,000 tuning** frames. The largest excursions beyond training bounds were 0.222 and 0.147 Å respectively. This weakens the hypothesis that the detector routinely rejects sampled reference shapes. It leaves open how training changes the energy surface between them. These split histograms contain no information about the chronological order of transitions.

<details>
<summary>Reproduce the reference check from the repository root</summary>

The local audit cache is outside Git. On the mlipstab volume use `/vol/data/forces_not_enough/md17/aspirin/10k` for `root`. Run with the project Python environment.

```sh
PYTHONPATH=src python - <<'PY'
from pathlib import Path
import numpy as np
from mlipstab.eval.observables import dihedral

root = Path("results/audits/gemnet_tune_overlap/data/forces_not_enough/md17/aspirin/10k")
def frames(split):
    with np.load(root / split / "nequip_npz.npz") as data:
        return data["R"]

train = frames("train")
for atoms in [(6, 12, 11, 8), (5, 6, 12, 11), (6, 5, 10, 7)]:
    phi = dihedral(train, *atoms)
    print(atoms, np.percentile(phi, [5, 95]).round(1))
    print(np.histogram(phi, bins=np.arange(-180, 181, 30))[0])

i, j = np.triu_indices(train.shape[1], 1)
def distances(x):
    return np.linalg.norm(x[:, i] - x[:, j], axis=-1)

d = distances(train)
for split in ["val", "tune"]:
    x = distances(frames(split))
    excess = np.maximum(x - d.max(0), d.min(0) - x).max(1)
    print(split, len(x), (excess > 0.3).sum(), excess.max())
PY
```

</details>

## A. Screen existing trajectories first

1. Locate `/vol/results/fu_md/aspirin_schnet/<variant>_seed<s>/rep<seed>_init<idx>/` on the Modal volume. Read `atoms.traj` and `result.json`. The [archived scores](../report/thermostat_results/data/hr_aspirin.json) contain summaries only. If files are missing, report the exact missing paths before scheduling new simulations.
2. Match each training seed (0–2) and each of the five starts across arms. Use the [archive's variant mapping](../report/thermostat_results/scripts/build_fig.py). Analyze the two training thermostats separately. All final tests used Nosé–Hoover at 500 K.

| Training | Frozen | Continued training | ROAM | ROAM+ |
|---|---|---|---|---|
| Langevin | `stageA` | `lam0` | `lam0.001` | `support` |
| Nosé–Hoover | `stageA` | `nh_lam0` | `nh_margin_lam0.003` | `nh_support_lam0.003` |

3. Check retry trimming and initial coordinates using [the trajectory scorer](../scripts/fane_hr.py). In particular, `nh_margin_lam0.003_seed0/rep124_init4385` records a pair exit at 0 ps even at 1 Å after 1,703 frames were trimmed. Keep the recorded result visible and show sensitivity to this suspect pair.
4. Compute each angle with [dihedral](../src/mlipstab/eval/observables.py). Start with matched 0–10 ps windows, then 10–50 ps and later windows where both arms have coverage. Report the number of pairs contributing and strict survival alongside each result. Report how many frames actually violate bounds and how often they recover. The existing hidden-distortion statistic counts all time after the first exit, including recovery.
5. Compare normalized angular histograms using base-2 Jensen–Shannon **divergence** (0 identical, 1 disjoint). Square SciPy's Jensen–Shannon distance if using that API. Include empty bins. The [existing evaluator](../scripts/evaluate.py) computes free-energy error on mutually occupied bins, which can hide missing states. For visualization use F(φ) = −kBT log p(φ) plus a common choice of zero, with empty bins marked.
6. Estimate sampling variation from equal-duration contiguous blocks of a suitable reference trajectory. Match temperature, ensemble and time resolution for physical claims. Without a matched reference, report changes relative to control and MD17 coverage. Use chronological trajectories for transitions, define state interiors and a minimum dwell time, and skip rate claims when crossings are sparse.

## B. Check whether the model itself favors one shape

Load the seed-matched Stage A, continued-training, ROAM and ROAM+ checkpoints using [MDSimBackend](../src/mlipstab/mdsim_backend.py). Use the same labeled validation or tuning geometries for every model. Preserve the final test set for confirmation.

- Subtract each model's mean energy offset relative to DFT on a fixed training subset. Plot signed energy residuals and force MAE by ring–ester bin, with sample counts. Compare ROAM+ with its matched control. These are conditional energy errors, distinct from the free energy inferred from populations.
- If one angular region is consistently overpopulated and assigned too low an energy, inspect the corresponding failure–anchor pairs. Check whether the earlier frame was already outside the pair bounds. Compare centered energy changes at both endpoints.
- A cheap ablation is `stage_b.anchor: labeled`. [The implementation](../src/mlipstab/losses/anchors.py) finds the training frame whose interatomic distances most closely match the earlier rollout anchor. Existing energy and force labels resist arbitrary shifts. Check match distances and retain gradients through both endpoints. A poor match can introduce its own bias.

**Decision for Daniel.** Return a two-panel figure with angular populations and centered energy errors, plus a table of divergence, matched counts, survival and force MAE by seed. Look for differences larger than reference sampling variation with consistent direction across seeds. If only short trajectories disagree, check sampling and starting-state dependence. If both analyses implicate the same region, prioritize a targeted intervention. If no reproducible discrepancy appears, keep torsions as an evaluation metric and spend the training budget on matched StABlE and CRMSE comparisons.

## C. Conditional Stage B pilot

Keep SchNet's architecture and inference unchanged. Add a small distribution penalty to the supervised and ROAM+ losses during fine-tuning. For a selected torsion, let each snapshot contribute a one-hot vector of circular angle bins. The average vector is the population histogram.

$$
L = L_{E,F} + \lambda L_{\mathrm{margin}} + \gamma \sum_b (p_\theta(b)-p_{\mathrm{ref}}(b))^2.
$$

Use a training-only reference appropriate to the rollout temperature. A poorly matched reference can teach the wrong populations. The objective targets populations. It cannot guarantee correct transition times.

- Reuse [the Boltzmann covariance estimator](../src/mlipstab/losses/observable.py) with per-frame angle bins in place of the all-pairs histogram. Wire it into [train_stability.py](../scripts/train_stability.py) and [Stage B](../src/mlipstab/train/stage_b.py). A detached histogram difference alone supplies no parameter gradient.
- [The guarded backend](../src/mlipstab/mdsim_backend.py) currently rejects observable training. Support sampling before the first reset, exclude initialization and restarted frames, and track effective sample coverage. Refresh samples as weights change. Short, censored rollouts may bias an equilibrium estimator. If all samples fall in one bin, the covariance signal vanishes. Check for zero gradient before normalizing the weight and revisit sampling first.
- The [previous h(r) pilot](../report/schnet_results/schnet_results.tex) gave limited gains. A torsion-specific objective is a hypothesis worth testing only after A and B.
- Compare unchanged ROAM+ with two exploratory initial gradient ratios, 5% and 20% of the supervised gradient norm. These ratios are distinct from the raw coefficient γ. Use identical checkpoints, three seeds, starts, rollout budget and updates. Fit only the ring–ester torsion. Keep the other two independent.
- Advance only if the paired improvement exceeds sampling variation, strict survival holds up, held-out torsions remain accurate and force MAE stays within 5% of the continued-training control. Show all seeds and disclose the cost. A better training histogram alone is insufficient.
