# Paired SchNet comparisons on Fu MD17

This suite uses the Nosé–Hoover ROAM+ configuration for aspirin and naphthalene. Each arm loads the same seed-specific Stage A SchNet from the existing mlipstab volume. The two molecular systems run separately. The harness leaves existing sweep outputs alone.

## Inspect locally without running MD or training

From the repository root, initialize the pinned StABlE submodule if absent. Run these commands with NumPy and PyYAML, or use uv as shown.

```sh
uv run --no-project --with numpy --with pyyaml python scripts/compare_schnet.py plan --method stable
uv run --no-project --with numpy --with pyyaml python scripts/compare_schnet.py plan --method crmse --molecule naphthalene --seed 2
modal run cloud/modal/compare_schnet.py --help
```

The runner inherits the existing Modal image from cloud/modal/app.py (Python 3.10, CUDA 12.1, torch 2.3.0, PyG 2.5.3, NequIP 0.6.1). Run in the profile holding the Fu data and the mlipstab volume. The preflight expects results/checkpoints/fane_seed{seed}/schnet/md17-{molecule}_10k_schnet/checkpoints/best_checkpoint.pt and the original MD17 split under data/forces_not_enough/md17/{molecule}/10k. Checkpoint hashes and YAML seeds guard against mixing runs.

| Arm | Settings and tradeoffs |
| --- | --- |
| stageA | Frozen Fu weights. The runner rejects a competing best_training_checkpoint.pt. |
| control, roam, plus | Fresh Adam at 1e-5, 3 × 500 updates of 100 labeled frames. Control λ = 0. ROAM and ROAM+ use the archived NH λ = 0.003, with the extra 0.3 Å pair detector only on plus. |
| stable | Upstream StABlE. Same 128 replicas, 500 K, 0.5 fs and NH thermostat. Retains SGD at 0.001, 0.25 Å trigger criterion, 75% instability trigger, E/F weight 10 and 500 epochs. The number of learning steps depends on the trigger. A run without learning checkpoints fails explicitly. Uses the last saved cycle checkpoint. |
| crmse | Adaptation with the same fresh Adam, clipping, 1,500 updates and 150,000 supervised examples as ROAM. Each of three cycles advances 1,000 persistent negatives by 200 ULA steps. Retains CRMSE λ = 0.015. The sampler uses a rollout-seeded buffer without mass preconditioning. |

This is a matched starting point and evaluation protocol. Record elapsed training time from run.json and report StABlE learning epochs separately. The arms have different sampling costs. Three CRMSE refreshes match the ROAM cycle count and change the original CRMSE update schedule. Treat this as a pilot adaptation.

## GPU commands for later

Start with the validation and loading checks. These commands use GPU time. Check logs for 9,500/500/10,000 train/validation/test frames and 1,000 disjoint tuning frames. If tune data is missing, run the repository's sweep_lambda.py prepare-tune command for that molecule in the mounted training environment first.

```sh
modal run cloud/modal/compare_schnet.py --action check --seeds 0,1,2 --molecule aspirin
modal run cloud/modal/compare_schnet.py --action check --methods crmse --step-size 1e-5 --molecule aspirin
```

The step size above is a probe in Å²/eV. Compare candidate values on the same 32 training starts over 200 steps, inspect finite displacements and chain movement, and choose separately per molecule. Training requires an explicit positive step size. Validate the resulting model on tune frames. A finite probe alone does not establish sampling quality.

Use a fresh alphanumeric tag per experiment. Each method/seed runs in its own GPU container. For a small pilot, limit the methods and seeds first. The following shell commands require setting ULA_STEP to the chosen value.

```sh
modal run --detach cloud/modal/compare_schnet.py --action train --methods control,roam,plus,stable,crmse --step-size "${ULA_STEP:?set a calibrated step}" --seeds 0,1,2 --tag nh1 --molecule aspirin
modal run --detach cloud/modal/compare_schnet.py --action tune --methods stageA,control,roam,plus,stable,crmse --seeds 0,1,2 --tag nh1 --molecule aspirin
```

Wait for training to finish before tuning. Inspect results/comparisons/nh1/aspirin/{method}/seed{seed}/ for resolved configs, logs, run.json and final.pt. Existing training directories are protected. Retry failed jobs under a new tag. The shared evaluator writes results/eval/comparisons/nh1/aspirin/{method}/seed{seed}/metrics.json. Compare support.mean_tau_ps on the same 64 tune starts at 100 ps, 0.5 Å pair tolerance fitted on training ranges, and force MAE within 5% of control. Record failed constraints. Keep test evaluation separate until settings are frozen.

## Final evaluation

Rescore the same test split, then use Fu's historical environment for 300 ps at 500 K with five shared starts per seed. Repeat for naphthalene by changing the molecule and path. The final launcher automatically includes Stage A. It skips missing weights, so check all five trained arms have final.pt for all three seeds and verify 15 finished runs per arm before reporting.

```sh
modal run cloud/modal/compare_schnet.py --action accuracy --methods stageA,control,roam,plus,stable,crmse --seeds 0,1,2 --tag nh1 --molecule aspirin
extra=$(python3 -c 'print(",".join("nh1_"+m+"=/vol/results/comparisons/nh1/aspirin/"+m+"/seed{seed}/final.pt" for m in ["control","roam","plus","stable","crmse"]))')
modal run --detach cloud/modal/fane_md.py::main --molecule aspirin --seeds 0,1,2 --extra "$extra"
modal run cloud/modal/fane_md.py::hr_report --molecules aspirin --variants stageA,nh1_control,nh1_roam,nh1_plus,nh1_stable,nh1_crmse --out-name hr_nh1.json
```

Test errors are in accuracy.json. The final histogram and per-trajectory exit times are in results/fu_md/aspirin_schnet/hr_nh1.json. The legacy scorer fits distance ranges to the entire MD17 reference. Keep this final metric distinct from tuning. Report paired effects by training seed and compare equal time windows with matched survivor counts.
