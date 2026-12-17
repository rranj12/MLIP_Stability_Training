# Where ROAM goes next: findings on the four open questions

Written 2026-12-14 from five parallel research passes over the repo, the committed per-run data and the literature. Each claim is marked where it matters: **checked** (read in the code, data or paper text), **inferred** (reasoning from checked facts) or **unverified**. The last section lists what could not be checked.

## The short version

1. **GemNet-T fails in the opposite direction from SchNet.** SchNet's energy is too *low* outside the data, so the molecule slides away. GemNet-T's energy is absurdly too *high* at the edge of the data, so the molecule is kicked apart in one step. ROAM can only raise energy, so it is the wrong tool by sign.
2. **Current state-of-the-art models mostly fail in neither way.** Their failures are quieter: wrong observables, a softened energy surface, energy drift, or a simulation cell that expands without limit.
3. **ROAM does not stop the molecule from leaving the data region. It stops the collapse that follows.** That leaves the molecule parked in a distorted state. ROAM+ puts the wall at the edge of the data region instead. This is new, and it comes from the data already committed.
4. **The test can only resolve about a 2x change,** so fine-tuning numbers (margin, softplus scale) would be invisible. The choices that matter are structural: what λ is selected on, how "unhealthy" is defined, what the anchor is, and how much Stage B data is collected.
5. **ROAM's defensible niche is cost and force accuracy** (20 minutes and +3 to 5% force error, against hours and far more for StABlE). CRMSE has never been run here, and a claim against it would not survive review.

---

## 1. Failure modes

### 1a. What the GemNet-T failure is

| | SchNet | GemNet-T |
|---|---|---|
| Onset | Gradual, over picoseconds | One 0.5 fs step |
| Model's energy at the bad frame | Too low | Too high, by about 10⁵ to 10⁶ eV |
| Warning beforehand | Distances drift out of range | None found |
| Hidden distortion | 72 to 83% under ROAM | Zero |

What the data shows (all **checked**):

- 57 of 60 failures move atoms more than 2 Å in a single step.
- On a captured frame the largest force is 6×10⁷ eV/Å, against 3.4 on a normal frame.
- Frames 25 fs and 250 fs before the spike look the same as each other, with normal forces.
- It is a real feature of the learned energy surface, not a numerical bug: it reproduces in 64-bit precision, and the force matches a finite-difference check.
- It is a cliff, not a needle. Adding small random noise to a spike frame still gives a spike 72 to 99% of the time.
- The geometry is nearly, but not quite, ordinary. In the one capture saved locally, one C–C–H angle is bent to 94° (110 to 128° in the other replicas), which puts a C···H distance 0.06 Å below anything in training. The giant force pushes that hydrogen back the right way. So the picture is **a wall in the right place that is about a million times too steep**. This rests on one frame.

### 1b. How the spike arises, and the link to the architecture

GemNet-T is a stack of message-passing blocks with no normalisation layers; it relies on fixed scale constants fitted once at initialisation (**checked** in the code and the GemNet paper).

On the spike frame, the size of the internal signals grows about 100x per block: 23 → 988 → 96,721 → 1.1×10⁷. On a normal frame it stays flat (25 → 8 → 8 → 5). The inputs to the first block are the same size in both cases (**checked**). So the blow-up happens inside the learned layers when the input is slightly outside what they saw in training, and nothing in the architecture bounds it. The layers' amplification factors also grew during training, from about 1.8 at epoch 1 to 4.5 at epoch 260 (**checked**).

Ruled out (**checked**): directly predicted forces (ours are energy gradients), singular basis functions (the config uses Gaussian radial functions and a polynomial cutoff), floating-point precision, and neighbour-list truncation.

Still open: which sub-layer amplifies, and why Nosé–Hoover triggers spikes far more often than Langevin. Confidence in the overall mechanism: medium-high.

### 1c. Why ROAM does not help, and what might

- **Wrong sign.** The mined "bad" frames already sit 0.56 eV above their anchors, more than the 0.43 eV target, so the loss has nothing to do.
- **No precursor.** There is no healthy-then-unhealthy pair to contrast.
- **At λ = 300 it made things worse** (p = 0.001).

Options, most plausible first:

1. **A ceiling loss** (push spike energies *down*). Already tried locally: trained spikes vanish, but each new round of simulation finds 6 to 15 fresh ones. Incremental.
2. **More labelled data at the edges.** Only 9,500 of 326,250 naphthalene frames are used. The literature (Fu et al., Stocker et al.) points at data coverage as the driver.
3. **A smoothness penalty** on noise-perturbed training frames. Aims at the mechanism directly. Speculative.

Two cheap diagnostics would settle most of this: a geometry audit of all mined spikes (are they always at the edge of the data?), and single-point forces on all 326k reference frames (does real data reach the cliffs?). Both are under one GPU-hour.

### 1d. Other models

**Is it true that most state-of-the-art models do not fail like SchNet? Partly.**

- **True:** the best current models rarely show SchNet-style bond drift on small molecules. NequIP is fully stable on every MD17 molecule in Fu et al. (**checked**).
- **Not the whole story:** they do not share GemNet-T's spike as their main failure either. Spikes are documented for GemNet-T, occasionally NequIP (1 of 6 alanine dipeptide runs in Fu et al.) and GemNet on small training sets. No report was found for eSEN, UMA, Orb-v3 or the MACE foundation models under ordinary conditions.
- **Caveat:** nobody publishes a drift-versus-spike label. Most labels here are inferred from how papers describe their failures.

| What goes wrong | Typical models | Would ROAM help? |
|---|---|---|
| Drift into low-energy unphysical states | SchNet, GNN-LF | Yes, this is its target |
| Sudden spike | GemNet-T, sometimes NequIP | Not as designed |
| Energy drift from non-conservative forces | Orb v1/v2, EquiformerV2, eSCN | No, architectural |
| Softened surface (barriers too low) | M3GNet, CHGNet, MACE-MP-0 | Weak |
| Run survives but observables are wrong | Several, including ROAM-trained SchNet | No, and it can make it worse |
| Cell expands without limit in constant-pressure melt-quench | All eight foundation models tested, including UMA-S and MACE-MPA-0 (arXiv 2606.16385, **checked**) | Plausibly: it is drift-like |

**Next testbeds worth considering:**

- NequIP or MACE on Ac-Ala3-NHMe (MD22) at 500 K. StABlE reports on it, so there is a direct baseline.
- A foundation model in the 96-atom melt-quench above, with "unhealthy" defined as density below a threshold. Failure shows within 1 to 10 ps.

Before spending compute on either, plot the largest force over time for a handful of failures. That one figure says whether the failure is a drift or a spike.

---

## 2. Locality

### What the committed data shows

"Leaves data region" is the strict check at 0.5 Å. "Time parked" is how long the molecule then survives before a bond breaks. Medians over 15 simulations (recomputed for this report).

| Setting | Leaves data region (ps): control / ROAM / ROAM+ | Time parked (ps): control / ROAM / ROAM+ |
|---|---|---|
| Aspirin, Langevin | 41 / 37 / 90 | 2.7 / 242 / 44 |
| Aspirin, Nosé–Hoover | 41 / 36 / 84 | 0.8 / 81 / 0.6 |
| Naphthalene, Langevin | 20 / 33 / 86 | 0.2 / 15 / 0.5 |
| Naphthalene, Nosé–Hoover | 21 / 32 / 22 | 0.2 / 255 / 0.3 |

### The hills-and-dips picture

- **Baseline SchNet:** outside the data there is a downhill channel. Once a molecule leaves, a bond breaks within 0.2 to 3 ps.
- **ROAM builds its hill at the far end of that channel.** Molecules leave the data region just as early as before, but can no longer finish collapsing, so they sit in a distorted-but-bonded state for tens to hundreds of picoseconds. A holding pen. This is why h(r) got worse.
- **ROAM+ builds the hill at the mouth.** Leaving is delayed 2 to 4x in three of four settings, and when a ROAM+ run does fail it fails like a control, all at once.

So ROAM versus ROAM+ is not local versus global. It is **where the wall sits**. Both are local in the same ways (**checked** in code): they train on roughly 26 pairs per cycle (about 80 in total), they only raise energy, and they never look at the shape of the surface inside the healthy region.

Two refinements:

- The bond wall generalises well beyond the frames it was trained on (failures on unseen starting frames fell from 49% to 6%). Narrowness in space is not the main problem. Narrowness in the *definition of failure* is.
- On aspirin, "hidden distortion" overstates the damage. It records the first exit only, and 6 of 8 surviving runs have a healthy h(r) late in the run.

### What a global method adds

CRMSE needs no definition of failure. It raises the energy of everything the model's own sampler visits and lowers it on the data, so it also reshapes populations inside the healthy region, which ROAM never touches. The CRMSE paper also tried a fixed fence (stiff springs on bond and angle ranges) and reports that some chains still escaped, concluding a static prior is "not enough on its own" (**checked**). Theirs is a fixed add-on rather than a trained wall, so it is a warning for ROAM+, not a refutation.

### A hypothesis worth testing

Nothing checks that the anchor frame is healthy (**checked**), and the loss can be satisfied by *lowering* the anchor's energy as well as by raising the failed frame's. If anchors are often already outside the data region, ROAM may be digging the holding pen deeper. **Inferred, not shown.**

Cheap checks, all needing files from Daniel's workspace:

1. **Anchor audit:** what share of anchors already fail the ROAM+ rule? CPU minutes.
2. **Coordinate census:** which atom pair leaves first and which bond breaks, for control, ROAM and ROAM+. CPU minutes.
3. **Energy scans** along a bond stretch and a non-bonded approach, before and after Stage B. About one CPU-hour.

---

## 3. What to sweep

### Two facts that set the priorities

**The noise is large.** The three aspirin Stage A seeds survive 13, 25 and 92 ps on average (**checked**). With 15 test simulations, paired on the same Stage A model, the smallest change that can be detected is about 2x. Detecting a 30% change needs roughly 110 simulations per arm (**inferred**).

**λ and the margin are mostly one knob.** Once a pair is near the margin, multiplying λ by 10 does the same as adding 2.3 kT to the margin. The existing λ grid has therefore already scanned about 6 kT of margin. The softplus scale is redundant with both.

One number would say whether the margin matters at all, and it is not logged: the distribution of U(x⁻) − U(x⁰) at the moment of detection. Logging it is free.

### Ranking

| Tier | What | Why |
|---|---|---|
| 1 | **Select λ on the strict check, not the bond rule** | The paper's own finding is that the bond rule can be gamed. ROAM+ reused ROAM's λ and needed 10⁻² in one setting. Config change only. |
| 1 | **Anchor type**: current, current + health check, rollout start frame, nearest training frame | Bears directly on the holding-pen hypothesis. The modes already exist in `losses/anchors.py` and have never been run. |
| 1 | **Detector tightness**: pair slack 0.3 vs 0.5 Å, or a per-pair spread-based threshold | 0.3 Å was set by "no false alarms on aspirin", never tuned. |
| 1 | **Stage B budget**: 3, 10, 30 cycles; stop at 20% vs 50% failed | Only about 80 pairs are ever collected, and the early stop keeps only the fastest failures. |
| 2 | Margin (5, 10, 20 kT), rollout temperature, learning rate, pairs per batch | Small grids, only after the gap logging says they can matter. |
| 3 | Softplus scale, buffer size, gradient clip, loss weights, anchor time lag on its own | Redundant, never binding, or secondary to anchor type. |

On the two knobs asked about: the **time lag** matters less than **what kind of frame** the anchor is, and the **margin** is worth sweeping only if the logged gaps show pairs actually reaching it.

Tier 1 comes to about 100 GPU-hours, against about 71 for all training so far (**estimate**; the cost of a tuning evaluation is not in the compute records).

### A protocol that is not improvised

1. Fix the selection metric first: strict-check median survival, with force error within 5% and h(r) no worse than control. Report the bond rule but never select on it.
2. Measure the noise before any grid: rerun Stage B three times from one Stage A model. This has never been done, because the Stage B seed is tied to the Stage A seed.
3. Sweep structural choices one at a time (detector, then anchor, then budget), with a three-point λ bracket each time.
4. Use short simulations to eliminate arms, and run the 300 ps test once, on at most two finalists.
5. Draw new test starting frames. The current five have been looked at across several values of λ.

For context, StABlE and CRMSE both report sensitivity after the fact with no held-out selection, so the tuning split and pre-declared rule here are already more careful than either.

---

## 4. Against StABlE and CRMSE

| | ROAM / ROAM+ | StABlE | CRMSE |
|---|---|---|---|
| What it corrects | Detected failure frames only | The average structure, h(r) | Everything the sampler visits |
| Needs a failure rule | Yes | Only as a trigger | No |
| Needs reference data | No | A reference observable | No |
| Added compute | About 20 min | 4 to 6 h | Not reported |
| Force error | +3 to 5% | 36.8 → 63.5 meV/Å in our run (its own log) | Aspirin about +5%; ethanol about +86% on a much more accurate model |
| Shown on | SchNet, 2 molecules | 3 models, 3 systems | 1 model (GNN-LF), 2 molecules |
| Main weakness | Only as good as the rule | Cost and force error | Energy bias; no time-to-failure numbers |

### Combinations, best value first

1. **ROAM plus a contrastive term** (the reviewer's idea). The two are not in conflict: the contrastive term is zero-sum and vanishes when samples look like data. The negatives are free, since Stage B already saves the non-failed frames, and the change is about 20 lines. The real risks are that the term has no off-switch and that its samples go stale between cycles. Staleness is the likely reason the "ROAM + h(r) term" hybrid the team already ran changed nothing. **Even odds at best.**
2. **A labelled or global anchor.** One config flag. This overlaps with the anchor sweep above.
3. **DFT-label about 50 failure pairs,** purely as a check on wall height. The design notes already estimate that a 0.25 Å C–H stretch truly costs about 22 kcal/mol, twice the 10 kT margin.
4. **ROAM+ then a short StABlE run.** ROAM then StABlE already gives the best strict check (91 to 118 ps), at a cost of 30% or more in force error. The ROAM+ version is untested.

### Claims to avoid

- "More targeted, therefore more stable." Default StABlE matches or beats ROAM on the bond rule and h(r).
- Anything comparative about CRMSE until it is run.

A fair comparison uses the same Stage A models, tunes each method with the same rule, matches both wall-clock and number of MD steps, and takes every error from one evaluator.

---

## Suggested order of work

1. **Free diagnostics** (need Daniel's files): gap logging, anchor audit, coordinate census.
2. **Re-select λ for ROAM+ on the strict check,** with the noise calibration.
3. **Anchor and detector sweeps.**
4. **Run CRMSE from the authors' released code,** then the contrastive hybrid.
5. **Pick one new testbed,** after the force-trace plot labels its failure as drift or spike.
6. **Treat GemNet-T as a separate "spike" track,** starting with the two diagnostics in 1c.

## Housekeeping found along the way

- `~/Downloads/StableMLIP_paper.pdf` is a build of the ROAM paper, not StABlE. The StABlE paper is `~/Downloads/Stability-Aware Training of ML Force Fields.pdf`.
- CRMSE was revised in October 2026 and now releases code (Zenodo 10.5281/zenodo.23371888). `src/mlipstab/losses/crmse.py` implements the first version and says code is not released; it has never been run (`step_size` is unset). The aspirin energy figure in `docs/design_notes.md` (0.06 → 0.33 kcal/mol) is from the first version.
- `report/gemnet_results/README.md` says no MD was run with the ceiling loss, but local untracked results in `results/gemnet_ceiling_quick/` include several rounds.
- The paper says CRMSE uses "the same trajectories"; it uses rMD17. Worth checking the wording.

## What could not be verified

- Anything in the SchNet sweep outputs: real buffer sizes, margin-loss values, which coordinates fail. They are on Daniel's workspace.
- The reviewer's exact comment on locality. It is not in the repo.
- The geometry of GemNet-T spikes beyond the one local capture.
- That the ceiling loss raised median survival from about 16 to 19–21 ps. One agent read this from the local untracked results; only the "new spikes keep appearing" part was rechecked.
- Stocker et al. 2022 was read through a page summary only.
- CRMSE's aspirin error numbers and its exact count of escaped chains come from an appendix that could not be read verbatim.
- Maheshwari et al. (arXiv 2506.14850) report that pre-training on OC20 takes GemNet-T on aspirin from 43 to 274 ps, but the two models differ in size, so this is not a clean test.
- The p-values quoted for the locality table treat 15 runs from 3 models as independent, which overstates the evidence.

## Main sources

- Fu et al., "Forces are not Enough": arXiv 2210.07237
- StABlE: arXiv 2402.13984
- CRMSE: arXiv 2606.31660
- GemNet: arXiv 2106.08903
- Stocker et al.: https://iopscience.iop.org/article/10.1088/2632-2153/ac9955
- Melt-quench failures of foundation models: arXiv 2606.16385
- Non-conservative forces (Bigi et al.): arXiv 2412.11569
- eSEN: arXiv 2502.12147
- Softening in foundation models (Deng et al.): arXiv 2405.07105
- Pre-training and MD stability (Maheshwari et al.): arXiv 2506.14850
- PENNe: arXiv 2612.04288
