# ROAM handoff · Do water-model errors change peptide conformations?

Rishabh and Daniel · [Conformations + X](https://conformations-x.github.io/) · Revised 30 December 2026

**First decision.** Test whether a frozen potential predicts experimentally observed peptide conformations in water. Change the solution volume while keeping the potential fixed to test one possible explanation for a mismatch. Check covalent connectivity on every trajectory. Spend training compute only if an error survives the simpler controls.

| Revised direction | Role in the experiment | What would justify more work? |
|---|---|---|
| **Distribution-aware ROAM** | Primary endpoint. Compare predicted NMR couplings with experiment, then inspect φ/ψ populations and transitions. | A reproducible experimental discrepancy larger than the sampling and NMR conversion uncertainty. |
| **Solvation-aware ROAM** | Mechanism to test alongside shape. Measure bulk water, solution volume and hydration within each backbone state. | Changing volume shifts the peptide observable, or local hydration still differs at matched volume. |
| **Chemistry-aware ROAM** | Integrity check throughout. The original hydrogen-loss project becomes a fallback. | Persistent events on the intended checkpoint at the intended temperature, after checking integration and straightforward alternatives. |

[Work split](#how-to-split-the-experiments) · [Evidence](#why-the-priority-changed) · [Water data](#a-quantitative-check-across-water-models) · [NMR calculation](#how-to-predict-an-nmr-observable-from-a-trajectory) · [Experiment](#paired-experiment-with-frozen-potentials) · [ROAM comparison](#what-carries-over-from-roam) · [Milestones](#workshop-milestones)

**Status.** This is a proposal using released checkpoints and existing experimental data. The water comparison below recalculates published results. The earlier Ala5 pilot used classical dynamics and static model evaluations. The proposed paired MLIP runs and post-training have yet to be done. No new DFT or pretraining is planned.

## How to split the experiments

These are suggested owners. Both tracks can start immediately on the same classical test case. The first joint milestone is one Ala trajectory that both people can read and score.

| Stage | Rishabh · simulations and solvent | Daniel · experimental comparison and sampling | Joint decision |
|---|---|---|---|
| 1 · Before GPU runs | Prepare capped Ala in water. Share the topology, a short classical trajectory and an example run manifest. Check checkpoint access, periodic forces, pressure and speed. | Verify the experimental molecules, temperatures, atom indices and coupling equations. Test φ/ψ wrapping and frame-by-frame J on the classical trajectory. | Independently check one frame. Freeze the model list, exclusions, basin definitions and holdouts before viewing rankings. |
| 2 · Pilot | Run the water controls and paired Ala volumes for two models. Record all events, pressure, site contacts, throughput and costs. | Run the classical comparison, assess block variation, then score both MLIP arms identically. Join hydration to basin labels. | Inspect the paired J shifts, transitions and conditional contact frequencies. Decide whether to extend sampling, add models or stop. |
| 3 · Replicate | Add the third family and Val if the pilot is interpretable. Prepare fresh boxes and reserve Ser for transfer. | Compare absolute J values, Val − Ala, and the additional Ala couplings where conditions match. Show preparation-level uncertainty and sensitivity to the coupling equations. | Decide how far the result generalizes and whether a protocol change is enough. |
| 4 · Optional Stage B | Fit at most one correction. Compare matched random and rollout-selected data and record total cost. | Keep validation data separate. Score fresh trajectories for the best frozen model, simple control and correction with the same analysis. | Accept only gains that survive held-out evaluation without loss of switching, chemistry or hydration quality. |

**Exchange format.** Use one run ID per trajectory and a pair ID shared by its two volumes. Rishabh supplies a manifest, topology, periodic trajectory, equilibration record, event log and site contacts. Daniel returns per-frame φ/ψ, state and predicted couplings, then a summary per preparation and arm. Join frames by run ID, time in ps and residue/site. Record model hash and task head, peptide and atom order, water count, preparation, start basin, seed, volume source, ensemble, temperature, timestep, constraints, precision, elapsed time and stop reason.

**First joint review.** Bring one paired plot of J against experiment, a φ/ψ map with visits and returns, and a table of hydration within each basin. Include exposure, exclusions and cost per usable nanosecond. Report inconclusive sampling explicitly.

**Repo status.** The [torsion analysis notes](docs/roam_conformational_fidelity.md) and [observable code](src/mlipstab/eval/observables.py) are starting points. Use peptide-specific atom indices. Rishabh's MIRAP checkpoints, alanine-only builder and diagnostic scripts are local. Share a reproducible preparation and scoring example before splitting runs. Other model environments and the Val/Ser builder still need verification.

## Why the priority changed

**Ron's question was whether the failure actually limits current simulations.** In [Fu et al., Table 5 and Fig. 5](https://arxiv.org/pdf/2210.07237#page=10), GemNet-T finished 6/6 five-nanosecond alanine-dipeptide runs and NequIP finished 5/6. Both missed parts of the free-energy surface. Their metadynamics experiment used implicit solvent. That leaves two separate questions in explicit water. Does the trajectory stay intact? Does it recover the property people need?

[Eastman et al.](https://arxiv.org/pdf/2601.16331#page=14) tested 15 pretrained potentials on one 50-atom solute surrounded by 212 waters. They observed **zero broken bonds** during 100 ps of production per model at 400 K. [MIRAP](https://arxiv.org/pdf/2612.16718#page=40) reports 14 H lost in one 1.6 ns solvated crambin run for 2M and zero for 2XL at 300 K. Fourteen atoms in one trajectory give a strong reason to check that system. Neither study estimates a field-wide failure rate.

Across current benchmarks, a recurring practical limitation is **a stable simulation that gives a biased physical observable**. The [field perspective on six open questions](https://www.nature.com/articles/s42256-026-01324-7) also emphasizes reference quality, long-range interactions, useful simulation scale and evaluation. These sources establish relevance to model development. They provide no usage shares for production simulations.

### What developers are already addressing

| Problem | Evidence and current practice | Implication for us |
|---|---|---|
| Water and intermolecular interactions | [LiTEN](https://www.nature.com/articles/s41467-026-70377-4) found similar water structure errors for two SPICE-only models. [MACE-OFF](https://arxiv.org/pdf/2312.15211#page=9) tested a longer cutoff and expanded coverage. [GEMS](https://deepmind.google/research/publications/88551/) uses fragments at multiple scales and checks protein–water dynamics against spectroscopy. | Test bulk water independently, then measure whether errors matter for the solute. |
| Shape, hydration and sampling | [ICTP](https://arxiv.org/html/2508.10841v1) compared peptide free energies and couplings across models and protocols. [Adaptive hydration-shell ML/MM](https://doi.org/10.1021/acs.jpclett.6c03701) improved agreement with full ML on nine cationic tripeptides by treating nearby waters with ML. | This motivates the hydration test. Hybrid embedding results alone cannot establish the cause of errors in full ML simulations. |
| Charge and long-range effects | [MACE-POLAR](https://arxiv.org/abs/2602.19411) improves protein–ligand interaction energies. [ICTP](https://doi.org/10.1021/acs.jctc.5c01828) found no consistent gain from explicit electrostatics across its simulated systems. | Start with neutral peptides in each model's domain. A poor match alone cannot identify a missing electrostatic term. |
| Numerical reliability and cost | [eSEN](https://proceedings.mlr.press/v267/fu25h.html) tests smoothness through energy conservation. [MLIPAudit](https://doi.org/10.1002/aisy.70652) tests downstream properties. Its [preprint](https://arxiv.org/pdf/2511.20487#page=19) limits biomolecular trajectories to 250 ps. [GROMACS](https://arxiv.org/pdf/2604.21441#page=5) supports enhanced sampling with ML/MM. | Time the actual engine and test timestep convergence. Verify visits and returns before interpreting population differences. |

### What materials science adds

[A comparison of six models on 13 materials](https://pmc.ncbi.nlm.nih.gov/articles/PMC13350857/) found underestimated bulk modulus and overestimated thermal expansion on average, consistent with [systematic softening](https://arxiv.org/abs/2405.07105). An [elemental benchmark](https://www.nature.com/articles/s41524-026-02251-2) found accurate equilibrium volumes for many transition metals and larger gaps for other groups. [MACE-OMAT-0](https://arxiv.org/pdf/2610.26701#page=3) completed 35/35 pure-carbon runs and 18/35 with O/H, including 13/15 at 0.5–1.5 g/cm³. Report the regime people actually need.

In [IrO₂ melt–quenching](https://arxiv.org/abs/2606.16385), eight potentials including NequIP-OAM-XL produced excessive expansion under one protocol. Pressure-focused training and changing the hot stage to fixed volume both helped. The broader 30-material test used GRACE. The lesson for peptides is to compare a protocol change before training. The underlying mechanisms can differ.

## A quantitative check across water models

[Kaiser et al.](https://arxiv.org/pdf/2612.31292#page=18) report stable liquid simulations for every main foundation model, alongside recurring errors in the hydrogen-bond network, oxygen–oxygen structure and tetrahedral order. Signed errors were recalculated from [Kaiser et al., Tables S8–S9](https://arxiv.org/pdf/2612.31292#page=42) and [Figure 3](https://arxiv.org/pdf/2612.31292#page=9). The chart covers the nine foundation-model entries in the main comparison, excluding classical models and the water-specific revPBE-D3OPT potential. The reference values near 298 K are 0.997 g/cm³ and 0.230 Å²/ps. Errors are 100 × (prediction / reference − 1). Density is measured at constant pressure. Diffusion uses their finite-size-corrected values. These are rounded point estimates from a December 2026 preprint.

![Signed density and diffusion errors for nine water-model variants near 298 K](docs/figures/roam_water_comparison.png)

<details>
<summary>Numerical values behind the chart</summary>

| Model or head | Density (g/cm³) | Density error | Diffusion (Å²/ps) | Diffusion error |
|---|---:|---:|---:|---:|
| SPLICE-L | 1.000 | +0.3% | 0.277 | +20.4% |
| MACE-MH-1 · SPICE | 1.004 | +0.7% | 0.240 | +4.3% |
| MACE-MH-1 · OMol | 1.040 | +4.3% | 0.201 | −12.6% |
| DPA4 Air | 1.063 | +6.6% | 0.249 | +8.3% |
| MACE-OFF24(M) | 1.076 | +7.9% | 0.211 | −8.3% |
| OrbMol-v2 | 1.090 | +9.3% | 0.242 | +5.2% |
| UMA-S 1.2.1 · OMol | 1.091 | +9.4% | 0.267 | +16.1% |
| MACE-POLAR-1(M) | 1.098 | +10.1% | 0.229 | −0.4% |
| eSEN-OMol | 1.141 | +14.4% | 0.249 | +8.3% |

</details>

**Six of nine** exceed 5% density error. Changing that descriptive threshold to 1% or 10% gives seven or two. Excluding the five MACE-derived entries, including SPLICE, leaves DPA4 Air, OrbMol-v2, UMA and eSEN. All four exceed 5%. All four also use OMol25, and UMA and eSEN are architecturally related. The authors trace part of the water error to the underlying quantum reference. More labels from the same method may preserve that bias.

**The ranking changes with the task.** SPLICE-L nearly matches density but overpredicts diffusion by about 20%. MACE-POLAR-1(M) does almost the reverse. MACE-MH-1/SPICE does well on both. [MIRAP's independent comparison](https://arxiv.org/pdf/2612.16718#page=40) gives 1.073 g/cm³ for OFF24(M), close to 1.076 here. The original MACE paper's near-2% result was a [cutoff experiment](https://arxiv.org/pdf/2312.15211#page=9). Preserve the exact checkpoint and protocol in comparisons. Bulk-water results cannot tell us the sign of a peptide population error.

## How to predict an NMR observable from a trajectory

**What the experiment adds.** Two potentials can keep every bond intact and favor different shapes. NMR gives us a physical measurement independent of either potential. A change in hydration or in a Ramachandran plot tells us that something moved. A smaller error against a held-out NMR measurement gives evidence that the change improved that observable.

We predict **³J(HN,Hα)**, a scalar coupling in hertz between the backbone amide hydrogen and the hydrogen on Cα, separated by three bonds. It affects the spacing of peaks in an NMR spectrum. We can estimate this one number from saved coordinates without simulating a spectrum or running new quantum calculations.

1. Reconstruct the whole peptide across periodic boundaries. In each equilibrated, chemically intact frame measure φ from the ordered atoms C′(previous)–N–Cα–C′. For Ace–Ala–NMe the first atom is the acetyl carbonyl carbon.
2. Convert each φ to a predicted coupling with the [Pardi Karplus relation](https://pubmed.ncbi.nlm.nih.gov/6084720/) using the [simulation convention](https://doi.org/10.1021/acs.jcim.6b00399) below. The shift accounts for the difference between the backbone angle and the hydrogen dihedral.
3. Average the **couplings** over the sampled ensemble. The equation is nonlinear, so evaluating it at the mean angle gives a different answer. Use equal weights for equally spaced unbiased frames. For biased sampling use validated equilibrium weights. Compute uncertainties across independent preparations and correlated time blocks.

```python
import numpy as np

# Replace these two example angles with one residue's φ values in degrees.
phi_deg = np.array([-60.0, -120.0])
c = np.cos(np.deg2rad(phi_deg - 60.0))
j_hz = 6.4 * c**2 - 1.4 * c + 1.9
predicted_hz = np.mean(j_hz)  # Equally spaced, unbiased trajectory
print(f"{predicted_hz:.2f} Hz")
```

**Check the implementation.** Two equally weighted frames at −60° and −120° give 4.20 and 9.70 Hz, hence 6.95 Hz. Spending more time at −120° raises the prediction even when every bond stays intact. For an angle array already in radians, use `np.cos(phi_rad - np.pi / 3)`. Repeat with [Hu–Bax](https://spin.niddk.nih.gov/bax-apps/lit/508/244.pdf#page=7), `7.09c² − 1.42c + 1.55`. Report when the conclusion depends on the coefficients.

### Experimental targets

Use neutral Ace–X–NMe in water at 303.15 K. These are [Avbelj et al., Table 1](https://rbaldwin.stanford.edu/PDFs/intrinsic_backbone.pdf#page=2) measurements at pH 4.9.

| X | Measured ³J(HN,Hα) | Proposed use |
|---|---:|---|
| Ala | 6.06 Hz | First paired run |
| Val | 7.30 Hz | Test whether the effect repeats on another residue |
| Ser | 7.02 Hz | Reserve for transfer if we train |
| Leu | 6.88 Hz | Optional extension |
| Ile | 7.33 Hz | Optional extension |

Report each signed and absolute error plus **Val − Ala**, measured at +1.24 Hz. A model could get the difference exactly right while overpredicting both values by 1 Hz. The experiment used 20 mM peptide, buffer and 10% D₂O. Document the mismatch when using dilute neutral solutes in pure water.

**One coupling mainly probes φ.** Different φ/ψ distributions can give the same average. [Lin et al.](https://doi.org/10.1021/acs.biochem.5c00117) measured 11 couplings for alanine dipeptide, including ψ-sensitive ones. Use their coupling-specific equations and match their molecular form, solvent and temperature before comparing. Treat the inferred ψ populations as tentative. If only one solute is affordable, prioritize multiple couplings and independent sampling on Ala. A claim about transfer to another residue would remain open.

## Paired experiment with frozen potentials

**Question.** For the same peptide and checkpoint, does changing solution volume shift the predicted coupling toward experiment?

1. **Choose the panel.** Start with [MACE-MH-1/SPICE](https://huggingface.co/mace-foundations/mace-mh-1) and [OrbMol-v2](https://huggingface.co/Orbital-Materials/orbmol-v2) in conservative periodic mode. They give contrasting bulk-water density predictions. Add [MIRAP-2XL/SPICE 2](https://github.com/mushroomfire/MIRAP_models) as a third family. If a pilot checkpoint is unavailable, document the substitution before scoring. Include AMBER14SB/TIP3P as a classical comparator. Optional MACE-OFF24(M) is a within-family check.
2. **Validate each engine.** Compare fixed-frame forces and check pressure or stress sign, units, periodic images and the barostat. Run short energy-conservation tests at 1 and 0.5 fs. Time 5,000 production steps after warm-up with logging enabled.
3. **Measure pure water separately.** At 298.15 K and 1 atm, check constant-pressure (NPT) density and the oxygen–oxygen radial distribution after equilibration. This tests the bulk-water result. It does not supply the correct peptide-solution volume.
4. **Prepare matched solutions at 303.15 K.** For each peptide and fixed composition, obtain a common mean reference volume from AMBER14SB/TIP3P NPT at 1 atm. Independently estimate each potential's own mean solution volume at the same temperature and pressure. Check equilibration and volume uncertainty. If pressure cannot be validated, limit the claim to fixed-volume sensitivity.
5. **Run both arms at fixed volume (NVT).** Arm A uses the model's own mean volume. Arm B uses the common reference volume. Pair each initial preparation, backbone basin and seed across arms. Hold the model, composition, temperature and integrator fixed. Re-equilibrate separately at each volume. Report mean pressure in both arms. The common volume is a controlled perturbation, with no presumption that it is correct.
6. **Score paired effects.** For each preparation compute `ΔJ = J_B − J_A` and `Δerror = abs(J_B − J_exp) − abs(J_A − J_exp)`. Negative Δerror favors the common volume. Report both, along with the actual volume change, switching and hydration. If the two volumes coincide, the pair serves as a control.

### Sampling and compute

| Screen | Design at 1 fs | Production steps | GPU-hours at 10 / 40 ms per step |
|---|---|---:|---:|
| Feasibility | 2 models × Ala × 2 volumes × 3 preparations × 50 ps | 600,000 | 1.7 / 6.7 |
| Full initial panel, including pilot | 3 models × Ala and Val × 2 volumes × 3 preparations × 50 ps | 3,600,000 | 10 / 40 |

These are illustrative production costs. Add the water controls, preparation, equilibration, retries and any extensions. [MACE-OFF](https://arxiv.org/pdf/2312.15211#page=9) reported about 2.2 million solvated Ala3 steps per A100 day, compared with about 150 million for molecular mechanics. Use actual per-engine timing to decide how far to expand. Keep the original $50 discovery budget as a planning estimate and reprice before extending.

**Fifty picoseconds checks feasibility.** Start independent solvent preparations across several basins. Require repeat visits in both directions and stable estimates across increasing block lengths. If sampling dominates, extend matched arms or use overlapping restrained windows with validated reweighting. Report finite-time observations only when mixing is inadequate. Avoid inferring physical rates from biased trajectories.

**Record and analyze consistently.** Save periodic cells and full coordinates every 0.1 ps. Monitor bonds every step and keep short every-step windows with velocities around warnings and matched healthy controls. Use minimum-image distances. Keep every launch in the denominator and report censoring, failed starts and intact exposure. Compare shape on matched intact windows. Show all three paired estimates, then resample independent paired preparations to summarize uncertainty. Treat frames from a single preparation as correlated.

### How to read the result

| Observation | Interpretation and next step |
|---|---|
| The common volume improves held-out J and switching remains healthy | Solvent packing may contribute. Compare the protocol change with any learned correction. The intervention also changes pressure and cannot identify a specific interaction by itself. |
| Bulk water improves, but J stays biased | Check within-basin hydration and torsion energetics. Bulk agreement alone cannot validate local chemistry. |
| J agrees despite biased bulk water | Report the limited sensitivity of the measured coupling. Check additional observables before claiming the whole ensemble is accurate. |
| Models agree with each other and miss experiment | Check the NMR conversion, experimental conditions, sampling and shared reference data before fitting. |
| Sampling uncertainty is as large as the effect | Spend the next compute on sampling. Postpone training. |
| Chemical events dominate | Verify the events and integration first. Reopen chemistry-aware training only on the affected checkpoint. |

Seek replication in two independently developed families and on a second solute before describing a result as recurrent in this panel. Report successful models and null results too. The closest precedents test [imposed density in pure water](https://arxiv.org/pdf/2612.31292#page=19), [peptide conformations across models](https://arxiv.org/html/2508.10841v1) and [which waters receive ML treatment](https://doi.org/10.1021/acs.jpclett.6c03701). Our proposed comparison changes solution volume within each frozen potential and scores the effect against solute measurements.

## One trajectory, three questions

Follow one residue and its backbone N–H in a movie of the peptide surrounded by water. **Shape** asks how the backbone is twisted. **Chemistry** asks which atom the H belongs to. **Hydration** asks which waters are nearby and how they point. All three can be measured from positions over time.

### Shape · Where does the peptide spend its time?

The two [backbone dihedrals](https://www.ebi.ac.uk/training/online/courses/foundations-protein-structure/fundamentals-of-protein-composition/the-peptide-bond-and-primary-structure/the-ramachandran-plot-a-map-of-the-possible/) φ and ψ measure rotation about N–Cα and Cα–C. Each uses four atoms. Rotating about these bonds can leave their lengths almost unchanged while changing steric contacts and water interactions. One frame gives one point on a residue's φ/ψ map. A **basin** is a region of related shapes around a free-energy minimum. Its **population** is the fraction of time spent there.

Suppose two basins cover all frames. A matched reference spends 60% in A and 40% in B. The model visits both but spends 90% in A. Its estimated error in A is **+30 percentage points**. That is the observation. At equilibrium the A:B odds changed from 1.5 to 9, equivalent to favoring A by an extra kBT ln(6), about 1.07 kcal/mol at 300 K. This is a free-energy difference across many peptide and water arrangements, even if the two lowest-energy snapshots look equally favorable. A short trajectory stuck near its starting point can produce the same numbers. Check returns from both starting basins before blaming the potential.

Make per-residue φ/ψ maps in 15° periodic bins, retaining empty bins. Compare model distributions using base-2 Jensen–Shannon divergence. Report PPII, β and α-like occupancy and count transitions with 1 and 5 ps dwell filters. Divergence between models measures disagreement. The independent couplings judge experimental agreement.

### Chemistry · Did the hydrogen leave?

In `peptide N—H ··· O(water)`, the solid line is a covalent bond and the dots are a hydrogen bond. Water can approach, leave or exchange places with another water while H stays attached to N. That is ordinary hydration.

Track the **same N and H** every step. At 1 fs, an N–H separation above 2 Å for 20 steps followed by recovery is a short excursion. A continuous 500-step interval above 2 Å meets our proposed 0.5 ps loss rule. If the same water oxygen also stays within 1.25 Å of that H for 100 steps, flag a possible transfer. Track any return, other acceptors, new heavy-atom bonds and water defects. Repeat the persistence test at 0.1 and 1 ps. These are screening thresholds. Establishing that the reaction is physically wrong requires independent evidence.

### Hydration · How many waters, and how often are they aligned?

- **Coordination** counts distinct water oxygens near a chosen site per frame. For example, counts of 1, 2, 1 and 0 near one carbonyl oxygen average to 1.0 water. Set the shell radius from the first minimum of the reference site–water distance distribution (radial distribution function) and hold it fixed across models.
- **Hydrogen-bond occupancy** counts the fraction of intact frames with at least one suitably oriented water at that site. For carbonyl O, water donates `O(water)—H ··· O=C`. For amide N–H, water accepts. Start with donor–acceptor distance ≤3.5 Å and donor–H–acceptor angle ≥150°, then check cutoff sensitivity. Two qualifying frames out of four give 50% occupancy, even if different waters supplied the two contacts. Water residence time is a separate measurement.
- **Solvent forces** in our preservation check mean the total predicted forces on water atoms, identified by the topology. Compare each Cartesian component on the same intact configurations against the chosen reference in eV/Å. A force component is the negative energy derivative with respect to that coordinate. Isolating the part of a peptide atom's force due to water would require an explicit decomposition for a many-body model. Neither counting contacts nor detecting H loss requires that decomposition.

**Why condition hydration on shape?** Suppose the N–H site bonds to water in 80% of A frames and 20% of B frames in both models. The reference's overall occupancy is 0.60 × 0.80 + 0.40 × 0.20 = **56%**. The model gives 0.90 × 0.80 + 0.10 × 0.20 = **74%**. The entire 18-point difference comes from the shape mix. A difference that persists *within A* motivates a closer look at peptide–water interactions.

## What carries over from ROAM

**The transferable idea from ROAM is the rollout-based training framework.** Start with a pretrained potential (Stage A). Run short simulations with the current model, identify where its own predictions fail, save targeted examples, and fine-tune with a loss that also preserves behavior on ordinary configurations (Stage B). Test on fresh starts. What changes across the three directions is the definition of failure, the example we save, the reference we trust and the correction we train.

A stretched bond can warn us about a chemical event. It tells us very little about how often an intact peptide should occupy a backbone conformation or how water stabilizes that conformation. Even a valid transition can move distant atom pairs outside their training range. Water molecules also exchange neighbors. Keep fixed identities for covalent bonds and use exchangeable neighbors for hydration.

### Table 1 · Mechanisms and evidence

The observed differences motivate hypotheses. The mechanisms still need testing.

| Specification | Current ROAM / ROAM+ | Distribution-aware ROAM | Chemistry-aware ROAM | Solvation-aware ROAM |
|---|---|---|---|---|
| Question | How long does the molecule remain geometrically intact? | Does the intact peptide spend the right fraction of time in each shape? | Does the peptide retain the expected covalent connectivity? | Does water stabilize the right shapes? |
| Candidate mechanism | The energy rise toward a distorted geometry is too small. A force spike can also cause failure. | Wrong relative basin free energies bias populations. High barriers or too little sampling can mimic that bias. | The donor loses restoring force too early, a nearby acceptor becomes too favorable, or the integrator overshoots. | Peptide–water interactions favor exposed over internally bonded states, or vice versa. A bulk pressure bias can change density. |
| Evidence | On aspirin with Langevin Stage B, mean bond survival rose from 48 to 221 ps. Median strict survival fell from 41 to 37 ps. ROAM+ reached 90 ps on the strict check. [SchNet results](report/thermostat_results/thermostat_results.pdf) | [MACE-OFF24(M) and AMBER](https://arxiv.org/pdf/2312.15211#page=10) found the same four Ala3 minima. The β minimum was 0.1 vs 1.0 kcal/mol above polyproline II (PPII). Both gave plausible NMR couplings. | [MIRAP, Table S15](https://arxiv.org/pdf/2612.16718#page=40) reports 14 backbone H lost in one 1.6 ns 2M crambin run at 300 K. 2XL had a transient excursion and zero losses. | [MACE-OFF23(M)](https://arxiv.org/pdf/2312.15211#page=10) overestimated water density by about 20%. [Nine solvated tripeptides](https://doi.org/10.1021/acs.jpclett.6c03701) also showed sensitivity to how peptide–water interactions were modeled. |
| What could fool us? | A trapped molecule can pass every distance check. | Model disagreement alone cannot identify the more accurate ensemble. | Fourteen atoms in one protein are one trajectory's outcome. Neutral capped Ala5 may behave differently. | [MIRAP-2M](https://arxiv.org/pdf/2612.16718#page=40) gave 0.990 g/cm³ in pure water despite the protein losses. MIRAP-M kept its bonds but gave 1.143 g/cm³. |

### Table 2 · What would change in Stage B?

The ROAM column follows the [reported SchNet protocol](report/thermostat_results/README.md) for isolated MD17 molecules. The strict test flags any pair more than 0.5 Å outside its training range. All three peptide analyses use the same paired trajectories. Only one proposed correction should proceed to training.

| Specification | Current ROAM / ROAM+ | Distribution-aware ROAM | Chemistry-aware ROAM | Solvation-aware ROAM |
|---|---|---|---|---|
| Rollout per model | 128 starts/cycle, 500 K, 0.5 fs, up to 20 ps. Check every 50 fs. Stop collection at 20% failed. | Paired Ala and Val NVT at 303.15 K. Begin with 3 × 50 ps per volume. Extend until adequately sampled. | Same free-bond trajectories. Check every step and repeat affected starts at half timestep. | Same peptide runs, contacts every 0.1 ps. Separate pure-water NPT near 298 K and solution NPT at 303.15 K. |
| Failure trigger | First bond deviation above the largest training deviation + 0.05 Å. ROAM+ also flags any pair >0.3 Å outside its training range. | Replicated J error beyond sampling and coupling-model uncertainty. | N–H >2 Å continuously for 0.5 ps. Separately flag sustained acceptor changes. | Repeated bulk discrepancy or within-basin hydration discrepancy against an independent target. |
| Replay item | First failed frame and earlier healthy frame. | Intact blocks with basin labels, weights and reference populations. | Last intact environment before a warning, small H displacements, recoveries and matched healthy contexts. | Periodic blocks labeled by site, basin and hydration, including ordinary contacts. |
| Anchor or target | Same trajectory 250 fs earlier. | Designated training observables only. Hold out other couplings or residues for independent testing. | Move only H by 0.05–0.10 Å along N–H in the same box. Compare energy increments with a vetted teacher. | Measured water properties or validated site-specific hydration at matched conditions. A volume comparison alone supplies no site labels. |
| Extra loss | Scaled softplus on the shortfall from a 10 kBT failed–anchor energy gap. ROAM+ uses the same loss. | Squared error in reweighted training observables, scaled by their uncertainties. Use a distribution loss only when a credible distribution target exists. | Huber loss on student minus teacher increments, each ΔU = U(r + δ) − U(r). Differentiate both energies. | Match reweighted coordination by site and basin with trusted targets. For a bulk bias, test pressure across volumes separately. |
| Primary evaluation | Mean time to 0.5 Å bond deviation capped at 300 ps, median strict survival, distance histogram error and force MAE. | Held-out J errors in Hz and Val − Ala contrast. Inspect populations, divergence and dwell times. | Time to first persistent loss, affected runs, exposure, returns and acceptor changes. | Held-out peptide J, site contacts by basin, O–O radial distribution and NPT density. |
| Cheap control | Continued training with λ = 0. | Extend runs from multiple basins, then try a simple periodic torsion correction. | Halve timestep, constrain peptide X–H, try a smooth one-sided restraint, compare frozen 2XL. | Match volume, verify pressure and barostat, compare a better water checkpoint. |
| Useful result | Longer survival within the force-error budget. | Improvement exceeds sampling variability on fresh starts with switching preserved. | Fewer persistent events with free bonds, preserved hydration and conformational diversity. | Better hydration within basins with stable or improved held-out shape evidence. |

### Training details that matter

The [current loss](src/mlipstab/losses/margin.py) is `L_EF + λ kBT mean[softplus((10 kBT − gap) / kBT)]`, where `gap = U(failed) − U(anchor)`. The simulation is detached. Gradients flow through both energies. The [Stage B loop](src/mlipstab/train/stage_b.py) used three cycles of 500 updates, 100 labeled frames plus 16 pairs per batch and a 2,000-pair buffer. Abort above a 15% validation force MAE increase over Stage A. Require validation force MAE within 5% of the λ = 0 control when selecting λ. The 500 K Nosé–Hoover test used five starts × three seeds.

For peptides use **L = L_preserve + λ L_correction**. Retain trusted energy and force labels where available. Otherwise measure changes from the frozen parent model on ordinary configurations, separately for solvent and peptide. A fit to 2XL measures teacher agreement. Neither comparison establishes quantum accuracy.

For ensemble corrections at fixed volume, weight equilibrated NVT frames by `exp[−(U_new − U_old)/kBT]`, normalize and monitor effective sample size. Refresh when a few frames dominate. Reweighting cannot create an unvisited basin. Validate with fresh unbiased dynamics.

**What would make the training useful?** [DiffTRe](https://www.nature.com/articles/s41467-021-27241-4), [StABlE](https://arxiv.org/abs/2402.13984) and [BAMBOO](https://www.nature.com/articles/s42256-025-01009-7) already establish observable-based training and density alignment. Test whether choosing examples from the model's own problematic rollouts improves transfer to an unseen residue or from water to a solute.

- **Volume response.** A correction depending only on box volume changes pressure. Its derivative with respect to atomic positions vanishes at fixed volume. Compare with simply choosing the common volume before attributing improvement to better local forces.
- **Residual conformational error.** Try a small periodic torsion correction first. One J value underdetermines a two-dimensional surface. Freeze the training and test split before tuning. If fitting Ala and Val, move the final evaluation to blind Ser and unused observables.
- **Persistent chemical failure.** Test timestep, checkpoint switch, X–H constraints and a smooth restraint. Locked bonds pass by construction. Assess their side effects on switching and hydration.
- **Fair comparison.** Include the frozen model, preservation-only training, random contexts and rollout-selected contexts. Match reference calls and updates between random and selected examples. Begin with one offline fit and at most one refresh. Recheck all three outcomes on independent preparations. If the simple control suffices or the discrepancy fails to replicate, stop there.

<details>
<summary>Earlier Ala5 pilot and the limits of the original margin</summary>

These earlier checks motivate the sampling and chemistry controls. They used one AMBER14/TIP3P Ala5 preparation with 641 waters. The pilot scripts and inputs remain local. These are exploratory static model evaluations and classical dynamics. The proposed MLIP trajectories have yet to run.

- **The margin can saturate.** At 1.30 and 1.50 Å, 2M pulled inward less strongly than 2XL at all 20 selected N–H sites across ten correlated snapshots. At 1.30 Å the smallest 2M energy rise from the original geometry was 0.876 eV, already far above 10 kBT at 300 K (0.259 eV). The original loss gives almost no gradient here. Log actual 250 fs gaps too, since moving water changes them.
- **A cheap restraint is competitive in the static test.** For U(1.50 Å) − U(1.30 Å), fitting on 12 sites and checking eight gave MAE against 2XL of 0.210 eV frozen, 0.064 with one shared increment and 0.049 after fitting the output layer. Try a one-sided potential `½ k max(0, r − 1.30 Å)²` with k = 12.44 eV/Å² to reproduce that increment. Its MD behavior remains untested.
- **Short windows can disagree dramatically.** Central-residue PPII occupancy was 0.1% and 64.6% in successive 1 ns halves of the same classical run. Treat short runs as a screen. Reserve independently solvated starts for confirmation.

</details>

## Workshop milestones

| Internal target | Output |
|---|---|
| Jan 4 | Shared classical example, NMR checks, measured throughput and feasible model panel |
| Jan 11 | Paired Ala pilot, water controls and a sampling decision |
| Jan 18 | Replication on Val or deeper Ala sampling. Run a correction only if the controls justify it and there is time for fresh validation. |
| Jan 26 | Anonymized 3–4 page Tiny paper with the observed scope, costs and limitations |

The [Conformations + X deadline](https://conformations-x.github.io/#submissions) is January 28, 2027, Anywhere on Earth. A reproducible comparison with clear limits is a valid outcome even if no training intervention is warranted.
