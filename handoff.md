# ROAM handoff · Peptides in explicit water

Rishabh and Daniel · [Conformations + X](https://conformations-x.github.io/) · Research plan, 29 December 2026

**Can we prevent a fast potential from losing backbone hydrogens without changing which shapes a peptide visits in water?** Start by checking whether the problem occurs at 300 K in the system we care about. Run the chemistry, conformation and hydration analyses in parallel on the same trajectories. Pick **one** post-training experiment only after comparing against cheap controls.

## What carries over from ROAM

**The transferable idea from ROAM is the rollout-based training framework.** Start with a pretrained potential (Stage A). Run short simulations with the current model, identify where its own predictions fail, save targeted examples, and fine-tune with a loss that also preserves behavior on ordinary configurations (Stage B). Test on fresh starts. What changes across the three directions is the definition of failure, the example we save, the reference we trust and the correction we train.

A stretched bond can warn us about a chemical event. It tells us very little about how often an intact peptide should occupy a backbone conformation or how water stabilizes that conformation. Even a valid transition can move distant atom pairs outside their training range. Water molecules also exchange neighbors. Keep fixed identities for covalent bonds and use exchangeable neighbors for hydration.

**Ron's question is when this matters in practice.** In [Fu et al., Table 5 and Fig. 5](https://arxiv.org/pdf/2210.07237#page=10), GemNet-T finished 6/6 five-nanosecond alanine-dipeptide runs and NequIP finished 5/6. Both missed parts of the free-energy surface. That experiment used metadynamics and implicit solvent. We need a separate estimate for each released checkpoint, system and protocol in explicit water.

## One trajectory, three questions

Follow one residue and its backbone N–H in a movie of the peptide surrounded by water. **Shape** asks how the backbone is twisted. **Chemistry** asks which atom the H belongs to. **Hydration** asks which waters are nearby and how they point. All three can be measured from positions over time.

### Shape · Where does the peptide spend its time?

The two [backbone dihedrals](https://www.ebi.ac.uk/training/online/courses/foundations-protein-structure/fundamentals-of-protein-composition/the-peptide-bond-and-primary-structure/the-ramachandran-plot-a-map-of-the-possible/) φ and ψ measure rotation about N–Cα and Cα–C. Each uses four atoms. Rotating about these bonds can leave their lengths almost unchanged while changing steric contacts and water interactions. One frame gives one point on a residue's φ/ψ map. A **basin** is a region of related shapes around a free-energy minimum. Its **population** is the fraction of time spent there.

Suppose two basins cover all frames. A matched reference spends 60% in A and 40% in B. The model visits both but spends 90% in A. Its estimated error in A is **+30 percentage points**. That is the observation. At equilibrium the A:B odds changed from 1.5 to 9, equivalent to favoring A by an extra kBT ln(6), about 1.07 kcal/mol at 300 K. This is a free-energy difference across many peptide and water arrangements, even if the two lowest-energy snapshots look equally favorable. A short trajectory stuck near its starting point can produce the same numbers. Check returns from both starting basins before blaming the potential.

### Chemistry · Did the hydrogen leave?

In `peptide N—H ··· O(water)`, the solid line is a covalent bond and the dots are a hydrogen bond. Water can approach, leave or exchange places with another water while H stays attached to N. That is ordinary hydration.

Track the **same N and H** every step. At 1 fs, an N–H separation above 2 Å for 20 steps followed by recovery is a short excursion. A continuous 500-step interval above 2 Å meets our proposed 0.5 ps loss rule. If the same water oxygen also stays within 1.25 Å of that H for 100 steps, flag a possible transfer. Track any return. These are screening thresholds. Establishing that the reaction is physically wrong requires independent evidence.

### Hydration · How many waters, and how often are they aligned?

- **Coordination** counts distinct water oxygens near a chosen site per frame. For example, counts of 1, 2, 1 and 0 near one carbonyl oxygen average to 1.0 water. Set the shell radius from the first minimum of the reference site–water distance distribution (radial distribution function) and hold it fixed across models.
- **Hydrogen-bond occupancy** counts the fraction of intact frames with at least one suitably oriented water at that site. For carbonyl O, water donates `O(water)—H ··· O=C`. For amide N–H, water accepts. Use the distance and angle rule below. Two qualifying frames out of four give 50% occupancy, even if different waters supplied the two contacts. Water residence time is a separate measurement.
- **Solvent forces** in our preservation check mean the total predicted forces on water atoms, identified by the topology. Compare each Cartesian component on the same intact configurations against the chosen reference in eV/Å. A force component is the negative energy derivative with respect to that coordinate. Isolating the part of a peptide atom's force due to water would require an explicit decomposition for a many-body model. Neither counting contacts nor detecting H loss requires that decomposition.

**Why condition hydration on shape?** Suppose the N–H site bonds to water in 80% of A frames and 20% of B frames in both models. The reference's overall occupancy is 0.60 × 0.80 + 0.40 × 0.20 = **56%**. The model gives 0.90 × 0.80 + 0.10 × 0.20 = **74%**. The entire 18-point difference comes from the shape mix. A difference that persists *within A* motivates a closer look at peptide–water interactions.

## 1. What can go wrong?

The observations below motivate hypotheses. The proposed mechanisms still need testing.

| Specification | Current ROAM / ROAM+ | Distribution-aware ROAM | Chemistry-aware ROAM | Solvation-aware ROAM |
|---|---|---|---|---|
| Question | How long does the molecule remain geometrically intact? | Does the intact peptide spend the right fraction of time in each shape? | Does the peptide retain the expected covalent connectivity? | Does water stabilize the right shapes? |
| Candidate mechanism | The energy rise toward a distorted geometry is too small. A force spike can also cause failure. | Wrong relative basin free energies bias populations. High barriers or too little sampling can mimic that bias. | The donor loses restoring force too early, a nearby acceptor becomes too favorable, or the integrator overshoots. | Peptide–water interactions favor exposed over internally bonded states, or vice versa. A bulk pressure bias can change density. |
| Evidence | On aspirin with Langevin Stage B, mean bond survival rose from 48 to 221 ps. Median strict survival fell from 41 to 37 ps. ROAM+ reached 90 ps on the strict check. [SchNet results](report/thermostat_results/thermostat_results.pdf) | [MACE-OFF24(M) and AMBER](https://arxiv.org/pdf/2312.15211#page=10) found the same four Ala3 minima. The β minimum was 0.1 vs 1.0 kcal/mol above polyproline II (PPII). Both gave plausible NMR couplings. | [MIRAP, Table S15](https://arxiv.org/pdf/2612.16718#page=40) reports 14 backbone H lost in one 1.6 ns 2M crambin run at 300 K. 2XL had a transient excursion and zero losses. | [MACE-OFF23(M)](https://arxiv.org/pdf/2312.15211#page=10) overestimated water density by about 20%. [Nine solvated tripeptides](https://doi.org/10.1021/acs.jpclett.6c03701) also showed sensitivity to how peptide–water interactions were modeled. |
| What could fool us? | A trapped molecule can pass every distance check. | Model disagreement alone cannot identify the more accurate ensemble. | Fourteen atoms in one protein are one trajectory's outcome. Neutral capped Ala5 may behave differently. | [MIRAP-2M](https://arxiv.org/pdf/2612.16718#page=40) gave 0.990 g/cm³ in pure water despite the protein losses. MIRAP-M kept its bonds but gave 1.143 g/cm³. |

**How others handle it.** MACE-OFF24(M) used a longer cutoff and additional training data and retained crambin bonds over 1 ns. Switching checkpoints is a serious baseline. Materials give a parallel lesson. [MACE-OMAT-0](https://arxiv.org/pdf/2610.26701#page=3) completed 35/35 pure-carbon runs and 18/35 with O/H, including 13/15 at 0.5–1.5 g/cm³. In [IrO₂ melt–quenching](https://arxiv.org/abs/2606.16385), models including NequIP-OAM-XL suffered severe expansion. Pressure-focused training or a fixed-volume hot quench followed by cold pressure equilibration helped. Keep materials as context for choosing a mechanism-specific control.

## 2. What goes into Stage B?

The ROAM column follows the [reported SchNet protocol](report/thermostat_results/README.md) for isolated MD17 molecules. The strict test flags any pair more than 0.5 Å outside its training range. The three peptide columns are proposed discovery runs. Their durations do not guarantee equilibrium.

| Specification | Current ROAM / ROAM+ | Distribution-aware ROAM | Chemistry-aware ROAM | Solvation-aware ROAM |
|---|---|---|---|---|
| Rollout per model | 128 starts/cycle, 500 K, 0.5 fs, up to 20 ps. Check every 50 fs. Stop collection at 20% failed. | Ace–Ala–NMe in water, 303.15 K, fixed volume (NVT). 4 × 500 ps at 1 fs from different basins. Record φ/ψ every 0.1 ps. | Ace–(Ala)₅–NMe in water, 300 K NVT. 4 × 100 ps at 1 fs. Repeat two starts at 0.5 fs for 100 ps. Check every step. | Reuse intact peptide windows every 0.1 ps. Separately test pure water at 298.15 K, 1 atm (NPT), 2 × 200 ps after equilibration. |
| Failure trigger | First bond deviation above the largest training deviation + 0.05 Å. ROAM+ also flags any pair >0.3 Å outside its training range. | Repeated basin excess or deficit beyond matched reference block variation after observing returns. | Flag N–H >2 Å. Require 0.5 ps continuously for persistent loss. Flag candidate transfer if the same new O–H stays <1.25 Å for 0.1 ps. | Repeated excess or deficit of site-specific water contacts within a fixed backbone basin. Diagnose bulk density separately. |
| Replay item | First failed frame and earlier healthy frame. | Intact blocks with basin labels, weights and reference populations. | Last intact environment before a warning, small H displacements, recoveries and matched healthy contexts. | Periodic blocks labeled by site, basin and hydration, including ordinary contacts. |
| Anchor or target | Same trajectory 250 fs earlier. | Independently sampled matched ensemble, e.g. equilibrated 2XL. Reserve experimental J for testing. | Move only H by δ = 0.05–0.10 Å along N–H in the same box. Compare the energy increment with a vetted teacher. | Reference hydration in the same basin at matched temperature and volume. Use measured density for bulk water. |
| Extra loss | Scaled softplus on the shortfall from a 10 kBT failed–anchor energy gap. ROAM+ uses the same loss. | Jensen–Shannon divergence between reweighted and target basin populations. | Huber loss on student minus teacher increments, each ΔU = U(r + δ) − U(r). Differentiate both energies. | Squared error in reweighted first-shell coordination by site and basin. For a bulk bias, fit mean pressure across volumes separately. |
| Primary evaluation | Mean time to 0.5 Å bond deviation capped at 300 ps, median strict survival, distance histogram error and force MAE. | Held-out joint φ/ψ divergence, PPII/β/α fractions, transitions, dwell times and HN–Hα coupling error in Hz. | Time to first persistent loss, affected runs, exposure, returns, acceptor changes, water defects and new heavy-atom bonds. | Carbonyl and amide water coordination by basin, contact occupancy, water O–O radial distribution and NPT density. |
| Cheap control | Continued training with λ = 0. | Extend runs from multiple basins, then try a simple periodic torsion correction. | Halve timestep, constrain peptide X–H, try a smooth one-sided restraint, compare frozen 2XL. | Match volume, verify pressure and barostat, compare a better water checkpoint. |
| Useful result | Longer survival within the force-error budget. | Improvement exceeds sampling variability on fresh starts with switching preserved. | Fewer persistent events with free bonds, preserved hydration and conformational diversity. | Better hydration within basins with stable or improved held-out shape evidence. |

### Training details that matter

The [current loss](src/mlipstab/losses/margin.py) is `L_EF + λ kBT mean[softplus((10 kBT − gap) / kBT)]`, where `gap = U(failed) − U(anchor)`. The simulation is detached. Gradients flow through both energies. The [Stage B loop](src/mlipstab/train/stage_b.py) used three cycles of 500 updates, 100 labeled frames plus 16 pairs per batch and a 2,000-pair buffer. Abort above a 15% validation force MAE increase over Stage A. Select λ within 5% of the λ = 0 control. The 500 K Nosé–Hoover test used five starts × three seeds.

For peptides use **L = L_preserve + λ L_correction**. Retain trusted energy and force labels where available. Otherwise measure changes from frozen 2M on ordinary configurations, separately for solvent and peptide. A fit to 2XL measures teacher agreement. Neither comparison establishes quantum accuracy.

For ensemble corrections, weight equilibrated NVT frames by `exp[−(U_new − U_old)/kBT]`, normalize and monitor effective sample size. Refresh when a few frames dominate. Reweighting cannot create an unvisited basin. Validate with fresh unbiased dynamics. See [DiffTRe](https://www.nature.com/articles/s41467-021-27241-4) for reweighting and [StABlE](https://arxiv.org/abs/2402.13984) for observable-based training.

## Why start with chemistry?

It is closest to the original failure-triggered replay loop and has a direct within-family comparison. The key test is whether **selecting solvent environments from near-failures beats random stretches at the same teacher budget**.

Three local checks informed this plan. They used one AMBER14/TIP3P Ala5 preparation with 641 waters. The pilot scripts and inputs remain local. These are exploratory static model evaluations and classical dynamics. The proposed MLIP trajectories have yet to run.

- **The margin can saturate.** At 1.30 and 1.50 Å, 2M pulled inward less strongly than 2XL at all 20 selected N–H sites across ten correlated snapshots. At 1.30 Å the smallest 2M energy rise from the original geometry was 0.876 eV, already far above 10 kBT at 300 K (0.259 eV). The original loss gives almost no gradient here. Log actual 250 fs gaps too, since moving water changes them.
- **A cheap restraint is competitive in the static test.** For U(1.50 Å) − U(1.30 Å), fitting on 12 sites and checking eight gave MAE against 2XL of 0.210 eV frozen, 0.064 with one shared increment and 0.049 after fitting the output layer. Try a one-sided potential `½ k max(0, r − 1.30 Å)²` with k = 12.44 eV/Å² to reproduce that increment. Its MD behavior remains untested.
- **Short windows can disagree dramatically.** Central-residue PPII occupancy was 0.1% and 64.6% in successive 1 ns halves of the same classical run. Treat short runs as a screen. Reserve independently solvated starts for confirmation.

## Parallel work plan

Suggested split for the first pass. Start by sharing a short trajectory, topology and manifest so both people can verify the same frame before the full screen finishes. The existing [torsion analysis notes](docs/roam_conformational_fidelity.md) and [observable code](src/mlipstab/eval/observables.py) are starting points. Use peptide-specific atom indices.

| Workstream | Suggested lead | First deliverable |
|---|---|---|
| Chemistry and rollouts | Rishabh | Pair [MIRAP SPICE 2](https://github.com/mushroomfire/MIRAP_models) 2M and 2XL by input box and seed. Validate the event detector on a transient and a persistent loss. Return event timelines, exposure and cost per intact ns. |
| Conformations | Daniel | Freeze basin definitions and validate periodic binning on classical frames. Return per-residue Ramachandran maps, block variability, visits, returns and predicted NMR couplings. |
| Solvation | Shared | Rishabh saves periodic water geometry and site contacts. Daniel joins contacts to backbone states and compares hydration within each basin. Return a basin-by-site table and flag whether a separate water run is justified. |

**Agree on one run ID before launching.** Keep a run manifest with preparation, replica, seed, checkpoint hash, topology, atom order, timestep, ensemble, temperature, constraints, minimization, precision, time observed and stop reason. Join events, torsions and contacts by run ID, time in ps and residue/site. Save periodic cells and full coordinates every 0.1 ps plus every-step windows around warnings and matched healthy controls, including velocities. Use minimum-image distances and reconstruct whole peptides for torsions.

### Rules for reading the results

1. **Chemistry.** Keep every launch in the denominator. Separate initialization failures, numerical blowups, recoveries and right-censored runs. Count the first event separately from cascades. Repeat the duration test at 0.1 and 1 ps. Inspect competing acceptors and verify ambiguous transfers independently before calling them spurious. Run short energy-conservation checks at both timesteps.
2. **Shape.** Use matched intact windows, report exclusions and count survivors at each horizon. Use 15° periodic bins with empty bins retained and base-2 Jensen–Shannon divergence. Count transitions with 1 and 5 ps dwell filters. Require returns from multiple preparations and a difference larger than within-model block variation. Otherwise report finite-window differences only.
3. **Experiment.** For Ace–Ala–NMe only, compare with [6.02 and 6.06 Hz at 303.15 K](https://doi.org/10.1073/pnas.0510420103). Average the [Karplus prediction](https://doi.org/10.1021/acs.jcim.6b00399) frame by frame, using `6.4c² − 1.4c + 1.9` Hz with `c = cos(φ − 60°)`. One coupling mainly constrains φ. Keep it blind during fitting.
4. **Water.** Compare basin frequency P(B) and contact probability P(H given B) separately. More total contacts can simply mean more time in an exposed basin. Start with donor–acceptor distance ≤3.5 Å and donor–H–acceptor angle ≥150°. Check cutoff sensitivity. Fixed-volume runs cannot test relaxed density.

## What to run and when to stop

| Order | Comparison | Decision |
|---|---|---|
| 1 · Establish incidence | Frozen 2M vs 2XL, free bonds, both timesteps. Spot-check selected contexts with MACE-OFF24(M). | If half-steps remove events, investigate integration. If neither checkpoint fails, report exposure and shift to the best-supported shape or hydration discrepancy. |
| 2 · Try the cheap fix | For H loss, run 2M with X–H constraints and separately with the smooth restraint. For a population or hydration discrepancy, use the relevant control in Table 2. | Constraints guarantee the locked endpoint. Compare side effects, switching and cost. Keep the simpler fix if it suffices. |
| 3 · Test one correction | Frozen 2M, preservation-only, random contexts and rollout-selected contexts. For H loss include the original lagged ROAM margin on the same events. Match teacher calls and updates between random and selected examples. | Run one offline fit and at most one refresh. Hold out whole preparations. Reject gains that move the defect elsewhere, trap the backbone or cost more per intact ns than switching models. |

**Budget.** Time 5,000 production steps per checkpoint after warm-up with logging on. The paired chemistry screen costs 1.6 million steps. At an illustrative 10 ms/step that is 4.44 GPU-hours, about $12 at [$0.000747/s for an A100 80 GB](https://modal.com/pricing), before startup, CPU, storage and retries. The two-model shape screen adds four million steps. Treat $50 as a proposed discovery cap and reprice from actual throughput before extending.

**First joint review.** Bring one paired event timeline, one set of φ/ψ maps with transitions, and one hydration table broken down by basin. Decide together which single defect survives the controls. If none survives, document the conditions tested, exposure and sampling limits.

**Workshop target.** Aim for an anonymized 3–4 page Tiny paper by January 26. The [submission deadline](https://conformations-x.github.io/#submissions) is January 28, 2027, Anywhere on Earth.
