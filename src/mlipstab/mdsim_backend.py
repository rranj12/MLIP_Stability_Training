"""Glue between this package and StABlE/MDsim (third_party/StABlE-Training).

One `MDSimBackend` per (molecule, model) wraps a Stage A checkpoint in StABlE's
batched ForceCalculator and exposes what Stage B, CRMSE and evaluation need:
energies/forces in eV, the labeled energy/force loss, and Langevin rollouts.

NequIP note (checked against nequip 0.6.1): its outputs are in physical units only
in eval() mode, and its forces carry a parameter graph only in train() mode.
StABlE never switches modes, so this class does it explicitly: eval() for MD, and
train() plus a manual rescale wherever a loss needs parameter gradients.
`_check_nequip_modes` verifies at start-up that the two paths agree.
"""

import os
from pathlib import Path

import numpy as np
import torch

from mlipstab.data.bonds import bond_list, nonbonded_floor
from mlipstab.detect import bond_deviation, extract_failure_pairs, out_of_support, pair_range, unstable
from mlipstab.md import guarded_rollout, rollout

CELL = 30.0  # Å, the dummy cubic cell prepare_rmd17.py writes (override with data.cell)


def _l2mae(pred, target):
    """MDsim's `l2mae` (GemNet-T's force loss): mean Euclidean norm of the per-atom error."""
    return (pred - target).norm(dim=-1).mean()


LOSSES = {"l1": torch.nn.functional.l1_loss, "mae": torch.nn.functional.l1_loss,
          "mse": torch.nn.functional.mse_loss, "l2mae": _l2mae}


def _load_state(path, device):
    """State dict from an MDsim/OCP checkpoint, a StABlE checkpoint, or a raw NequIP .pth."""
    sd = torch.load(path, map_location=device)
    for key in ("state_dict", "model_state"):
        if isinstance(sd, dict) and key in sd:
            sd = sd[key]
    if all(k.startswith("module.") for k in sd):
        sd = {k[7:]: v for k, v in sd.items()}
    return sd


class MDSimBackend:
    def __init__(self, cfg, molecule, model_type, root=".", checkpoint=None, device=None):
        import ase
        from nequip.data import AtomicData
        from nequip.utils.torch_geometric import Batch
        from mdsim.md.calculator import ForceCalculator

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model_type, self.is_nequip = model_type, model_type == "nequip"
        self.e_shift = 0.0  # NequIP's rescale layers return absolute energies
        root, d = Path(root), cfg["data"]
        base = root / d["src"] / d["name"] / molecule / d["size"]
        self.data = {s: dict(np.load(base / s / "nequip_npz.npz")) for s in ("train", "val", "test", "tune")
                     if s != "tune" or (base / s / "nequip_npz.npz").exists()}  # tune: selection starts, optional
        z = self.data["train"]["z"]
        self.n_atoms = len(z)

        # ---- model: architecture + Stage A weights, optionally overwritten by `checkpoint`
        pre = root / cfg["pretrained"]["dir"] / model_type
        matches = sorted(pre.glob(f"{d['name']}-{molecule}_{d['size']}_*{model_type}"))
        if len(matches) != 1:
            raise FileNotFoundError(f"expected one Stage A run matching {pre}/{d['name']}-{molecule}_{d['size']}_*{model_type}, found {matches}")
        self.stage_a_dir = matches[0]
        if self.is_nequip:
            from nequip.train.trainer import Trainer
            self.model, nequip_cfg = Trainer.load_model_from_training_session(
                str(self.stage_a_dir), model_name="best_model.pth", device=self.device)
            self.model_config, r_max_key = {"model": nequip_cfg}, "r_max"
            self.rescale_layers, layer = [], self.model  # outermost first, as in simulator.py
            while hasattr(layer, "unscale"):
                self.rescale_layers.append(layer)
                layer = getattr(layer, "model", None)
        else:
            import mdsim
            from mdsim.models.load_models import load_pretrained_model
            # GemNet-T's config names its scale file relative to the submodule, so load from there
            path, cwd = str(self.stage_a_dir.resolve()), os.getcwd()
            os.chdir(Path(mdsim.__file__).parents[1])
            try:
                self.model, _, self.model_config = load_pretrained_model(
                    model_type, path=path, device=self.device)
            finally:
                os.chdir(cwd)
            # Baseline evaluation and every Stage B arm use the same raw weights
            # paired with the optimizer. Keep legacy EMA exports usable for evaluation.
            self.stage_a_checkpoint = self.stage_a_dir / "checkpoints" / "best_training_checkpoint.pt"
            if self.stage_a_checkpoint.exists():
                self.model.load_state_dict(_load_state(self.stage_a_checkpoint, self.device))
                print(f"Loaded matched Stage A training weights: {self.stage_a_checkpoint}")
            r_max_key = "cutoff"
            # MDsim models are trained on E - mean(E_train) and the calculator returns that raw
            # output, so labeled energies must be shifted the same way before comparing.
            ds = self.model_config["dataset"]
            self.e_shift = float((ds[0] if isinstance(ds, list) else ds).get("target_mean", 0.0))
        if checkpoint is not None:
            self.model.load_state_dict(_load_state(checkpoint, self.device))
        expected_seed = cfg["pretrained"].get("seed")
        actual_seed = self.model_config["model"].get("seed") if self.is_nequip else self.model_config.get("seed")
        if expected_seed is not None and actual_seed != expected_seed:
            raise ValueError(f"Stage A seed {actual_seed} does not match requested seed {expected_seed}: "
                             f"{self.stage_a_dir}")
        if self.is_nequip:
            for p in self.model.parameters():
                p.requires_grad = True
        # MDsim constructors preserve frozen parameters (e.g. GemNet scale factors).

        # ---- StABlE's batched calculator (mirrors Simulator.__init__)
        cell = d.get("cell", CELL)
        atoms = ase.Atoms(numbers=z, positions=self.data["train"]["R"][0], cell=np.eye(3) * cell, pbc=True)
        self.masses = torch.tensor(atoms.get_masses(), dtype=torch.float32, device=self.device).view(1, -1, 1)
        batch = Batch.from_data_list(
            [AtomicData.from_ase(atoms=atoms, r_max=self.model_config["model"][r_max_key])])
        batch["natoms"] = torch.tensor([self.n_atoms], device=self.device)
        batch["cell"] = batch["cell"].to(self.device)
        batch["atomic_numbers"] = batch["atomic_numbers"].squeeze().long().to(self.device)
        if self.is_nequip:
            type_names = nequip_cfg["type_names"]
            type_ids = [type_names.index(s) for s in atoms.get_chemical_symbols()]
            batch = {k: v.to(self.device) for k, v in AtomicData.to_AtomicDataDict(batch).items()}
            batch["atom_types"] = torch.tensor(type_ids, device=self.device).unsqueeze(-1)
            del batch["ptr"], batch["atomic_numbers"]
        self.calc = ForceCalculator(
            self.model, model_type, self.model_config, r_max_key, self.n_atoms,
            torch.tensor(z, dtype=torch.long, device=self.device), batch, False,
            torch.eye(3, device=self.device) * cell, self.device)

        # ---- topology from the training frames
        bonds, b0 = bond_list(z, self.data["train"]["R"], scale=cfg.get("detect", {}).get("bond_scale", 1.2))
        self.bonds = torch.tensor(bonds, dtype=torch.long, device=self.device)
        self.b0 = torch.tensor(b0, dtype=torch.float32, device=self.device)
        self._bonds_np = bonds
        self.rng = np.random.default_rng(cfg.get("seed", 0))
        if self.is_nequip:
            self._check_nequip_modes()

    # ------------------------------------------------------------------ energies and forces
    def frames(self, split, key="R"):
        a = self.data[split][key]
        if key == "E":
            a = a - self.e_shift  # in float64, before the cast
        return torch.tensor(a, dtype=torch.float32, device=self.device)

    def energy_force(self, x, param_grad=False):
        """x (B, N, 3) Å -> (energy (B,) eV, forces (B, N, 3) eV/Å).

        param_grad=True keeps the graph to the model parameters (and to x)."""
        if self.is_nequip:
            self.model.train(param_grad)
            self.calc.atoms_batch["natoms"] = torch.full((x.shape[0],), self.n_atoms, device=self.device)
        e, f = self.calc.calculate_energy_force(x, retain_grad=param_grad)
        e = e.reshape(-1)
        if self.is_nequip and param_grad:  # train mode skips RescaleOutput; apply it by hand
            for layer in reversed(self.rescale_layers):
                if getattr(layer, "has_scale", False):  # without one, nequip stores an empty tensor, not None
                    if "total_energy" in layer.scale_keys:
                        e = e * layer.scale_by
                    if "forces" in layer.scale_keys:
                        f = f * layer.scale_by
                if getattr(layer, "has_shift", False):
                    if list(layer.shift_keys) != ["total_energy"]:
                        raise NotImplementedError(f"unsupported NequIP shift keys {layer.shift_keys}")
                    e = e + layer.shift_by
        return e, f

    def calculate_energy_force(self, radii, retain_grad=False):
        """Calculator interface for StABlE's integrators (MD: physical units, no graph)."""
        return self.energy_force(radii, param_grad=retain_grad)

    def forces(self, x):
        return self.energy_force(x)[1]

    def _check_nequip_modes(self):
        x = self.frames("train")[:4]
        e0, f0 = self.energy_force(x.clone())
        e1, f1 = self.energy_force(x.clone(), param_grad=True)
        if not (torch.allclose(e0, e1.detach(), rtol=1e-4, atol=1e-4)
                and torch.allclose(f0, f1.detach(), rtol=1e-3, atol=1e-4)):
            raise RuntimeError("NequIP train-mode outputs + manual rescale do not match eval-mode "
                               "outputs; check the installed nequip version against mdsim_backend.py")

    # ------------------------------------------------------------------ callables for the loops
    def energy_fn(self, model, x):
        return self.energy_force(x, param_grad=True)[0]

    def make_ef_loss_fn(self, cfg):
        """Labeled energy/force loss with Stage A's weights (override with cfg['ef_loss']).

        MDsim models: w_E * loss(E) + w_F * loss(F), loss type and weights from the Stage A config.
        NequIP: w_E * per-atom energy MSE + w_F * force MSE, computed in eV rather than
        NequIP's normalized units (same minimizer; keeps lambda comparable across models)."""
        R, E, F = (self.frames("train", k) for k in ("R", "E", "F"))
        o = cfg.get("ef_loss", {})
        if self.is_nequip:
            lc = self.model_config["model"].get("loss_coeffs", {})
            te = lc.get("total_energy", 1.0)
            w_e = o.get("energy_weight", float(te[0] if isinstance(te, (list, tuple)) else te))
            w_f = o.get("force_weight", float(lc.get("forces", 1000.0)))
            e_loss = lambda e, ref: (((e - ref) / self.n_atoms) ** 2).mean()
            f_loss = torch.nn.functional.mse_loss
        else:
            optim = self.model_config.get("optim", {})
            w_e = o.get("energy_weight", optim.get("energy_coefficient", 1.0))
            w_f = o.get("force_weight", optim.get("force_coefficient", 30.0))
            e_loss, f_loss = LOSSES[optim.get("loss_energy", "mse")], LOSSES[optim.get("loss_force", "mse")]

        def ef_loss_fn(model, batch_size):
            idx = torch.as_tensor(self.rng.choice(len(R), batch_size, replace=False), device=self.device)
            e, f = self.energy_force(R[idx], param_grad=True)
            return w_e * e_loss(e, E[idx].reshape(-1)) + w_f * f_loss(f, F[idx])

        return ef_loss_fn

    def errors(self, split, batch_size=50):
        """(energy MAE eV, force MAE eV/Å) on a labeled split."""
        R, E, F = (self.frames(split, k) for k in ("R", "E", "F"))
        e_err = f_err = 0.0
        for s in range(0, len(R), batch_size):
            e, f = self.energy_force(R[s:s + batch_size].clone())
            e_err += (e - E[s:s + batch_size].reshape(-1)).abs().sum().item()
            f_err += (f - F[s:s + batch_size]).abs().sum().item()
        return e_err / len(R), f_err / F.numel()

    def val_force_mae_fn(self, model):
        return self.errors("val")[1]

    def sample_train(self, batch_size):
        idx = self.rng.choice(len(self.data["train"]["R"]), batch_size, replace=False)
        return self.frames("train")[torch.as_tensor(idx, device=self.device)]

    def make_optimizer(self, cfg):
        o = cfg["optim"]
        optimizer_class = getattr(torch.optim, o["name"])
        self.optimizer_source = None
        if o.get("reuse_stage_a_state"):
            if self.is_nequip:
                raise ValueError("NequIP trainer.pth is not paired with best_model.pth; "
                                 "use reuse_stage_a_state: false for an explicit fresh optimizer")
            if not self.stage_a_checkpoint.exists():
                raise FileNotFoundError(f"Missing matched Stage A optimizer checkpoint: {self.stage_a_checkpoint}. "
                                        "Rerun scripts/pretrain.sh, or explicitly set reuse_stage_a_state: false")
            saved = torch.load(self.stage_a_checkpoint, map_location=self.device)
            if saved["optimizer_class"] != o["name"]:
                raise ValueError(f"Stage A optimizer {saved['optimizer_class']} does not match {o['name']}")
            current = self.model.state_dict()
            if current.keys() != saved["state_dict"].keys() or any(
                    not torch.equal(current[n], p) for n, p in saved["state_dict"].items()):
                raise ValueError("Model weights do not match the Stage A optimizer checkpoint")
            params = dict(self.model.named_parameters())
            # Restore the exact parameter order and decay/no-decay groups, not just moments.
            groups = [{**g, "params": [params[n] for n in names]} for g, names in
                      zip(saved["optimizer"]["param_groups"], saved["optimizer_param_names"], strict=True)]
            opt = optimizer_class(groups, lr=o["lr"])
            opt.load_state_dict(saved["optimizer"])
            for g in opt.param_groups:
                g["lr"] = o["lr"]
            self.optimizer_source = str(self.stage_a_checkpoint)
            print(f"Restored {o['name']} from {self.optimizer_source} (Stage A step {saved['step']})")
        else:
            opt = optimizer_class(self.model.parameters(), lr=o["lr"], **o.get("params", {}))
        return opt

    # ------------------------------------------------------------------ MD
    def langevin(self, x0, n_steps, save_every, failed_fn, sim, stop_frac=None,
                 store_device=None, temperature=None, friction=None, progress_fn=None):
        """Rollout with StABlE's integrators. Returns (traj (T, R, N, 3), failed (R,)).

        simulate.integrator: Langevin (default) or NoseHoover (Fu et al.'s thermostat; simulate.ttime
        in timesteps, guarded rollouts only)."""
        from ase import units
        from mdsim.common.utils import initialize_velocities
        from mdsim.md.integrator import Langevin, NoseHoover

        temperature = sim["temperature"] if temperature is None else temperature
        n = x0.shape[0]
        v0 = initialize_velocities(self.n_atoms, self.masses, temperature * units.kB, n).to(self.device)
        reset_fn = None
        if sim.get("integrator", "Langevin") == "NoseHoover":
            if not sim.get("guard_before_force"):
                raise NotImplementedError("Nose-Hoover rollouts require simulate.guard_before_force")
            integrator = NoseHoover(self, self.masses, n, self.n_atoms, {
                "timestep": sim["timestep_fs"], "temperature": temperature,
                "integrator_config": {"ttime": sim["ttime"]}}, self.device)
            zeta = integrator.zeta

            def step_fn(x, v, f):
                nonlocal zeta
                x, v, _, f, zeta = integrator.step(x, v, f, zeta)
                return x, v, f

            def reset_fn(bad):  # a restarted replica begins with a fresh thermostat, as a new run does
                nonlocal zeta
                zeta = torch.where(bad[:, None, None], torch.zeros_like(zeta), zeta)

            propose_fn = lambda x, v, f: (x + v * integrator.dt
                                          + (f / self.masses - zeta * v) * (0.5 * integrator.dt ** 2))
        else:
            friction = sim["friction_per_ps"] if friction is None else friction
            integrator = Langevin(self, self.masses, n, self.n_atoms, {
                "timestep": sim["timestep_fs"], "temperature": temperature,
                "integrator_config": {"gamma": friction}}, self.device)

            def step_fn(x, v, f):
                x, v, _, f, _ = integrator.step(x, v, f)
                return x, v, f

            propose_fn = lambda x, v, f: x + integrator.dt * v

        self.last_rollout_events = None
        if sim.get("guard_before_force"):
            def save_events(events):
                if progress_fn is not None and hasattr(progress_fn, "directory"):
                    torch.save(events, progress_fn.directory / "failure_events.pt")

            traj, failed, self.last_rollout_events = guarded_rollout(
                self.forces, step_fn, propose_fn,
                x0, v0, n_steps, save_every, failed_fn,
                anchor_lag=sim.get("anchor_lag_steps", 1), stop_frac=stop_frac,
                store_device=store_device, progress_fn=progress_fn, event_fn=save_events,
                reset_fn=reset_fn)
            return traj, failed
        return rollout(self.forces, step_fn, x0, v0, n_steps, save_every, failed_fn,
                       stop_frac=stop_frac, store_device=store_device, progress_fn=progress_fn,
                       failure_fn=getattr(progress_fn, "failure", None))

    def make_simulate_fn(self, cfg, progress_dir=None):
        """simulate_fn(model) -> (x_fail, x_anchor, fail_frac) for mlipstab.train.stage_b."""
        sim, det = cfg["simulate"], cfg["detect"]
        every = sim["check_every_steps"]
        n_steps = int(round(sim["max_ps"] * 1000 / sim["timestep_fs"]))
        failed_fn = lambda x: unstable(x, self.bonds, self.b0, det["bond_threshold"])
        bad_fn = None
        if det.get("pair_margin") is not None:
            # Option 1 (support margin): a frame also fails when any atom pair leaves the range it
            # takes in the training frames, widened by pair_margin Å.
            lo, hi = pair_range(self.frames("train"))
            support = lambda x: out_of_support(x, lo, hi, det["pair_margin"])
            failed_fn = lambda x: unstable(x, self.bonds, self.b0, det["bond_threshold"]) | support(x)
            bad_fn = lambda traj: (bond_deviation(traj, self.bonds, self.b0) > det["bond_threshold"]) | support(traj)
        self.stable_samples = None
        cycle = 0

        def simulate_fn(model):
            nonlocal cycle
            recorder = None
            if progress_dir is not None and sim.get("progress_every_s", 0) > 0:
                from mlipstab.rollout_log import RolloutRecorder

                recorder = RolloutRecorder(Path(progress_dir) / f"cycle{cycle:03d}",
                                           sim["timestep_fs"], n_steps, every,
                                           interval_s=sim["progress_every_s"])
            cycle += 1
            traj, failed = self.langevin(self.sample_train(sim["n_replicas"]), n_steps, every,
                                         failed_fn, {**sim, "anchor_lag_steps": det["anchor_lag_steps"]},
                                         stop_frac=sim["end_phase_fail_frac"],
                                         progress_fn=recorder)
            if sim.get("guard_before_force"):
                if cfg.get("stage_b", {}).get("obs_ratio", 0):
                    raise NotImplementedError("Guarded rollouts currently support Option 1 only")
                events = self.last_rollout_events
                empty = traj.new_empty((0, self.n_atoms, 3))
                x_fail = torch.cat([e["x_fail"] for e in events]).to(self.device) if events else empty
                x_anchor = torch.cat([e["x_anchor"] for e in events]).to(self.device) if events else empty
                return x_fail, x_anchor, failed.float().mean().item()
            _, _, x_fail, x_anchor = extract_failure_pairs(
                traj, self.bonds, self.b0, det["bond_threshold"], det["anchor_lag_steps"] // every, bad_fn)
            # Frames before each replica's first failure: samples of the model's Boltzmann
            # distribution for the h(r) term (option 2). Rollouts reset failed replicas to x0.
            bad = bad_fn(traj) if bad_fn else bond_deviation(traj, self.bonds, self.b0) > det["bond_threshold"]
            first = torch.where(bad.any(0), bad.float().argmax(0), torch.full_like(bad[0], len(traj), dtype=torch.long))
            keep = torch.arange(len(traj), device=bad.device)[:, None] < first[None]
            keep[0] = False  # frame 0 is a training frame, not a sample of the model
            self.stable_samples = traj[keep]
            return x_fail, x_anchor, failed.float().mean().item()

        return simulate_fn

    def train_threshold(self, det):
        """Stage B bond threshold in Å. `auto`: the largest bond deviation among the DFT
        training frames plus det['auto_margin'], so real DFT geometries are never flagged."""
        if det["bond_threshold"] != "auto":
            return float(det["bond_threshold"])
        return bond_deviation(self.frames("train"), self.bonds, self.b0).max().item() + det["auto_margin"]

    def nonbonded(self, tol):
        pairs, floor = nonbonded_floor(self.data["train"]["R"], self._bonds_np, tol=tol)
        return (torch.tensor(pairs, dtype=torch.long, device=self.device),
                torch.tensor(floor, dtype=torch.float32, device=self.device))

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.model.state_dict()}, path)
