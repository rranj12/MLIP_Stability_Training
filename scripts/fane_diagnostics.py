"""Training-only threshold calibration and cached per-step MD failure windows."""

from collections import deque
import json
from pathlib import Path

import numpy as np


def bond_lengths(positions, bonds):
    delta = np.asarray(positions)[..., bonds[:, 1], :] - np.asarray(positions)[..., bonds[:, 0], :]
    delta -= 30. * np.round(delta / 30.)
    return np.linalg.norm(delta, axis=-1)


def threshold_summary(positions, bonds, means, auto_margin=0.05):
    deviation = np.abs(bond_lengths(positions, bonds) - means)
    if not np.isfinite(deviation).all() or len(deviation) == 0:
        raise ValueError("Threshold calibration requires finite training geometries")
    per_frame = deviation.max(axis=1)
    frame, bond = np.unravel_index(deviation.argmax(), deviation.shape)
    maximum = float(per_frame.max())
    return {"frames": len(positions), "bonds": len(bonds),
            "max_deviation_A": maximum,
            "p99_9_frame_max_deviation_A": float(np.quantile(per_frame, 0.999)),
            "p99_9_all_bond_deviation_A": float(np.quantile(deviation, 0.999)),
            "max_frame_index": int(frame), "max_bond": bonds[bond].tolist(),
            "auto_margin_A": auto_margin, "collection_threshold_A": maximum + auto_margin,
            "evaluation_threshold_A": 0.5,
            "headroom_to_evaluation_A": 0.5 - maximum - auto_margin,
            "collection_at_or_above_evaluation": maximum + auto_margin >= 0.5}


def prepare_threshold(data, output):
    from mlipstab.data.bonds import bond_list
    data, output = Path(data), Path(output)
    validation = json.loads((data / "validation.json").read_text())
    for split, expected in (("train", 9499), ("val", 499), ("test", 9999)):
        if validation["splits"][split]["upstream_loader"] != expected:
            raise ValueError("Unexpected original-MD17 split")
        for filename in ("data.lmdb", "nequip_npz.npz"):
            if not (data / split / filename).exists():
                raise FileNotFoundError(data / split / filename)
    count = validation["splits"]["train"]["upstream_loader"]
    with np.load(data / "train/nequip_npz.npz") as frames:
        positions, z = frames["R"][:count], frames["z"]
        bonds, means = bond_list(z, positions)
        summary = threshold_summary(positions, bonds, means)
        summary.update(stored_train_frames=len(frames["R"]),
                       scope="effective upstream training frames only; no validation/test frames",
                       topology="mean training distance < 1.2 * sum of covalent radii")
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / "collection_reference.npz", bonds=bonds, means_A=means, z=z,
             threshold_A=summary["collection_threshold_A"])
    (output / "threshold_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


class FailureWindow:
    """Keep 50 preceding steps plus the trigger. Queries reuse ASE calculator caches.

    Collection and full-step bond events are diagnostic only: the paper's metric
    continues to use saved 100-step frames and its full-reference bond means.
    """

    def __init__(self, output, bonds, means, collection, n_steps=50):
        self.output = Path(output)
        self.bonds, self.means = np.asarray(bonds), np.asarray(means)
        self.collection_bonds = np.asarray(collection["bonds"])
        self.collection_means = np.asarray(collection["means_A"])
        self.threshold = float(collection["threshold_A"])
        self.frames = deque(maxlen=n_steps + 1)
        self.events = {}

    def observe(self, atoms, step):
        if self.frames and step == self.frames[-1]["step"]:
            return
        positions = atoms.get_positions()
        # MDsim computes energy and forces together. These calls read the cache
        # at the current geometry; no separate model pass is introduced.
        record = {"step": step, "positions_A": positions.copy(),
                  "velocities_A_per_ASE_time": atoms.get_velocities().copy(),
                  "momenta": atoms.get_momenta().copy(),
                  "energy_eV": float(atoms.get_potential_energy()),
                  "forces_eV_A": atoms.get_forces().copy()}
        self.frames.append(record)
        values = np.abs(bond_lengths(positions, self.bonds) - self.means)
        collection_values = np.abs(bond_lengths(positions, self.collection_bonds) - self.collection_means)
        for name, dev, threshold, bonds, means in (
                ("collection", collection_values, self.threshold, self.collection_bonds, self.collection_means),
                ("bond_failure_full_step", values, 0.5, self.bonds, self.means)):
            if name not in self.events and dev.max() > threshold:
                index = int(dev.argmax())
                self.events[name] = {"step": step, "ps": step * 0.0005,
                                     "bond": bonds[index].tolist(), "threshold_A": threshold}
                self.save(name, bonds[index], means[index], atoms.numbers)

    def save(self, name, bond=None, mean=None, z=None):
        if not self.frames:
            return
        arrays = {key: np.asarray([frame[key] for frame in self.frames]) for key in self.frames[0]}
        arrays["time_fs"] = arrays["step"] * 0.5
        arrays["max_force_eV_A"] = np.linalg.norm(arrays["forces_eV_A"], axis=-1).max(axis=-1)
        if bond is not None:
            i, j = bond
            delta = arrays["positions_A"][:, j] - arrays["positions_A"][:, i]
            delta -= 30. * np.round(delta / 30.)
            length = np.linalg.norm(delta, axis=-1)
            direction = np.divide(delta, length[:, None], out=np.zeros_like(delta), where=length[:, None] > 0)
            # Positive projection means inward/restoring for a stretched bond.
            projection = ((arrays["forces_eV_A"][:, i] - arrays["forces_eV_A"][:, j]) * direction).sum(-1)
            arrays.update(bond=np.asarray(bond), bond_mean_A=mean, bond_length_A=length,
                          inward_force_projection_eV_A=projection, z=np.asarray(z))
        np.savez_compressed(self.output / f"{name}_window.npz", **arrays)
        (self.output / "window_events.json").write_text(json.dumps(self.events, indent=2) + "\n")
