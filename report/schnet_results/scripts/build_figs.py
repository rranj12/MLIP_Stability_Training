"""Figures for the SchNet results report, from hr_<molecule>.json / hr_curves_<molecule>.npz."""
import collections
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

S = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C = {"stageA": "#4C72B0", "lam0": "#8C8C8C", "margin": "#DD8452", "ref": "black"}
FU = {"naphthalene": (18, 2), "aspirin": (26, 23), "ethanol": (247, 106), "salicylic_acid": (300, 0)}
LAM = {"naphthalene": "lam0.003", "aspirin": "lam0.001"}


def times(h, crit):
    out = collections.defaultdict(list)
    for k, v in h.items():
        end = (v["frames"] - 1) / 20 if v["bond_failure_ps"] is None else v["bond_failure_ps"]
        s = None if crit == "bond" else v["strict_failure_ps"][crit]
        out[k.split("_seed")[0]].append(end if s is None else min(s, end))
    return out


def load(m):
    p = S / f"hr_{m}.json"
    return json.loads(p.read_text()) if p.exists() else None


# Figure 1: Stage A stability vs Fu et al., per molecule
mols = [m for m in ("naphthalene", "aspirin", "ethanol", "salicylic_acid") if load(m)]
fig, ax = plt.subplots(figsize=(6.2, 2.6))
rng = np.random.default_rng(0)
for i, m in enumerate(mols):
    x = np.array(times(load(m), "bond")["stageA"])
    ax.scatter(i - 0.12 + rng.uniform(-0.06, 0.06, len(x)), x, s=12, color=C["stageA"], alpha=0.8,
               label="ours (each simulation)" if i == 0 else None)
    ax.plot([i - 0.22, i - 0.02], [np.median(x)] * 2, color=C["stageA"], lw=2, label="ours (median)" if i == 0 else None)
    mu, sd = FU[m]
    ax.errorbar(i + 0.15, mu, yerr=sd, fmt="D", color=C["ref"], ms=4, capsize=3, label="Fu et al. (mean ± SD)" if i == 0 else None)
ax.set_xticks(range(len(mols)), [m.replace("_", " ") for m in mols])
ax.set_ylabel("time to failure (ps)")
ax.set_ylim(0, 320)
ax.axhline(300, ls=":", color="gray", lw=0.8)
ax.legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "stageA_vs_fu.pdf")

# Figure 2: margin loss vs baselines, bond rule vs strict check
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7), sharey=True)
for ax, m in zip(axes, ("naphthalene", "aspirin")):
    h = load(m)
    for j, (crit, title) in enumerate((("bond", "bond rule (Fu)"), ("0.5", "strict check"))):
        t = times(h, crit)
        for i, (k, lab) in enumerate((("stageA", "Stage A"), ("lam0", "λ = 0"), (LAM[m], "margin"))):
            x = np.array(t[k])
            pos = j * 3.6 + i
            col = C["margin"] if k.startswith("lam0.") else C[k]
            ax.scatter(pos + rng.uniform(-0.15, 0.15, len(x)), x, s=9, color=col, alpha=0.75)
            ax.plot([pos - 0.3, pos + 0.3], [np.median(x)] * 2, color=col, lw=2)
        ax.text(j * 3.6 + 1, 318, title, ha="center", fontsize=8)
    ax.set_xticks([0, 1, 2, 3.6, 4.6, 5.6], ["A", "λ=0", "M"] * 2)
    ax.set_title(m, fontsize=9, pad=14)
    ax.axhline(300, ls=":", color="gray", lw=0.8)
axes[0].set_ylabel("time to failure (ps)")
axes[0].set_ylim(0, 330)
fig.text(0.5, 0.01, "A = Stage A,  λ=0 = extra training without margin,  M = margin loss.  Bar = median.",
         ha="center", fontsize=7)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(OUT / "margin_bond_vs_strict.pdf")

# Figure 3: h(r) curves and h(r) error over time
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4))
for ax, m in zip(axes[:2], ("naphthalene", "aspirin")):
    c = np.load(S / f"hr_curves_{m}.npz")
    ax.axhline(0, color=C["ref"], lw=0.8)
    ax.plot(c["r"], c["stageA"] - c["reference"], color=C["stageA"], lw=0.9, label="Stage A")
    ax.plot(c["r"], c[LAM[m]] - c["reference"], color=C["margin"], lw=0.9, label="margin")
    ax.set_title(m, fontsize=9)
    ax.set_xlabel("r (Å)")
    ax.set_xlim(0.5, 8.5)
axes[0].set_ylabel("h(r) − reference h(r)")
axes[0].legend(frameon=False, fontsize=7)
ax = axes[2]
wins = ["0-10ps", "10-50ps", "50-150ps", "150-300ps"]
for m, ls in (("naphthalene", "-"), ("aspirin", "--")):
    h = load(m)
    for k, col, lab in (("stageA", C["stageA"], "Stage A"), (LAM[m], C["margin"], "margin")):
        y = [np.mean([v["window_hr_mae"][w] for kk, v in h.items() if kk.startswith(k + "_seed") and w in v["window_hr_mae"]] or [np.nan])
             for w in wins]
        ax.plot(range(4), y, ls, marker="o", ms=3, color=col, label=f"{m[:5]}. {lab}")
ax.set_xticks(range(4), ["0–10", "10–50", "50–150", "150–300"], fontsize=7)
ax.set_xlabel("time window (ps)")
ax.set_ylabel("h(r) error")
ax.set_title("drift over time", fontsize=9)
ax.legend(frameon=False, fontsize=6)
fig.tight_layout()
fig.savefig(OUT / "hr.pdf")
print("figures:", sorted(p.name for p in OUT.iterdir()))
