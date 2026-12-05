"""Bond-rule vs strict-check survival per model (data/hr_<molecule>.json from scripts/fane_hr.py)."""
import collections, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[1]
ROWS = {  # label, variant per molecule
    "aspirin": [("Stage A", "stageA"), ("L: control", "lam0"), ("L: margin", "lam0.001"), ("L: Option 1", "support"),
                ("NH: control", "nh_lam0"), ("NH: margin", "nh_margin_lam0.003"), ("NH: Option 1", "nh_support_lam0.003"),
                ("NH: margin $\\lambda$=0.01", "nh_margin"), ("NH: Option 1 $\\lambda$=0.01", "nh_support")],
    "naphthalene": [("Stage A", "stageA"), ("L: control", "lam0"), ("L: margin", "lam0.003"), ("L: Option 1", "support"),
                    ("NH: control", "nh_lam0"), ("NH: margin", "nh_margin_lam0.003"), ("NH: Option 1", "nh_support_lam0.003"),
                    ("NH: margin $\\lambda$=0.01", "nh_margin"), ("NH: Option 1 $\\lambda$=0.01", "nh_support")],
}
GREY, MARGIN, OPT1 = "#9aa0a6", "#e8710a", "#1a73e8"

def load(m):
    g = collections.defaultdict(list)
    for k, v in json.load(open(HERE / f"data/hr_{m}.json")).items():
        g[k.split("/")[0].rsplit("_seed", 1)[0]].append(v)
    out = {}
    for var, runs in g.items():
        bond = np.array([(r["frames"] - 1) / 20 if r["bond_failure_ps"] is None else r["bond_failure_ps"] for r in runs])
        st = np.array([min(r["strict_failure_ps"]["0.5"] if r["strict_failure_ps"]["0.5"] is not None else 1e9, b)
                       for r, b in zip(runs, bond)])
        out[var] = (bond, st)
    return out

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, m in zip(axes, ROWS):
    d = load(m)
    for i, (label, var) in enumerate(ROWS[m]):
        bond, st = d[var]
        c = OPT1 if "Option" in label else MARGIN if "margin" in label else GREY
        x = i + np.random.default_rng(i).uniform(-0.12, 0.12, len(bond))
        ax.scatter(x - 0.18, bond, s=14, facecolors="none", edgecolors=c, alpha=0.6, lw=0.8)
        ax.scatter(x + 0.18, st, s=14, color=c, marker="s", alpha=0.85)
        ax.hlines(np.mean(bond), i - 0.33, i - 0.03, color=c, lw=2, alpha=0.6)
        ax.hlines(np.median(st), i + 0.03, i + 0.33, color="k", lw=2)
    ax.set_xticks(range(len(ROWS[m])), [l for l, _ in ROWS[m]], rotation=40, ha="right", fontsize=8)
    ax.axvline(0.5, color="k", lw=0.4); ax.axvline(3.5, color="k", lw=0.4, ls=":"); ax.axvline(6.5, color="k", lw=0.4, ls=":")
    ax.set_title(m.capitalize(), pad=4); ax.set_ylim(0, 310); ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("survival time (ps), 300 = never failed")
axes[0].scatter([], [], facecolors="none", edgecolors="k", label="bond rule (each run; bar = mean)")
axes[0].scatter([], [], color="k", marker="s", label="strict check (each run; bar = median)")
fig.legend(fontsize=8, loc="upper center", ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(HERE / "figures/survival.pdf"); fig.savefig(HERE / "figures/survival.png", dpi=150)
print("wrote figures/survival.pdf")
