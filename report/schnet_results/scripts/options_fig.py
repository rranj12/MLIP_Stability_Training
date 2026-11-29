"""Figure for the options section: bond rule vs strict check per variant (aspirin), and hidden-distortion share."""
import collections, json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
h = json.load(open(sys.argv[1])); out = Path(sys.argv[2])
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
V = [("stageA", "Stage A", "#4C72B0"), ("lam0", "λ=0", "#8C8C8C"), ("lam0.001", "margin", "#DD8452"),
     ("support", "1: support", "#2A9D8F"), ("hr0.3", "2: +h(r) 0.3", "#B279A2"), ("hr1", "2: +h(r) 1", "#8E5B87"),
     ("margin_stable", "3: StABlE", "#C44E52"), ("stable_always", "3: always", "#9E3A3E"), ("stable_fromA", "3: from A", "#E8A0A2")]
g = collections.defaultdict(lambda: ([], []))
for k, v in h.items():
    var = k.split("/")[0].rsplit("_seed", 1)[0]
    end = (v["frames"] - 1) / 20 if v["bond_failure_ps"] is None else v["bond_failure_ps"]
    s = v["strict_failure_ps"]["0.5"]
    g[var][0].append(end); g[var][1].append(end if s is None else min(s, end))
V = [x for x in V if x[0] in g]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [2.2, 1]})
rng = np.random.default_rng(0)
for i, (k, lab, c) in enumerate(V):
    bond, strict = map(np.array, g[k])
    for off, x, mk in ((-0.18, bond, "o"), (0.18, strict, "s")):
        a.scatter(i + off + rng.uniform(-0.06, 0.06, len(x)), x, s=7, color=c, alpha=0.35 if mk == "o" else 0.9, marker=mk, lw=0)
        a.plot([i + off - 0.13, i + off + 0.13], [np.median(x)] * 2, color=c, lw=2, alpha=0.5 if mk == "o" else 1)
    b.barh(i, (bond - strict).sum() / bond.sum() * 100, color=c)
a.set_xticks(range(len(V)), [x[1] for x in V], rotation=35, ha="right")
a.set_ylabel("time to failure (ps)"); a.set_ylim(0, 315); a.axhline(300, ls=":", color="gray", lw=0.7)
a.set_title("faded circles: bond rule (Fu)   solid squares: strict check;  bar = median", fontsize=7)
b.set_yticks(range(len(V)), [x[1] for x in V]); b.invert_yaxis()
b.set_xlabel("hidden distortion (%)\n(bond-stable time already distorted)"); b.set_xlim(0, 100)
fig.tight_layout(); fig.savefig(out); print("wrote", out)
