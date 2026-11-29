"""Per-variant summary from hr.json (fane_hr.py): bond rule, strict check, h(r), hidden distortion."""
import collections, json, sys
import numpy as np
h = json.load(open(sys.argv[1]))
g = collections.defaultdict(list)
for k, v in h.items():
    g[k.split("/")[0].rsplit("_seed", 1)[0]].append(v)
print(f"{'variant':22s} n  bond_mean bond_300 strict_med strict_300 hidden% hr_all hr_0-10")
for var, runs in sorted(g.items()):
    bond = np.array([(r["frames"] - 1) / 20 if r["bond_failure_ps"] is None else r["bond_failure_ps"] for r in runs])
    st = np.array([min(r["strict_failure_ps"]["0.5"] if r["strict_failure_ps"]["0.5"] is not None else 1e9, b) for r, b in zip(runs, bond)])
    hidden = (bond - st).sum() / bond.sum() * 100
    w = [r["window_hr_mae"].get("0-10ps") for r in runs]
    w = [x for x in w if x is not None]
    print(f"{var:22s} {len(runs):2d} {bond.mean():8.0f} {int((bond>=299.9).sum()):5d}/{len(runs)} {np.median(st):9.1f} {int((st>=299.9).sum()):5d}/{len(runs)} {hidden:6.0f} {np.mean([r['hr_mae'] for r in runs]):6.2f} {np.mean(w) if w else float('nan'):6.2f}")
