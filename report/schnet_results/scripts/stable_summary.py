import sys, runpy, io, contextlib, glob, collections
import numpy as np
for f in sorted(glob.glob(sys.argv[1] + "/*.tfev")):
    sys.argv = ["x", f]
    with contextlib.redirect_stdout(io.StringIO()):
        g = runpy.run_path(sys.argv[0] if False else __file__.replace("stable_summary.py", "tfev.py"))
    o = {k: dict(v) for k, v in g["out"].items()}
    lr = o["Learning Rate"]; learn = sorted(s for s, x in lr.items() if x > 0)
    fm = o["Force MAE"]; ol = o["Observable Loss"]; uf = o["Fraction of Unstable Replicas"]
    last = max(fm)
    print(f"{f.split('/')[-1][:-5]:26s} epochs {max(lr)}  learning epochs {len(learn)} (first {learn[0] if learn else None})  "
          f"forceMAE {fm[1]*1000:.1f}->{fm[last]*1000:.1f} meV/A  obsloss {ol[1]:.5f}->{ol[last]:.5f}  "
          f"unstable frac max {max(uf.values()):.2f} final {uf[max(uf)]:.2f}  sim time {sum(o['Simulation Time'].values())/3600:.2f} h")
