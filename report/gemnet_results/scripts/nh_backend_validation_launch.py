"""Does the batched Nose-Hoover rollout reproduce the Fu-style Stage A collapse (7.4-25.8 ps, 5/5)?

Stage A GemNet-T naphthalene (frozen epoch-260 EMA of campaign v5), 64 test-frame starts, 500 K,
0.5 fs, ttime 20, up to 40 ps; failure = bond deviation > 0.5 A, checked before every force call.
No training, no test-based selection. Run from the repository root with the Modal environment.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from cloud.modal.gemnet_support import app, train_job

OUT = '/vol/results/gemnet_diagnostics/nh_backend_validation_20261201_v1'
code = r'''
import json, sys
import numpy as np, torch
sys.path.insert(0, 'scripts')
from pathlib import Path
from gemnet_support import load_campaign, _merge, load_config, system_overrides, ROOT
from mlipstab.detect import unstable
from mlipstab.mdsim_backend import MDSimBackend
from mlipstab.rollout_log import RolloutRecorder
out = Path('%s')
_, manifest, cfg = load_campaign('naphthalene-support-20261201-v5')
system = cfg['systems']['naphthalene_gemnet_t']
config = _merge(_merge(load_config(system['train']['config']), system['train']['overrides']), system_overrides(system, 0))
backend = MDSimBackend(config, 'naphthalene', 'gemnet_t', root=ROOT, checkpoint=None)
test = backend.frames('test')
idx = torch.linspace(0, len(test) - 1, 64).long()
sim = {'timestep_fs': 0.5, 'temperature': 500.0, 'integrator': 'NoseHoover', 'ttime': 20.0,
       'guard_before_force': True, 'anchor_lag_steps': 1}
n_steps, every = 80000, 100
np.random.seed(0); torch.manual_seed(0)
recorder = RolloutRecorder(out / 'rollout', sim['timestep_fs'], n_steps, every, interval_s=60)
traj, failed = backend.langevin(test[idx.to(test.device)], n_steps, every,
                                lambda x: unstable(x, backend.bonds, backend.b0, 0.5), sim,
                                stop_frac=0.95, store_device='cpu', progress_fn=recorder)
times = np.full(64, np.nan)
jump = np.full(64, np.nan)
for e in backend.last_rollout_events:
    for k, r in enumerate(e['replicas'].tolist()):
        times[r] = e['step'] * 0.0005
        jump[r] = (e['proposal'][k] - e['x_anchor'][k]).norm(dim=1).max().item()
done = np.isfinite(times)
report = {'stage_a_weights_sha256': manifest['stage_a']['weights_sha256'], 'sim': sim, 'test_indices': idx.tolist(),
          'simulated_ps': (len(traj) - 1) * every * 0.0005, 'replicas': 64, 'failed': int(done.sum()),
          'failure_ps_sorted': sorted(times[done].tolist()),
          'failed_by_26ps': int((times[done] <= 26).sum()),
          'median_ps_of_failed': float(np.median(times[done])) if done.any() else None,
          'one_step_jump_A_sorted': sorted(jump[done].tolist())}
print(json.dumps(report), flush=True)
(out / 'result.json').write_text(json.dumps(report, indent=2))
''' % OUT

with app.run(detach=True):
    call = train_job.spawn(['python', '-c', code], OUT + '/job', 2)
    info = {'app_id': app.app_id, 'call_id': call.object_id, 'output': OUT}
    Path('results/gemnet_nh_validation/launch.json').write_text(json.dumps(info, indent=2))
    print(info, flush=True)
