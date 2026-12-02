"""Restart the lambda=300 arm of the Nose-Hoover pilot after a Modal GPU preemption.

The arm was preempted 172 s into its first mining rollout (no optimizer update, no checkpoint);
Modal's automatic retry was rejected by the write-once job directory. The partial rollout is
archived and the arm restarts from the frozen Stage A weights with the unchanged config and seed.
Run from the repository root with the Modal environment.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from cloud.modal.gemnet_support import app, train_job

BASE = '/vol/results/gemnet_support/naphthalene-nh-pilot-20261201-v1'
code = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, 'scripts')
import sweep_lambda as sweep
base = Path('%s')
cfg = sweep.load_sweep(base / 'sweep.yml'); s = cfg['systems']['naphthalene_gemnet_t']
old = json.loads((base / 'jobs/tune_lam300_seed0/job.json').read_text())
assert old['status'] == 'failed' and old['error'] == 'KeyboardInterrupt()', old
ckpt = sweep.ckpt_path(cfg, s, 300.0, 0)
run = ckpt.parent
assert not ckpt.exists() and not (run / 'history.json').exists(), 'arm already trained'
archive = run.with_name(run.name + '_preempted_20261201T1840')
assert not archive.exists()
if run.exists():
    run.rename(archive)
record = {'reason': 'Modal GPU preemption during the first mining rollout; no optimizer update had run',
          'lambda': 300.0, 'archived_partial': str(archive),
          'strategy': 'restart Stage B and tune evaluation from frozen Stage A with unchanged config and seed'}
(base / 'tune_lam300_preemption_recovery.json').write_text(json.dumps(record, indent=2))
sweep.run_one(cfg, s, 'tune', 300.0, 0)
record['status'] = 'completed'
(base / 'tune_lam300_preemption_recovery.json').write_text(json.dumps(record, indent=2))
''' % BASE

with app.run(detach=True):
    call = train_job.spawn(['python', '-c', code], BASE + '/jobs/tune_lam300_seed0_recovery1', 8)
    info = {'app_id': app.app_id, 'call_id': call.object_id}
    Path('results/gemnet_support_launch/nh_pilot_recover_lam300.json').write_text(json.dumps(info, indent=2))
    print(json.dumps(info), flush=True)
