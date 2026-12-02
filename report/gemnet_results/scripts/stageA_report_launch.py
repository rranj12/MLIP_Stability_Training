"""Stage A GemNet naphthalene: Fu h(r)/strict report (CPU) and test accuracy (GPU). Run from the repo root."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from cloud.modal.gemnet_support import app, report_job, train_job, PYTHON

ROOT = '/vol/results/reproduce/fane_gemnet_t_naphthalene/full_seed0/fu_report'
accuracy = r'''
import json, sys
sys.path.insert(0, 'scripts')
from pathlib import Path
from gemnet_support import load_campaign, _merge, load_config, system_overrides, ROOT
from mlipstab.mdsim_backend import MDSimBackend
out, manifest, cfg = load_campaign('naphthalene-support-20261201-v5')  # same frozen epoch-260 EMA (sha 30ec6766)
system = cfg['systems']['naphthalene_gemnet_t']
config = _merge(_merge(load_config(system['train']['config']), system['train']['overrides']), system_overrides(system, 0))
backend = MDSimBackend(config, 'naphthalene', 'gemnet_t', root=ROOT, checkpoint=None)
e, f = backend.errors('test', batch_size=8)
report = {'stage_a_weights_sha256': manifest['stage_a']['weights_sha256'], 'energy_mae_eV': e, 'force_mae_eV_A': f,
          'frames': len(backend.data['test']['R'])}
print(report, flush=True)
Path('%s/stageA_test_accuracy.json').write_text(json.dumps(report, indent=2))
''' % ROOT

with app.run(detach=True):
    hr = report_job.spawn([PYTHON, '/opt/fane_hr.py', 'naphthalene', ROOT], ROOT + '_jobs/hr')
    acc = train_job.spawn(['python', '-c', accuracy], ROOT + '_jobs/test_accuracy', 1)
    print(json.dumps({'app_id': app.app_id, 'hr_call': hr.object_id, 'accuracy_call': acc.object_id}), flush=True)
