import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from cloud.modal.gemnet_support import app, train_job
code = Path('results/gemnet_ceiling_probe/probe.py').read_text()
with app.run(detach=True):
    call = train_job.spawn(['python', '-c', code], '/vol/results/gemnet_diagnostics/ceiling_probe_20261201_v1/job', 0.5)
    info = {'app_id': app.app_id, 'call_id': call.object_id}
    Path('results/gemnet_ceiling_probe/launch.json').write_text(json.dumps(info, indent=2)); print(info, flush=True)
