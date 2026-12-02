"""Ceiling-margin probe on captured GemNet force-spike frames. Diagnostic only: keeps no model, selects nothing.
Spike frames come from Fu-style trajectories started on TEST frames (and one v4 training-path capture)."""
import json, math, sys
import numpy as np, torch
sys.path.insert(0, 'scripts')
from pathlib import Path
from gemnet_support import load_campaign, _merge, load_config, system_overrides, ROOT
from mlipstab.mdsim_backend import MDSimBackend

out = Path('/vol/results/gemnet_diagnostics/ceiling_probe_20261201_v1')
out.mkdir(parents=True, exist_ok=True)
_, manifest, cfg = load_campaign('naphthalene-support-20261201-v5')
system = cfg['systems']['naphthalene_gemnet_t']
config = _merge(_merge(load_config(system['train']['config']), system['train']['overrides']), system_overrides(system, 0))
b = MDSimBackend(config, 'naphthalene', 'gemnet_t', root=ROOT, checkpoint=None)
dev = b.device
initial = {k: v.detach().clone() for k, v in b.model.state_dict().items()}
CAP = 2.0  # eV

run = Path('/vol/results/reproduce/fane_gemnet_t_naphthalene/full_seed0')
names, spikes, anchors = [], [], []
for tag in ['seed123_init857', 'seed124_init4385', 'seed125_init1428', 'seed126_init6672', 'seed127_init4367']:
    w = np.load(run / f'eval_{tag}/terminal_window.npz')
    names.append(tag); spikes.append(w['positions_A'][-1]); anchors.append(w['positions_A'][0])
v4 = torch.load('/vol/results/gemnet_support/naphthalene-support-20261130-v4/original_capture_1/training/naphthalene_gemnet_t_seed0/rollouts/cycle000/failure.pt', map_location='cpu')
names.append('v4_capture'); spikes.append(v4['previous_positions'][24].numpy()); anchors.append(b.frames('train')[0].cpu().numpy())
S = torch.tensor(np.stack(spikes), dtype=torch.float32, device=dev)
A = torch.tensor(np.stack(anchors), dtype=torch.float32, device=dev)

def ef(x):
    es, fs = [], []
    for c in x.split(8):
        e, f = b.energy_force(c.clone()); es.append(e.detach().cpu()); fs.append(f.detach().abs().flatten(1).max(1).values.cpu())
    return torch.cat(es), torch.cat(fs)

def state(idx):
    es, fs = ef(S[idx]); ea, fa = ef(A[idx])
    return {'gap_eV': (es - ea).tolist(), 'spike_max_force': fs.tolist(), 'anchor_max_force': fa.tolist()}

all_idx = list(range(len(names)))
s0 = state(all_idx)
keep = [i for i in all_idx if s0['spike_max_force'][i] > 100]
result = {'note': 'spike frames from test-start Fu trajectories (+1 v4 capture, anchored on train frame 0); no model kept, nothing selected',
          'cap_eV': CAP, 'names': names, 'stageA_all': s0, 'spiking': [names[i] for i in keep], 'runs': {}}
print('stageA', json.dumps(s0), 'kept', result['spiking'], flush=True)
train_idx, held_idx = keep[:4], keep[4:]
result['train'] = [names[i] for i in train_idx]; result['held_out'] = [names[i] for i in held_idx]

g = torch.Generator(device='cpu').manual_seed(0)
noise = {s: torch.randn(len(train_idx), 20, 18, 3, generator=g) * s for s in (0.001, 0.01, 0.05)}
def neighbours():
    rep = {}
    for s, n in noise.items():
        x = (S[train_idx].cpu()[:, None] + n).reshape(-1, 18, 3).to(dev)
        es, fs = ef(x); ea, _ = ef(A[train_idx]); gap = es.reshape(len(train_idx), 20) - ea[:, None]
        rep[str(s)] = {'median_max_force': fs.median().item(), 'max_max_force': fs.max().item(),
                       'frac_force_gt_100': (fs > 100).float().mean().item(),
                       'median_gap_eV': gap.median().item(), 'max_gap_eV': gap.max().item(),
                       'frac_gap_gt_cap': (gap > CAP).float().mean().item()}
    return rep

def ceiling(idx):
    gap = b.energy_fn(b.model, S[idx].clone()) - b.energy_fn(b.model, A[idx].clone())
    return torch.log1p(torch.relu(gap - CAP)).mean()  # log1p(excess / 1 eV): gradient = d gap / (1 + excess)

params = [p for p in b.model.parameters() if p.requires_grad]
gnorm = lambda loss: math.sqrt(sum(x.double().square().sum().item() for x in torch.autograd.grad(loss, params, allow_unused=True) if x is not None))
ef_loss = b.make_ef_loss_fn(config)

for lr in (1e-5, 1e-4):
    b.model.load_state_dict(initial)
    b.rng = np.random.default_rng(0)
    opt = torch.optim.AdamW(params, lr=lr, eps=1e-7, weight_decay=2e-6, amsgrad=True)
    n_ef, n_c = gnorm(ef_loss(b.model, 8)), gnorm(ceiling(train_idx))
    w = n_ef / n_c  # weighted ceiling gradient starts equal in norm to the labeled-loss gradient; fixed afterwards
    rec = {'lr': lr, 'weight': w, 'ef_grad_norm0': n_ef, 'ceiling_grad_norm0': n_c,
           'val_before': b.errors('val', batch_size=8), 'neighbours_before': neighbours(), 'log': []}
    for step in range(301):
        if step % 10 == 0:
            entry = {'step': step, 'train': state(train_idx), 'held': state(held_idx) if held_idx else None}
            rec['log'].append(entry)
            print(lr, step, 'train gap', ['%.3g' % x for x in entry['train']['gap_eV']], 'F', ['%.3g' % x for x in entry['train']['spike_max_force']],
                  '| held gap', ['%.3g' % x for x in (entry['held'] or {}).get('gap_eV', [])], 'F', ['%.3g' % x for x in (entry['held'] or {}).get('spike_max_force', [])], flush=True)
        if step == 300:
            break
        lc = ceiling(train_idx)
        loss = ef_loss(b.model, 8) + w * lc
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(b.model.parameters(), 1.0)
        opt.step()
    rec['val_after'] = b.errors('val', batch_size=8); rec['neighbours_after'] = neighbours()
    rec['final_ceiling_loss'] = ceiling(train_idx).item()
    print(lr, 'val', rec['val_before'], '->', rec['val_after'], flush=True)
    print(lr, 'neigh before', json.dumps(rec['neighbours_before']), flush=True)
    print(lr, 'neigh after', json.dumps(rec['neighbours_after']), flush=True)
    result['runs'][str(lr)] = rec
    (out / 'result.json').write_text(json.dumps(result, indent=1))
print('COMPLETE', flush=True)
