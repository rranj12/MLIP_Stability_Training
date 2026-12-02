"""Read-only model/pair diagnostics; writes only a separate diagnostic directory."""
import hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from mlipstab.config import load_config
from mlipstab.mdsim_backend import MDSimBackend,_load_state
from mlipstab.detect import bond_deviation,out_of_support,pair_range
from mlipstab.losses.margin import margin_loss
from mlipstab.units import kT

base=Path('/vol/results/gemnet_support/naphthalene-support-20261201-v5')
out=Path('/vol/results/gemnet_diagnostics/margin_signal_20261201_v2');out.mkdir(exist_ok=True,parents=True)
assert not (out/"result.json").exists() and not (out/"pairs.pt").exists()
labels=['0','0.001','0.01','0.1','1','10','100']
cfg=load_config(base/'sweep/naphthalene_gemnet_t/configs/train_lam0.1_seed0.yml')
b=MDSimBackend(cfg,'naphthalene','gemnet_t',root='/root/repo')
initial={k:v.detach().clone() for k,v in b.model.state_dict().items()}
lo,hi=pair_range(b.frames('train'));threshold=b.train_threshold(cfg['detect'])
scale=kT(500);margin=10*scale
result={'training_threshold':threshold,'scale_eV':scale,'margin_eV':margin,'model_config':b.model_config,'pairs':[],'models':{}}
xf=[];xa=[]
for label in labels:
 td=base/f'sweep/naphthalene_gemnet_t/train/lam{label}/naphthalene_gemnet_t_seed0'
 h=json.loads((td/'history.json').read_text())
 for cycle in range(3):
  p=td/f'rollouts/cycle{cycle:03d}/failure_events.pt'
  events=torch.load(p,map_location='cpu') if p.exists() else []
  for e in events:
   for i,rid in enumerate(e['replicas'].tolist()):
    f,a,proposal=e['x_fail'][i:i+1].to(b.device),e['x_anchor'][i:i+1].to(b.device),e['proposal'][i:i+1].to(b.device)
    d=torch.cdist(proposal,proposal)
    result['pairs'].append({'source_lambda':label,'cycle':cycle,'replica':rid,'step':e['step'],
       'bond_deviation':bond_deviation(f,b.bonds,b.b0).item(),
       'support_failed':out_of_support(f,lo,hi,.3).item(),
       'anchor_bond_deviation':bond_deviation(a,b.bonds,b.b0).item(),
       'anchor_support_failed':out_of_support(a,lo,hi,.3).item(),
       'proposal_diameter_A':d.max().item(),
       'boundary_anchor_rms_A':((f-a)**2).mean().sqrt().item()})
    xf.append(f.cpu());xa.append(a.cpu())
  assert sum(r['source_lambda']==label and r['cycle']<=cycle for r in result['pairs'])==h['history'][cycle]['buffer']
xf=torch.cat(xf).to(b.device);xa=torch.cat(xa).to(b.device)
torch.save({'x_fail':xf.cpu(),'x_anchor':xa.cpu(),'metadata':result['pairs']},out/'pairs.pt')
# Fix the same four labeled batches for all gradient comparisons.
idx=np.random.default_rng(1221).choice(9500,(4,8),replace=False)
params=[p for p in b.model.parameters() if p.requires_grad]
def grads(loss):
 return [g.detach() if g is not None else torch.zeros_like(p) for p,g in zip(params,torch.autograd.grad(loss,params,allow_unused=True))]
def norm(gs):return math.sqrt(sum(g.double().square().sum().item() for g in gs))
def energies(x):
 es=[];fs=[]
 for batch in x.split(8):
  e,f=b.energy_force(batch.clone());es.append(e.cpu());fs.append(f.cpu().abs().flatten(1).max(1).values)
 return torch.cat(es),torch.cat(fs)
spike=torch.load('/vol/results/gemnet_support/naphthalene-support-20261130-v4/original_capture_1/training/naphthalene_gemnet_t_seed0/rollouts/cycle000/failure.pt',map_location='cpu')['previous_positions'][24:25].to(b.device)
for label in ['stageA']+labels:
 if label=='stageA':b.model.load_state_dict(initial)
 else:b.model.load_state_dict(_load_state(base/f'sweep/naphthalene_gemnet_t/train/lam{label}/naphthalene_gemnet_t_seed0/ckpt.pt',b.device))
 ef,ff=energies(xf);ea,fa=energies(xa)
 gap=ef-ea;weights=torch.sigmoid((margin-gap)/scale)
 rec={'energy_fail':ef.tolist(),'energy_anchor':ea.tolist(),'gap_eV':gap.tolist(),'softplus_weight':weights.tolist(),
      'loss_per_pair':(scale*torch.nn.functional.softplus((margin-gap)/scale)).tolist(),
      'fail_force_max_eV_A':ff.tolist(),'anchor_force_max_eV_A':fa.tolist()}
 own=[i for i,r in enumerate(result['pairs']) if r['source_lambda']==label]
 if own:
  lm=margin_loss(b.energy_fn(b.model,xf[own].clone()),b.energy_fn(b.model,xa[own].clone()),margin,scale)
  gm=grads(lm);nm=norm(gm)
  rec['own_pair_margin_loss']=lm.item();rec['own_pair_margin_grad_norm']=nm
  rec['ef_grad_comparison']=[]
  for batch in idx:
   # Match the production labeled-loss code using fixed indices via the backend RNG interface.
   class Fixed:
    def choice(self,*args,**kwargs):return batch
   b.rng=Fixed();lf=b.make_ef_loss_fn(cfg)(b.model,8);gf=grads(lf);nf=norm(gf)
   dot=sum((x.double()*y.double()).sum().item() for x,y in zip(gm,gf))
   lam=float(label);total=math.sqrt(max(0,nf*nf+lam*lam*nm*nm+2*lam*dot))
   rec['ef_grad_comparison'].append({'ef_loss':lf.item(),'ef_grad_norm':nf,
       'weighted_margin_to_ef_norm':lam*nm/nf,'cosine':dot/(nf*nm) if nf*nm else None,
       'combined_grad_norm':total,'clip_factor':min(1,1/total) if total else 1})
 es,fs=b.energy_force(spike.clone());rec['captured_spike']={'energy_eV':es.item(),'force_max_eV_A':fs.abs().max().item()}
 result['models'][label]=rec
 (out/'result.json').write_text(json.dumps(result,indent=2))
 print(label,'pairs',len(own),'spike',rec['captured_spike'],'margin_grad',rec.get('own_pair_margin_grad_norm'),flush=True)
# Diagnose the exact captured Stage A state: finite differences and nearby perturbations.
b.model.load_state_dict(initial);b.model.double();x=spike.double()
e,f=b.energy_force(x.clone());flat=int(f.abs().reshape(-1).argmax());direction=torch.zeros_like(x);direction.reshape(-1)[flat]=1
fd=[]
for eps in [1e-2,1e-3,1e-4,1e-5,1e-6]:
 ep,fp=b.energy_force(x+eps*direction);em,fm=b.energy_force(x-eps*direction)
 fd.append({'epsilon_A':eps,'analytic_force':f.reshape(-1)[flat].item(),'fd_force':(-(ep-em)/(2*eps)).item(),
            'plus_energy':ep.item(),'minus_energy':em.item(),'plus_force_max':fp.abs().max().item(),'minus_force_max':fm.abs().max().item()})
result['spike_float64_finite_difference']=fd
result['spike_geometry']={'bond_deviation':bond_deviation(spike,b.bonds,b.b0).item(),'support_failed':out_of_support(spike,lo,hi,.3).item()}
# Forward activation magnitudes help localize pathological amplification without changing model behavior.
activations={};handles=[]
def tensor_max(obj):
 if torch.is_tensor(obj):return obj.detach().abs().max().item() if obj.numel() else 0
 if isinstance(obj,(list,tuple)):return max([tensor_max(v) for v in obj] or [0])
 return 0
for name,module in b.model.named_modules():
 if name in ['radial_basis','cbf_basis3','atom_emb','edge_emb'] or name.startswith(('int_blocks.','out_blocks.')) and name.count('.')==1:
  def hook(module,args,output,name=name):activations.setdefault(name,[]).append(tensor_max(output))
  handles.append(module.register_forward_hook(hook))
for name,coords in [('spike',x),('real_train',b.frames('train')[:1].double())]:
 activations.clear();ee,ff=b.energy_force(coords.clone())
 result['activations_'+name]={'energy_eV':ee.item(),'force_max':ff.abs().max().item(),'modules':dict(activations)}
for handle in handles:handle.remove()
(out/'result.json').write_text(json.dumps(result,indent=2))
print('COMPLETE',out,flush=True)
