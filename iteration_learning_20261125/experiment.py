"""Iteration-first screening with the original certified outer splitting step.

Learning changes only split inputs. One original proximal sweep is performed per
outer attempt; the original guaranteed fallback is retained and charged.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'certified_unroll_20261122'))
from unrolled import (OuterLayer, State, ImageOperators, Problem, Reference,
                      CertifiedSplit, SR2, frozen_config, load_image, np, torch)
from train import Example, TRAIN, VALIDATION
from model import write_json, write_csv, coeff
from torch import nn
import torch.nn.functional as tf

SEED = 2026112507
KINDS = ('residual_inverse', 'coarse_correction', 'state_warm')
TEST = ('camera', 'astronaut', 'retina', 'hubble_deep_field', 'page', 'horse')


def detached(s):
    return State(s.x.detach(), s.u.detach(), s.t, s.split.detach(),
                 [(a.detach(), b.detach()) for a,b in s.memory])


def initial(p, config):
    x = torch.from_numpy(p.x0)
    delta = config['delta']
    t = max(1/math.sqrt(p.mu), 2**(1/delta), 2*delta/(3*math.sqrt(p.mu)))
    return State(x, x, t, torch.cat((x.flatten(), torch.zeros_like(x).flatten())))


def bands(p):
    return [p.slices[0]] + [sl[key] for sl in p.slices[1:] for key in ('ad','da','dd')]


class LearnedLayer(OuterLayer):
    def __init__(self, kind):
        super().__init__(frozen_config())
        self.raw_gamma.requires_grad_(False)
        self.raw_prediction.requires_grad_(False)
        self.kind = kind
        self.active = True
        self.network_calls = 0
        if kind == 'residual_inverse':
            self.net = nn.Sequential(nn.Linear(16,32), nn.Tanh(), nn.Linear(32,32),
                                     nn.Tanh(), nn.Linear(32,6)).double()
        elif kind == 'coarse_correction':
            self.net = nn.Sequential(nn.Conv2d(5,16,3,padding=1,padding_mode='circular'),
                nn.LeakyReLU(.1), nn.Conv2d(16,16,3,padding=1,padding_mode='circular'),
                nn.LeakyReLU(.1), nn.Conv2d(16,2,3,padding=1,padding_mode='circular')).double()
        elif kind == 'state_warm':
            self.net = nn.Sequential(nn.Conv2d(4,16,5,padding=2,padding_mode='circular'),
                nn.LeakyReLU(.1), nn.Conv2d(16,16,3,padding=1,padding_mode='circular'),
                nn.LeakyReLU(.1), nn.Conv2d(16,2,3,padding=1,padding_mode='circular')).double()
        else:
            raise ValueError(kind)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def gamma(self,p):
        return self.config['gamma']/math.sqrt(p.mu*p.L)

    def time_feature(self, p, t):
        return min(t*math.sqrt(p.mu)/20, 3)

    def warm(self,ops,state):
        p=ops.p; gamma=self.gamma(p)
        pure=ops.ifft(ops.fft(ops.b)/ops.hessian_spectrum)
        grad=ops.grad(state.x)
        features=torch.stack([ops.synthesis(v) for v in
                              (state.x,pure-state.x,grad,state.u-state.x)])
        scales=features.square().mean((-2,-1),keepdim=True).sqrt().detach().clamp_min(1e-5)
        raw=self.net((features/scales)[None])[0]
        radius=.25*scales[0]
        da=ops.analysis(radius*raw[0].tanh())
        db=ops.analysis(radius*raw[1].tanh())/gamma
        self.network_calls+=1
        return State(state.x,state.u,state.t,torch.cat(((state.x+da).flatten(),db.flatten())),[])

    def residual_update(self,ops,state,split,memory):
        p=ops.p; gamma=self.gamma(p)
        output=memory[-1][0].reshape(2,*p.shape)
        r=memory[-1][1].reshape(2,*p.shape)
        r=torch.stack((r[0],gamma*r[1]))
        if len(memory)>1:
            previous=memory[-2][1].reshape(2,*p.shape)
            previous=torch.stack((previous[0],gamma*previous[1]))
        else:
            previous=torch.zeros_like(r)
        xs=state.x.square().mean().sqrt().detach().clamp_min(1e-6)
        feats=[];locations=bands(p)
        rms=[]
        for i,sl in enumerate(locations):
            ra,rb=r[0][sl],r[1][sl]
            pa,pb=previous[0][sl],previous[1][sl]
            scale=(ra.square().mean()+rb.square().mean()).sqrt().detach().clamp_min(1e-12)
            aa,bb,cc,dd=(v/scale for v in (ra,rb,pa,pb))
            rms.append(scale)
            rmsx=state.x[sl].square().mean().sqrt().detach().clamp_min(1e-9)
            fs=[aa.square().mean(),bb.square().mean(),(aa*bb).mean(),
                cc.square().mean().clamp_max(100),dd.square().mean().clamp_max(100),
                (aa*cc).mean().clamp(-10,10),(bb*dd).mean().clamp(-10,10),
                (output[0][sl].abs()>1e-10).double().mean(),
                torch.log1p(scale/rmsx),torch.log1p(rmsx/xs),
                (state.u-state.x)[sl].square().mean().sqrt().detach()/xs,
                ra.new_tensor(i/9),ra.new_tensor(self.time_feature(p, state.t)),
                (aa*dd).mean().clamp(-10,10),(bb*cc).mean().clamp(-10,10),
                ra.new_tensor(len(memory)/3)]
            feats.append(torch.stack(fs))
        weights=1.5*self.net(torch.stack(feats).detach()).tanh()
        da=torch.zeros_like(state.x); db=torch.zeros_like(state.x)
        for i,sl in enumerate(locations):
            ra,rb=r[0][sl],r[1][sl]
            pa,pb=previous[0][sl],previous[1][sl]
            # Block-diagonal residual preconditioning plus a history term.
            # Limit very large historical residuals without altering certificates.
            ps=(pa.square().mean()+pb.square().mean()).sqrt().detach().clamp_min(1e-12)
            factor=(3*rms[i]/ps).clamp_max(1)
            a,b,c,d,e,f=weights[i]
            da[sl]=a*ra+b*rb+c*factor*pa
            db[sl]=(d*ra+e*rb+f*factor*pb)/gamma
        self.network_calls+=1
        return split+torch.cat((da.flatten(),db.flatten()))

    def coarse_update(self,ops,state,split,memory):
        p=ops.p;gamma=self.gamma(p)
        r=memory[-1][1].reshape(2,*p.shape)
        old=memory[-2][1][:p.N].reshape(p.shape) if len(memory)>1 else torch.zeros_like(state.x)
        channels=torch.stack([ops.synthesis(v) for v in
            (r[0],gamma*r[1],old,state.u-state.x,state.x)])
        scales=channels.square().mean((-2,-1),keepdim=True).sqrt().detach().clamp_min(1e-10)
        normalized=channels/scales
        size=min(32,p.shape[0]//2)
        coarse=tf.adaptive_avg_pool2d(normalized[None],(size,size))
        raw=self.net(coarse)
        raw=tf.interpolate(raw,size=p.shape,mode='bilinear',align_corners=False)[0]
        radius=(scales[0]+scales[1]).clamp_min(1e-12)
        da=ops.analysis(1.5*radius*raw[0].tanh())
        db=ops.analysis(1.5*radius*raw[1].tanh())/gamma
        self.network_calls+=1
        return split+torch.cat((da.flatten(),db.flatten()))

    def forward(self,ops,state):
        # Preserve the entire original acceptance, fallback and auxiliary update.
        self._ops=ops
        return super().forward(ops,state)

    def extrapolate(self,state,z,q_h):
        split,memory=super().extrapolate(state,z,q_h)
        if self.active and self.kind=='residual_inverse':
            split=self.residual_update(self._ops,state,split,memory)
        elif self.active and self.kind=='coarse_correction':
            split=self.coarse_update(self._ops,state,split,memory)
        return split,memory


def scheduled(k,kind,policy=None):
    if kind=='state_warm':return False
    if policy is None:
        return kind=='residual_inverse' or k%3==0
    cutoff=policy['cutoff'];period=policy['period']
    return k<cutoff and k%period==0


def roll(layer,ex,steps=40,start=None,policy=None,grad=True):
    p=ex.problem;ops=ImageOperators(p)
    s=initial(p,layer.config) if start is None else start
    states=[s];infos=[]
    layer.network_calls=0
    if layer.kind=='state_warm' and start is None and (policy is None or policy['cutoff']>0):
        s=layer.warm(ops,s)
    for k in range(steps):
        layer.active=scheduled(k,layer.kind,policy)
        s,info=layer(ops,s)
        states.append(s);infos.append(info)
    return states,infos


def cases():
    rng=np.random.default_rng(SEED)
    tr=[]
    for i,name in enumerate(TRAIN):
        clean=load_image(name,192)
        for j in range(4):
            size=(64,64,96,96)[j]
            y,x=rng.integers(193-size,size=2)
            tr.append(Example(Problem(clean[y:y+size,x:x+size],(1.4,2.2)[j%2],.01,SEED+i*20+j)))
    va=[Example(Problem(load_image(n,128),blur,.01,SEED+100+i*5+j))
        for i,n in enumerate(VALIDATION) for j,blur in enumerate((1.4,2.2))]
    return tr,va


def loss(layer,ex,rng,update):
    # Random horizons and short late-state training, not a fixed shallow unroll.
    horizon=int(rng.choice((12,20,28,36,44)))
    start=None
    if layer.kind!='state_warm' and update%3==0:
        prefix=int(rng.choice((8,16,24)))
        with torch.no_grad():
            s=initial(ex.problem,layer.config);ops=ImageOperators(ex.problem)
            base=OuterLayer(layer.config)
            for _ in range(prefix):s,_=base(ops,s)
            start=detached(s)
        horizon=int(rng.choice((6,10,16)))
    states,infos=roll(layer,ex,horizon,start)
    inds=sorted(set((max(1,horizon//3),max(1,2*horizon//3),horizon)))
    return sum(ex.gap(states[i]).clamp_min(1e-13).log() for i in inds)/len(inds)


@torch.no_grad()
def validation(layer,va):
    values=[]
    for ex in va:
        states,_=roll(layer,ex,48)
        # Give high precision at least as much importance as early layers.
        values.append(sum(w*ex.gap(states[k]).clamp_min(1e-13).log().item()
                          for k,w in ((10,.15),(20,.2),(30,.25),(40,.25),(48,.15))))
    return float(np.mean(values))


def fit(kind,tr,va,updates):
    torch.manual_seed(SEED+KINDS.index(kind))
    rng=np.random.default_rng(SEED+KINDS.index(kind))
    layer=LearnedLayer(kind)
    opt=torch.optim.Adam(layer.net.parameters(),lr=.001 if kind=='residual_inverse' else .0006)
    best=validation(layer,va);snapshot=copy.deepcopy(layer.state_dict());best_at=0
    history=[dict(update=0,validation=best)];start=perf_counter()
    print('TRAIN',kind,'initial',best,flush=True)
    for update in range(1,updates+1):
        ex=tr[int(rng.integers(len(tr)))]
        opt.zero_grad(set_to_none=True)
        value=loss(layer,ex,rng,update)
        if value.requires_grad:
            value.backward()
            norm=nn.utils.clip_grad_norm_(layer.net.parameters(),3.)
            if torch.isfinite(norm):opt.step()
        if update%40==0 or update==updates:
            score=validation(layer,va)
            history.append(dict(update=update,validation=score,train_loss=value.item(),
                                seconds=perf_counter()-start))
            if score<best:
                best=score;best_at=update;snapshot=copy.deepcopy(layer.state_dict())
            print('TRAIN',kind,update,'val',round(score,4),'best',round(best,4),
                  'seconds',round(perf_counter()-start,1),flush=True)
            write_json(HERE/f'{kind}_training_progress.json',history)
            torch.save(dict(kind=kind,state_dict=snapshot,best_update=best_at),HERE/f'{kind}.pt')
    layer.load_state_dict(snapshot)
    return layer.eval(),dict(kind=kind,best_update=best_at,best_validation=best,
          initial_validation=history[0]['validation'],updates=updates,
          training_seconds=perf_counter()-start,history=history,
          parameters=sum(p.numel() for p in layer.net.parameters()))


def load_layers():
    out={}
    for kind in KINDS:
        data=torch.load(HERE/f'{kind}.pt',map_location='cpu',weights_only=True)
        layer=LearnedLayer(kind);layer.load_state_dict(data['state_dict']);out[kind]=layer.eval()
    return out


def thresholds(errors):
    future=np.maximum.accumulate(np.asarray(errors)[::-1])[::-1]
    result={}
    for power in (2,4,6,8):
        found=np.flatnonzero(future<=10.**-power)
        result[f'n{power}']=int(found[0]) if len(found) else len(errors)+200
    return result


@torch.no_grad()
def trace(p,ref,layer=None,policy=None,method='original',maxsteps=220,stop=1e-10,audit=False):
    start=perf_counter();certs=[];frames={}
    if method=='sr2':solver=SR2(p);s=None
    elif method=='original':solver=CertifiedSplit(p,frozen_config());s=None
    else:
        ops=ImageOperators(p);s=initial(p,layer.config);layer.network_calls=0
        if layer.kind=='state_warm' and policy['cutoff']>0:s=layer.warm(ops,s)
        solver=None
    elapsed=perf_counter()-start
    errors=[ref.upper(p,p.x0)[0]/ref.denominator];times=[elapsed];ts=[s.t if s else 0.]
    energy=[]
    def audit_energy(state):
        la,_,_,_,ba,ca=coeff(state.t,p.mu,frozen_config()['delta'])
        fgap=p.objective(state.x.numpy())-p.objective(ref.x)
        v=fgap+ba*float((state.u.numpy()-ref.x).ravel()@(state.u.numpy()-ref.x).ravel())
        v+=ca*float((state.x.numpy()-ref.x).ravel()@(state.x.numpy()-ref.x).ravel())
        return la+math.log(max(v,1e-300))
    if s and audit:energy.append(audit_energy(s))
    for k in range(maxsteps):
        begin=perf_counter()
        if solver:
            x=solver.step()
            if method=='original':certs.append(dict(solver.details[-1]))
        else:
            layer.active=scheduled(k,layer.kind,policy)
            s,info=layer(ops,s);x=s.x.numpy();certs.append(info)
        elapsed+=perf_counter()-begin
        errors.append(ref.upper(p,x)[0]/ref.denominator);times.append(elapsed)
        ts.append(s.t if s else getattr(solver,'t',0.))
        if k+1 in (0,5,10,15,20,30,40):frames[str(k+1)]=p.synthesis(x)
        if s and audit:energy.append(audit_energy(s))
        if errors[-1]<=stop:break
    calls=layer.network_calls if layer else 0
    return dict(errors=np.array(errors),seconds=np.array(times),t=np.array(ts),
                certificates=certs,network_calls=calls,frames=frames,
                final=x.copy(),energy=energy,**thresholds(errors))


@torch.no_grad()
def select(layers,va):
    base=[trace(e.problem,e.reference,maxsteps=160) for e in va]
    selected={};records=[]
    for kind,layer in layers.items():
        candidates=([dict(cutoff=c,period=1) for c in (0,10,20,30,50,10000)]
                    if kind=='residual_inverse' else
                    [dict(cutoff=0,period=3)]+[dict(cutoff=c,period=q)
                        for q in (3,5) for c in (15,30,10000)]
                    if kind=='coarse_correction' else [dict(cutoff=c,period=1) for c in (0,1)])
        for policy in candidates:
            ratios=[];last=[]
            for ex,b in zip(va,base):
                r=trace(ex.problem,ex.reference,layer,policy,method=kind,maxsteps=160)
                ratios.append(r['n8']/b['n8'])
                last.append(np.mean([r[f'n{power}']/b[f'n{power}'] for power in (4,6,8)]))
            row=dict(kind=kind,**policy,median_n8_ratio=float(np.median(ratios)),
                     mean_multitolerance_ratio=float(np.mean(last)))
            records.append(row);print('SELECT',row,flush=True)
        subset=[r for r in records if r['kind']==kind]
        winner=min(subset,key=lambda r:(r['median_n8_ratio'],r['mean_multitolerance_ratio'],r['cutoff']))
        selected[kind]={key:winner[key] for key in ('cutoff','period')}
    write_csv(HERE/'validation_selection.csv',records)
    write_json(HERE/'frozen_selection.json',dict(selected=selected,validation_images=VALIDATION,
        validation_size=128,criterion='median paired n8, then mean paired n4/n6/n8',
        test_images=TEST,test_sizes=[256,512],seed=SEED))
    return selected


@torch.no_grad()
def evaluate(layers,selection,sizes):
    rows=[];curves=[];audits={};comparison=[]
    for size in sizes:
        for i,name in enumerate(TEST):
            blur=(1.4,2.2)[i%2]
            p=Problem(load_image(name,size),blur,.01,SEED+5000+size+i)
            ref=Reference(p)
            methods=['original','sr2']+list(layers)
            for method in methods:
                layer=layers.get(method);policy=selection.get(method)
                run=trace(p,ref,layer,policy,method=method,maxsteps=240,audit=True)
                result=dict(image=name,size=size,blur=blur,method=method,
                    final_error=float(run['errors'][-1]),steps=len(run['errors'])-1,
                    network_calls=run['network_calls'],reference_uncertainty=ref.cert/ref.denominator)
                result.update({f'n{power}':run[f'n{power}'] for power in (2,4,6,8)})
                for power in (2,4,6,8):
                    ix=run[f'n{power}'];result[f't{power}']=float(run['seconds'][ix]) if ix<len(run['seconds']) else None
                rows.append(result)
                certs=run['certificates']
                for c in certs:
                    assert 0<=c['ratio']<=1+1e-10,c
                    assert c.get('Q_over_A',c.get('Q'))<0,c
                    assert c.get('K_eff_over_A',c.get('Keff'))>0,c
                    assert c['tau']>=c.get('safe_tau',c.get('minimum'))>0,c
                key=f'{name}_{size}_{method}'
                audits[key]=dict(certificates=certs,log_energy=run['energy'],
                    largest_log_energy_increase=float(np.max(np.diff(run['energy']))) if run['energy'] else None)
                curves.extend(dict(image=name,size=size,method=method,k=k,error=float(er),
                    seconds=float(run['seconds'][k]),t=float(run['t'][k])) for k,er in enumerate(run['errors']))
                np.savez_compressed(HERE/f'{key}.npz',errors=run['errors'],seconds=run['seconds'],t=run['t'],
                    final=run['final'],**{f'frame_{k}':im for k,im in run['frames'].items()})
                print('TEST',name,size,method,'n4/n6/n8',*[run[f'n{q}'] for q in (4,6,8)],
                      'final',run['errors'][-1],flush=True)
                write_csv(HERE/'results.csv',rows);write_csv(HERE/'curves.csv',curves)
                write_json(HERE/'certificates.json',audits)
            np.savez_compressed(HERE/f'{name}_{size}_problem.npz',clean=p.clean,observed=p.noisy,
                reference=p.synthesis(ref.x))
    for method in layers:
        rr=[]
        for size in sizes:
            for name in TEST:
                by={r['method']:r for r in rows if r['image']==name and r['size']==size}
                rr.append(by[method]['n8']/by['original']['n8'])
        comparison.append(dict(method=method,median_iteration_ratio=float(np.median(rr)),
            mean_iteration_ratio=float(np.mean(rr)),wins=sum(x<1 for x in rr),ties=sum(x==1 for x in rr),
            cases=len(rr)))
    write_json(HERE/'summary.json',comparison)
    print('SUMMARY',comparison,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--updates',type=int,default=400)
    parser.add_argument('--phase',choices=['pilot','train','select','test','all'],default='all')
    parser.add_argument('--kind',choices=KINDS)
    parser.add_argument('--sizes',type=int,nargs='+',default=[256,512])
    args=parser.parse_args()
    torch.set_num_threads(1);torch.manual_seed(SEED)
    if args.phase=='pilot':
        ex=Example(Problem(load_image('brick',64),2.2,.01,SEED));rng=np.random.default_rng(SEED)
        with torch.no_grad():
            base=OuterLayer(frozen_config());s=initial(ex.problem,base.config);ops=ImageOperators(ex.problem)
            expected=[]
            for _ in range(12):s,_=base(ops,s);expected.append(s.x)
        for kind in KINDS:
            layer=LearnedLayer(kind)
            with torch.no_grad():states,infos=roll(layer,ex,12)
            parity=max((a-b.x).abs().max().item() for a,b in zip(expected,states[1:]))
            assert parity<1e-9,(kind,parity)
            start=perf_counter();value=loss(layer,ex,rng,1);value.backward()
            norm=sum(float(p.grad.abs().sum()) for p in layer.net.parameters() if p.grad is not None)
            assert norm>0 and math.isfinite(norm),(kind,norm)
            print('PILOT',kind,'parity',parity,'gradient',norm,'seconds',perf_counter()-start,flush=True)
        return
    if args.phase in ('all','train'):
        tr,va=cases();records=[]
        for kind in ([args.kind] if args.kind else KINDS):
            layer,record=fit(kind,tr,va,args.updates);records.append(record)
            write_json(HERE/'training.json',dict(seed=SEED,train_images=TRAIN,validation_images=VALIDATION,
                patches=len(tr),validation_cases=len(va),runs=records,
                hardware='single-thread CPU float64',
                selection='best validation multi-horizon log certified objective gap'))
    if args.phase in ('all','select'):
        if args.phase=='select':_,va=cases()
        layers=load_layers();selection=select(layers,va)
    if args.phase in ('all','test'):
        if args.phase=='test':
            layers=load_layers();selection=json.loads((HERE/'frozen_selection.json').read_text())['selected']
        evaluate(layers,selection,args.sizes)


if __name__=='__main__':main()
