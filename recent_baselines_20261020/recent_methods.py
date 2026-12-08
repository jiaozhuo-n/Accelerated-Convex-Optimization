"""Paper recurrences, independent batch rows, float64, explicit oracle costs.

No reporting certificate is used by an algorithm. Euclidean Bregman distances
are evaluated as exact quadratic forms to avoid subtracting close objectives.
"""
import math
import torch

METHODS=['AdProxBB','AC-FGM','NIDAAREM','Free R-WAPG','M-APM','G-APM',
         'GPGM','B-adaPG','ABF']
DEFAULTS={'AdProxBB':{'initial':'known_L'},'AC-FGM':{'alpha':.1},
          'NIDAAREM':{'memory':5},'GPGM':{'alpha':.8}}

def dot(a,b): return (a*b).sum(1,keepdim=True)
def norm2(a): return dot(a,a)
def ratio(a,b): return a/b.clamp_min(1e-300)

class Oracle:
    def __init__(self,p):
        self.p=p; self.x0=p.x0; self.L=float(p.L)
        self.count=torch.zeros((len(p.x0),4),dtype=torch.int64,device=p.x0.device)
    def ids(self): return torch.arange(len(self.x0),device=self.x0.device)
    def grad(self,x,ids):
        self.count[ids,0]+=1
        return self.p.grad(x,ids) if hasattr(self.p,'grad') else self.p.fg(x,ids)[1]
    def fg(self,x,ids):
        self.count[ids,0]+=1
        return self.p.fg(x,ids)
    def prox(self,x,t,ids):
        self.count[ids,1]+=1; return self.p.prox(x,t,ids)
    def h(self,x,ids):
        self.count[ids,3]+=1; return self.p.h(x,ids)
    def obj(self,x,ids):
        self.count[ids,2]+=1; return self.p.f(x,ids)+self.h(x,ids)
    def breg(self,d,ids):
        self.count[ids,2]+=1; return self.p.breg(d,ids)

class State:
    def __init__(self,o):
        self.o=o; self.x=o.x0.clone(); self.output=self.x; self.k=0
    def scalar(self,v): return torch.full_like(self.x[:,:1],float(v))
    def finish(self,x):
        self.x=x; self.output=x; self.k+=1; return x

class AdProxBB(State):
    def __init__(self,o,initial='known_L'):
        super().__init__(o)
        self.step=self.scalar(1/o.L if initial=='known_L' else 1e-10)
        self.theta=self.scalar(1/3); self.delta=self.scalar(0)
        self.Ltilde=1/self.step
    def update(self):
        o=self.o; ii=o.ids(); g=o.grad(self.x,ii)
        if self.k:
            s=self.x-self.old; y=g-self.g; ss=norm2(s); yy=norm2(y); sy=dot(s,y)
            bb1=ratio(ss,sy); bb2=ratio(sy,yy); bar=torch.sqrt(ratio(ss,yy))
            eps=torch.minimum(self.Ltilde/(max(1,self.k)**1.1),self.scalar(1e6))
            growth=torch.sqrt((1+eps)*(1+self.theta))*self.step
            conservative=torch.sqrt(ratio((ratio(self.delta,ss)+1)*self.step,
                                           2*(self.step-bb2)))*bar
            step=torch.where(self.step>bb2,torch.minimum(conservative,bb2),torch.minimum(growth,bb1))
            zerocase=torch.where(yy==0,self.step,torch.minimum(bar/math.sqrt(2),self.step))
            step=torch.where((sy<=0)|(ss==0),zerocase,step)
            step=torch.where(ss==0,self.step,step)
            M=step**2*(ratio(yy,ss)-ratio(sy,ss*self.step))
            self.delta=self.delta-(2*M-1)*ss
            # Exact theory gives delta>=0; only remove roundoff at zero.
            if bool((self.delta < -1e-8*(1+ss)).any()): raise ArithmeticError('AdProxBB delta invariant')
            self.delta=self.delta.clamp_min(0)
            self.theta=step/self.step; self.step=step
            self.Ltilde=torch.maximum(self.Ltilde,1/step)
        new=o.prox(self.x-self.step*g,self.step,ii)
        self.old=self.x.clone(); self.g=g
        return self.finish(new)

class ACFGM(State):
    def __init__(self,o,alpha=.1):
        super().__init__(o); self.alpha=alpha; self.beta=.184
        self.y=self.x.clone(); self.eta=self.scalar(.4/o.L)
        self.Le=self.scalar(o.L); self.tau=self.scalar(1); self.tau_old=self.scalar(0)
    def update(self):
        o=self.o; ii=o.ids()
        if not self.k:
            g=o.grad(self.x,ii)
            new=o.prox(self.x-self.eta*g,self.eta,ii)
            self.g=o.grad(new,ii)
        else:
            if self.k==1:
                self.eta=torch.minimum((1-self.beta)*self.eta,1/(4*self.Le))
            candidate=torch.minimum(4*self.eta/3,(self.tau_old+1)/self.tau*self.eta)
            candidate=torch.minimum(candidate,ratio(self.tau,4*self.Le))
            self.eta=torch.where(self.Le>0,candidate,self.eta)
            self.tau_old=self.tau.clone()
            self.tau=self.tau+2*(1-self.alpha)*self.eta*self.Le/self.tau+self.alpha/2
            z=o.prox(self.y-self.eta*self.g,self.eta,ii)
            self.y=(1-self.beta)*self.y+self.beta*z
            new=(z+self.tau*self.x)/(1+self.tau)
            g=o.grad(new,ii); d=new-self.x
            self.Le=ratio(norm2(g-self.g),2*o.breg(d,ii)); self.g=g
        return self.finish(new)

class APM(State):
    def __init__(self,o,monotone=False,gamma=2/3):
        super().__init__(o); self.y=self.x.clone(); self.t=1.; self.gamma=gamma; self.monotone=monotone
        self.value=o.obj(self.y,o.ids()) if monotone else None
    def update(self):
        o=self.o; ii=o.ids(); tnew=(1+math.sqrt(1+4*self.t**2))/2
        z=o.prox(self.x-o.grad(self.x,ii)/o.L,1/o.L,ii)
        if self.monotone:
            value=o.obj(z,ii); good=value<=self.value
            y=torch.where(good,z,self.y); self.value=torch.where(good,value,self.value)
        else: y=z
        xx=y+(self.t-1)/tnew*(y-self.y)+self.t/tnew*(z-y)+self.t*(self.gamma-1)/tnew*(z-self.x)
        self.y=y; self.x=xx; self.output=y; self.t=tnew; self.k+=1
        return y

class GPGM(State):
    def __init__(self,o,alpha=.8):
        super().__init__(o); self.alpha=alpha; self.hat=self.x.clone(); self.t=0.
    def update(self):
        o=self.o; ii=o.ids(); self.t=(1+math.sqrt(1+4*self.t**2))/2
        theta=1/self.t; step=self.alpha/(o.L*theta)
        md=(1-theta)*self.x+theta*self.hat
        z=o.prox(self.hat-step*o.grad(md,ii),step,ii)
        self.hat=(self.alpha-1)*self.hat+(2-self.alpha)*z
        return self.finish((1-theta)*self.x+theta*z)

class BadaPG(State):
    def __init__(self,o):
        super().__init__(o); self.step=self.scalar(1/o.L); self.rho=self.scalar(1)
    def update(self):
        o=self.o; ii=o.ids(); g=o.grad(self.x,ii)
        if self.k:
            s=self.x-self.old; y=g-self.g; ss=norm2(s)
            ell=ratio(dot(s,y),ss); lam=ratio(norm2(s-self.step*y),ss)
            rh=torch.sqrt(1+self.rho)
            term=(lam-(1-self.step*ell)).clamp_min(0)
            newrho=torch.minimum(rh,ratio(torch.ones_like(rh),2*rh*term))
            newrho=torch.where(ss==0,torch.ones_like(rh),newrho)
            self.step*=newrho; self.rho=newrho
        new=o.prox(self.x-self.step*g,self.step,ii)
        self.old=self.x.clone(); self.g=g
        return self.finish(new)

class FreeRWAPG(State):
    def __init__(self,o):
        super().__init__(o); self.y=self.x.clone(); self.L=self.scalar(o.L)
        self.mu=self.scalar(o.L/2); self.alpha=self.scalar(1)
    def update(self):
        o=self.o; ii=o.ids(); g=o.grad(self.y,ii); pending=ii
        new=torch.empty_like(self.x)
        for _ in range(100):
            if not len(pending): break
            ix=pending; L=self.L[ix]
            z=o.prox(self.y[ix]-g[ix]/L,1/L,ix); d=z-self.y[ix]
            B=o.breg(d,ix); bound=L/2*norm2(d)
            ok=(B<=bound+16*torch.finfo(z.dtype).eps*bound.abs().clamp_min(1e-300))[:,0]
            new[ix[ok]]=z[ok]; pending=ix[~ok]; self.L[pending]*=2
        else: raise RuntimeError('Free R-WAPG backtracking')
        a=self.alpha; q=self.mu/self.L-a*a
        anew=(q+torch.sqrt(q*q+4*a*a))/2
        theta=a*(1-a)/(a*a+anew)
        ynew=new+theta*(new-self.x); d=ynew-self.y; ss=norm2(d)
        estimate=ratio(o.breg(d,ii),ss)+.5*self.mu
        self.mu=torch.where(ss>0,torch.minimum(estimate,self.L/2),self.mu)
        self.alpha=anew; self.y=ynew
        return self.finish(new)

class ABF(State):
    def __init__(self,o):
        super().__init__(o); self.s=1/o.L; self.gamma=self.s; self.t=1.
        self.mu=float(getattr(o.p,'mu',0)); self.y=None
    def update(self):
        o=self.o; ii=o.ids(); yy=self.x-self.s*o.grad(self.x,ii)
        if not self.k:
            # The original common start is y0; its first PG update is paper x0.
            self.z=yy.clone()
            out=o.prox(yy,self.s,ii)
            self.y=yy if self.mu==0 else None
        else:
            if self.mu>0:
                q=math.sqrt(self.mu*self.s); lam=(1-q)/(1+q)
                if self.y is None: self.y=yy.clone()
            else:
                tn=(1+math.sqrt(1+4*self.t*self.t))/2
                lam=(self.t-1)/tn; self.t=tn
            zz=yy+lam*(yy-self.y)+lam*self.s/self.gamma*(self.z-self.x)
            self.gamma=(1+lam)*self.s
            out=o.prox(zz,self.gamma,ii); self.y=yy; self.z=zz
        return self.finish(out)

def damped_coefficients(F,f,delta):
    """Rank-revealing SVD and bisection for the prescribed ridge shrinkage.

    Scaled singular values keep the root solve invariant under rescaling F.
    The Moore-Penrose limit handles rank deficiency and identically zero rows.
    """
    U,s,Vh=torch.linalg.svd(F,full_matrices=False)
    scale=s[:,:1].clamp_min(1e-300); sn=s/scale
    tol=torch.finfo(s.dtype).eps*max(F.shape[1:])
    good=sn>tol; ev=sn*sn
    uf=(U.transpose(1,2)@f.unsqueeze(-1)).squeeze(-1)/scale
    ls=torch.where(good,uf/sn.clamp_min(1e-300),torch.zeros_like(uf))
    target=delta*norm2(ls)
    # ||beta(lambda)|| <= ||F^T f||/lambda gives an upper root bracket.
    rhs=torch.where(good,sn*uf,torch.zeros_like(uf))
    high=torch.sqrt(ratio(norm2(rhs),target)).clamp_min(1.).log()
    low=torch.where(good,ev.clamp_min(1e-300),torch.ones_like(ev)).amin(1,keepdim=True).log()-40
    # Log-space bracketing also resolves roots far below machine epsilon in
    # normalized coordinates, common near a fixed point with dependent history.
    for _ in range(60):
        mid=(low+high)/2; co=rhs/(ev+mid.exp()).clamp_min(1e-300)
        too_large=norm2(co)>target
        low=torch.where(too_large,mid,low); high=torch.where(too_large,high,mid)
    co=rhs/(ev+high.exp()).clamp_min(1e-300)
    co=torch.where(delta>=1,ls,co)
    beta=(Vh.transpose(1,2)@co.unsqueeze(-1)).squeeze(-1)
    condition=torch.where(s[:,-1:]>0,s[:,:1]/s[:,-1:].clamp_min(1e-300),torch.full_like(scale,float('inf')))
    return beta,condition,ratio(norm2(beta),norm2(ls)),norm2(ls)

class NIDAAREM(State):
    def __init__(self,o,memory=5):
        super().__init__(o); self.m=memory; n=len(self.x); dev=self.x.device
        self.y=self.x.clone(); self.t=self.scalar(1)
        self.phase=torch.zeros(n,dtype=torch.int64,device=dev)
        self.cycle=torch.zeros_like(self.phase); self.aa_step=torch.zeros_like(self.phase)
        self.s=self.scalar(0); self.value=o.obj(self.x,o.ids()); self.cycle_value=self.value.clone()
        self.px=self.x.clone(); self.pf=torch.zeros_like(self.x)
        self.X=torch.zeros((n,self.x.shape[1],memory),dtype=self.x.dtype,device=dev)
        self.F=torch.zeros_like(self.X); self.switch=torch.full_like(self.phase,-1)
        self.accepted=torch.zeros_like(self.phase); self.rejected=torch.zeros_like(self.phase)
        self.last_ridge_error=0.
    def update(self):
        o=self.o; ii=o.ids(); out=self.x.clone(); val=self.value.clone()
        ni=ii[self.phase==0]
        if len(ni):
            z=o.prox(self.y[ni]-o.grad(self.y[ni],ni)/o.L,1/o.L,ni)
            v=o.obj(z,ni); switch=((v>self.value[ni])[:,0]) | (self.k+1>=2000)
            out[ni]=z; val[ni]=v
            tn=(1+torch.sqrt(1+4*self.t[ni]**2))/2
            self.y[ni]=z+(self.t[ni]-1)/tn*(z-self.x[ni]); self.t[ni]=tn
            self.phase[ni[switch]]=1; self.switch[ni[switch]]=self.k+1
        ai=ii[(self.phase>0)&(self.switch!=self.k+1)]
        if len(ai):
            f=o.prox(self.x[ai]-o.grad(self.x[ai],ai)/o.L,1/o.L,ai)-self.x[ai]
            init=self.phase[ai]==1; rows=ai[init]
            if len(rows):
                out[rows]=self.x[rows]+f[init]; val[rows]=o.obj(out[rows],rows)
                self.px[rows]=self.x[rows]; self.pf[rows]=f[init]
                self.phase[rows]=2; self.cycle_value[rows]=val[rows]
            oldcycle=self.cycle[ai].clone()
            for width in range(1,self.m+1):
                mask=(~init)&(oldcycle==width-1); rows=ai[mask]
                if not len(rows): continue
                ff=f[mask]
                self.X[rows,:,width-1]=self.x[rows]-self.px[rows]
                self.F[rows,:,width-1]=ff-self.pf[rows]
                F=self.F[rows,:,:width]; X=self.X[rows,:,:width]
                # Algorithm 3 condition-number safeguard is absent in the older R code.
                singular=torch.linalg.svdvals(F)
                condition=ratio(singular[:,:1],singular[:,-1:])
                self.s[rows]=torch.where(condition>1e8,(self.s[rows]-1).clamp_min(-50),self.s[rows])
                delta=torch.sigmoid((self.s[rows]-25)*math.log(1.2))
                beta,_,achieved,lsnorm=damped_coefficients(F,ff,delta)
                valid=lsnorm>1e-24
                if bool(valid.any()):
                    self.last_ridge_error=max(self.last_ridge_error,float((achieved[valid]-delta[valid]).abs().max()))
                proposal=self.x[rows]+ff-((X+F)@beta.unsqueeze(-1)).squeeze(-1)
                vp=o.obj(proposal,rows)
                eps=((self.aa_step[rows]//self.m)%2==0).to(self.x.dtype)[:,None]
                good=(vp<=self.value[rows]+eps)&torch.isfinite(vp)
                out[rows]=torch.where(good,proposal,self.x[rows]+ff)
                val[rows]=vp
                badrows=rows[~good[:,0]]
                if len(badrows): val[badrows]=o.obj(out[badrows],badrows)
                self.accepted[rows]+=good[:,0]; self.rejected[rows]+=(~good[:,0])
                self.s[rows]+=good.to(self.x.dtype)
                self.px[rows]=self.x[rows]; self.pf[rows]=ff
                self.aa_step[rows]+=1; self.cycle[rows]=width%self.m
                if width==self.m:
                    self.s[rows]=torch.where(val[rows]>self.cycle_value[rows],(self.s[rows]-self.m).clamp_min(-50),self.s[rows])
                    self.cycle_value[rows]=val[rows]
        self.value=val
        return self.finish(out)

def create(name,o,config=None):
    cfg=(config or {}).get(name,DEFAULTS.get(name,{}))
    if name=='AdProxBB': return AdProxBB(o,**cfg)
    if name=='AC-FGM': return ACFGM(o,**cfg)
    if name=='NIDAAREM': return NIDAAREM(o,**cfg)
    if name=='Free R-WAPG': return FreeRWAPG(o)
    if name in ['M-APM','G-APM']: return APM(o,monotone=name=='M-APM')
    if name=='GPGM': return GPGM(o,**cfg)
    if name=='B-adaPG': return BadaPG(o)
    if name=='ABF': return ABF(o)
    raise KeyError(name)
