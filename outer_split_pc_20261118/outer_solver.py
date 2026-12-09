"""One outer splitting sweep, scalar time certificate, ODE auxiliary correction.

The implementation is for a quadratic g and weighted l1 h. All operator calls,
failed fast proposals and scalar searches belong to the cost of the method.
"""
from model import Problem,Reference,SR2,load_image,np,math,time,write_json,write_csv,HERE
from coefficients import scalar
from scipy.fft import rfft2,irfft2
from scipy.optimize import minimize_scalar

class CertifiedSplit:
    def __init__(self,p,cfg):
        self.p=p;self.cfg=cfg;self.delta=cfg.get("delta",1.);self.sigma=cfg.get("sigma",.9999)
        assert .8<self.sigma<1
        self.t=max(1/math.sqrt(p.mu),2**(1/self.delta),2*self.delta/(3*math.sqrt(p.mu)))
        self.x=p.x0.copy();self.u=self.x.copy();self.k=0
        self.gamma=cfg.get("gamma",1.2)/math.sqrt(p.mu*p.L)
        self.depth=cfg.get("depth",2);self.memory_count=0;self.memory_index=0
        self.state=np.concatenate([self.x.ravel(),np.zeros(p.N)])
        self.outputs=np.empty((self.depth+1,2*p.N));self.residuals=np.empty_like(self.outputs)
        self.grad_calls=0;self.proxg_calls=0;self.proxh_calls=0;self.eps_calls=0
        self.rejections=0;self.scalar_calls=0;self.details=[]
        self.den_base=1+self.gamma*(p.power+p.ridge)
        self.gamma_b=self.gamma*p.b
        self.rhs_buffer=np.empty(p.shape);self.den_buffer=np.empty_like(self.den_base)
        self.weak=cfg.get("weak",False)
        if self.weak:
            self.spectrum_g=np.maximum(p.power+p.ridge-p.mu,0.)
            self.fft_weight=np.full(p.power.shape[1],2.);self.fft_weight[0]=1.
            if p.shape[1]%2==0:self.fft_weight[-1]=1.
            self.eps_spectral=self.spectrum_g*self.fft_weight[None,:]/(2*p.N)
            self.eps_buffer=np.empty_like(p.power)

    def coefficients(self,tau):
        self.scalar_calls+=1
        return scalar(self.p.mu,self.delta,self.t,tau)

    def safe(self):
        p=self.p;tau=1/math.sqrt(p.L)
        for _ in range(80):
            d=self.coefficients(tau)
            if d["valid"] and d["fb_bound"]*p.L*p.L<=.8**2:return tau,d
            tau*=.5
        raise ArithmeticError("Safe scalar step unresolved")

    def propose(self):
        p=self.p;gamma=self.gamma
        d=self.coefficients(self.cfg.get("prediction_tau",20.)/math.sqrt(p.L))
        y=((1-d["omega"])*self.x+d["theta"]*self.u)/d["den"];lam=d["lam"]
        a=self.state[:p.N].reshape(p.shape);b=self.state[p.N:].reshape(p.shape)
        np.multiply(b,-gamma,out=self.rhs_buffer)
        self.rhs_buffer+=a;self.rhs_buffer+=self.gamma_b
        self.rhs_buffer+=(gamma/lam)*y
        np.add(self.den_base,gamma/lam,out=self.den_buffer)
        sf=rfft2(p.synthesis(self.rhs_buffer),workers=1)/self.den_buffer
        s=p.analysis(irfft2(sf,s=p.shape,workers=1));self.proxg_calls+=1
        z=p.prox(s+gamma*b,gamma);self.proxh_calls+=1
        qh=b+(s-z)/gamma;diff=z-s
        if self.weak:
            w=(a-z)/gamma+(y-s)/lam+p.mu*diff
            fd=rfft2(p.synthesis(diff),workers=1)
            np.absolute(fd,out=self.eps_buffer);np.square(self.eps_buffer,out=self.eps_buffer)
            epsilon=float(np.dot(self.eps_spectral.ravel(),self.eps_buffer.ravel()))
            self.eps_calls+=1
        else:
            w=p.hess(diff)+(a-z)/gamma+(y-s)/lam;self.grad_calls+=1;epsilon=0.
        # A fixed-size Anderson memory: no repeated proximal solve in this step.
        slot=self.memory_index;out=self.outputs[slot]
        out[:p.N]=z.ravel();out[p.N:]=qh.ravel()
        np.subtract(out,self.state,out=self.residuals[slot])
        self.memory_count=min(self.memory_count+1,self.depth+1)
        self.memory_index=(slot+1)%(self.depth+1)
        M=self.outputs[:self.memory_count];R=self.residuals[:self.memory_count]
        extrapolated=None
        if self.depth and self.memory_count>1:
            G=R@R.T
            reg=self.cfg.get("regularization",1e-8)*max(float(np.trace(G))/self.memory_count,1e-30)
            try:
                weights=np.linalg.solve(G+reg*np.eye(self.memory_count),np.ones(self.memory_count))
                weights/=sum(weights)
                if np.linalg.norm(weights)<=10:extrapolated=weights@M
            except np.linalg.LinAlgError:pass
        self.state=out.copy() if extrapolated is None else extrapolated
        return z,w,epsilon,qh

    def clock(self,z,w,epsilon,lower_tau):
        p=self.p;dx=(z-self.x).ravel();vel=(self.u-self.x).ravel();wr=w.ravel()
        vec=(wr,dx,vel);G=np.empty((3,3))
        for i in range(3):
            for j in range(i+1):G[i,j]=G[j,i]=float(np.dot(vec[i],vec[j]))
        def value(logtau,full=False):
            tau=math.exp(logtau)/math.sqrt(p.L);d=self.coefficients(tau)
            if not d["valid"]:return (math.inf,None) if full else 1e20
            th,D,lam=d["theta"],d["den"],d["lam"]
            ec=np.array([1.,1/lam,-th/(D*lam)]);vc=np.array([0.,1+1/th,-1.])
            en=max(0.,float(ec@G@ec));vn=max(0.,float(vc@G@vc))
            lhs=d["ba"]*d["chi"]*d["alpha"]**2*en+(1+th)*epsilon
            rhs=self.sigma**2*(d["ba"]*vn+d["Keff"]*G[1,1])
            ratio=lhs/rhs if rhs>0 else (0. if lhs==0 else math.inf)
            return (ratio,(tau,d)) if full else ratio
        low=math.log(lower_tau*math.sqrt(p.L));high=math.log(self.cfg.get("max_tau",40.))
        grid=np.linspace(low,high,self.cfg.get("clock_grid",17));values=[value(a) for a in grid]
        j=int(np.argmin(values))
        opt=minimize_scalar(value,bounds=(grid[max(0,j-1)],grid[min(len(grid)-1,j+1)]),
                            method="bounded",options={"xatol":1e-4})
        _,best=min((values[j],grid[j]),(opt.fun,opt.x))
        return value(best,True)

    def step(self):
        p=self.p;minimum,sd=self.safe()
        z,w,epsilon,qh=self.propose()
        ratio,pack=self.clock(z,w,epsilon,minimum)
        fallback=bool(ratio>1-1e-8)
        if fallback:
            self.rejections+=1;self.memory_count=0;self.memory_index=0
            tau,d=minimum,sd
            y=((1-d["omega"])*self.x+d["theta"]*self.u)/d["den"]
            gy=p.grad(y);self.grad_calls+=1
            z=p.prox(y-d["lam"]*gy,d["lam"]);self.proxh_calls+=1
            gz=p.grad(z);self.grad_calls+=1
            qh=(y-z)/d["lam"]-gy;w=gz+qh;epsilon=0.
            self.state=np.concatenate([z.ravel(),qh.ravel()])
        else:tau,d=pack
        th=d["theta"];y=((1-d["omega"])*self.x+th*self.u)/d["den"]
        dx=z-self.x;uh=z+dx/th;e=w+(z-y)/d["lam"]
        du=uh-self.u
        lhs=d["ba"]*d["chi"]*d["alpha"]**2*float(np.dot(e.ravel(),e.ravel()))+(1+th)*epsilon
        rhs=self.sigma**2*(d["ba"]*float(np.dot(du.ravel(),du.ravel()))+
            d["Keff"]*float(np.dot(dx.ravel(),dx.ravel())))
        actual=lhs/rhs if rhs>0 else (0. if lhs==0 else math.inf)
        if actual>1+1e-10:raise ArithmeticError((self.k,ratio,actual))
        if self.cfg.get("audit",False):
            self.last_certificate=dict(z=z.copy(),w=w.copy(),epsilon=epsilon,qh=qh.copy(),e=e.copy(),
                uh=uh.copy(),coefficients=d.copy(),tau=tau)
        self.x=z;self.u=uh-d["alpha"]*e;self.t+=tau;self.k+=1
        self.details.append(dict(k=self.k,t=self.t,tau=tau,minimum=minimum,ratio=actual,
            epsilon=epsilon,Q=d["Q"],H=d["H"],Keff=d["Keff"],lam=d["lam"],
            logA=d["logAp"],fallback=fallback,grad=self.grad_calls,proxg=self.proxg_calls,
            proxh=self.proxh_calls,epsilon_calls=self.eps_calls,scalar_calls=self.scalar_calls))
        return self.x

def trajectory(p,ref,cfg,maxsteps=500,target=1e-10):
    begin=time.perf_counter();st=SR2(p) if cfg.get("name")=="SR2" else CertifiedSplit(p,cfg)
    elapsed=time.perf_counter()-begin
    hist=[[0,ref.upper(p,st.x)[0]/ref.denominator,elapsed,0,0,0,0]]
    for k in range(maxsteps):
        begin=time.perf_counter();z=st.step();elapsed+=time.perf_counter()-begin
        gap=ref.upper(p,z)[0]/ref.denominator
        hist.append([k+1,gap,elapsed,st.grad_calls,st.proxg_calls,st.proxh_calls,st.rejections])
        if gap<=target:break
    return st,np.array(hist)

def main():
    rows=[]
    for name in ("brick","text"):
        p=Problem(load_image(name,256),1.8,.01,180001);ref=Reference(p)
        configs=[dict(name="SR2")]
        for weak in (False,True):
          for gamma in (.8,1.,1.2):
            configs.append(dict(delta=1.,gamma=gamma,depth=2,weak=weak,sigma=.9999,prediction_tau=20.))
        for cfg in configs:
            st,h=trajectory(p,ref,cfg,target=1e-8,maxsteps=250)
            row=dict(image=name,**cfg,k=st.k,seconds=h[-1,2],gap=h[-1,1],rejections=st.rejections)
            print(row,flush=True);rows.append(row);write_json(HERE/"validation_optimized.json",rows)
if __name__=="__main__":main()
