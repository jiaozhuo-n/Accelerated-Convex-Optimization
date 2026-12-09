"""Shared strongly convex image model and unmodified original SR2 baseline."""
import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
from pathlib import Path
import sys,math,time,json,csv
HERE=Path(__file__).resolve().parent
for _local in (HERE.parent.parent/"work"/"pythonlibs",HERE/"pythonlibs"):
    if _local.is_dir():sys.path.insert(0,str(_local))
import numpy as np
from scipy.fft import rfft2,irfft2


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def coeff(t, mu, delta):
    m = math.sqrt(mu)
    omega = m / math.tanh(m*t)
    r = 2*omega + delta/(3*t)
    dr = 2*(mu-omega*omega)-delta/(3*t*t)
    c = -2*mu+delta*omega/(3*t)+delta*(delta+3)/(9*t*t)
    beta = t**delta
    gamma = r-3*omega-dr/r
    b = r*r/(4*beta)  # B/W
    cbar = c/(4*beta)  # C/W
    logW = delta*math.log(t)/3+2*(m*t+math.log1p(-math.exp(-2*m*t))-math.log(2))
    return logW, beta, r, gamma, b, cbar


class Problem:
    def __init__(self,clean,sigma_blur,noise_std,seed,ridge=.003,reg=.0035):
        import pywt
        self.clean=clean
        self.shape=clean.shape
        self.ridge=ridge
        self.reg=reg
        coords=[np.minimum(np.arange(n),n-np.arange(n)) for n in self.shape]
        psf=np.exp(-(coords[0][:,None]**2+coords[1][None,:]**2)/(2*sigma_blur**2))
        psf/=psf.sum()
        self.transfer=rfft2(psf,workers=1)
        self.power=np.abs(self.transfer)**2
        self.noisy=self.blur(clean)+np.random.default_rng(seed).normal(0,noise_std,self.shape)
        empty,self.slices=pywt.coeffs_to_array(
            pywt.wavedec2(np.zeros(self.shape),"db2",mode="periodization",level=3))
        assert empty.shape==self.shape
        self.mask=np.ones(self.shape)
        self.mask[self.slices[0]]=0
        self.penalty=reg*self.mask
        self.x0=self.analysis(self.noisy)
        self.b=self.analysis(self.blur(self.noisy,adjoint=True))
        self.L=float(self.power.max()+ridge)
        self.mu=float(self.power.min()+ridge)
        self.N=clean.size

    def analysis(self,im):
        import pywt
        return pywt.coeffs_to_array(pywt.wavedec2(
            im,"db2",mode="periodization",level=3))[0]

    def synthesis(self,a):
        import pywt
        return pywt.waverec2(pywt.array_to_coeffs(
            a,self.slices,output_format="wavedec2"),"db2",mode="periodization")

    def blur(self,im,adjoint=False):
        multiplier=np.conj(self.transfer) if adjoint else self.transfer
        return irfft2(multiplier*rfft2(im,workers=1),s=self.shape,workers=1)

    def hess(self,a):
        return self.analysis(irfft2(self.power*rfft2(
            self.synthesis(a),workers=1),s=self.shape,workers=1))+self.ridge*a

    def inverse(self,a):
        return self.analysis(irfft2(rfft2(self.synthesis(a),workers=1)/
                                  (self.power+self.ridge),s=self.shape,workers=1))

    def grad(self,a):
        return self.hess(a)-self.b

    def prox(self,a,eta):
        return np.sign(a)*np.maximum(np.abs(a)-eta*self.penalty,0.)

    def objective(self,a):
        residual=self.blur(self.synthesis(a))-self.noisy
        return float(.5*np.sum(residual**2)+.5*self.ridge*np.sum(a*a)+
                     np.sum(self.penalty*np.abs(a)))

    def certificate(self,a):
        grad=self.grad(a)
        dual=-np.clip(grad,-self.penalty,self.penalty)
        residual=grad+dual
        gap=.5*np.sum(residual*self.inverse(residual))
        gap+=np.sum(np.abs(a)*(self.penalty-np.sign(a)*dual))
        return float(gap),dual

    def quality(self,im):
        from skimage.metrics import structural_similarity
        mse=float(np.mean((im-self.clean)**2))
        return -10*math.log10(max(mse,1e-300)),float(
            structural_similarity(im,self.clean,data_range=1.))


class Reference:
    def __init__(self,p):
        a=p.x0.copy()
        previous=a.copy()
        mom=(math.sqrt(p.L)-math.sqrt(p.mu))/(math.sqrt(p.L)+math.sqrt(p.mu))
        initial=p.certificate(a)[0]
        target=initial*1e-12
        for k in range(1,12001):
            z=a+mom*(a-previous)
            anew=p.prox(z-p.grad(z)/p.L,1/p.L)
            previous,a=a,anew
            if k%25==0:
                gap,dual=p.certificate(a)
                if gap<=target:
                    break
        else:
            raise ArithmeticError("Reference solver did not reach certificate tolerance.")
        self.x=a
        self.cert=gap
        self.dual=dual
        self.center=p.inverse(p.b-dual)
        self.center_image=p.synthesis(self.center)
        self.initial=self.upper(p,p.x0)[0]
        self.denominator=self.initial-gap
        self.iterations=k
        assert gap/self.denominator < 1e-10

    def upper(self,p,a,return_image=True):
        im=p.synthesis(a)
        da=a-self.center
        residual=p.blur(im-self.center_image)
        gap=.5*np.sum(residual**2)+.5*p.ridge*np.sum(da*da)
        gap+=np.sum(np.abs(a)*(p.penalty-np.sign(a)*self.dual))
        return float(max(gap,0.)), im


def load_image(name,size):
    from skimage import data,color,transform,img_as_float
    im=img_as_float(getattr(data,name)())
    if im.ndim==3:
        im=color.rgb2gray(im)
    return transform.resize(im,(size,size),anti_aliasing=True,preserve_range=True)


class SR2:
    def __init__(self,p,cfg=None):
        self.p=p;self.x=p.x0.copy();self.u=self.x.copy();self.A=0.;self.k=0
        self.grad_calls=0;self.proxg_calls=0;self.proxh_calls=0
        self.rejections=0;self.aa_attempts=0;self.details=[]
    def step(self):
        p=self.p;A=self.A
        Ap=(p.L*A+1+math.sqrt(p.mu*(2*p.L-p.mu)*A*A+2*p.L*A+1))/(p.L-p.mu)
        d=Ap-A;theta=d/Ap;tau=d/(2*(1+p.mu*A))
        B=Ap/d+p.mu*Ap/(2*(1+p.mu*A));eta=tau/B
        z=self.x+theta*(self.u-self.x)
        xn=p.prox(self.x+(1+tau*p.mu*theta)/B*(self.u-self.x)-eta*p.grad(z),eta)
        self.u=xn+A/d*(xn-self.x);self.x=xn;self.A=Ap;self.k+=1
        self.grad_calls+=1;self.proxh_calls+=1
        return self.x
