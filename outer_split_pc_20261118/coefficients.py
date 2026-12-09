"""Exact sampled continuous weights and scalar acceptance coefficients."""
from model import coeff,math

def scalar(mu,delta,t,tau):
    la,_,_,_,ba,ca=coeff(t,mu,delta)
    lap,_,_,_,bap,cap=coeff(t+tau,mu,delta)
    th=math.expm1(lap-la)
    chi=math.exp(lap-la)*bap/ba
    om=(1-chi)/2
    D=1+th-om
    lam=th*th/(2*ba*D)
    alpha=th/(2*ba*chi)
    Q=(1+th)*(bap+cap)-(ba+ca)-mu*th/2
    H=ca-ba*om/th
    K=ca+mu/2
    Keff=K+H*H/Q if Q<0 else -math.inf
    valid=Q<0 and Keff>0 and ca>=-mu/4
    fb_bound=ba*chi*alpha*alpha/D**2*(th*th/ba+om*om/Keff) if valid else math.inf
    return dict(theta=th,chi=chi,omega=om,den=D,lam=lam,alpha=alpha,
        ba=ba,ca=ca,Q=Q,H=H,K=K,Keff=Keff,valid=valid,
        fb_bound=fb_bound,logA=la,logAp=lap)
