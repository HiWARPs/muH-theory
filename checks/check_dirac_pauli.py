#!/usr/bin/env python3
"""Limit y -> 1 of the difference of the 2S and 1S hyperfine splittings and of the ln(Zal) in the 1S splitting: a Dirac-Pauli particle (mass 1, anomalous moment k) in the Coulomb and dipole field of a heavy
point source, with dipole Dirac and magnetic form factors (radii r1, rM). Dirac equation solved numerically (Gauss-Legendre collocation in ln r, matching), hyperfine operator in first order.
Written independently of calc/nS_hfs_D21.py."""
import json, math, os, sys
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
s=6; x,w=np.polynomial.legendre.leggauss(s); c=(x+1)/2; b=w/2
# collocation matrix A_ij = int_0^{c_i} l_j
V=np.vander(c,s,increasing=True); I=np.array([[ci**(k+1)/(k+1) for k in range(s)] for ci in c]); A=I@np.linalg.inv(V)
def ser(x): # 1-e^-x(1+x+x^2/2) accurate at small x
    x=np.asarray(x,float); o=np.where(x<0.3, sum((-1)**(j+1)*0+0 for j in range(1)),0.)
    t=np.exp(-x); big=1-t*(1+x+x*x/2)
    # e^-x * sum_{k>=3} x^k/k!
    sm=t*sum(x**k/math.factorial(k) for k in range(3,18)); return np.where(x<1.0,sm,big)
def pot(x): # (1-e^-x(1+x/2))/x
    t=np.exp(-x); big=(1-t*(1+x/2))/x
    sm=t*(0.5+sum(x**(k-1)/math.factorial(k) for k in range(2,18))); return np.where(x<1.0,sm,big)
class Sys:
    def __init__(S,a,k,LE,LM,n,h=0.03):
        S.a,S.k,S.n=a,k,n; t0=math.log(1e-4/LE); t1=math.log(45.*n/a if n==1 else 38.*n/a); N=int((t1-t0)/h)+1; S.h=(t1-t0)/N; S.N=N
        S.t=t0+S.h*(np.arange(N)[:,None]+c[None,:]); r=S.r=np.exp(S.t)
        S.V=-a*LE*pot(LE*r); S.W=-(k/2)*a*ser(LE*r)/r**2; S.f=ser(LM*r); S.fp=LM*np.exp(-LM*r)*(LM*r)**2/2; S.r0=math.exp(t0)
        S.im=int((math.log(1.0*n/a)-t0)/S.h)
    def mats(S,e):
        r=S.r; return np.array([[1-S.W*r,(2+e-S.V)*r],[-(e-S.V)*r,-1+S.W*r]]).transpose(2,3,0,1) # N,s,2,2
    def run(S,e,full=False):
        M=S.mats(e); h=S.h; N=S.N; n2=2*s
        # stage eq: K_i = M_i (y + h sum A_ij K_j)
        big=np.zeros((N,n2,n2)); 
        for i in range(s):
            for j in range(s): big[:,2*i:2*i+2,2*j:2*j+2]=-h*A[i,j]*M[:,i]
        big+=np.eye(n2); rhs=M.reshape(N,n2,2); K=np.linalg.solve(big,rhs) # N,2s,2 : K = R y
        P=np.eye(2)+h*np.einsum('i,nijk->njk',b,K.reshape(N,s,2,2))
        Pinv=np.linalg.inv(P)
        Y=np.zeros((N+1,2)); Y[0]=[S.r0, -(e-S.V[0,0])*S.r0**2/3]; sc=0
        for i in range(S.im): Y[i+1]=P[i]@Y[i]
        yo=Y[S.im].copy(); lam=math.sqrt(-e*(2+e)); Z=np.zeros((N+1,2)); Z[N]=[1e-18,-1e-18*lam/(2+e)]
        for i in range(N-1,S.im-1,-1): Z[i]=Pinv[i]@Z[i+1]
        yi=Z[S.im]; w=(yo[0]*yi[1]-yo[1]*yi[0])/(yo[0]*yi[0])
        if not full: return w
        Z*=yo[0]/yi[0]; Y[S.im:]=Z[S.im:]
        st=Y[:-1,None,:]+h*np.einsum('ij,njkl,nl->nik',A,K.reshape(N,s,2,2),Y[:-1]); return st[...,0],st[...,1]
    def solve(S):
        a,n=S.a,S.n; e0=-a*a/(2*n*n); e1=e0*(1+1e-4*1); f0,f1=S.run(e0),S.run(e1)
        for _ in range(40):
            if f1==f0: break
            e2=e1-f1*(e1-e0)/(f1-f0); e0,f0=e1,f1; e1=e2; f1=S.run(e1)
            if abs(e1-e0)<1e-15*abs(e1): break
        S.e=e1; G,F=S.run(e1,True); r=S.r; q=S.h*b[None,:]*r; f,fp,k=S.f,S.fp,S.k
        nn=(q*(G*G+F*F)).sum(); I1=(q*4/3*G*F*f/r**2).sum(); I2=-(k/2)*2/3*(q*(G*G*fp/r**2+F*F*(fp/r**2-2*f/r**3))).sum(); return n**3*(I1+I2)/nn/(-(1+k)*4*a**3/3)
ln2=math.log(2)
def Dy(y,m): return 5/8+y*((7/4*ln2-73/64)/m-3/32-1.5*ln2+m*(7/4*ln2-145/64))+y*y*((7/64-ln2/4)/m-15/8+2*ln2+m*(337/64-15/4*ln2))
def d21(a,k,rE,rM,h): 
    LE,LM=math.sqrt(12)/rE,math.sqrt(12)/rM; q=[Sys(a,k,LE,LM,n,h).solve() for n in (1,2)]; return (q[1]-q[0])/a**2,q
RES, OK = {}, [True]
def record(name, passed, **info):
    RES[name] = dict(passed=bool(passed), **{k: str(z) for k, z in info.items()}); OK[0] &= bool(passed); print('PASS' if passed else 'FAIL', name, info, flush=True)
if __name__ == '__main__':
    tab = []
    for k in (0., 1.79284734463, -.5, 3.):
        for r1, rM in ((.2, .2), (.4, .2), (.2, .4)):
            pred = Dy(1, 1 + k) + 4/3*(1.5 - ln2)*r1**2 - rM**2/4                     # Eqs. (D21) and (D21fs); the term -3k/2 of r_1^2 is part of the point value
            v = [d21(a, k, r1, rM, .04)[0] for a in (2e-3, 1e-3, 5e-4, 2.5e-4)]; one = [2*v[i+1] - v[i] for i in range(3)]; two = [(4*one[i+1] - one[i])/3 for i in range(2)]; ext = two[1]
            tab.append([1 + k, r1, rM, ext, pred]); record(f'D21_mu_{1+k:.3f}_r1_{r1}_rM_{rM}', abs(ext - pred) < 3e-4, numerical=round(ext, 6), closed=round(pred, 6))
    record('step', abs(d21(1e-3, 1.79284734463, .2, .2, .04)[0] - d21(1e-3, 1.79284734463, .2, .2, .025)[0]) < 1e-5)
    logs = []
    for k in (0., 1.79284734463, -.5, 3.):
        m = 1 + k; r1 = .3; LE = math.sqrt(12)/r1; aa = np.array([4e-3, 2e-3, 1e-3, 5e-4, 2.5e-4, 1.25e-4]); d = np.array([(Sys(a, k, LE, LE, 1, .03).solve() - 1)/a for a in aa])
        B = np.array([aa**0, aa, aa*np.log(aa), aa**2, aa**2*np.log(aa), aa**2*np.log(aa)**2]).T; cf = np.linalg.solve(B, d)[2]; L = 7/(4*m) - 1.5 + 7*m/4 - (1/(4*m) - 2 + 15*m/4); pred = -L + 4/3*r1**2
        logs.append([m, cf, pred]); record(f'log_mu_{m:.3f}', abs(cf - pred) < 5e-3, numerical=cf, closed=pred)
    json.dump(dict(all_passed=OK[0], checks=RES, D21=tab, log=logs, columns='D21: mu_p, r_1, r_M (Compton wavelengths), numerical, closed;  log: mu_p, numerical, closed'), open(ROOT + '/results/check_dirac_pauli.json', 'w'), indent=1); print('ALL PASS' if OK[0] else 'FAILURES'); sys.exit(0 if OK[0] else 1)
