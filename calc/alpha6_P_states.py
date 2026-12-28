# Direct l = 1 calculation of the (Z alpha)^6 spin-dependent operators, contact terms included. Same as checks/P_levels/alpha6.py;
# used by calc/muH_P_levels.py, which tests it.
"""Spin-dependent (Z alpha)^6 of the 2P levels of two Dirac-Pauli particles, any masses m1,m2 and moments k1,k2.
Own derivation: FW Hamiltonian of each particle + Coulomb-gauge photon exchange (instantaneous, seagulls, retardation).
H6 is written with vertices polynomial in p',p; every p is moved onto the wave function, so contact terms need no care.
Orbital integrals are exact fractions. Units mu*alpha=1 inside; E6 = alpha^6 * (mass factors).
Particle 1 has momentum p, particle 2 has -p, V=-alpha/r."""
from fractions import Fraction as Fr
from functools import lru_cache
from itertools import product
from math import factorial
import numpy as np, sympy as sp

# ---------- functions: {(i,j,k,n): c} = c x^i y^j z^k r^n (times e^{-r/2} for wave functions)
def add(a,b,c=1):
    o=dict(a)
    for k,v in b.items():
        o[k]=o.get(k,0)+c*v
        if o[k]==0: del o[k]
    return o
def mul(a,b):
    o={}
    for (i,j,k,n),u in a.items():
        for (I,J,K,N),v in b.items():
            t=(i+I,j+J,k+K,n+N); o[t]=o.get(t,0)+u*v
    return {k:v for k,v in o.items() if v!=0}
def diff(a,x,g=Fr(0)):            # derivative; g=1/2 for wave functions
    o={}
    for m,u in a.items():
        def put(dx,dn,c):
            if c==0: return
            t=list(m); t[x]+=dx; t[3]+=dn; t=tuple(t); o[t]=o.get(t,0)+c
        put(-1,0,u*m[x]); put(1,-2,u*m[3]); put(1,-1,-g*u)
    return {k:v for k,v in o.items() if v!=0}
def dfac(n): return 1 if n<=0 else n*dfac(n-2)
def integ(a):                      # (1/4pi) int d^3r a e^{-r}
    rad={}
    for (i,j,k,n),u in a.items():
        if i%2 or j%2 or k%2: continue
        s=i+j+k+n+2
        rad[s]=rad.get(s,0)+u*Fr(dfac(i-1)*dfac(j-1)*dfac(k-1),dfac(i+j+k+1))
    tot=Fr(0)
    for s,c in rad.items():
        if c==0: continue
        if s<0: raise ValueError(f"divergent r^{s} coefficient {c}")
        tot+=c*factorial(s)/(2*GAM)**(s+1)
    return tot
X=[{tuple(int(q==x) for q in range(3))+(0,):Fr(1)} for x in range(3)]
rp=lambda n:{(0,0,0,n):Fr(1)}
sc=lambda c,a:{k:v*c for k,v in a.items()}
D3=range(3); dl=lambda i,j:int(i==j)
eps=lambda i,j,k:(i-j)*(j-k)*(k-i)//2
import os
LL_=int(os.environ.get('LSTATE','1')); NN_=LL_+1; GAM=Fr(1,NN_)     # nodeless states n=l+1; LSTATE=2 tests the l=2 case
if LL_==1: BAS=X; NRM=[1.,1.,1.]
else:
    xx=[mul(X[i],X[i]) for i in D3]
    BAS=[mul(X[0],X[1]),mul(X[1],X[2]),mul(X[2],X[0]),sc(Fr(1,2),add(xx[0],xx[1],-1)),sc(Fr(1,2),add(add(sc(Fr(2),xx[2]),xx[0],-1),xx[1],-1))]
    NRM=[1.,1.,1.,1.,3**-.5]
DB=range(len(BAS))
@lru_cache(None)
def dpsi(a,idx):                   # derivative of basis function times e^{-r/n}
    if not idx: return BAS[a]
    return diff(dpsi(a,idx[:-1]),idx[-1],GAM)

N0=float(integ(mul(BAS[0],BAS[0])))
KER={}
def ker(name,f): KER[name]=f; return name
ker('C',rp(-1))                                     # 4pi/k^2
for i,j in product(D3,D3):
    ker(('D',i,j),add(sc(Fr(dl(i,j),2),rp(-1)),sc(Fr(1,2),mul(mul(X[i],X[j]),rp(-3)))))    # 4pi(d-kk/k2)/k2
    ker(('K',i,j),add(sc(Fr(-3*dl(i,j),8),rp(1)),sc(Fr(1,8),mul(mul(X[i],X[j]),rp(-1))))) # 4pi(d-kk/k2)/k4
for i,j,l in product(D3,D3,D3):
    ker(('dK',i,j,l),diff(KER[('K',i,j)],l))
for i,j,l,m in product(D3,D3,D3,D3):
    ker(('ddK',i,j,l,m),diff(KER[('dK',i,j,l)],m))

@lru_cache(None)
def orb(left,k,right):             # <psi_a| p^left Ker p^right |psi_b>, normalised
    M=np.zeros((len(BAS),)*2,complex)
    for a,b in product(DB,DB):
        M[a,b]=float(integ(mul(mul(dpsi(a,left),KER[k]),dpsi(b,right))))*NRM[a]*NRM[b]/N0
    return M*(1j)**len(left)*(-1j)**len(right)

# ---------- spin
s=[np.array([[0,1],[1,0]],complex),np.array([[0,-1j],[1j,0]]),np.array([[1,0],[0,-1]],complex)]
I2=np.eye(2); I4=np.eye(4)
S1=[np.kron(x,I2) for x in s]; S2=[np.kron(I2,x) for x in s]
DIM=4*len(BAS)
# polynomials in p',p with 4x4 spin coefficient: {(left,right):matrix}
class P:
    def __init__(s,d=None): s.d=d or {}
    def __add__(a,b):
        o=dict(a.d)
        for k,v in b.d.items(): o[k]=o[k]+v if k in o else v
        return P(o)
    def __mul__(a,b):
        if not isinstance(b,P): return P({k:v*b for k,v in a.d.items()})
        o={}
        for (l,r),u in a.d.items():
            for (L,R),v in b.d.items():
                t=(tuple(sorted(l+L)),tuple(sorted(r+R))); w=u@v
                o[t]=o[t]+w if t in o else w
        return P(o)
    __rmul__=lambda a,c:a*c
    def __sub__(a,b): return a+b*(-1)
pl=[P({((i,),()):I4}) for i in D3]; pr=[P({((),(i,)):I4}) for i in D3]
one=P({((),()):I4}); mat=lambda m:P({((),()):m})
def psum(it):
    o=P()
    for t in it: o=o+t
    return o
def cross(a,b): return [psum(eps(i,j,k)*(a[j]*b[k]) for j,k in product(D3,D3) if eps(i,j,k)) for i in D3]
def dot(a,b): return psum(a[i]*b[i] for i in D3)
def evalop(poly,k):
    H=np.zeros((DIM,DIM),complex)
    for (l,r),m in poly.d.items():
        if np.abs(m).max()<1e-14: continue
        H+=np.kron(orb(l,k,r),m)
    return H
def localop(kern,left=(),right=()):
    nm=('tmp',tuple(sorted(kern.items()))); KER[nm]=kern
    return orb(left,nm,right)

Lm=[sum(eps(i,j,k)*localop(X[j],(),(k,)) for j,k in product(D3,D3) if eps(i,j,k)) for i in D3]
k_=[pl[i]-pr[i] for i in D3]; Q=[pl[i]+pr[i] for i in D3]
ksq=dot(k_,k_); pl2=dot(pl,pl); pr2=dot(pr,pr); pxp=cross(pl,pr)
LS=lambda S:sum(np.kron(Lm[i],S[i]) for i in D3)

def H6(m1,m2,k1,k2,parts=False):
    """first-order operators; masses in units with mu=1; returns 12x12 in units alpha^6 mu"""
    out={}
    sig=[S1,S2]; m=[m1,m2]; kp=[k1,k2]; sg=[1,-1]
    S=[[mat(x) for x in S1],[mat(x) for x in S2]]
    g=[1+k1,1+k2]; c=[1+2*k1,1+2*k2]
    # C1a: 1/m^4 Coulomb spin-orbit  -(3/32+k/8)/m^4 {p^2, sig.(grad V x p)};  grad V = i k V, V=-4pi/k^2
    H=0
    for a in (0,1):
        H=H+evalop((-(3/32+kp[a]/8)/m[a]**4)*(-1)*1j*((pl2+pr2)*dot(S[a],pxp)),'C')
    out['C 1/m4']=H
    # C1b: product of the 1/m^2 charge densities; k x p = p' x p
    A=[dot(S[a],pxp) for a in (0,1)]
    f=c[0]*c[1]/(64*m1**2*m2**2)*(-1)
    out['C SOxSO']=evalop(f*(-4)*(A[0]*A[1])+f*(-2j)*(ksq*(A[0]+A[1])),'C')
    # currents (particle a: momenta sg*p, absorbs sg*k)
    jo=[[sg[a]*Q[i]*(1/(2*m[a])) for i in D3] for a in (0,1)]
    Sxk=[cross(S[a],k_) for a in (0,1)]
    js=[[1j*g[a]*sg[a]/(2*m[a])*Sxk[a][i] for i in D3] for a in (0,1)]
    j3o=[]; j3s=[]
    for a in (0,1):
        j3o.append([(-1/(8*m[a]**3))*sg[a]*((pl2+pr2)*Q[i])+(-kp[a]/(16*m[a]**3))*sg[a]*(ksq*Q[i]) for i in D3])
        j3s.append([(-1/(8*m[a]**3))*sg[a]*1j*((pl2+pr2)*Sxk[a][i])
             +(-kp[a]/(16*m[a]**3))*sg[a]*((-2j)*(pxp[i]*dot(S[a],Q))+1j*(ksq*Sxk[a][i])) for i in D3])
    H=0
    for i,j in product(D3,D3):
        poly=js[0][i]*(j3o[1][j]+j3s[1][j])+jo[0][i]*j3s[1][j]+(j3o[0][i]+j3s[0][i])*js[1][j]+j3s[0][i]*jo[1][j]
        H=H+evalop(poly,('D',i,j))
    out['T j3 j1']=H
    # T1': transverse electric field in the spin-orbit vertex, kinetic part
    H=0
    for a in (0,1):
        b=1-a
        QS=cross(Q,S[a])
        w=[(-c[a]/(8*m[a]**2))*sg[a]*QS[i] for i in D3]
        for i,j in product(D3,D3):
            poly=1j/(2*m[b])*((pl2-pr2)*(w[i]*(jo[b][j]+js[b][j])))
            H=H+evalop(poly,('D',i,j))
    out['T E_T kin']=H
    r4=localop(rp(-4)); LS1,LS2=LS(S1),LS(S2); LSa=[LS1,LS2]
    r4L=lambda M:np.kron(r4,I4)@M        # r^-4 is diagonal in the P manifold
    # T1' with [V,p_b]: -(c_a/(4 m_a^2 m_b)) r^-4 sig_a.L
    out['T E_T V']=sum(-c[a]/(4*m[a]**2*m[1-a])*r4L(LSa[a]) for a in (0,1))
    # T2: seagull e^2 c/(4m^2) sig.(E x A)
    H=0
    for a in (0,1):
        b=1-a
        # (c_a/4m_a^2) eps_{xyi} sig_a^x d_y V_a A_i ; V=-1/r -> grad_a V = sg r/r^3 ; e A_i = -D_ij j_b^j as operator with sign from -e1e2/4pi=+1:
        # H = +(c_a/4m_a^2) eps_{xyi} sig^x (grad_a V)_y (1/2){.,D_ij j_b^j}
        for x,y,i in product(D3,D3,D3):
            if not eps(x,y,i): continue
            pref=c[a]/(4*m[a]**2)*eps(x,y,i)*sg[a]
            gV=mul(X[y],rp(-3))
            for j in D3:       # orbital current j_b = sg_b p/m_b, symmetrised
                kf=mul(gV,KER[('D',i,j)])
                O=(localop(kf,(j,),())+localop(kf,(),(j,)))/2
                H=H+pref*sg[b]/m[b]*np.kron(O,sig[a][x])
            # spin current: A_i part = D_ij j_b^j = -(sg_b... ) computed from eps_{jcl} sg_b i k_l -> d_l
            for q,l in product(D3,D3):
                for j in D3:
                    if not eps(j,q,l): continue
                    kf=mul(gV,diff(KER[('D',i,j)],l))
                    H=H+pref*g[b]*sg[b]/(2*m[b])*eps(j,q,l)*np.kron(localop(kf),sig[a][x]@sig[b][q])
    out['T seagull SO']=H
    # T3: e^2A^2/2m : (1/2m_a){A_o,A_s}
    out['T A^2/2m']=sum(-g[b]/(4*m[1-b]*m[b]**2)*r4L(LSa[b]) for b in (0,1))
    # R kinetic-kinetic: -K_ij (p'^2-p^2)^2/(4 m1 m2) j1 j2 ; spin currents carry d on K
    H=0; dk=(pl2-pr2)*(pl2-pr2)*(-1/(4*m1*m2))
    for i,j,x,l in product(D3,D3,D3,D3):
        if eps(i,x,l):
            H=H+evalop(dk*(g[0]/(2*m1)*eps(i,x,l))*S[0][x]*jo[1][j],('dK',i,j,l))
        if eps(j,x,l):
            H=H+evalop(dk*(-g[1]/(2*m2)*eps(j,x,l))*S[1][x]*jo[0][i],('dK',i,j,l))
    for i,j,x,l,y,n in product(D3,repeat=6):
        e=eps(i,x,l)*eps(j,y,n)
        if e: H=H+evalop(dk*(-g[0]*g[1]/(4*m1*m2)*e)*S[0][x]*S[1][y],('ddK',i,j,l,n))
    out['R kin kin']=H
    # R kinetic-V: (i/2) g_a/(4 m_a^2 m_b) eps_{ixl} sig_a^x {[p^2, d_l K_ij], d_j V},  d_jV=r_j/r^3
    H=0
    for a in (0,1):
        for i,x,l,j in product(D3,repeat=4):
            if not eps(i,x,l): continue
            # j_a^i with i free contracts K_ij with d_jV of the other: here gradient index j, current index i
            F=KER[('dK',i,j,l)]; G=mul(X[j],rp(-3)); FG=mul(F,G)
            # {[p2,F],G} = p2 FG - F p2 G + G p2 F - FG p2 ; F p2 G = F G p2 + F(-lapG) -2i F gradG.p ...
            # use: [p2,F]G+G[p2,F] with [p2,F]=-(lap F)-2i gradF.p  (ordering kept)
            # = -2 lapF G - 2i(gradF.p G + G gradF.p) = -2 lapF G -4i G gradF.p -2 gradF.gradG
            lapF={}; gg={}
            for q in D3:
                dF=diff(F,q); lapF=add(lapF,diff(dF,q)); gg=add(gg,mul(dF,diff(G,q)))
            O=localop(add(sc(Fr(-2),mul(lapF,G)),sc(Fr(-2),gg)))
            for q in D3: O=O-4j*localop(mul(G,diff(F,q)),(),(q,))
            H=H+0.5j*g[a]/(4*m[a]**2*m[1-a])*eps(i,x,l)*np.kron(O,sig[a][x])
    out['R kin V']=H
    tot=sum(out.values())
    return (tot,out) if parts else tot

# ---------- second order in the (Z alpha)^4 Hamiltonian
def radial():
    """<A|G'|B> for intermediate l', A,B={power:coef} acting on R=r^l e^{-r/n} (exact, sympy). (H0-E) r^k e^{-g r} =
    { -[k(k+1)-l'(l'+1)]/2 r^(k-2) + [g(k+1)-1] r^(k-1) } e^{-g r}"""
    g=sp.Rational(1,NN_); l=LL_
    I=lambda n:sp.gamma(n+1)/(2*g)**(n+1)
    J=lambda n:I(n)*(sp.digamma(n+1)-sp.log(2*g))          # int r^n log r e^{-2 g r}
    nor=I(2*l+2)
    def solve(src,lp):
        src={n:sp.nsimplify(c) for n,c in src.items()}
        if lp==l:
            av=sum(c*I(n+l+2) for n,c in src.items())/nor
            src[l]=src.get(l,0)-av
        ks=range(0,l+4); a=sp.symbols('a0:%d'%len(ks)); b=sp.symbols('b'); res={}
        def ad(n,lg,c): res[(n,lg)]=res.get((n,lg),0)+c
        for k in ks:
            ad(k-2,0,-a[k]*sp.Rational(k*(k+1)-lp*(lp+1),2)); ad(k-1,0,a[k]*(g*(k+1)-1))
        if lp==l: ad(l-2,0,-b*sp.Rational(2*l+1,2)); ad(l-1,0,b*g)
        for n,c in src.items(): ad(n,0,c)
        so=sp.solve([v for v in res.values() if v!=0],list(a)+[b],dict=True)[0]
        sol=[sp.sympify(so.get(x,x)) for x in a]; bb=so.get(b,sp.Integer(0) if lp!=l else b)
        if lp==l:
            o=sum(sol[k]*I(k+l+2) for k in ks)+bb*J(2*l+2)
            s1=sp.solve(o,a[l])[0]; sol=[x.subs(a[l],s1) for x in sol]
        if lp==0: sol=[x.subs(a[2],0) for x in sol]     # 3S admixture is free: <3S|r^-3|3D>=0
        assert all(not x.has(*a) for x in sol),sol
        return sol,bb
    def me(A,B,lp):
        sol,bb=solve(B,lp)
        v=sum(c*(sum(sol[k]*I(n+k+2) for k in range(len(sol)))+(bb*J(n+l+2) if bb!=0 else 0)) for n,c in A.items())/nor
        return sp.nsimplify(sp.simplify(sp.expand_func(v)))
    return me
me=radial()
# sources (operator acting on r e^{-r/2}); r^-3 -> r^-2
def on_psi(op):   # op: function dict -> function dict, returns radial powers for x-component
    f=op(BAS[0]); o={}          # x g(r), or xy g(r): evaluate along x=y (z=0) resp. the x axis
    for (i,j,k,n),c in f.items():
        if LL_==1 and j==0 and k==0: o[i+n]=o.get(i+n,0)+c
        if LL_==2 and k==0: o[i+j+n]=o.get(i+j+n,0)+c*Fr(2,2**((i+j)//2))
    return {k:sp.Rational(v.numerator,v.denominator) for k,v in o.items() if v!=0}
g_=GAM
def lap(f):
    o={}
    for q in D3: o=add(o,diff(diff(f,q,g_),q,g_))
    return o
p4=on_psi(lambda f:lap(lap(f)))
def oo(f):   # p_i (d_ij+n_i n_j)/r p_j = - d_i[(..)/r d_j f]
    o={}
    for i in D3:
        for j in D3:
            kf=add(sc(Fr(dl(i,j)),rp(-1)),mul(mul(X[i],X[j]),rp(-3)))
            o=add(o,diff(mul(kf,diff(f,j,g_)),i,g_),-1)
    return o
ooR=on_psi(oo)
r3={LL_-3:sp.Integer(1)}
G_33=me(r3,r3,LL_); G_33F=me(r3,r3,LL_+2); G_33S=me(r3,r3,0) if LL_==2 else 0; G_p3=me(p4,r3,LL_); G_o3=me(ooR,r3,LL_)
r3av=float(2/sp.Integer(LL_*(LL_+1)*(2*LL_+1)*NN_**3))
L12=sum(np.kron(np.eye(len(BAS)),S1[i]@S2[i]) for i in D3)
ANG={}
def ang(i,j): return localop(mul(mul(X[i],X[j]),rp(-2)))
S12=sum(np.kron(3*ang(i,j),S1[i]@S2[j]) for i,j in product(D3,D3))-L12
# tensor coupling of l=2 to l'=0
if LL_==2:
    v0=lambda i,j:np.array([float(integ(mul(BAS[a],mul(mul(X[i],X[j]),rp(-4)))))*NRM[a] for a in DB])
    ang0=float(integ(rp(0))); angb=float(integ(mul(mul(BAS[0],BAS[0]),rp(-4))))
    N_S=sum(np.kron(3*v0(i,j)[None,:]/np.sqrt(ang0*angb),S1[i]@S2[j]) for i,j in product(D3,D3))
    NSS=N_S.conj().T@N_S
else: NSS=np.zeros((DIM,DIM))

def H4(m1,m2,k1,k2,full=False):
    g1,g2,c1,c2=1+k1,1+k2,1+2*k1,1+2*k2
    so1=(c1/(4*m1**2)+g1/(2*m1*m2)); so2=(c2/(4*m2**2)+g2/(2*m1*m2)); t=g1*g2/(4*m1*m2)
    M=so1*LS(S1)+so2*LS(S2)+t*S12        # coefficient of r^-3
    return (M,t) if full else M*r3av
def second(m1,m2,k1,k2):
    M,t=H4(m1,m2,k1,k2,True)
    cross=2*(-(1/m1**3+1/m2**3)/8*float(G_p3)-1/(2*m1*m2)*float(G_o3))*M
    F=t*t*(6*np.eye(DIM)+2*L12-2*S12-S12@S12-NSS)
    return cross+float(G_33)*M@M+float(G_33F)*F+float(G_33S)*t*t*NSS

# ---------- projections
O1=LS(S1)/2; O2=LS(S2)/2; Oss=L12/4
Jz=[np.kron(Lm[i],I4)+np.kron(np.eye(len(BAS)),S1[i]/2) for i in D3]; Fv=[Jz[i]+np.kron(np.eye(len(BAS)),S2[i]/2) for i in D3]
J2=sum(x@x for x in Jz); F2=sum(x@x for x in Fv)
def proj(A,vals,v):
    out=np.eye(DIM,dtype=complex)
    for w in vals:
        if w!=v: out=out@(A-w*np.eye(DIM))/(v-w)
    return out
PJ={j:proj(J2,[.75,3.75],j*(j+1)) for j in (.5,1.5)}; PF={F:proj(F2,[0,2,6],F*(F+1)) for F in (0,1,2)}
def levels(H):
    """diagonal elements E(j,F) and |off-diagonal|, trace-FS, hfs"""
    e={(j,F):(np.trace(PJ[j]@PF[F]@H)/(2*F+1)).real for j,F in((.5,0),(.5,1),(1.5,1),(1.5,2))}
    fs=(3*e[1.5,1]+5*e[1.5,2])/8-(e[.5,0]+3*e[.5,1])/4
    assert abs(np.trace(PJ[.5]@H).real/4-(e[.5,0]+3*e[.5,1])/4)<1e-9*(1+abs(H).max())
    return dict(FS=fs,h1=e[.5,1]-e[.5,0],h3=e[1.5,2]-e[1.5,1],e=e)
def E6(m1,m2,k1,k2):
    mu=m1*m2/(m1+m2); a,b=m1/mu,m2/mu
    H=H6(a,b,k1,k2)+second(a,b,k1,k2)
    assert abs(H-H.conj().T).max()<1e-10
    for x in Fv: assert abs(x@H-H@x).max()<1e-10      # rotational invariance
    return H*mu        # times alpha^6
if __name__=="__main__":
    print("G_33,G_33F,G_p3,G_o3 =",G_33,G_33F,G_p3,G_o3, " p4,oo sources",p4,ooR)
    # test 1: Dirac limit
    x=levels(E6(1.,1e9,0.,0.)); print("Dirac FS*256 (5):",x['FS']*256)
    # test 2: heavy magnetic nucleus: hfs/hfs4 -> 47/24, 7/24
    M=1e7; k=1e3
    h6=levels(E6(1.,M,0.,k)-E6(1.,M,0.,-1.)); h4=levels(H4(1.,M,0.,k)-H4(1.,M,0.,-1.))
    print("hfs ratio*24 (47, 7):",h6['h1']/h4['h1']*24,h6['h3']/h4['h3']*24)
    # test 3: first recoil of FS: (FS-5/256)*M -> -1/64
    M=1e5; x=levels(E6(1.,M,0.,0.)); print("recoil FS*64*M (-1):",(x['FS']-5/256)*M*64)
    # test 4: exchange symmetry
    A=levels(E6(1.,3.,.3,.7))['e']; B=levels(E6(3.,1.,.7,.3))['e']; print("1<->2, F=0 in LS basis is common to both:",A[.5,0]-B[.5,0])
    # test 5: positronium without annihilation: energies F=0(3P0),F=2(3P2), singlet/triplet F=1
    x=levels(E6(1.,1.,0.,0.)); print("equal masses e(j,F)/(alpha^6 m):",x['e'])
