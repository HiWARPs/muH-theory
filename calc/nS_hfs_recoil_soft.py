"""Soft part of the (Zal)^2 correction to the 1S hyperfine splitting: matrix elements of the effective operators in the 1S state minus the same operators in the
threshold scattering state with a photon mass lam, S(y, mu, r1^2, rM^2). Used by nS_hfs_recoil.py; the hard part is nS_hfs_recoil_hard.c.
Units m_r = 1, y = m_r/M, mu = magnetic moment, r1 and rM the Dirac and magnetic radii. Each element is relative to the Fermi contact term and cut at r = d; the terms 1/d and ln d
are the same in the two states and are dropped. Elements: P1..P6 first order, Ap4 (p^4), AD (contact), Ac (convection), AT (tensor) second order.
With a photon mass the transverse projector is delta_ij - k_i k_j/(k^2 + lam^2), which is not orthogonal to k: this gives the second line of Ac and the element P5."""
import numpy as np, math
from numpy.polynomial.legendre import leggauss
gE=0.5772156649015329; ln2=math.log(2)
X,W=leggauss(24)
def grid(d,R,n=140):
    e=np.concatenate([np.geomspace(d,1,n//2),np.linspace(1,R,n//2+1)[1:]]); h=np.diff(e)/2; c=(e[1:]+e[:-1])/2
    return (c[:,None]+h[:,None]*X).ravel(),(h[:,None]*W).ravel(),e
# cumulative integrals on the panel grid
V=np.vander(X,24,increasing=True); Vi=np.linalg.inv(V); 
CUM=np.array([[(x**(k+1)-(-1)**(k+1))/(k+1) for k in range(24)] for x in X])@Vi      # int_{-1}^{x_i}
def cum(y,e):                       # int_d^r y at the nodes
    h=np.diff(e)/2; Y=y.reshape(-1,24); part=(Y@CUM.T)*h[:,None]; tot=(Y@W)*h; return (part+np.concatenate([[0],np.cumsum(tot)[:-1]])[:,None]).ravel(), tot.sum()
def rcum(y,e):                      # int_r^inf y at the nodes, summed from the far end: no cancellation for y singular at 0
    h=np.diff(e)/2; Y=y.reshape(-1,24); part=((Y@W)[:,None]-Y@CUM.T)*h[:,None]; tot=(Y@W)*h; return (part+np.concatenate([np.cumsum(tot[::-1])[::-1][1:],[0]])[:,None]).ravel()
def bound(n,d):
    r,w,e=grid(d,60*n)
    E=-.5/n**2
    f=np.exp(-r) if n==1 else (1-r/2)*np.exp(-r/2); f1=-np.exp(-r) if n==1 else (-1+r/4)*np.exp(-r/2)
    F=lambda x:math.exp(-x) if n==1 else (1-x/2)*math.exp(-x/2); F1=lambda x:-math.exp(-x) if n==1 else (-1+x/4)*math.exp(-x/2)
    I=lambda y:float((y*w).sum())
    f2=np.exp(-r) if n==1 else (.75-r/8)*np.exp(-r/2)
    o={}
    o['P1']=I(2/r*(f1**2+2*r*f1*f2)); o['P2']=4*(E+1/d)*F(d)**2; o['P3']=4*(E+1/d)*F(d)**2-2*F1(d)**2
    Y2=I(f*f/r**2); o['P4']=4*Y2; o['P5']=0.; o['P6']=Y2
    if n==1:
        g=np.exp(-r)*(-2/r+4*np.log(r)+4*r-10+4*gE+4*ln2); gd=math.exp(-d)*(-2/d+4*math.log(d)+4*d-10+4*gE+4*ln2)
        hbar=0.5   # <f|(E-V)|f>/<ff>
        o['Ap4']=-4*((E+1/d)*F(d)**2-hbar)+4*I(r*r*g*(E+1/r)**2*f)
        o['AD']=F(d)*gd
        rfp=-np.exp(-r)*(1-r)         # (r^2 f' /r)' = (r f')'
        o['Ac']=I(-g*rfp)
        o['AT']=I(3/r*np.exp(-r)*(-np.exp(-r))*(1/r+1/3))
    return o
def threshold(d):                   # lam = 1; coefficient of alpha^2 (relative), raw
    r,w,e=grid(d,60.); I=lambda y:float((y*w).sum()); ex=np.exp(-r); Y=ex/r; em=-np.expm1(-r)
    f1=2*em/r; f1p=2*(ex/r-em/r**2); f1pp=2*(-ex/r-2*ex/r**2+2*em/r**3)
    s=4*ex*em/r; a,_=cum(r*s,e); b=rcum(s,e); u2=a+r*b+4*d*d/2      # int_0^d r' s = 4 d^2/2
    f2=u2/r
    # derivative of f2: u2' = int_r^inf s
    f2p=b/r-u2/r**2
    val=lambda y:float(np.polyval(np.polyfit(r[:24]/d,y[:24],5),1.))       # value at r = d
    ed=math.exp(-d); Yd=ed/d; f1d=-2*math.expm1(-d)/d; f2d=val(f2); f1pd=2*(ed/d+math.expm1(-d)/d**2)
    dY=-ex*(1+r)/r**2; ff=lambda i:{0:np.ones_like(r),1:2*f1,2:f1*f1+2*f2}[i]; ffd=lambda i:{0:1.,1:2*f1d,2:f1d**2+2*f2d}[i]
    o={}
    o['a2']=ffd(2)-I(r*r*Y*ff(2))                                    # leading order: pure (m_r/lam)^2
    o['P1']=I(2*Y*(f1p**2+2*r*f1p*f1pp))
    o['P2']=4*(Yd*ffd(1)-I(r*r*Y*Y*ff(1)))                                # (E-V) = alpha Y
    o['P3']=4*Yd*ffd(1)-2*f1pd**2-ffd(2)+I(r*r*Y*ff(2))
    y2=I(r*r*dY**2*ff(1)); o['P4']=4*y2; o['P6']=y2
    o['P5']=4*I(r*r*dY*(-ex/2)*ff(1))
    g0=-2*Y; g0d=-2*Yd
    # second order: D|h>, h=Y f at alpha^2
    o['Ap4']=-4*(2*Yd*f1d-I(r*r*Y*Y*2*f1))+4*I(r*r*g0*Y*Y)      # <f|D|h>, h = Y f: f1 enters on both sides
    # g1: (r g1)''/2 = r*( -Y f1 + 2 Y^2 ) + delta part 4 pi f1(0): g1 = -2 f1(0)/r*... ; f1(0)=2
    src=r*(-Y*f1+2*Y*Y)                                             # u''=2 src
    a,_=cum(r*2*src,e); b=rcum(2*src,e)
    # near 0: 2 src ~ 4/r, int_0^d r' 2 src = 4 d
    u1=-(a+4*d*1.0+r*b)-2*2.0*np.ones_like(r)                    # -G0 convolution, minus 2 f1(0) (point source)
    g1=u1/r; g1d=val(g1*r)/d
    o['AD']=(f1d*g0d+g1d)-I(r*r*Y*(f1*g0+g1))
    Y2pp=ex/2                                                       # (e^{-r}/2)''
    K=Y+Y2pp; Kp=dY-ex/2; o['Ac']=I(-g0*(2*r*f1p*K+r*r*(f1pp*K+f1p*Kp)))
    o['Ac']+=I(r*r*(Y-ex/2)/4*(g1+g0*f1))          # Q_i U_ij Q_j/4 - p_i U_ij p_j, Q = p + p': pi k^2 lam^2/(k^2+lam^2)^2, the massive projector is not transverse
    # D wave
    Z=ex*(3+3*r+r*r)/r**3; small=r<0.05
    # 3 - e^{-x}(3+3x+x^2) = x^2/2 - x^4/8 + x^5/15 - ...
    ser=sum(c*r**k for k,c in enumerate(series)); d3=np.where(small,ser,3-ex*(3+3*r+r*r)); gT0=-2*d3/r**3
    S1=2*(Z*f1-Y*gT0)*r                                             # u'' - 6u/r^2 = S1, u = r g
    a,_=cum(r**3*S1,e); b=rcum(S1/r**2,e); u=-(a*r**-2+r**3*b)/5 
    # contribution of 0<r'<d to a: S1 ~ (12+... )/r^2: 2*(3/r^3*2 + 1/r^2)*r -> 12/r^2 + O(1/r)
    c=val(S1*r*r); u=u-(c*d*d/2)*r**-2/5
    o['AT']=I(r*r*Z*(f1*gT0+u/r))
    return o
series=np.zeros(14)
for k in range(14):
    c=0
    for j,cc in ((0,3),(1,3),(2,1)):
        if k-j>=0: c+=cc*(-1)**(k-j)/math.factorial(k-j)
    series[k]=(3 if k==0 else 0)-c
keys=['P1','P2','P3','P4','P5','P6','Ap4','AD','Ac','AT']
ds=[1.6e-2*2**-i for i in range(9)]
def finite(fn):                     # coefficients of 1/d, ln d, 1
    v=[fn(d) for d in ds]; L=[math.log(d) for d in ds]; B=np.array([[1/d,l,1,d*l,d,d*l*l,d*d*l,d*d,d*d*l*l] for d,l in zip(ds,L)]); n=np.abs(B).max(0); return {k:(np.linalg.solve(B/n,[x[k] for x in v])/n)[:3] for k in keys}
b1,b2,t=finite(lambda d:bound(1,d)),finite(lambda d:{**{k:0 for k in keys},**bound(2,d)}),finite(threshold)
def coef(y,mu,r1sq=0.,rMsq=0.):
    yb=1-y; k=mu-1
    return dict(P1=(2-1/mu)/8*y*yb-y*y*k/(4*mu), P2=-y*y/(4*mu)-yb*yb/4, P3=-y*y*k/(8*mu)-rMsq/6, P4=(3-1/mu)/8*y*yb-y*yb/4, P5=y*yb/4, P6=.5*(yb+(2-1/mu)*y),
                Ap4=-(yb**3+y**3)/4, AD=(yb**2+(2*mu-1)*y*y+4/3*r1sq)/4-mu*y*yb/3, Ac=-2*y*yb, AT=mu*y*yb/12)
def tot(tab,i,*a): c=coef(*a); return sum(c[k]*tab[k][i] for k in keys)
S=lambda *a: tot(b1,2,*a)-tot(t,2,*a)
Lp=lambda y,h: y*(7/(4*h)-1.5+7*h/4)+y*y*(-1/(4*h)+2-15*h/4)
