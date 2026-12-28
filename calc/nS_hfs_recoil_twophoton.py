"""Two-photon exchange at threshold with a photon mass lam and the conventions of nS_hfs_recoil_hard.c: values = [coefficient of Zal relative to the Fermi term] - 2/lam -> D2 for lam -> 0.
Form-factor sets: (0, 0, 1, 1) point; (1, kappa, a, b) Sachs dipoles with masses a, b; (2, kappa, a, b) dipoles for F1 and F2; (3, kappa, 1, 1, coefficients) ratios of polynomials in Q^2/4M^2. m_r = 1."""
import numpy as np, math
sx=[np.array([[0,1],[1,0]],complex),np.array([[0,-1j],[1j,0]]),np.array([[1,0],[0,-1]],complex)]; Z=np.zeros((2,2)); I2=np.eye(2)
G=[np.block([[I2,Z],[Z,-I2]]).astype(complex)]+[np.block([[Z,s],[-s,Z]]) for s in sx]; g=[1,-1,-1,-1]
def ff(mod,Q2,M):
    ty,kap,a,b=mod[:4]
    if ty==0: return np.ones_like(Q2),0*Q2
    A,B=(1+Q2/a**2)**-2,(1+Q2/b**2)**-2; t=Q2/4/M**2
    if ty==2: return A,kap*B
    if ty==3:
        p=mod[4]; f=lambda n,d:(1+sum(c*t**(i+1) for i,c in enumerate(n)))/(1+sum(c*t**(i+1) for i,c in enumerate(d))); A,B=f(p[0:3],p[3:8]),f(p[8:11],p[11:16])
    GE,GM=A,(1+kap)*B; return (GE+t*GM)/(1+t),(GM-GE)/(1+t)
def line(k,m,F):                         # forward double Compton amplitude, spin part b^i for (mu,nu)
    n=k.shape[0]; ks=sum(g[a]*k[:,a,None,None]*G[a] for a in range(4)); k2=sum(g[a]*k[:,a]**2 for a in range(4))
    out=np.zeros((n,4,4,3),complex); V=lambda mu,s:F[0][:,None,None]*G[mu]-s*F[1][:,None,None]*(G[mu]@ks-ks@G[mu])/(4*m)
    p=m*G[0]+m*np.eye(4)
    for mu in range(4):
        for nu in range(4):              # photon mu incoming k, photon nu incoming -k
            A=V(nu,-1)@(p+ks)@V(mu,1)/(k2+2*m*k[:,0])[:,None,None]+V(mu,1)@(p-ks)@V(nu,-1)/(k2-2*m*k[:,0])[:,None,None]
            for i in range(3): out[:,mu,nu,i]=np.einsum('ab,nba->n',sx[i],A[:,:2,:2])/2
    return out
def values(r,mod,lams):            # A2(lam) - 2/lam, one evaluation of the amplitude for all lam
    m,M=1+r,(1+r)/r; H=max(m,M); x,w=np.polynomial.legendre.leggauss(12)
    def nodes(e): h=np.diff(e)/2; return ((e[1:]+e[:-1])[:,None]/2+h[:,None]*x).ravel(),(h[:,None]*w).ravel()
    lk,wk=nodes(np.linspace(math.log(1e-5),math.log(3e7*H),52)); u,wu=nodes(np.linspace(0,1,20)); k=np.repeat(np.exp(lk),len(u)); W0=np.repeat(np.exp(lk)*wk,len(u)); U=np.tile(u,len(lk)); WU=np.tile(wu,len(lk))
    w0=k*k/(np.sqrt(k*k+H*H)+H); XX=np.arcsinh(3e7*np.maximum(k,H)/w0); om=w0*np.sinh(XX*U); J=XX*w0*np.cosh(XX*U)
    K=np.zeros((len(k),4),complex); K[:,0]=1j*om; K[:,3]=k; Q2=om**2+k**2; one=(np.ones_like(Q2),0*Q2)
    L=line(K,m,one); P=line(-K,M,ff(mod,Q2,M)); gg=np.array(g); s=np.einsum('nabi,nabi,a,b->n',L,P,gg,gg).real/6
    pre=-(4*math.pi)**2/(2*math.pi)**4*4*math.pi*2/(2*math.pi*(1+(mod[1] if mod[0] else 0))/(3*m*M)); v=[]
    A,B=k*k/(2*m),k*k/(2*M); hs=(A+B)/math.pi*A*B/((om**2+A*A)*(om**2+B*B)); X2=pre*s
    for l in lams: v.append(float(((X2/(Q2+l*l)**2-8*math.pi*16*math.pi/(2*math.pi)**3*hs/(k*k+l*l)**2)*W0*WU*J*k*k).sum()))      # leading nonrelativistic part, integral 2/lam, subtracted pointwise
    return np.array(v)
def radii(mod,M):                   # r1^2 and rM^2 from the slopes at Q^2 = 0
    if mod[0]==0: return 0.,0.
    e=1e-6; f0=ff(mod,np.array([e]),M); f1=ff(mod,np.array([2*e]),M); return -6*(f1[0][0]-f0[0][0])/e,-6*(sum(f1)-sum(f0))[0]/e/(1+mod[1])
