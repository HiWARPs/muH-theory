"""Doubly-virtual Compton amplitude of the proton at order p^3 of baryon chiral perturbation theory (pi N loops), non-Born part, for a momentum transfer between the photons.
T_NB: covariant, Lagrangian (expNlagran2) of Alarcon, Lensky, Pascalutsa, 1312.1219 (pi+ n and pi0 p loops, reducible graphs minus the Born terms with on-shell form factors), Breit frame, spin average or the parts with sigma_k.
K_HB: static nucleon, charged-pion propagator in the photon field, closed form up to two Feynman parameters.  T12: closed forms at nu = 0, 1312.1219, App. A.  T_disp: dispersion relations (dispSRs) with tree-level cross sections.
Energy of the static nucleon in the fields a1, a2: dE = - e^2 T_{mu nu} a1^mu a2^nu, photon energies +iw and -iw, both absorbed with momenta k1, k2.  Used by three_photon.py."""
import json, os
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); inp = {k: (v['value'] if isinstance(v, dict) else v) for k, v in json.load(open(ROOT + '/calc/inputs.json')).items()}
P, al, MN, gA, fpi, mpi = np.pi, 1/inp['alpha_inv'], inp['m_p_MeV'], inp['chpt_g_A'], inp['chpt_f_pi_MeV'], inp['chpt_m_pi_MeV']; g4 = np.diag([1., -1, -1, -1]).astype(complex); LPV = None; M = MN; e2 = 4*P*al; g = gA*M/fpi
s_=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],complex); Z=np.zeros((2,2)); I2=np.eye(2)
gam=np.array([np.block([[I2,Z],[Z,-I2]])]+[np.block([[Z,x],[-x,Z]]) for x in s_]).astype(complex); gl_=np.einsum('ab,bij->aij',g4,gam); I4=np.eye(4,dtype=complex)
GA=np.concatenate([I4[None],gl_]); g5=np.zeros((5,5),complex); g5[1:,1:]=g4          # slot (scalar, vector^alpha) contracted with (1, gamma_alpha)
MAP=0
def gl(n):       # Gauss-Legendre after a map that resolves both ends
    t,w=np.polynomial.legendre.leggauss(n); t,w=(t+1)/2,w/2
    for _ in range(MAP): t,w=t*t*(3-2*t),w*6*t*(1-t)
    return t,w
def simplex(n,nx):       # nodes for n Feynman parameters, sum = 1
    x,w=gl(nx)
    if n==2: return np.array([1-x,x]).T,w
    if n==3: a,b=np.meshgrid(x,x,indexing='ij'); W=np.outer(w,w)*a; return np.array([1-a,a*(1-b),a*b]).reshape(3,-1).T,W.ravel()
    a,b,c=np.meshgrid(x,x,x,indexing='ij'); W=np.einsum('i,j,k->ijk',w,w,w)*a*a*b; return np.array([1-a,a*(1-b),a*b*(1-c),a*b*c]).reshape(4,-1).T,W.ravel()
sq=lambda v: v[...,0]**2-(v[...,1:]**2).sum(-1)
def loop(mom,mass,slots,nx,pv=False):
    """units i/16pi^2; mom list of (N,4), mass list (string 'pi' for the pion), slots: list of (r0 (N,d), t, metric d x d, off) meaning r0 + t*l"""
    n=len(mom); X,W=simplex(n,nx); N=mom[0].shape[0]; mo=np.stack(mom,1); r=np.einsum('xi,nia->nxa',X,mo); q2=sq(mo); res=0
    for mp,sg in ((mpi,1),(LPV,-1)) if pv else ((mpi,1),):
        if mp is None and n==4: continue
        if mp is None: D=np.repeat((X[:,[y=='pi' for y in mass]].sum(1)*MN**2)[None],N,0)+0j
        else: ma=np.array([mp if y=='pi' else y for y in mass]); D=sq(r)-np.einsum('xi,ni->nx',X,q2-ma**2)
        if n==4: i0,i2=1/D**2,-.5/D
        elif n==3: i0,i2=-1/D*(mp is not None),-.5*np.log(D)
        else: i0,i2=-np.log(D),None
        vec=[]
        for r0,t,ext in slots:
            sh=-t*r; sh=np.concatenate([np.zeros(sh.shape[:2]+(1,)),sh],-1) if ext else sh; vec.append((r0[:,None,:]+sh,t,ext))
        let='abc'[:len(vec)]; res=res+sg*np.einsum('x,nx,'+','.join('nx'+y for y in let)+'->n'+let,W,i0,*[v[0] for v in vec],optimize=True)
        for i in range(len(vec)):
            for j in range(i+1,len(vec)):
                me=(g5 if vec[i][2] else g5[1:])[:, slice(None) if vec[j][2] else slice(1,None)]*vec[i][1]*vec[j][1]; k=[u for u in range(len(vec)) if u not in (i,j)]
                if k: res=res+sg*np.einsum('nx'+let[k[0]]+',nx,'+let[i]+let[j]+'->n'+let,vec[k[0]][0],W*i2,me,optimize=True)
                else: res=res+sg*np.einsum('nx,'+let[i]+let[j]+'->n'+let,W*i2,me,optimize=True)
    return res
S5=lambda M,v: np.concatenate([np.full(v.shape[:1]+(1,),M,complex),v],-1)
sl=lambda v: np.einsum('na,aij->nij',v,gl_)
def spinor(p,M):
    E=np.sqrt(M*M+(p**2).sum(-1)); N=len(p); sp=np.einsum('na,aij->nij',p,s_); u=np.zeros((N,4,2),complex); u[:,:2]=I2; u[:,2:]=sp/(E+M)[:,None,None]; return u*np.sqrt((E+M)/2/E)[:,None,None]    # u^+ u = 1
def T_NB(k1,k2,w,M=MN,nx=(10,10),spin=False,parts=('npi','ppi'),raw=False):
    """T[n,(s,)mu,nu] lower indices, nucleon -K/2 -> K/2; spin average, or (1, sigma_x, sigma_y, sigma_z)"""
    n3,n2=nx; g=gA*M/fpi; c0=g*g/(16*P*P); K=k1+k2; N=len(w); E=np.sqrt(M*M+(K**2).sum(-1)/4)
    p=np.concatenate([E[:,None],-K/2],-1).astype(complex); q1=np.concatenate([1j*w[:,None],k1],-1); q2=np.concatenate([-1j*w[:,None],k2],-1); pf=p+q1+q2; o=0*p; u,uf=spinor(-K/2,M),spinor(K/2,M); ub=np.einsum('nia,ij->naj',uf.conj(),gam[0])
    SI=np.concatenate([I2[None],s_])     # amplitude chi^+ (T0 + T_k sigma_k) chi:  T_s = tr[sigma_s ub X u]/2
    Pr=np.einsum('nia,sab,nbj->nsij',u,SI,ub)/2; tr=lambda X: np.einsum('n...ij,nsji->ns...',X,Pr)
    npi,ppi='npi' in parts,'ppi' in parts; one=np.ones((N,1),complex); out=np.zeros((N,4,4,4),complex); trG=np.einsum('Aij,nsji->nsA',GA,Pr)
    def vertex(Pi,k,on):         # Gamma^nu, off shell minus on shell (F1, F2)
        Pf=Pi+k; V=np.zeros((N,4,4,4),complex); X,W=simplex(3,n2); Q2=-sq(k)
        if npi: V+=2*c0*np.einsum('nAv,Aij->nvij',loop([o,k,-Pi],['pi','pi',M],[(S5(M,-Pi),1,True),(k,2,False)],n2,True),GA)
        if ppi: V+=-c0*np.einsum('nAB,Aij,vjk,Bkl->nvil',loop([o,-Pi,-Pf],['pi',M,M],[(S5(M,-Pf),1,True),(S5(M,-Pi),1,True)],n2,True),GA,gam,GA,optimize=True)
        F1=F2=0
        for mp,sg in ((mpi,1),(LPV,-1)):
            if npi: D=X[:,2]**2*M*M+(1-X[:,2])*mp**2+X[:,0]*X[:,1]*Q2[:,None] if mp else (1-X[:,2])*MN**2+0*Q2[:,None]; F1=F1+sg*2*c0*(W*(-np.log(D)-(2*M*M*X[:,2]**2/D if mp else 0))).sum(-1); F2=F2+sg*2*c0*(W*(2*M*M*X[:,2]**2/D if mp else 0*D)).sum(-1)
            if ppi: c=X[:,0]; D=(1-c)**2*M*M+c*mp**2+X[:,1]*X[:,2]*Q2[:,None] if mp else c*MN**2+0*Q2[:,None]; F1=F1-sg*c0*(W*(np.log(D)-(((1-c)**2*M*M-X[:,1]*X[:,2]*Q2[:,None])/D if mp else 0))).sum(-1); F2=F2-sg*c0*(W*((1-c)**2*2*M*M/D if mp else 0*D)).sum(-1)
        sg_=.5*(np.einsum('nij,vjk->nvik',sl(k),gam)-np.einsum('vij,njk->nvik',gam,sl(k)))      # i sigma^{nu la} k_la = (kslash gamma - gamma kslash)/2
        return V-np.einsum('n,vij->nvij',F1*one[:,0],gam)-np.einsum('n,nvij->nvij',F2*one[:,0]/(2*M),sg_)
    def self_(Pm):               # Sigma - Sigma(M) - dZ (Pslash - M)
        c=(2*npi+ppi)*c0; x,wx=gl(4*n2); P2=sq(Pm)[:,None]; r=0; ps=sl(Pm)
        for mp,sg in ((mpi,1),(LPV,-1)):
            D0=x*x*M*M+(1-x)*mp**2 if mp else (1-x)*MN**2; D=x*x*P2-x*(P2-M*M)+(1-x)*mp**2 if mp else D0+0*P2; dZ=(wx*((1-x)*np.log(D0)+(2*M*M*x*x*(1-x)/D0 if mp else 0))).sum(); L=np.log(D/D0)
            r=r+sg*(np.einsum('n,ij->nij',-(wx*L).sum(-1)*M,I4)+np.einsum('n,nij->nij',(wx*(1-x)*(L+np.log(D0))).sum(-1),ps)-(wx*(1-x)*np.log(D0)).sum()*M*I4-dZ*(ps-M*I4))
        return c*r
    for a,b,tp in ((q1,q2,False),(q2,q1,True)):
        T=np.zeros((N,4,4,4),complex); Pm=p+a
        if npi:
            T+=-2*c0*np.einsum('nAuv,nsA->nsuv',loop([o,a,a+b,-p],['pi','pi','pi',M],[(S5(M,-p),1,True),(a,2,False),(2*a+b,2,False)],n3,True),trG)
            T+=-c0/M*np.einsum('nuv,ns->nsuv',loop([o,a,a+b],['pi']*3,[(a,2,False),(2*a+b,2,False)],n2,True),trG[:,:,0])
        if ppi: T+=-c0*np.einsum('nABC,Aij,vjk,Bkl,ulm,Cmz,nszi->nsuv',loop([o,-pf,-Pm,-p],['pi',M,M,M],[(S5(M,-pf),1,True),(S5(M,-Pm),1,True),(S5(M,-p),1,True)],n3,True),GA,gam,GA,gam,GA,Pr,optimize=True)
        S=(sl(Pm)+M*I4)/(sq(Pm)-M*M)[:,None,None]; Sg=np.einsum('nij,ujk->nuik',S,gam); gS=np.einsum('vij,njk->nvik',gam,S)
        T+=-tr(np.einsum('nvij,nujk->nuvik',vertex(Pm,b,0),Sg)+np.einsum('nvij,nujk->nuvik',gS,vertex(p,a,0))+np.einsum('nvij,njk,nukl->nuvil',gS,self_(Pm),Sg))
        out+=T.transpose(0,1,3,2) if tp else T
    if npi:
        out+=4*c0*np.einsum('uv,nA,nsA->nsuv',g4,loop([o,q1+q2,-p],['pi','pi',M],[(S5(M,-p),1,True)],n2,True),trG)
        out+=2*c0/M*np.einsum('uv,n,ns->nsuv',g4,bub(q1+q2,4*n2),trG[:,:,0])
    if raw: return out,q1,q2
    out=np.einsum('ua,nsab,bv->nsuv',g4,out,g4); return out if spin else out[:,0]
def bub(k,nx):
    x,w=gl(nx); r=0
    for mp,sg in ((mpi,1),(LPV,-1)): r=r-sg*(w*np.log(mp**2-x*(1-x)*sq(k)[:,None] if mp else MN**2+0*sq(k)[:,None])).sum(-1)
    return r
g5m=1j*gam[0]@gam[1]@gam[2]@gam[3]
def T12(Q):     # 1312.1219, App. A, at nu = 0
    x,wx=gl(80); y,wy=np.polynomial.legendre.leggauss(60); y,wy=(y+1)/2,wy/2; x,y=x[:,None],y[None]; W=wx[:,None]*wy; mu2=(mpi/MN)**2; Q2=(Q/MN)**2; L=np.log; r=np.sqrt(4*mu2/Q2+1)
    d1=(x-1)*(Q2*(x-1)*y*y+Q2*y-x+1)-mu2*x; d2=(x-1)**2*(Q2*(y-1)*y-1)-mu2*x
    a=r*L((r+1)/(r-1))+3*(x-1)/Q2*(L(-Q2*(x-1)*x+mu2*x+(x-1)**2)-L(x*x+(mu2-2)*x+1))-2*(x-1)**2*x*((x-1)**2*(Q2*y*y-1)-mu2*x)/(d2*d1)+(x-1)**2*(y-1)*((x-1)*(Q2*(x-1)*y*y-Q2*(x-2)*y+x-1)-mu2*x*x)/d1**2-4*x*x*(x-1)*(y-1)/(x*x*(Q2*y*y-1)-x*(mu2+Q2*y-2)-1)-4*x*(x-1)**2/(x*x*(Q2*(y-1)*y-1)-(mu2-2)*x-1)+2*x*(x-1)/(x*x+(mu2-2)*x+1)-2
    b=(x-1)**2*x*(y-1)*((x-1)*(-Q2*y+2*x-2)+mu2*x)/d1**2+4*(x-1)*x*x*y*(x*x*(Q2*(y-1)*y+1)-(mu2+2)*x+1)/((x*(-mu2+x*(Q2*(y-1)*y-1)+2)-1)*(x*x*(Q2*y*y-1)-x*(mu2+Q2*y-2)-1))+4*x/Q2*(L(Q2*x*y*(1-x*y)+mu2*x+(x-1)**2)-L(x*(mu2+x*(1-Q2*(y-1)*y)-2)+1))+4*(x-1)*x**3*(y-1)*(Q2*y*(x*y-1)-mu2)/(x*(mu2-Q2*x*y*y+Q2*y+x-2)+1)**2+2*(x-1)/Q2*((x-1)**2*(Q2*(y-1)*y+1)/d2-(x-1)**2*(Q2*(y-1)*y+1)/d1-L(Q2*(1-x)*y*((x-1)*y+1)+mu2*x+(x-1)**2)+L(mu2*x-(x-1)**2*(Q2*(y-1)*y-1)))-3/Q2**2*(-2*Q2*x*(x-1)**2/(x*(mu2+x-2)+1)-((Q2-2)*x+2)*L(x*(mu2+x-2)+1)+((Q2-2)*x+2)*L(x*(mu2+Q2*(1-x)+x-2)+1))
    c=-al*gA**2*MN/(2*P*fpi**2); return c*(W*a).sum(),2*c*(W*b).sum()
# ---- static nucleon
x1,w1=gl(12); D3=np.diag([0.,1,1,1]).astype(complex)
def raw(k1,k2,w,mp,om=0.):
    """K[...,mu,nu], mu: photon 1 (energy iw), nu: photon 2 (energy -iw), both absorbed; k (N,3), w (N,); the pion leaves the static baryon with energy i om"""
    N=len(w); K=k1+k2; o1,o2=1j*(2*om+w),1j*(2*om-w); out=np.zeros((N,4,4),complex); m2=mp*mp+om*om; M1,M2=mp*mp+(om+w)**2,mp*mp+(om-w)**2; v4=lambda t,v: np.concatenate([np.broadcast_to(t,v.shape[:-1])[...,None].astype(complex),v],-1)
    def tri(ka,kb,oa,Mw):          # a then b; index a, b
        T=np.zeros((N,4,4),complex); kt=ka+kb
        for x,wx in zip(x1,w1):
            for y,wy in zip(x1,w1):
                a,b=x*(1-y),x*y; J=2*wx*wy*x; s=-(a*ka+b*kt); De=(1-x)*m2+a*(Mw+(ka**2).sum(-1))+b*(m2+(kt**2).sum(-1))-(s*s).sum(-1)
                A,B=s+kt,s; AB=(A*B).sum(-1)[:,None,None]; S=v4(0,A+B); u=v4(-oa,2*s+ka); v=v4(-oa,2*s+2*ka+kb); uv=u[:,:,None]*v[:,None,:]
                j0,j2,j4=(c*De**e/(32*P) for c,e in ((1,-1.5),(3,-.5),(-15,.5)))
                T+=J*(j4[:,None,None]*4*D3/3+j2[:,None,None]*(uv+2/3*(S[:,:,None]*v[:,None,:]+u[:,:,None]*S[:,None,:])+4/3*AB*D3)+j0[:,None,None]*AB*uv)
        return T
    out+=tri(k1,k2,o1,M1)+tri(k2,k1,o2,M2).transpose(0,2,1)
    g=np.diag([-1.,1,1,1])
    for x,wx in zip(x1,w1):
        s=-x*K; De=m2+x*(1-x)*(K**2).sum(-1); out+=(-2*wx*(-3/(8*P)*De**.5+((s+K)*s).sum(-1)/(8*P)*De**-.5))[:,None,None]*g
        for ka,kb,oa,Mw,tr in ((k1,k2,o1,M1,0),(k2,k1,o2,M2,1)):
            # source a, then b absorbed: -(l+kb).a_a (2l+kb).a_b D(l+kb,0) D(l,oa);  a absorbed, b at the end: -(l.a_b)(2l+ka).a_a D(l+ka,oa) D(l,0)
            s=-x*kb; De=(1-x)*Mw+x*(m2+(kb**2).sum(-1))-(s*s).sum(-1); j0,j2=De**-.5/(8*P),-3/(8*P)*De**.5
            T=-wx*(j2[:,None,None]*2/3*D3+j0[:,None,None]*v4(0,s+kb)[:,:,None]*v4(-oa,2*s+kb)[:,None,:])
            s=-x*ka; De=(1-x)*m2+x*(Mw+(ka**2).sum(-1))-(s*s).sum(-1); j0,j2=De**-.5/(8*P),-3/(8*P)*De**.5
            T=T-wx*(j2[:,None,None]*2/3*D3+j0[:,None,None]*v4(-oa,2*s+ka)[:,:,None]*v4(0,s)[:,None,:])
            out+=T.transpose(0,2,1) if tr else T
    return out-1/(4*P)*(M1**.5+M2**.5)[:,None,None]*D3
def K_HB(k1,k2,w,mp=mpi,om=0.):
    z=0*k1; R=raw(k1,k2,w,mp,om); a,b,c=raw(z,k2,w,mp,om),raw(k1,z,w,mp,om),raw(z,z,w,mp,om); R[:,0,:]-=a[:,0,:]; R[:,:,0]-=b[:,:,0]; R[:,0,0]+=c[:,0,0]; return R
CHI=gA**2/(4*fpi**2)       # T = CHI K_HB
def K_Delta(k1,k2,w,D,n=12):
    """static Delta with the excitation energy D: int dom/(2 pi) 2D/(om^2 + D^2) K_HB(om), even in om; T = (4/9) (g_piNDelta/f_pi)^2 K_Delta, S_i^+ S_j and T_a^+ T_b averaged, g_piNDelta = h_A/2.  All charge states: in the gauge A0(r) - A0(0) the baryon does not couple"""
    x,wx=np.polynomial.legendre.leggauss(n); return sum(a/2*K_HB(k1,k2,w,om=D*np.tan(P/4*(t+1))) for t,a in zip(x,wx))
# ---- forward, from the tree-level cross sections
dt=lambda a,b: a[...,0]*b[...,0]-(a[...,1:]*b[...,1:]).sum(-1)
def sig(nu,Q,nc=24):
    """sigma_T, sigma_L (flux 4 M nu) for arrays nu at fixed Q, pi+ n plus pi0 p"""
    s=M*M+2*M*nu-Q*Q; W=np.sqrt(s); qv=np.sqrt(nu**2+Q*Q); c,wc=np.polynomial.legendre.leggauss(nc); phi=np.array([0,P/2]); C,F=np.meshgrid(c,phi,indexing='ij'); C,F=C.ravel(),F.ravel(); wt=np.repeat(wc,2)*P       # phi average from 0 and pi/2
    n=len(nu); k=len(C); q0=(M*nu-Q*Q)/W; qc=qv*M/W; pf=np.sqrt((s-(M+mpi)**2)*(s-(M-mpi)**2))/2/W; ek=(s+mpi**2-M*M)/2/W; z=np.zeros(n); one=np.ones((n,k))
    q=np.stack([q0,z,z,qc],-1); p=np.stack([np.sqrt(M*M+qc**2),z,z,-qc],-1); S_=np.sqrt(1-C*C); kk=np.stack([ek[:,None]*one,pf[:,None]*S_*np.cos(F),pf[:,None]*S_*np.sin(F),pf[:,None]*C],-1)
    q,p=[np.repeat(x[:,None],k,1).reshape(-1,4).astype(complex) for x in (q,p)]; kk=kk.reshape(-1,4).astype(complex); pp=p+q-kk; N=len(q); sr=np.repeat(s,k); t=dt(kk-q,kk-q); u=dt(pp-q,pp-q); out=[]
    eT=[np.tile(np.array(v,complex),(N,1)) for v in ((0,1,0,0),(0,0,1,0))]; eL=np.stack([np.repeat(qc,k),0*sr,0*sr,np.repeat(q0,k)],-1)/Q+0j
    A=sl(pp)+M*I4; B=sl(p)+M*I4
    def m2(J): Jb=gam[0]@J.conj().transpose(0,2,1)@gam[0]; return np.einsum('nij,njk,nkl,nli->n',A,J,B,Jb,optimize=True).real/2
    for eps in (eT,[eL]):
        r=0
        for ep in eps:
            sc=np.einsum('ij,njk,nkl->nil',g5m,sl(p+q)+M*I4,sl(ep))/(sr-M*M)[:,None,None]; J1=2**.5*(sc+(dt(2*kk-q,ep)/(t-mpi**2))[:,None,None]*g5m); J0=sc+np.einsum('nij,njk,kl->nil',sl(ep),sl(pp-q)+M*I4,g5m)/(u-M*M)[:,None,None]
            r=r+(m2(J1)+m2(J0))/len(eps)
        out.append(e2*g*g*(r.reshape(n,k)*wt).sum(1)*pf/(16*P*P*W)/(4*M*nu))
    return out
def T_disp(Q,wl,nn=60):
    n0=mpi+(mpi**2+Q*Q)/2/M; x,w=np.polynomial.legendre.leggauss(nn); x,w=(x+1)/2,w/2; nu=n0+(n0+Q)*x**2/(1-x)**2; W=w*(n0+Q)*2*x/(1-x)**3; sT,sL=sig(nu,Q); T10=T12(Q)[0]
    return [(T10-2*wl_**2/P*(W*sT/(nu**2+wl_**2)).sum(),2/P*(W*nu**2*Q*Q/(nu**2+Q*Q)*(sT+sL)/(nu**2+wl_**2)).sum()) for wl_ in wl]
