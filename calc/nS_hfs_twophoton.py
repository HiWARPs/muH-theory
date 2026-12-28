#!/usr/bin/env python3
"""Two-photon exchange in the nS hyperfine splitting of muonic hydrogen at order (Zal)^5 and al(Zal)^5, relative to E_F.
Own calculation: gamma-matrix traces of the direct and crossed box with on-shell proton vertices gamma F1 + i sigma q F2/2M, Feynman gauge, Wick rotated, angular average numerically.
Compared with the one-dimensional representation of Maron, Pantak, Pachucki (2604.06930), Eqs. (49), (50), and with the point-Dirac logarithm, Eq. (hfscontact)."""
import json, math, os, sys
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
inp = {k: float(z['value']) for k, z in json.load(open(ROOT + '/calc/inputs.json')).items() if isinstance(z, dict)}
al, me, m, M, mup = 1/inp['alpha_inv'], inp['m_e_MeV'], inp['m_mu_MeV'], inp['m_p_MeV'], inp['mu_p']
hbarc = inp['h_Js']/(2*math.pi)*inp['c_m_s']/inp['e_C']*1e9; mr = m*M/(m + M); kp = mup - 1
RES, OK = {}, [True]
def record(name, passed, **info):
    RES[name] = dict(passed=bool(passed), **{k: str(z) for k, z in info.items()}); OK[0] &= bool(passed); print('PASS' if passed else 'FAIL', name, info, flush=True)
def panels(edges, n):
    t, w = np.polynomial.legendre.leggauss(n); a, b = np.array(edges[:-1]), np.array(edges[1:])
    return ((a + b)[:, None]/2 + (b - a)[:, None]/2*t).ravel(), ((b - a)[:, None]/2*w).ravel()

# ------------------------------------------------ own box
o, I2 = np.zeros((2, 2)), np.eye(2); s = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]], complex)]
G = [np.block([[I2, o], [o, -I2]]).astype(complex)] + [np.block([[o, z], [-z, o]]) for z in s]; g = np.diag([1., -1, -1, -1]); I4 = np.eye(4)
sig = [[.5j*(G[a] @ G[b] - G[b] @ G[a]) for b in range(4)] for a in range(4)]
SS = sum(np.kron(z, z) for z in s)
def slash(p): return p[0]*G[0] - p[1]*G[1] - p[2]*G[2] - p[3]*G[3]
def line(mass, q, F1, F2):
    """<u| V^nu(-q) S(t+q) V^mu(q) |u>, 2x2 blocks [nu][mu]; q complex four-vector (q incoming at mu)"""
    ql = [q[0], -q[1], -q[2], -q[3]]; sq = [sum(sig[a][b]*ql[b] for b in range(4)) for a in range(4)]
    Vin = [F1*G[a] + 1j*F2/(2*mass)*sq[a] for a in range(4)]; Vout = [F1*G[a] - 1j*F2/(2*mass)*sq[a] for a in range(4)]
    S = (slash(q) + mass*(G[0] + I4))/(q[0]**2 - q[3]**2 + 2*mass*q[0])
    return np.array([[(Vout[n] @ S @ Vin[u])[:2, :2] for u in range(4)] for n in range(4)])
def box(Q, F1, F2, m1=m, m2=M, nc=60):
    """Euclidean radial integrand of the coefficient of s1.s2, in units (Zal)^2: E = phi^2(0) s1.s2 int dQ box(Q); direct + crossed, nothing subtracted"""
    t, w = np.polynomial.legendre.leggauss(nc); tot = 0
    # cos psi = sin(chi), chi = (pi/2) sinh(a t)/sinh(a): resolves the pinch at chi ~ Q/2m, no end-point singularity
    a = math.asinh(20*max(1., m2/Q)); chi = math.pi/2*np.sinh(a*t)/math.sinh(a); cs = np.sin(chi); wc = w*math.pi/2*a*np.cosh(a*t)/math.sinh(a)*np.cos(chi)**2
    for c, wt in zip(cs, wc):
        q = np.array([1j*Q*c, 0, 0, Q*math.sqrt(1 - c*c)], complex); L1 = line(m1, q, 1., 0.); D, X = line(m2, -q, F1, F2), line(m2, q, F1, F2).transpose(1, 0, 2, 3)
        # crossed: photon mu is emitted last by particle 2, with the roles of the vertices exchanged; line(m2, q)[mu][nu] has outgoing index first
        tr = sum(g[n, n]*g[u, u]*np.trace(np.kron(L1[n, u], D[n, u] + X[n, u]) @ SS) for n in range(4) for u in range(4))/12*4
        tot += wt*tr
    # E = -int d^3q dw/(2pi)^4 V V S S (opposite charges: V = -4 pi Zal g_mn/(q^2)_M with q^2 = -Q^2), d^4Q = 4 pi Q^3 dQ sin^2 dpsi -> Q^3 dQ 4 pi sqrt(1-c^2) dc
    return -((4*math.pi)**2/Q**4*tot*4*math.pi*Q**3/(2*math.pi)**4).real

def FF(Q, L, k):
    """dipole G_E = G_M/mu = (1+Q^2/L^2)^-2"""
    d = (1 + Q*Q/L**2)**-2.; t = Q*Q/(4*M*M); GE, GM = d, (1 + k)*d; return (GE + t*GM)/(1 + t), (GM - GE)/(1 + t)
def Trec(k, F1, F2, m1=m, m2=M):
    GE, GM = F1 - k*k/(4*m2**2)*F2, F1 + F2; A = lambda z: 1/(1 + np.sqrt(1 + 4*z*z/k**2))
    return (4*m1/k*GE*GM + m1/m2*(k*k/(8*m1**2) - 2*A(m1)*(k*k/(8*m1**2) - 1))*F2**2
            + m2*m1/(m2**2 - m1**2)*(A(m2)*((1 - 8*m2**2/k**2)*F1 + 3*F2) - A(m1)*((1 - 8*m1**2/k**2)*F1 + 3*F2))*GM)
def pub(k, F1, F2, m1=m, m2=M):
    """unsubtracted integrand of 2604.06930 in the units of box()"""
    return 16/3/(m2*m1)/k*(4*m1/k*(F1 - k*k/(4*m2**2)*F2)*(F1 + F2) - Trec(k, F1, F2, m1, m2))
rZ = 1.054/hbarc; L = 35/(8*rZ)
d = []
for Q in (3., 40., 300., 2000., 9000.):
    for k in (0., kp):
        F = FF(Q, L, k); d.append((Q, round(k, 2), box(Q, *F), pub(Q, *F)))
for z in d: print(z, z[2]/z[3])
record('box_from_traces_equals_published_integrand', all(abs(z[2]/z[3] - 1) < 1e-6 for z in d))
EF = 8*math.pi*mup/(3*m*M)                                              # E_F/((Zal) phi^2(0) s1.s2); relative corrections = (Zal) int/EF
Q, wQ = panels(np.exp(np.linspace(math.log(1e-3), math.log(1e10), 80)), 12)
rel = lambda f: al/EF*float((f*wQ).sum())
point = rel(pub(Q, 1., 0.) - 16/3/(m*M)*4*mr/Q**2)*mup; ex = -8*al*math.log(M/m)/(M*M - m*m)/(8*math.pi/(3*m*M))
record('point_Dirac_logarithm', abs(point/ex - 1) < 1e-4, integral=point, exact=ex)
F1, F2 = FF(Q, L, kp); GEGM = (1 + Q*Q/L**2)**-4.*mup
C = 16/3/(m*M)
def wbar(k2, mass):                                                    # -omega-bar(-k^2/m'^2) > 0, one loop
    z = k2/mass**2; b = np.sqrt(1 + 4/z); small = z < 1e-5
    f = al/(3*math.pi)*(1/3 + 2*(1 - 2/z)*(b*np.arcsinh(np.sqrt(z)/2) - 1)); return np.where(small, al/(15*math.pi)*z, f)
fns = lambda h: rel(C*4*m/Q**2*(GEGM - mup)*h); rec = lambda h: rel(-C/Q*(Trec(Q, F1, F2) - 4*mup*m/Q*m/(m + M))*h)
full = lambda h: rel((pub(Q, F1, F2) - C*4*mup*mr/Q**2)*h)
res = {'fns': fns(1.), 'rec_dipole': rec(1.), 'evp_fns': fns(2*wbar(Q*Q, me)), 'evp_rec': rec(2*wbar(Q*Q, me)), 'muvp_fns': fns(2*wbar(Q*Q, m)),
       'muvp_rec': rel(-C/Q*Trec(Q, F1, F2)*2*wbar(Q*Q, m))}
for k, z in res.items(): print(f'{k:12s}{z*1e6:12.3f} ppm')
record('sum_fns_rec', abs(full(1.) - res['fns'] - res['rec_dipole']) < 1e-9)
record('fns_Zemach', abs(res['fns']/(-2*al*m*rZ) - 1) < 1e-4)
for k, z, t in (('rec_dipole', 1667, .6), ('evp_fns', -149.81, .02), ('muvp_fns', -25.10, .02), ('muvp_rec', -1.18, .02)):
    record('Maron_et_al_' + k, abs(res[k]*1e6 - z) < t, ours=round(res[k]*1e6, 3), theirs=z)
print('eVP x recoil: ours', round(res['evp_rec']*1e6, 3), 'ppm, 25.4715 in 30-digit arithmetic; Maron et al. print 25.24')
record('evp_rec_30_digits', abs(res['evp_rec']*1e6 - 25.4715) < 2e-3, ours=res['evp_rec']*1e6)
json.dump(dict(all_passed=OK[0], checks=RES, relative=res, r_Z_fm=1.054), open(ROOT + '/results/nS_hfs_twophoton.json', 'w'), indent=1, default=float)
print('ALL PASS' if OK[0] else 'FAILURES'); sys.exit(0 if OK[0] else 1)
