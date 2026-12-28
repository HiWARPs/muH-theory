"""Two-photon exchange in the hfs of H and muonic H: form factors, recoil, VP and SE insertions (imported by H_hfs_boxes, H_hfs)."""
import json, math, os, sys
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); sys.path.insert(0, ROOT + '/calc')
import nS_hfs_selfenergy as S
inp = S.inp; al, me, mmu, M, mup = 1/inp['alpha_inv'], inp['m_e_MeV'], inp['m_mu_MeV'], inp['m_p_MeV'], inp['mu_p']; hbarc = S.hbarc; kap = mup - 1
rat = lambda a, b: (lambda Q: (lambda t: sum(c*t**k for k, c in enumerate(a))/sum(c*t**k for k, c in enumerate(b)))(Q*Q/(4*M*M)))
def dip(L2): return lambda Q: (1 + Q*Q/L2)**-2.
L0 = (35/(8*inp['r_Z_fm']/hbarc))**2
FFS = {'dipole, r_Z = 1.054': (dip(L0), dip(L0)), 'dipole 0.71 GeV^2': (dip(.71e6), dip(.71e6)), 'Bradford et al. 2006': (rat([1, -.0578], [1, 11.1, 13.6, 33.0]), rat([1, .150], [1, 11.1, 19.6, 7.54])),
       'Arrington et al. 2007': (rat([1, 3.439, -1.602, .068], [1, 15.055, 48.061, 99.304, .012, 8.650]), rat([1, -1.465, 1.260, .262], [1, 9.627, 0, 0, 11.179, 13.245]))}
Q, w = S.nodes(1e-5, 1e7, 120)
def Trec(k, F1, F2, m):                                                                                      # 2604.06930, Eq. (50)
    GM = F1 + F2; A = lambda z: 1/(1 + np.sqrt(1 + 4*z*z/k**2)); GE = F1 - k*k/(4*M*M)*F2; d = lambda z: ((1 - 8*z*z/k**2)*F1 + 3*F2)
    return 4*m/k*GE*GM + m/M*(k*k/(8*m*m) - 2*A(m)*(k*k/(8*m*m) - 1))*F2**2 + M*m/(M*M - m*m)*(A(M)*d(M) - A(m)*d(m))*GM
def F12(f, Q): GE, GM, t = f[0](Q), mup*f[1](Q), Q*Q/(4*M*M); return (GE + t*GM)/(1 + t), (GM - GE)/(1 + t)
def rZ(f): return -4/math.pi*float((w/Q**2*(f[0](Q)*f[1](Q) - 1)).sum())*hbarc
def recoil(f, m):
    """relative to E_F; Zemach term scaled with the reduced mass; low-Q part below 1e-5 MeV negligible"""
    mr = m*M/(m + M); F1, F2 = F12(f, Q); T = Trec(Q, F1, F2, m); GG = f[0](Q)*f[1](Q)*mup
    return al/(8*math.pi*mup/3)*16/3*float((w/Q*(4*m/Q*GG - T - 4*mr/Q*GG)).sum())
def wb(K, mass): q = (K/mass)**2; b_ = np.sqrt(1 + 4/q); return np.where(q < 1e-5, al/(15*math.pi)*q, al/(3*math.pi)*(1/3 + 2*(1 - 2/q)*(b_*np.arcsinh(np.sqrt(q)/2) - 1)))
C = al/(8*math.pi*mup/3)*16/3; _c = {}
def box(name, m, sgn=1):
    """two-photon exchange with one form-factor set, lepton mass m, ppm of E_F: Zemach term with the reduced mass, recoil, VP insertions; SE insertion with the dipole of the same r_Z.
    _fns, _rec: split of 2604.06930 (lepton mass in the Zemach part); _mr: Zemach part with the reduced mass, as in 2205.10076. Point part of the insertion outside: eVP in H 3/4 al Zal, in muH with the reduced mass; muVP in H with the reduced mass, in muH 3/4 al Zal."""
    key = name, m, sgn
    if key in _c: return _c[key]
    f = FFS[name]; F1, F2 = F12(f, Q); GG = f[0](Q)*f[1](Q)*mup; T = Trec(Q, F1, F2, m); x = m/(m + M); rz = rZ(f); H = dict(Z=-2*al*m*M/(m + M)*rz/hbarc, rec=recoil(f, m), muVP_point=.75*al*al*M/(m + M)*m/mmu)
    for nm, mp in (('eVP', me), ('muVP', mmu)):
        h = 2*wb(Q, mp); H[nm + '_fns'] = C*float((w*4*m/Q**2*(GG - mup)*h).sum()); H[nm + '_rec'] = -C*float((w/Q*(T - (4*mup*m/Q*x if (nm == 'eVP') == (m > 1) else 0))*h).sum())
    S.SGN = sgn; r = S.parts(M/m, kap, 35/(8*rz/hbarc)/m, 3e7 if m < 1 else 1e6, 1e-3); S.SGN = 1; H['SE_fns'], H['SE_rec'] = r[1], r[2]; H.update({k + '_mr': (H[k + '_fns']*(1 - x), H[k + '_rec'] + H[k + '_fns']*x) for k in ('eVP', 'muVP', 'SE')}); _c[key] = {k: tuple(q*1e6 for q in z) if isinstance(z, tuple) else z*1e6 for k, z in H.items()}; return _c[key]
def dirac_fs(mrp):
    """static Dirac proton with dipole densities: finite size beyond the Zemach term, 1S, relative to E_F"""
    t = open(ROOT + '/calc/nS_hfs_finite_size.py').read(); G = dict(np=np, math=math, json=json, os=os, sys=sys, __file__=os.path.abspath(__file__)); exec(t[t.index('import json'):t.index('g1, g2 = grid(8)')].replace("ROOT = os", "ROOT = os"), G)
    r = []
    for p, k0 in ((8, -30), (10, -30), (10, -40)): g = G['grid'](p, k0); nr = G['hfs'](1, 1e-4, None, g); Lam = math.sqrt(12)/mrp; r.append((G['hfs'](1, al, Lam/al, g) - G['hfs'](1, al, None, g))/nr + 2*al*35/(8*Lam))
    print('  Dirac finite size, three bases:', r); return r[-1]
