#!/usr/bin/env python3
"""Nuclear-structure terms of the Lamb shift 2P1/2 - 2S1/2 of muonic hydrogen: elastic part recalculated, polarizability from calc/muH_polarizability_chpt.py. The comparisons with the tables of the review use its own polarizability.
1. Two photons, Born part: E(2S) = (Zal)^2 phi^2(0) int dQ [box(F1, F2) - box(1, 0) - 16 m_r r^2/(3 Q^2)] = Friar term -(pi/3)(Zal)^2 phi^2 m_r r_F^3 + recoil.
   The box is the closed form of the Dirac traces (compared here with the numerical traces of nS_hfs_twophoton); r_F^3 of Lin, Hammer, Meissner; the recoil from four form-factor sets.
2. eVP in the two-photon exchange: the same integrand times 2 w(Q), and the change of phi^2(0). eVP inside the polarizability: difference of the published total and our Born part.
3. Muon self-energy and muVP in the two-photon exchange, static proton: spectral function of Pachucki (1993), App. of 2212.13782; tested by the point nucleus, al (Zal)^5 (139/128 + 5/192 - ln2/2), and by the small nucleus, al (Zal)(4 ln2 - 5).
4. Three photons: Dirac equation with an exponential charge distribution, difference from the point nucleus minus (Zal)^4 r^2 and (Zal)^5 r_F^3; compared with the formula of Pachucki, Patkos, Yerokhin (Eqs. (101), (102) of 2212.13782). Reduced mass throughout."""
import contextlib, io, json, math, os, sys
import numpy as np
import mpmath as mp
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); RES, OK = {}, [True]
def record(name, passed, **info):
    RES[name] = dict(passed=bool(passed), **{k: str(z) for k, z in info.items()}); OK[0] &= bool(passed); print('PASS' if passed else 'FAIL', name, info, flush=True)
raw = {k: z for k, z in json.load(open(ROOT + '/calc/inputs.json')).items() if isinstance(z, dict)}; inp = {k: float(z['value']) for k, z in raw.items() if z.get('value') is not None}; unc = {k: float(z['unc']) for k, z in raw.items() if z.get('unc')}
al, me, m, M, mup = 1/inp['alpha_inv'], inp['m_e_MeV'], inp['m_mu_MeV'], inp['m_p_MeV'], inp['mu_p']; hbarc = inp['h_Js']/(2*math.pi)*inp['c_m_s']/inp['e_C']*1e9; mr = m*M/(m + M); P = math.pi
rp = inp['r_p_fm']/hbarc; phi2 = (al*mr)**3/(8*P); pre = al**2*phi2*1e9                                                    # meV, 2S
# ---- 1. Born box
sq = mp.sqrt; mp.mp.dps = 40
def box(Q, F1, F2):
    """spin-averaged two-photon box of two particles at threshold"""
    a, b = Q*Q/(4*mp.mpf(M)**2), Q*Q/(4*mp.mpf(m)**2); g1 = lambda t: (1 - 2*t)*sq(1 + t) + 2*t*sq(t); g2 = lambda t: (1 + t)*sq(1 + t) - t*sq(t) - 3*sq(t)/2; GE, GM = F1 - a*F2, F1 + F2; r = lambda g: g(a)/sq(a) - g(b)/sq(b)
    return -2*m/(M*(mp.mpf(M)**2 - mp.mpf(m)**2)*Q)*(r(g2)*(GE**2 + a*GM**2)/(a*(1 + a)) - r(g1)*GM**2) - 2/(Q*m*M)*g1(b)/sq(b)*F1**2
t = open(ROOT + '/calc/nS_hfs_twophoton.py').read(); T = dict(__file__=os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()): exec(t[:t.index('def FF(')], T)
def traces(Q, F1, F2, nc=60):
    x, w = np.polynomial.legendre.leggauss(nc); a = math.asinh(20*max(1., M/Q)); chi = P/2*np.sinh(a*x)/math.sinh(a); g, line = T['g'], T['line']; tot = 0
    for c, wt in zip(np.sin(chi), w*P/2*a*np.cosh(a*x)/math.sinh(a)*np.cos(chi)**2):
        q = np.array([1j*Q*c, 0, 0, Q*math.sqrt(1 - c*c)], complex); L, H = line(m, q, 1., 0.), line(M, -q, F1, F2) + line(M, q, F1, F2).transpose(1, 0, 2, 3)
        tot += wt*sum(g[n, n]*g[u, u]*np.trace(L[n, u])*np.trace(H[n, u]) for n in range(4) for u in range(4))/4
    return -((4*P)**2/Q**4*tot*4*P*Q**3/(2*P)**4).real
d = max(abs(float(box(mp.mpf(Q), *F))/traces(Q, *F) - 1) for Q in (5., 40., 300., 2000.) for F in ((1, 0), (1, 1.79), (.4, .9))); record('Born_box_equals_traces', d < 1e-8, largest_relative_difference=d)
rat = lambda a, b: (lambda Q: (lambda t: sum(mp.mpf(c)*t**k for k, c in enumerate(a))/sum(mp.mpf(c)*t**k for k, c in enumerate(b)))(Q*Q/(4*mp.mpf(M)**2)))
dip = lambda r: (lambda Q: (1 + Q*Q*r*r/12)**-2)
FFS = {'dipole, r_p': (dip(rp), dip(rp)), 'dipole, r_p, r_M = 0.85 fm': (dip(rp), dip(.85/hbarc)), 'Bradford et al. 2006': (rat([1, -.0578], [1, 11.1, 13.6, 33.0]), rat([1, .150], [1, 11.1, 19.6, 7.54])),
       'Venkat et al. 2011': (rat([1, 2.90966, -1.11542229, .03866171], [1, 14.5187212, 40.88333, 99.999998, 4.579e-5, 10.3580447]), rat([1, -1.43573, 1.19052066, .25455841], [1, 9.70703681, 3.7357e-4, 6e-8, 9.9527277, 12.7977739])),
       'Arrington et al. 2007': (rat([1, 3.439, -1.602, .068], [1, 15.055, 48.061, 99.304, .012, 8.650]), rat([1, -1.465, 1.260, .262], [1, 9.627, 0, 0, 11.179, 13.245]))}     # those of H_hfs_lib
x_, w_ = np.polynomial.legendre.leggauss(12); E = np.linspace(math.log(1e-5), math.log(1e7), 46); LQ = np.array([(a + b)/2 + (b - a)/2*x_ for a, b in zip(E, E[1:])]).ravel(); WQ = np.array([(b - a)/2*w_ for a, b in zip(E, E[1:])]).ravel()*np.exp(LQ); QS = [mp.mpf(float(z)) for z in np.exp(LQ)]
wb = lambda K, ml: (lambda q: np.where(q < 1e-5, al/(15*P)*q, al/(3*P)*(1/3 + 2*(1 - 2/q)*(np.sqrt(1 + 4/q)*np.arcsinh(np.sqrt(q)/2) - 1))))((K/ml)**2); w2 = 2*wb(np.exp(LQ), me)
point = [box(z, 1, 0) for z in QS]; born = {}; kap = mup - 1
Ik = -1/(16*mr)*sum(w*float(box(z, (1 + a*mup)/(1 + a), kap/(1 + a)) - p) for z, w, p in zip(QS, WQ, point) for a in (z*z/(4*mp.mpf(M)**2),))*1e9; record('recoil_kappa_term', abs(Ik + 2.85023) < 2e-4, ours_per_GeV3=Ik, Karshenboim_et_al_1501_06539=-2.85023)
for nm, (fE, fM) in FFS.items():
    r2 = -6*(fE(mp.mpf(1)/10**8) - 1)*mp.mpf(10)**16; GE = [fE(z) for z in QS]; F = [((e + z*z/(4*mp.mpf(M)**2)*mup*fM(z))/(1 + z*z/(4*mp.mpf(M)**2)), (mup*fM(z) - e)/(1 + z*z/(4*mp.mpf(M)**2))) for z, e in zip(QS, GE)]
    fri = np.array([float(-16*mr*(e*e - 1 + z*z*r2/3)/z**4) for z, e in zip(QS, GE)]); rec = np.array([float(box(z, *f) - p + 16*mr*(e*e - 1)/z**4) for z, e, f, p in zip(QS, GE, F, point)])
    rF3 = -3/(P*mr)*((fri*WQ).sum() - 16*mr*float(r2)/3/math.exp(E[-1])*1.)                                                       # tail of the r^2 subtraction beyond the grid
    born[nm] = dict(r_E_fm=float(mp.sqrt(r2))*hbarc, r_F3_fm3=rF3*hbarc**3, E_rec_meV=pre*(rec*WQ).sum(), eVP_Friar_meV=pre*(fri*w2*WQ).sum(), eVP_rec_meV=pre*(rec*w2*WQ).sum()); print(f'  {nm:28s}', {k: round(float(z), 6) for k, z in born[nm].items()}, flush=True)
D0 = born['dipole, r_p']; record('Friar_moment_dipole', abs(D0['r_F3_fm3']/(157.5*(rp*hbarc)**3/12**1.5) - 1) < 1e-6, ours=D0['r_F3_fm3'], exact=157.5*(rp*hbarc)**3/12**1.5)
E_Fri = -P/3*pre*mr*inp['r_F3_fm3']/hbarc**3; recs = [z['E_rec_meV'] for z in born.values()]; E_rec = float(np.mean(recs)); u_rec = (max(recs) - min(recs))/2
record('Friar_term', abs(E_Fri + .0211) < 1e-4, ours=E_Fri, table_82=-.0211); record('recoil', abs(E_rec + .00003) < 5e-5, ours=E_rec, half_spread=u_rec, Karshenboim_et_al_2015='-0.00003(5) for 2S')     # their I_rec = +0.03 GeV^-3 lowers the 2S level; Eq. (83) of 2212.13782 prints the 2P - 2S sign
CH = json.load(open(ROOT + '/results/muH_polarizability_chpt.json')); assert CH['all_passed'] is True; E_pol, E_polR = CH['E_2S_microeV']*1e-3, inp['E_2S_sub_meV'] + inp['E_2S_inel_meV']; E2, E2R = (E_Fri + E_rec + z for z in (E_pol, E_polR)); record('two_photon_exchange_2S', abs(E2R + .0292) < 2e-4, ours_with_polarizability_of_the_review=E2R, table_86='-0.0292(25)', ours=E2)
# ---- 2. eVP
t = open(ROOT + '/calc/muH_lamb_shift.py').read(); G = dict(__file__=os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()): exec(t[:t.index('# ---- point-like nucleus')], G)
w1 = float(G['w1']); record('eVP_at_the_origin', abs(w1/(al/P*1.4043) - 1) < 1e-3, ours_al_over_pi=w1*P/al, Karshenboim_et_al_2021=1.4043)
born_eVP = [z['eVP_Friar_meV'] + z['eVP_rec_meV'] for z in born.values()]; toR = -1/(P/3*pre*m/hbarc**3); pub = -P/3*pre*m*inp['delta_R_F3_eVP_fm3']/hbarc**3; E_eVP, E_eVPR = pub + w1*E2, pub + w1*E2R
print(f"  eVP in the photons, Born part: {[round(z*toR, 4) for z in born_eVP]} fm^3 (units of delta R_F^3) of the published total {inp['delta_R_F3_eVP_fm3']}; meV {[round(z, 6) for z in born_eVP]}")
record('eVP_Born_part_within_the_total', all(0 < z*toR < inp['delta_R_F3_eVP_fm3'] for z in born_eVP), Born_fm3=born_eVP[0]*toR); record('eVP_total', abs(E_eVPR + .0006) < 1e-4, ours_with_polarizability_of_the_review=E_eVPR, table_B5='-0.0006(1)', ours=E_eVP)
# ---- 3. self-energy and muVP
mp.mp.dps = 50; JA = lambda q: (mp.atan(q) - (mp.acos(2/q) if q > 2 else 0))/q
def fA(q):
    c = 4/q**2 + 1; r = q*q/4*(1/(1 + q*q) - JA(q)) + c*(JA(q) - 1)
    if q > 2: s = sq(1 - 4/q**2); r += c*(1/(q*q*s) + s) + mp.mpf(4)/3*s/q**2*(1 + 2/q**2)
    return r
h = lambda q, L: L**2/(L + q)**4 + 4*L/(L + q)**3 + mp.mpf(19)/2/(L + q)**2 + mp.mpf(35)/2/L/(L + q)
def I(L): F = lambda q: h(q, L)*fA(q); return mp.quad(F, [0, mp.mpf(10)**-3, .03, .3, 1, 2]) + mp.quad(lambda y: 2*y*F(2 + y*y), [0, .3, 1, 3, 10, 30, 100, 1000, 10000])
Ls = [mp.mpf(10)**-3*2**k for k in range(8)]; s = mp.lu_solve(mp.matrix([[mp.log(z)/z, 1/z, mp.log(z), 1, z*mp.log(z), z, z*z*mp.log(z), z*z] for z in Ls]), mp.matrix([I(z) for z in Ls]))
ex = 4*mp.pi*(mp.mpf(139)/128 + mp.mpf(5)/192 - mp.log(2)/2); record('self_energy_point_nucleus', abs(s[3]/ex + 1) < 5e-5, ours=mp.nstr(-s[3], 8), exact=mp.nstr(ex, 8))
f = I(mp.mpf(10)**5)*10**10/(8*mp.pi); record('self_energy_small_nucleus', abs(f/(4*mp.log(2) - 5) - 1) < 1e-4, ours=mp.nstr(f, 8), exact=mp.nstr(4*mp.log(2) - 5, 8))
E_SE = float(al*pre*I(2*sq(3)/(m*rp))/m**2); record('self_energy_and_muVP', abs(E_SE + .0004) < 5e-5, ours=E_SE, table_E12=-.0004)
# ---- 4. three photons: Dirac equation, collocation on a logarithmic mesh; E(finite) - E(point) = <point|dV|finite>/<point|finite>
S = 16; x_, w_ = np.polynomial.legendre.leggauss(S); IG = np.array([[np.polynomial.legendre.Legendre.basis(k).integ(lbnd=-1)(z) for k in range(S)] for z in x_]) @ np.linalg.inv(np.polynomial.legendre.legvander(x_, S - 1))
def dirac(kappa, n, za, L, npan=200):
    """energy shift in units of the mass; L = Lambda/mass"""
    e = np.linspace(math.log(1e-7/L), math.log(60*n/za), npan + 1); hh = np.diff(e)/2; r = np.exp((e[1:] + e[:-1])[:, None]/2 + hh[:, None]*x_); W = hh[:, None]*w_*r; dV = za/r*(1 + L*r/2)*np.exp(-L*r)
    g = math.sqrt(kappa**2 - za**2); k = n - abs(kappa); N = math.sqrt(k*k + 2*k*g + kappa*kappa); D0 = -za*za/(N*(N + k + g)); mid = int(np.searchsorted(e, math.log(.8*n*n/za)))
    def solve(D, fin):
        V = -za/r + (dV if fin else 0); Y = np.zeros((npan, S, 2)); v0, r0 = -za*L/2, math.exp(e[0])
        def step(i, y, out):
            a = np.zeros((S, 2, 2)); a[:, 0, 0], a[:, 1, 1], a[:, 0, 1], a[:, 1, 0] = -kappa, kappa, r[i]*(2 + D - V[i]), -r[i]*(D - V[i]); B = np.zeros((2*S, 2*S)); K = IG if out else IG - w_
            for p in (0, 1):
                for q in (0, 1): B[p::2, q::2] = hh[i]*K*a[:, p, q]
            z = np.linalg.solve(np.eye(2*S) - B, np.tile(y, S)).reshape(S, 2); return z, y + (1 if out else -1)*hh[i]*(w_ @ np.einsum('ipq,iq->ip', a, z))
        y = np.array([1., (kappa + g)/za]) if not fin else np.array([1., -r0*(D - v0)/(2*abs(kappa) + 1)]) if kappa < 0 else np.array([r0*(2 + D - v0)/(2*kappa + 1), 1.])
        for i in range(mid): Y[i], y = step(i, y, True); c = abs(y).max(); Y[:i + 1] /= c; y = y/c
        o, y = y, np.array([1., -math.sqrt(-D/(2 + D))])
        for i in range(npan - 1, mid - 1, -1): Y[i], y = step(i, y, False); c = abs(y).max(); Y[i:] /= c; y = y/c
        c = o[0]/y[0]; Y[mid:] *= c; nrm = (W*(Y**2).sum(2)).sum(); return (o[1] - y[1]*c)*o[0]/nrm, Y/math.sqrt(nrm)
    out = []
    for fin in (False, True):
        D = D0
        for _ in range(9): dD, Y = solve(D, fin); D += dD
        out.append((D, Y, abs(dD/D)))
    (Dp, Yp, a), (Df, Yf, b) = out; o = Yp*Yf; dE = (W*dV*o.sum(2)).sum()/(W*o.sum(2)).sum(); return dE, max(abs(Dp/D0 - 1), a, b, abs((Df - Dp - dE)/D0))
def formula(r, za, S_):
    c, a, b = 1.257433*r, 1.090044*r, 1.068497*r; ge = .5772156649015329
    return -za**6*r*r/12*(math.log(b*za) + ge - 31/16) + za**6*r**4/18*(math.log(a*za) + ge + 2.5) + za**6*c**4/480 if S_ else za**6*(r*r/64 + c**4/480)
def three(mass, za=al, npan=200):
    r = rp*mass; L = math.sqrt(12)/r; a, b = dirac(-1, 2, za, L, npan), dirac(1, 2, za, L, npan); return a[0] - za**4*r*r/12 + za**5*157.5/L**3/24, b[0], max(a[1], b[1])
c = [(k, three(m, k*al)) for k in (.25, .5, 1.)]; q = {k: (z[0]/formula(rp*m, k*al, 1), z[1]/formula(rp*m, k*al, 0)) for k, z in c}
record('three_photons_formula', all(abs(2*q[.25][i] - q[.5][i] - 1) < 5e-4 for i in (0, 1)) and max(z[2] for _, z in c) < 1e-12, Dirac_over_formula={k: tuple(round(float(y), 6) for y in z) for k, z in q.items()}, precision=max(z[2] for _, z in c))
z, z2 = three(mr), three(mr, npan=300); E3 = float((z[1] - z[0])*mr*1e9); E3f = (formula(rp*mr, al, 0) - formula(rp*mr, al, 1))*mr*1e9; record('three_photon_exchange', abs(E3 + .0013) < 1e-4 and abs(z2[0]/z[0] - 1) < 1e-6, ours_Dirac=E3, formula=E3f, table='-0.0013(3)')
# ---- sum, 2P - 2S
out = {'two-photon exchange': -E2, 'three-photon exchange': E3, 'two-photon exchange with eVP': -E_eVP, 'two-photon exchange with muon SE, VP': -E_SE}; tab = dict(zip(out, (.0292, -.0013, .0006, .0004))); outR = dict(zip(out, (-E2R, E3, -E_eVPR, -E_SE)))
print(f"\n{'2P - 2S, meV':42s}{'here':>10s}{'table':>9s}"); [print(f'{k:42s}{z:10.5f}{tab[k]:9.4f}') for k, z in out.items()]; print(f"{'sum':42s}{sum(out.values()):10.5f}{sum(tab.values()):9.4f}\n  2S, meV: Friar {E_Fri:.5f}, recoil {E_rec:.6f}({u_rec:.6f}), polarizability {E_pol:.4f}({CH['unc_microeV']*1e-3:.4f}), in the review {E_polR:.4f}")
json.dump(dict(all_passed=OK[0], checks=RES, terms_meV=out, terms_with_polarizability_of_the_review_meV=outR, table_meV=tab, sum_meV=sum(out.values()), two_photon_2S=dict(Friar=E_Fri, recoil=E_rec, recoil_half_spread=u_rec, polarizability=E_pol, polarizability_unc=CH['unc_microeV']*1e-3, polarizability_of_the_review=E_polR, eVP_Born_photons=born_eVP[0], eVP_photons_published=pub, eVP_wave_function=w1*E2), form_factors=born, three_photons=dict(Dirac=E3, formula=E3f)), open(ROOT + '/results/muH_structure.json', 'w'), indent=1, default=float)
print('ALL PASS' if OK[0] else 'FAILURES'); sys.exit(0 if OK[0] else 1)
