#!/usr/bin/env python3
"""Off-forward two-photon exchange (TPE) in muonic hydrogen.
1. S levels, static dipole polarizabilities of the proton, from the BChPT fit of the Compton data (project ComptonBChPT): once-subtracted dispersion relation in t; spectral function of Hagelstein, 1710.00874, Eq. (ImM).
   Leading logarithm: 4 pi al (Zal) m_r alpha_E1 ln(2 n m/(Zal m_r)) phi_nS(0)^2. Eq. (19) of Antognini, Hagelstein, Pascalutsa, 2205.10076, is printed without the factor pi m_r.
2. Neutral-pion exchange in the hfs, included in hfs_scaling.py. Formula of Hagelstein, Miskimen, Pascalutsa, 1512.03765, Eq. (pionHFS), with the opposite overall sign, that of Huong, Kou, Moussallam, 1511.06255:
   it follows from the pi0 pole of the backward spin polarizability, given in the same review. pi0 mu mu vertex normalized to the standard-model pi0 -> e+ e-.
3. Size of the remaining terms in the hfs. The forward TPE is subtracted throughout."""
import cmath, json, math, os, sys
import numpy as np
from mpmath import clsin, polylog
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); RES, OK = {}, [True]
def record(name, passed, **info):
    RES[name] = dict(passed=bool(passed), **{k: str(z) for k, z in info.items()}); OK[0] &= bool(passed); print('PASS' if passed else 'FAIL', name, info, flush=True)
raw = {k: z for k, z in json.load(open(ROOT + '/calc/inputs.json')).items() if isinstance(z, dict)}; inp = {k: float(z['value']) for k, z in raw.items() if z.get('value') is not None}
al, me, m, M = 1/inp['alpha_inv'], inp['m_e_MeV'], inp['m_mu_MeV'], inp['m_p_MeV']; hbarc = inp['h_Js']/(2*math.pi)*inp['c_m_s']/inp['e_C']*1e9; red = lambda a, b=M: a*b/(a + b); mr = red(m); ueV, P, ln = 1e12, math.pi, math.log
aE, bM = inp['alpha_E_p_fit_fm3']/hbarc**3, inp['beta_M_p_fit_fm3']/hbarc**3; X, W = np.polynomial.legendre.leggauss(40)
def integral(f, edges):
    """over ln q, Gauss-Legendre on panels"""
    e = np.log(np.unique(edges)); return sum((b - a)/2*(W*f(np.exp((b - a)/2*X + (a + b)/2))).sum() for a, b in zip(e[:-1], e[1:]))
# ---- 1. S levels
def ImV(t, a, b):
    """discontinuity of the TPE potential for a static source with polarizabilities a, b and a muon at threshold"""
    x = t/(4*m*m); y = np.sqrt(np.abs(1 - x)); s = np.sqrt(x); g = np.where(x < 1, np.arccos(np.minimum(s, 1)), np.arccosh(np.maximum(s, 1)))/y
    return P*al*m/(6*(1 - x)**3)*((a + b)*x*(10 - x + 6*x*x) - 3*s*((4 - 7*x + 10*x*x - 2*x**3)*a + x*(5 - 2*x + 2*x*x)*b)*g)
def level(n, l, a, b, g=al*mr, ff=lambda t: 1.):
    """shift, MeV; <exp(-q r)/r> with Coulomb wave functions, g = Zal m_r, minus 4 pi phi(0)^2/q^2 (forward part)"""
    w = {(1, 0): lambda q: 4*g**3/(q + 2*g)**2, (2, 0): lambda q: g**3*(2*q*q + g*g)/(4*(q + g)**4), (2, 1): lambda q: g**5/(4*(q + g)**4)}[n, l]; sub = 4*g**3/n**3 if l == 0 else 0
    return integral(lambda q: 2*q*q*ImV(q*q, a, b)*(w(q) - sub/q**2)*ff(q*q), np.concatenate([g*10.**np.arange(-6, 3, .5), 2*m*np.array([.03, .1, .3, .6, .8, .9, 1, 1.1, 1.2, 1.5, 2, 4, 8, 16, 1e2, 1e3, 1e4, 1e6])]))/(4*P**2)
log = lambda n, a, g=al*mr: 4*al*g**4/n**3*a*ln(2*n*m/g)                                                        # = 4 pi al g a ln(2 n m/g) phi^2, phi^2 = g^3/(pi n^3)
for n in (1, 2):
    gs = np.array([1, .1])*1e-4*m; slope = (level(n, 0, aE, bM, gs[0])/gs[0]**4 - level(n, 0, aE, bM, gs[1])/gs[1]**4)/ln(.1)
    record(f'logarithm_{n}S', abs(slope*n**3/(4*al*aE) - 1) < 3e-3, coefficient_over_formula=float(slope*n**3/(4*al*aE)))            # shift/g^4 = -c ln g + ...
nuc = {'muD': (1, 1875.612928, .6314, -.541, -.403), 'mu3H': (1, 2808.921112, .139, -.128, -.095), 'mu3He': (2, 2808.391586, .149, -1.950, -1.403), 'mu4He': (2, 3727.379378, .0683, -.925, -.665)}      # Z, M, alpha_E1, logarithm, complete integral (meV): 1710.00874, Eqs. (result2), (numresult)
z = {k: (-log(2, a/hbarc**3, Z*al*red(m, M_))*1e9, (level(2, 1, a/hbarc**3, 0, Z*al*red(m, M_)) - level(2, 0, a/hbarc**3, 0, Z*al*red(m, M_)))*1e9) for k, (Z, M_, a, *_) in nuc.items()}
record('nuclei_of_1710_00874', all(abs(z[k][i] - nuc[k][3 + i]) < 6e-4 for k in nuc for i in (0, 1)), meV={k: (round(a, 4), round(b, 4)) for k, (a, b) in z.items()})
zb = {k: (level(2, 1, a/hbarc**3, b/hbarc**3, Z*al*red(m, M_)) - level(2, 0, a/hbarc**3, b/hbarc**3, Z*al*red(m, M_)))*1e9 for k, b in (('muD', .072), ('mu3He', 5.7e-3)) for Z, M_, a, *_ in [nuc[k]]}      # beta_M1 of Carlson et al., quoted there
record('nuclei_with_beta_M1', abs(zb['muD'] + .398) < 6e-4 and abs(zb['mu3He'] + 1.395) < 6e-4, meV={k: round(float(b), 4) for k, b in zb.items()}, thesis=(-.398, -1.395))
L = lambda **k: (level(2, 1, aE, bM, **k) - level(2, 0, aE, bM, **k))*ueV; full, lead = L(), -log(2, aE)*ueV; onlyE = (level(2, 1, aE, 0) - level(2, 0, aE, 0))*ueV
print(f'2P - 2S, micro-eV: logarithm {lead:.3f}, complete {full:.3f} (alpha_E1 alone {onlyE:.3f}; 1710.00874 prints -0.138, incompatible with its own values for the nuclei)')
soft = {La: L(ff=lambda t: 1/(1 + t/La**2)**2) for La in (300, 500, 840)}; cd = {E: al*(al*mr)**4/4*aE*(1/6 + ln(2*mr*al**2/E))*ueV for E in (200, 300, 450)}   # proton structure at sqrt(t) = Lambda; Coulomb distortion, 2212.13782, Eq. (99), with one excitation energy
unc = abs(lead - full); record('estimates_within_uncertainty', all(abs(v - full) < unc for v in (*soft.values(), *cd.values())), dipole={k: round(v, 3) for k, v in soft.items()}, Coulomb_distortion={k: round(v, 3) for k, v in cd.items()}, uncertainty=unc)
uab = (abs(level(2, 1, 1, 0) - level(2, 0, 1, 0))*raw['alpha_E_p_fit_fm3']['unc'] + abs(level(2, 1, 0, 1) - level(2, 0, 0, 1))*raw['beta_M_p_fit_fm3']['unc'])/hbarc**3*ueV      # added linearly: the fit errors are anticorrelated, the two terms have opposite signs
rp = inp['r_p_fm']/hbarc; ge = .5772156649015329; r1, r2, r4 = 1.090044*rp, 1.068497*rp, 1.257433*rp                  # 2212.13782, Eqs. (101), (102): elastic three-photon exchange
el = lambda u: al**6*(u*(u*u*rp*rp/64 + u**4*r4**4/480) + u**3*rp*rp/12*(ln(u*r2*al) + ge - 31/16) - u**5*rp**4/18*(ln(u*r1*al) + ge + 2.5) - u**5*r4**4/480)*1e9
record('three_photon_line_of_2212_13782_is_elastic', abs(el(mr) + .0013) < 1e-4, reduced_mass=el(mr), muon_mass=el(m), table=-.0013)           # no polarizability in it, "Coulomb distortion" is 0.0 there
# ---- 2. pi0 exchange
mpi, F, gA = inp['m_pi0_MeV'], inp['F_pi_MeV'], inp['g_A']
def C(s, ml): b = cmath.sqrt(1 - 4*ml*ml/(s + 1e-9j)); return ((complex(polylog(2, (b - 1)/(b + 1))) + P*P/3 + cmath.log((b + 1)/(b - 1))**2/4)/b).real                   # 1511.06255, Eq. (C_l)
A = lambda s, ml: inp['ReA_pi0_ee'] - C(mpi**2, me) + 3*ln(ml/me) + C(s, ml)                                       # the counterterm is the same for e and mu
def pion(ml, cut=None, const=False, add=0.):
    """1S hfs, MeV, leading order in Zal: phi^2 (8 g/pi) (4 lam/3) int dq A(-q^2)/(q^2 + m_pi^2), lam = al^2 g_A/(8 pi^2 F^2)"""
    g = al*red(ml); f = lambda q: q*(add + np.array([A(-(1e-3 if const else z*z), ml) for z in q]))/(q*q + mpi**2)*(1 if cut is None else 1/(1 + q*q/cut**2))
    return g**3/P*8*g/P*4/3*al**2*gA/(8*P*P*F*F)*integral(f, np.concatenate([ml*10.**np.arange(-6, 0, 1.), mpi*10.**np.arange(-3, 9, .5)]))
A0 = A(-1e-3, m); pi = {k: pion(m, k)*ueV for k in (None, 1300, 700)}; con = pion(m, const=True)*ueV; EF = 8/3*al**4*mr**3*inp['mu_p']/(m*M)*ueV; EH = 8/3*al**4*red(me)**3*inp['mu_p']/(me*M)*ueV; piH = pion(me)*ueV/EH*1e6
uc = max(abs(pi[1300] - v) for v in pi.values()); uA = mpi/M*5*EF*1e-6                    # cutoff (covers the damping of the loop by the form factor of the pion, -0.6 ppm); recoil of the proton, m_pi/M of 5 ppm, not calculated. Coulomb photon outside with the off-shell vertex and between the other two: +0.30 - 0.25 = +0.05 ppm
E1, uE = pi[1300], math.hypot(uc, uA); dppm = E1/EF*1e6 - mr/red(me)*piH
th = math.asin(mpi/(2*m)); I_ = math.tan(th)*float(clsin(2, 2*th) - P*ln(math.tan(th/2))); printed = lambda a: -EF*M*gA/F*mr/(2*P*inp['mu_p']*mpi)*al**2*m/(2*P**2*F)*(a + I_)        # 1512.03765, Eq. (pionHFS), F(0) = al^2 m a/(2 pi^2 F_pi)
record('formula_of_1512_03765', abs(I_ - 3.4634) < 1e-4 and abs(printed(-4.)/8 - .02) < 5e-3 and abs(-printed(A0)/pi[None] - 1) < 1e-3, integral=I_, value_2S_with_its_input=printed(-4.)/8, minus_formula_over_here=-printed(A0)/pi[None])
gp = -al*gA/(2*P*P*F*F*mpi**2); q_ = .05; tail = 4/3*al**2*gA/(8*P*P*F*F)/mpi**2*(A(-q_*q_, m) - A(-q_*q_/100, m))/(.9*q_)*12/P**2; cl = -al*gp/m            # coefficient of 1/r^6 in E(F=1) - E(F=0): from the vertex, and from E.B of the Coulomb and the magnetic dipole field of a static muon, H = pi gamma_pi sigma_p.grad(E.B)
record('sign_from_gamma_pi', abs(gp*hbarc**4*1e4 + 46.04) < .1 and abs(tail/cl - 1) < 5e-3, gamma_pi_pole=gp*hbarc**4*1e4, printed_there=-46.04, tail_over_classical=tail/cl)
# spin polarizabilities without the pole: H = 4 pi [g_M1E2 s_i E_ij H_j - g_E1M2 s_i H_ij E_j]; in an S state the tail is -4 al g_M1E2/(m r^6) for E(F=1) - E(F=0), the pole has g_M1E2 = gamma_pi/4, g_E1M2 = -gamma_pi/4
c_, w_ = np.polynomial.legendre.leggauss(8); f_ = np.arange(8)*P/4; dirs = [(np.array([math.sqrt(1 - c*c)*math.cos(f), math.sqrt(1 - c*c)*math.sin(f), c]), wi/16) for c, wi in zip(c_, w_) for f in f_]; e3 = np.array([0, 0, 1.])
Ej, Hj = lambda x: x/np.linalg.norm(x)**3, lambda x: 3*x*x[2]/np.linalg.norm(x)**5 - e3/np.linalg.norm(x)**3; grad = lambda V, x: (lambda D: (D + D.T)/2)(np.array([(V(x + 1e-4*u) - V(x - 1e-4*u))/2e-4 for u in np.eye(3)]))
av = [sum(wi*(grad(U, x) @ V(x))[2] for x, wi in dirs) for U, V in ((Ej, Hj), (Hj, Ej))]; record('S_state_tail_is_gamma_M1E2', abs(av[0] + 2) < 1e-5 and abs(av[1]) < 1e-5, M1E2=av[0], E1M2=av[1])
gME = {k: (inp[f'gamma_M1E2_{k}_fm4'], raw[f'gamma_M1E2_{k}_fm4']['unc']) for k in ('chpt', 'DR', 'fit')}
nonpole = {k: dict(tail_over_pole=4*g/(gp*hbarc**4)) for k, (g, _) in gME.items()}; print('tail of the spin polarizabilities without the pole, relative to the pole:', {k: round(z['tail_over_pole'], 3) for k, z in nonpole.items()})       # its dependence on the momentum transfer in the hfs: three_photon.py
aF, bF = inp['alpha_E_p_fm3']/hbarc**3, inp['beta_M_p_fm3']/hbarc**3; Lpdg = (level(2, 1, aF, bF) - level(2, 0, aF, bF))*ueV; print(f'Lamb shift with alpha, beta of the PDG {Lpdg:.3f}')
record('pion_against_literature', abs(E1/8 + .09) < .06 and abs(con*(-6.1)/A0/1e3 + .0017) < 2e-4, here_2S=E1/8, Huong_et_al='-0.09(6)', constant_vertex_1S=con, Dorokhov_et_al='-1.7, the constant vertex alone')
print(f'pi0: A_mu(0) = {A0:.2f}; 1S {E1:.2f}({uE:.2f}) micro-eV = {E1/EF*1e6:.1f} ppm, 2S {E1/8:.3f}; H {piH:.5f} ppm; change of the prediction scaled from H {dppm:.1f} ppm')
# ---- 3. rest of the hfs: three_photon.py
json.dump(dict(all_passed=OK[0], checks=RES, Lamb_microeV=full, Lamb_unc_microeV=math.hypot(unc, uab), Lamb_log_microeV=lead, Lamb_alphaE_microeV=onlyE, shift_nS_microeV={n: level(n, 0, aE, bM)*ueV for n in (1, 2)}, log_nS_microeV={n: log(n, aE)*ueV for n in (1, 2)}, printed_formula_with_m_r_microeV=log(2, aE)*ueV/P, dipole=soft, Coulomb_distortion=cd,
               pion=dict(A_mu_0=A0, E1_microeV=E1, unc_microeV=uE, unc_cutoff_microeV=uc, unc_recoil_microeV=uA, unc_ppm=uE/EF*1e6, E2_microeV=E1/8, ppm=E1/EF*1e6, H_ppm=piH, scaled_change_ppm=dppm, cutoffs={str(k): v for k, v in pi.items()}, gamma_pi_pole=gp*hbarc**4*1e4, nonpole=nonpole), Lamb_PDG_microeV=Lpdg, Lamb_unc_polarizabilities_microeV=uab), open(ROOT + '/results/offforward_tpe.json', 'w'), indent=1)
print('ALL PASS' if OK[0] else 'FAILURES'); sys.exit(0 if OK[0] else 1)
