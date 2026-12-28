#!/usr/bin/env python3
"""Recoil and finite size at relative order (Zal)^2 in the 1S hyperfine splitting for any masses: the elastic three-photon exchange with the proton form factors.
  delta_1 = (Zal)^2 [c - L ln(Zal)],   c = c_A + S,   L = Lp(y, mu) - 4/3 r1^2    (units m_r = 1, y = m/(m+M), r1 the Dirac radius; the Breit correction 3/2 is part of c)
c_A: scattering amplitude at threshold with a photon mass lam (nS_hfs_recoil_hard.c, five-dimensional integral), after subtraction of a2/lam^2 + 4 D2/lam + L ln(1/lam), D2 the two-photon constant;
S: soft operators in the 1S state minus the same operators in the threshold state (nS_hfs_recoil_soft.py).
The terms that vanish with lam start with lam ln^2(lam) and go to zero slowly. They are common to all form factors, so muonic hydrogen is taken relative to point particles, for which c is known (arXiv:2210.06420).
The inelastic three-photon exchange is not included.
Usage:  nS_hfs_recoil.py          analysis of the stored samples (results/nS_hfs_recoil_samples), about a minute
        nS_hfs_recoil.py sample   computes the missing samples first (delete a file to redo it); about 45 minutes on 10 cores"""
import json, math, os, subprocess, sys, tempfile
import numpy as np, mpmath as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); sys.path[:0] = [ROOT + '/calc', ROOT + '/checks']
from nS_hfs_recoil_twophoton import values, radii, ff
import nS_hfs_recoil_soft as soft
from nS_hfs_recoil_soft import S, Lp
RES, OK = {}, [True]
def record(name, passed, **info):
    RES[name] = dict(passed=bool(passed), **{k: str(z) for k, z in info.items()}); OK[0] &= bool(passed); print('PASS' if passed else 'FAIL', name, info, flush=True)
inp = {k: float(z['value']) for k, z in json.load(open(ROOT + '/calc/inputs.json')).items() if isinstance(z, dict)}; al, m, M = 1/inp['alpha_inv'], inp['m_mu_MeV'], inp['m_p_MeV']; hbarc = inp['h_Js']/(2*math.pi)*inp['c_m_s']/inp['e_C']*1e9
mr, rmu, kp, P, La, ln2 = m*M/(m + M), m/M, inp['mu_p'] - 1, 1e6, math.log(inp['alpha_inv']), math.log(2); fm = mr/hbarc                # fm: 1 fm in units 1/m_r
# ---- form-factor sets
d12 = math.sqrt(12); LZ = 35/8/(inp['r_Z_fm']*fm); PT = (0, 0., 1., 1.)
BR = (3, kp, 1., 1., (-.0578, 0, 0, 11.1, 13.6, 33.0, 0, 0, .15, 0, 0, 11.1, 19.6, 7.54, 0, 0)); AR = (3, kp, 1., 1., (3.439, -1.602, .068, 15.055, 48.061, 99.304, .012, 8.65, -1.465, 1.26, .262, 9.627, 0, 0, 11.179, 13.245))      # as in H_hfs_lib.py
MU = {'point': PT, 'dipole, r_Z = 1.054': (1, kp, LZ, LZ), 'dipole 0.71 GeV^2': (1, kp, math.sqrt(.71e6)/mr, math.sqrt(.71e6)/mr), 'dipoles, r_E and r_M': (1, kp, d12/(inp['r_p_fm']*fm), d12/(inp['r_M_p_fm']*fm)), 'Bradford et al. 2006': BR, 'Arrington et al. 2007': AR, 'dipole, kappa = 0': (1, 0., LZ, LZ)}
# the same three shapes with two Zemach radii: G(Q c), c = r_Z(new)/r_Z(old), so that the coefficient of (Q^2/4M^2)^k gets c^2k
import H_hfs_lib as HL
RZ2 = (1.01, inp['r_Z_fm'])          # fm
def stretched(q, rz0, rz): c2 = (rz/rz0)**2; return q[:4] + (tuple(a*c2**(i % 8 + 1 if i % 8 < 3 else i % 8 - 2) for i, a in enumerate(q[4])),)
SH = {(k, rz): (1, kp, LZ*inp['r_Z_fm']/rz, LZ*inp['r_Z_fm']/rz) if q is None else stretched(q, HL.rZ(HL.FFS[k]), rz) for k, q in (('dipole, r_Z = 1.054', None), ('Bradford et al. 2006', BR), ('Arrington et al. 2007', AR)) for rz in RZ2}
def r_Z(mod): F1, F2 = ff(mod, (HL.Q/mr)**2, (1 + rmu)/rmu); t = HL.Q**2/(4*M*M); return -4/math.pi*float((HL.w/HL.Q**2*((F1 - t*F2)*(F1 + F2)/(1 + kp) - 1)).sum())*hbarc
K4 = (0., kp, -.5, 3.)
LC = (50., 100., 200., 400., 1000.)
CONF = {      # m/M, form-factor sets, (factor of the photon masses, seeds)
    'muH': (rmu, list(MU.values()), ((.25, range(1, 11)), (.0625, range(11, 21)))),
    'muH_two_radii': (rmu, [PT] + list(SH.values()), ((.25, range(601, 611)), (.0625, range(611, 621)))),
    'equal_masses': (1., [PT], ((.25, range(1, 11)), (.0625, range(11, 21)), (.04, range(401, 431)))), 'mass_ratio_0.3': (.3, [PT], ((.04, range(431, 461)),)),
    'static_proton': (.001, [PT, (1, kp, LZ, LZ), (1, 0., LZ, LZ)], ((.25, range(1, 11)), (.0625, range(501, 511)))),
    **{f'light_lepton_{r}': (r, [PT] + [(2, k, 400., 400.) for k in K4], ((.25, range(1, 11)),) + (((.0625, range(301, 309)), (.015625, range(311, 319))) if r == .01 else ((.0625, range(511, 521) if r == .003 else range(521, 531)),))) for r in (.01, .003, .001)},
    'cutoff': (.001, [PT] + [(2, k, L, L) for L in LC for k in (0., kp, 3.)], ((.25, range(321, 325)),)),
    'heavy_lepton': (1000., [PT] + [(2, k, 4., 4.) for k in K4], ((.25, range(1, 11)), (.0625, range(531, 541)), (.04, range(541, 561))))}
base, NPT, GEN, SAMP = np.array([.16, .11, .08, .055, .04, .028, .02, .01]), 1000003, 202153, ROOT + '/results/nS_hfs_recoil_samples'        # GEN: best of 61 by the P2 criterion
name = lambda c, f: f'{SAMP}/{c}_{f}.txt'
def sample():
    os.makedirs(SAMP, exist_ok=True); exe = tempfile.mkdtemp() + '/hard'; subprocess.run(['cc', '-O3', '-ffast-math', '-fno-finite-math-only', '-march=native', '-o', exe, ROOT + '/calc/nS_hfs_recoil_hard.c', '-lm'], check=True)
    def one(a): r, mods, f, s = a; return subprocess.run([exe, repr(r), str(s), str(NPT), '1', repr(f), str(GEN)], input='\n'.join(' '.join(repr(float(z)) if i else str(z) for i, z in enumerate(q[:4] + (q[4] if len(q) > 4 else ()))) for q in mods) + '\n', capture_output=True, text=True, check=True).stdout
    todo = [(c, f, s) for c, (r, mods, runs) in CONF.items() for f, seeds in runs if not os.path.exists(name(c, f)) for s in seeds]
    with ThreadPoolExecutor(max(1, (os.cpu_count() or 4)*2//3)) as ex: out = list(ex.map(lambda t: one((CONF[t[0]][0], CONF[t[0]][1], t[1], t[2])), todo))
    for c, f in dict.fromkeys((c, f) for c, f, s in todo): open(name(c, f), 'w').write(''.join(o for (cc, ff, s), o in zip(todo, out) if (cc, ff) == (c, f)))
def load(c, f):
    q = [list(map(float, l.split())) for l in open(name(c, f))]; n = int(max(z[0] for z in q)) + 1; return np.array([[z[1:] for z in q[i:i + n]] for i in range(0, len(q), n)])
# ---- limit lam -> 0
T = {'1': lambda l: 1 + 0*l, 'l': lambda l: l, 'lL': lambda l: l*np.log(l), 'lLL': lambda l: l*np.log(l)**2, 'lLLL': lambda l: l*np.log(l)**3, 'l2LL': lambda l: (l*np.log(l))**2, 'l2': lambda l: l*l, 'l2L': lambda l: l*l*np.log(l)}
FITS = ((('1', 'l', 'lL', 'lLL', 'lLLL'), .04), (('1', 'l', 'lL', 'lLL', 'l2', 'l2L'), .04), (('1', 'l', 'lL', 'lLL'), .0111))      # the first one is quoted, the others give the uncertainty of the extrapolation; without lam ln^3 lam the point-like limit is missed by 0.06 yY
def two(r, mod, lams):
    ls = (.08, .04, .02, .01, .005, .0025, .00125); v = values(r, mod, ls + tuple(lams)); B = np.array([[T[t](l) for t in ('1', 'l', 'lL', 'l2', 'l2L')] for l in ls]); return np.linalg.lstsq(B, v[:len(ls)], rcond=None)[0][0], v[len(ls):]
def gauss(t, n):
    """Student t of n seeds as the number of Gaussian standard deviations with the same probability"""
    return np.array([math.copysign(float(mp.sqrt(2)*mp.erfinv(1 - mp.betainc((n - 1)/2, .5, 0, (n - 1)/((n - 1) + z*z), regularized=True))), z) for z in t])
def curve(c, i):
    """samples of c_A(lam) + S for form-factor set i, L, D2, and the pulls of the two control variates"""
    r, mods, runs = CONF[c]; mod = mods[i]; y, mu = r/(1 + r), 1 + mod[1]; r1, rM = radii(mod, (1 + r)/r); L = Lp(y, mu) - 4/3*r1; s = S(y, mu, r1, rM); out, pull = [], []
    z, e = two(r, mod, np.concatenate([base*f for f, _ in runs])); a2 = 4 + 8*ln2 - 12*math.log(4/3)
    for j, (f, _) in enumerate(runs):
        a, l, n = load(c, f), base*f, len(mods); ee = e[8*j:8*j + 8]; out.append((l, a[:, i] - a[:, n] - a[:, n + 1 + i] + 4*(ee - z)/l - L*np.log(1/l) + s))
        for q in (a[:, n]*l*l - a2, a[:, n + 1 + i]*l/4 - ee): pull.append(gauss(q.mean(0)/(q.std(0, ddof=1)/len(q)**.5), len(q)))
    return out, L, z, pull
def limit(ds, fits=FITS, extra=None):
    """constant of each fit, all sets of photon masses together, weighted with the covariance of the independent seeds; [value, statistical error, spread of the fits]; extra: further coefficients of each set, independent of lam"""
    o = []; extra = extra or [()]*len(ds)
    for t, lm in fits:
        q, z = zip(*[((l[u], x[:, u]), g) for (l, x), g in zip(ds, extra) for u in [l <= lm*1.0001] if u.any()])
        if sum(len(l) for l, x in q) <= len(t) + len(z[0]): continue
        A = [np.array([T[k](l) for k in t] + [h + 0*l for h in g]).T for (l, x), g in zip(q, z)]; n = np.abs(np.concatenate(A)).max(0); A = [a/n for a in A]; W = []
        for l, x in q: C = np.atleast_2d(np.cov(x.T)); W.append(np.linalg.inv(.8*C + .2*np.diag(np.diag(C)))*len(x))             # damped correlations: few seeds
        G = np.linalg.pinv(sum(a.T @ w @ a for a, w in zip(A, W)), rcond=1e-14)[0]/n[0]; c = [x @ (w @ (a @ G)) for (l, x), a, w in zip(q, A, W)]; o.append((sum(z.mean() for z in c), sum(z.var(ddof=1)/len(z) for z in c)**.5))
    return o[0][0], o[0][1], max(abs(q[0] - o[0][0]) for q in o)
def job(a): return a, curve(*a)
z3 = 1.2020569031595942
def c_point(x):
    """point particles, m/M = x < 1, exact: Adkins, Gomprecht, Li, Shinn, arXiv:2210.06420, h_hfs and the 1S energy; harmonic polylogarithms H by Gauss-Legendre in t = x s^3"""
    gx, gw = np.polynomial.legendre.leggauss(60); s, w = (gx + 1)/2, gw/2
    def I(f, u): t = np.multiply.outer(u, s**3); return np.sum(f(t)*3*np.multiply.outer(u, s**2)*w, axis=-1)                    # int_0^u f(t) dt
    p, q, L = (lambda t: 1/(1 - t)), (lambda t: 1/(1 + t)), np.log
    H10, Hm10 = (lambda u: I(lambda t: p(t)*L(t), u)), (lambda u: I(lambda t: q(t)*L(t), u)); X = np.array(x); P2 = math.pi**2; l = math.log(x)
    H100, Hm100 = I(lambda t: p(t)*L(t)**2/2, X), I(lambda t: q(t)*L(t)**2/2, X); H20, Hm20 = I(lambda t: H10(t)/t, X), I(lambda t: Hm10(t)/t, X); Hm110, H1m10 = I(lambda t: q(t)*H10(t), X), I(lambda t: p(t)*Hm10(t), X)
    h = (2*P2*x*(x*x - 29)*(x - 1) + 144*P2*x*(x*x - 1)*ln2 - 72*x*x*(3*x*x - 11)*z3 + 8*P2*x*x*(x*x + 3)*l + 12*x*x*(x*x - 3)*l*l - 12*P2*(x + 1)**3*(x - 1)*math.log(1 - x) + 12*P2*(x - 1)**2*(x*x - 3)*math.log(1 + x)
         + 12*(x*x - 1)*(x*x - 10*x + 1)*H10(X) - 12*(x*x - 1)*(x*x + 10*x + 1)*Hm10(X) - 48*(x + 1)**2*(x*x + 2*x - 2)*H100 + 48*(x - 1)**2*(x*x - 2*x - 2)*Hm100 - 48*(x + 1)*(2*x**3 - 6*x*x + 3*x - 1)*H20
         + 48*(x - 1)*(2*x**3 + 6*x*x + 3*x + 1)*Hm20 + 144*(x + 1)*(x - 1)**3*Hm110 + 144*(x - 1)*(x + 1)**3*H1m10)/(9*P2*(1 - x*x)**2)
    return float(1.5 + 3/8*h + x/(1 + x)**2*(115/36 - 2*ln2))
c_series = lambda r, a, b, c: (lambda l, p: 1.5 + r/(1 + r)**2*(65/18 - 8*ln2 + r*(4.5/p*l*l + 13.5/p*l - l - 12*ln2 + a + (33*z3 + 23.25)/p) + r*r*(9/p*l*l + 27/p*l - 2*l - b*ln2 + c + (66*z3 + 46.5)/p)))(math.log(1/r), math.pi**2)      # Eq. (hfs-rec-tot) of hep-ph/0112267: printed with a, b, c = -13/12, 13, -4/3; corrected in 2210.06420 to 11/12, 12, -7/3
c_total = lambda r: c_series(r, -13/12, 13, -4/3)
c_ps = 3*(331/432 - ln2/4 - 17*z3/(8*math.pi**2) + 5/(12*math.pi**2))                                                                         # equal masses without annihilation, hep-ph/9901394: m al^6 [0.37632 - ln(al)/6]
c_lin = lambda r, k: 1.5 + r/(1 + k)*(65/18 + 13/18*k + 31/36*k*k - (8 + 2*k - k*k/4)*ln2)                                                    # first order in m/M, 2602.15616
def dirac_static(Lam):
    """static proton with a dipole charge and magnetization: Dirac equation, functions of nS_hfs_finite_size.py"""
    src = open(ROOT + '/calc/nS_hfs_finite_size.py').read(); G = {'__file__': ROOT + '/calc/nS_hfs_finite_size.py', '__name__': 'x'}; exec(src[:src.index('for n, b in ((1, 1.5)')], G); hfs, g = G['hfs'], G['g2']
    aa = np.array([.032, .016, .008, .004, .002]); d = np.array([(hfs(1, a, Lam/a, g) - hfs(1, a, None, g))/a for a in aa]) - 16/Lam**2*aa*np.log(aa); return 1.5 + np.linalg.solve(np.array([aa**0, aa, aa**2, aa**2*np.log(aa), aa**2*np.log(aa)**2]).T, d)[1]
def dirac_pauli(k, Lam=4.):
    """proton as a Dirac-Pauli particle in the field of a heavy lepton: Dirac equation, checks/check_dirac_pauli.py"""
    from check_dirac_pauli import Sys
    aa = np.array([8e-3, 4e-3, 2e-3, 1e-3, 5e-4]); L = Lp(1., 1 + k) - 16/Lam**2; d = np.array([(Sys(a, k, Lam, Lam, 1, .03).solve() - 1)/a + L*a*math.log(a) for a in aa]); return np.linalg.solve(np.array([aa**0, aa, aa**2, aa**2*np.log(aa), aa**2*np.log(aa)**2]).T, d)[1]
if __name__ == '__main__':
    if 'sample' in sys.argv[1:]: sample()
    # ---- soft operators
    pts = ((0., 1.), (0., 2.79), (.1, 1.), (.5, 1.), (.1012, 2.7928), (1., 2.7928), (.3, .5)); record('soft_logarithm', all(abs(-soft.tot(t, 1, *a) - Lp(*a)) < 1e-3 for a in pts for t in (soft.b1, soft.t)), note='1S state and threshold state against the coefficient of ln 2 in the 2S-1S difference')
    record('soft_logarithm_finite_size', abs(soft.tot(soft.b1, 1, 0., 1., 1., 0.) - soft.tot(soft.b1, 1, 0., 1.) - 4/3) < 2e-3); record('static_point', abs(S(0., 1.) - 1.5) < 3e-3, c=S(0., 1.))
    # ---- two-photon exchange
    for r in (.1126, .5): v = two(r, PT, (.01,))[0]; ex = -3/math.pi*r/(1 - r*r)*math.log(1/r); record(f'two_photon_point_{r}', abs(v/ex - 1) < 1e-4, value=v, closed=ex)
    v = two(1e-4, (1, kp, 5., 5.), (.01,))[0]; record('two_photon_Zemach', abs(v/(-35/4/5.) - 1) < 1e-3, value=v, closed=-35/4/5.)
    record('point_formula', abs(c_point(.98) - c_ps) < 1e-4 and abs(c_point(.003) - c_series(.003, 11/12, 12, -7/3)) < 1e-8, note='limit of equal masses and corrected series')
    # ---- three-photon exchange against known limits
    jobs = [(c, i) for c, q in CONF.items() for i in range(len(q[1]))]
    with ProcessPoolExecutor(8) as ex: CV = dict(ex.map(job, jobs)); refs = list(ex.map(dirac_pauli, K4)); st = ex.submit(dirac_static, LZ).result()
    pl = np.abs(np.array([p for v in CV.values() for p in v[3]])); record('control_variates',      # 3.37 standard deviations: t = 5 for 10 seeds
         pl.max() < 3.37 and np.median(pl) < 1., largest_pull=pl.max(), median_pull=np.median(pl))
    tab = {}
    def test(key, c, i, ref, acc):
        v, e, f = limit(CV[c, i][0]); u = math.hypot(e, f); tab[key] = (v, e, f, ref); record(key, abs(v - ref) < 2.5*u and u < acc, c='%.4f' % v, statistical='%.4f' % e, extrapolation='%.4f' % f, reference='%.4f' % ref)
    test('point_equal_masses', 'equal_masses', 0, c_ps, .02); test('point_muon_proton_masses', 'muH', 0, c_point(rmu), .02); test('static_dipole', 'static_proton', 1, st, .03); test('static_dipole_kappa_0', 'static_proton', 2, st, .03)
    v, e, f = limit(CV['muH', 0][0]); record('point_printed_total_excluded', abs(v - c_total(rmu)) > 2.5*math.hypot(e, f), c='%.4f' % v, printed_total='%.4f' % c_total(rmu), exact='%.4f' % c_point(rmu))
    for r in (.01, .003, .001): test(f'point_{r}', f'light_lepton_{r}', 0, c_point(r), .01)
    # the slow terms are the same function of lam times yY for every mass ratio: all point-like runs together leave no constant
    v, e, f = limit([(l, (x - ref)*(1 + r)**2/r) for c, r, ref in (('equal_masses', 1., c_ps), ('mass_ratio_0.3', .3, c_point(.3)), ('muH', rmu, c_point(rmu)), ('light_lepton_0.01', .01, c_point(.01)), ('light_lepton_0.003', .003, c_point(.003))) for l, x in CV[c, 0][0]]); record('point_all_mass_ratios', abs(v) < 2.5*math.hypot(e, f) and math.hypot(e, f) < .05, constant='%.4f' % v, statistical='%.4f' % e, extrapolation='%.4f' % f, reference=0)
    test('point_mass_ratio_0.3', 'mass_ratio_0.3', 0, c_point(.3), .02)
    # first order in m/M with an anomalous moment: [c(kappa) - c(0)]/yY for three r, one fit with the terms r and r ln r (or r ln^2 r) and the same slow terms for the three r
    # the reference holds for a point proton, the runs for a dipole cut-off 400 m_r: difference from the runs with other cut-offs, (a + b ln Lam)/Lam, for any kappa from mu [c(kappa) - c(0)] = A kappa + B kappa^2
    rr = (.01, .003, .001); yY = lambda r: r/(1 + r)**2; cc = [CV['cutoff', i][0][0][1] for i in range(16)]; d = lambda a, j: ((cc[1 + 3*a + j] - cc[1 + 3*a])/yY(.001))[:, 3:7].mean()
    def cut(k, sel):
        AB = np.linalg.solve([[kp, kp*kp], [3., 9.]], [[(1 + z)*(d(a, j) - d(3, j)) for a in sel] for j, z in ((1, kp), (2, 3.))]); L = np.array([LC[a] for a in sel]); return np.linalg.solve(np.array([1 + 0*L, 1/L, np.log(L)/L]).T, AB.T @ [k, k*k]/(1 + k))[0]
    for i, k in list(enumerate(K4, 1))[1:]:
        ds = [(r, l, (x - x0)/yY(r)) for r in rr for (l, x), (_, x0) in zip(CV[f'light_lepton_{r}', i][0], CV[f'light_lepton_{r}', 1][0])]; v, e, f = limit([z[1:] for z in ds], extra=[(z[0], z[0]*math.log(z[0])) for z in ds]); f2 = limit([z[1:] for z in ds], extra=[(z[0]*math.log(z[0])**2,) for z in ds])[0] - v
        h, h2 = cut(k, (1, 2, 3)), cut(k, (2, 3, 4)); u = math.sqrt(e*e + f*f + f2*f2 + (h - h2)**2); ref = c_lin(1., k) - c_lin(1., 0.); record(f'first_order_in_m_over_M_kappa_{k:.2f}', abs(v + h - ref) < 2.5*u and u < .5, coefficient='%.3f' % (v + h), unc='%.3f' % u, reference='%.3f' % ref, parts=dict(cutoff_400='%.3f' % v, to_point='%.3f' % h, stat='%.3f' % e, tail='%.3f' % f, mass_terms='%.3f' % f2, to_point_spread='%.3f' % (h2 - h)))
    for i, (k, c0) in enumerate(zip(K4, refs), 1): test(f'heavy_lepton_kappa_{k:.2f}', 'heavy_lepton', i, c0, .3)
    # ---- muonic hydrogen, relative to point particles
    out = {}; y = rmu/(1 + rmu); con = lambda r1: 4/3*r1*(.5772156649015329 - 1 + math.log(2*5.274565/d12*math.sqrt(r1)) + .25) if r1 else 0.
    for i, (n, mod) in enumerate(MU.items()):
        if not i: continue
        ds, L, D2, _ = CV['muH', i]; v, e, f = limit([(l, x - x0) for (l, x), (_, x0) in zip(ds, CV['muH', 0][0])]); c = c_point(rmu) + v; direct = limit(ds)[0]; r1, rM = radii(mod, (1 + rmu)/rmu); rE = math.sqrt(r1 + 1.5*mod[1]*y*y)/fm
        out[n] = dict(c=c, c_direct=direct, stat=e, extrapolation=f, L=L, two_photon=D2, r_E_fm=rE, r_M_fm=math.sqrt(rM)/fm, constant_ppm=(c - 1.5)*al*al*P, total_ppm=(c - 1.5 + L*La)*al*al*P, unc_ppm=math.sqrt(e*e + f*f + (direct - c)**2)*al*al*P)
        print(f"{n:24s} r_E = {rE:.3f} fm  c = {c:.4f}({math.hypot(e, f):.4f}), directly {direct:.4f}  L = {L:.4f}  beyond the Breit correction: constant {out[n]['constant_ppm']:.2f}, with the logarithm {out[n]['total_ppm']:.2f} ppm")
    # ---- dependence on the Zemach radius at fixed shape
    record('two_radii', all(abs(r_Z(q) - rz) < 2e-4 for (k, rz), q in SH.items()), r_Z=[round(r_Z(q), 4) for q in SH.values()]); rad = {k: {} for k, rz in SH}
    for i, ((k, rz), mod) in enumerate(SH.items(), 1):
        ds, L, D2, _ = CV['muH_two_radii', i]; v, e, f = limit([(l, x - x0) for (l, x), (_, x0) in zip(ds, CV['muH_two_radii', 0][0])]); rad[k][f'{rz}'] = dict(total_ppm=(c_point(rmu) + v - 1.5 + L*La)*al*al*P, unc_ppm=math.hypot(e, f)*al*al*P, L=L)
    lo, hi = map(str, RZ2); slope = {k: (z[hi]['total_ppm'] - z[lo]['total_ppm'])/(RZ2[1] - RZ2[0]) for k, z in rad.items()}; ms = sum(slope.values())/3; a, b = rad['dipole, r_Z = 1.054'][hi], out['dipole, r_Z = 1.054']
    record('two_radii_same_dipole', abs(a['total_ppm'] - b['total_ppm']) < 2.5*math.hypot(a['unc_ppm'], b['unc_ppm']), here=a, there=b['total_ppm']); record('slope_in_r_Z_common_to_all_shapes', max(abs(z/ms - 1) for z in slope.values()) < .2, ppm_per_fm=slope); print('at two Zemach radii:', rad, slope)
    json.dump(dict(all_passed=OK[0], checks=RES, two_radii=dict(r_Z_fm=RZ2, sets=rad, slope_ppm_per_fm=slope, slope=ms), muH=out, limits=tab, c_point_muH=c_point(rmu)), open(ROOT + '/results/nS_hfs_recoil.json', 'w'), indent=1); print('ALL PASS' if OK[0] else 'FAILURES'); sys.exit(0 if OK[0] else 1)
