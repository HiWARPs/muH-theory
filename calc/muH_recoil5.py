"""Recoil correction of order (Z alpha)^5 (m/M) m (Salpeter term), exact in m/M, in the frozen split; muonic-hydrogen Lamb
shift E(2P_1/2) - E(2S_1/2) at the hyperfine centroid.

Notation (Antognini-Hagelstein-Pascalutsa review): m = muon, M = proton, m_r = mM/(m+M), Z alpha, mu = m/M.
Bjorken-Drell, natural units; reduction in the rest frame of P (u = (1,0,0,0), k_perp = (0,k)).
Frozen split (paper Secs. II, IV): K = K_C + K_R, G_0 -> G_C + G_R;
  K_C = V(q) uslash x uslash (Coulomb photon of the covariant Coulomb gauge w.r.t. u, exact Dirac vertices);
  K_R contains the transverse photon of the same gauge, retarded (u.q != 0): U_T = -4 pi Z alpha alpha_1^i alpha_2^j P_ij /(q0^2-q^2+i0);
  G_C = -(i/8)(s-(M-m)^2)/s N(P)/(phat^2 + k_perp^2), N = 2(W+m+M) Pi_+ - 2(W-m-M) Pi_-   [Eqs. (GC), (Ncal)].
Normalization as in calc/muH_recoil.py: -i K -> potential U (energy), g = i G for propagators, so that an instantaneous box
reads Delta E = Int d^3q/(2pi)^3 U(q)^2 g(q) |phi(0)|^2 in the scattering approximation; g_C^{++} = 2 m_C/(phat^2 - q^2).
Units of the results: P = m_r^3 (Z alpha)^5/(pi n^3 m M) = (m/M)(Z alpha)^5 m (m_r/m)^3/(pi n^3)  (Eides' prefactor).

Organization as in Eides, Grotch, Shelyuto (hep-ph/0002158, Sec. "Recoil corrections of order (Z alpha)^5(m/M)m"):
 (CC) K_C (G_ET + G_X - G_C) K_C at threshold: box + crossed box with two K_C photons, minus the frozen iteration.
 (TT) K_T G_0 K_T = K_T G_R K_T + K_T G_C^{--} K_T (retarded transverse photons): hard part (scattering approximation) +
      soft part (the -- sector = seagull x seagull, operator C/r^3), matched with a momentum cutoff lambda.
 (CT) one retarded transverse photon, convection currents from G_R, Coulomb ladder (K_C G_C^full) during its flight:
      NR retarded operator; Delta E^< (k < sigma, Bethe logarithm) + Delta E^> (k > sigma, first order in (H-E)/k).
 Bethe logarithms: Sturmian representation of the Coulomb Green's function (the l-channel Green's function of the frozen
      zeroth order at the level, m_C(W_n) -> m_r), summed in closed form (Lerch transcendent), integrated over k.
Writes results/muH_recoil5.json (incrementally) and results/muH_recoil5.log; exits non-zero if any check fails. Runtime ~6.5 min
(MUH5_FAST=1 skips the Bethe-log quadrature for development only and marks the JSON FAST_MODE_NOT_FOR_RESULTS).
"""
import json, os, sys, time
import numpy as np
import sympy as sp
import mpmath as mp
from sympy.physics.hydrogen import R_nl

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
os.makedirs(RES, exist_ok=True)
JSON = os.path.join(RES, 'muH_recoil5.json')
LOG = open(os.path.join(RES, 'muH_recoil5.log'), 'w')
T0 = time.time()
out = {'script': 'calc/muH_recoil5.py', 'checks': {}, 'not_derived': [], 'discrepancies': []}
ok = True


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


def save():
    out['runtime_s'] = round(time.time() - T0, 1)
    out['passed'] = bool(ok)
    json.dump(out, open(JSON, 'w'), indent=1, default=str)


def chk(name, cond, info=''):
    global ok
    ok &= bool(cond)
    out['checks'][name] = bool(cond)
    say(('PASS ' if cond else 'FAIL ') + name + (('   [' + info + ']') if info else ''))
    save()


def section(t):
    say('\n' + '=' * 100 + '\n' + t + f'   (t = {time.time() - T0:.0f} s)\n' + '=' * 100)


# ================================================================================================================
section('(0) inputs (calc/inputs.json, CODATA 2022)')
inp = json.load(open(os.path.join(HERE, 'inputs.json')))
alpha_num = 1 / mp.mpf(inp['alpha_inv']['value'])
m_mu, m_p, Z_num = mp.mpf(inp['m_mu_MeV']['value']), mp.mpf(inp['m_p_MeV']['value']), inp['Z_muH']['value']
out['inputs'] = {k: inp[k] for k in ('alpha_inv', 'm_mu_MeV', 'm_p_MeV', 'Z_muH')}
say('alpha^-1 =', inp['alpha_inv']['value'], ' m_mu =', m_mu, 'MeV  m_p =', m_p, 'MeV')

m, M, Za, lk0 = sp.symbols('m M Zalpha lnk0', positive=True)
n, l = sp.symbols('n l', positive=True, integer=True)
mr = m * M / (m + M)
mu_ = sp.Symbol('mu', positive=True)                       # mu = m/M
PREF = mr**3 * Za**5 / (sp.pi * n**3 * m * M)
Hn = sp.harmonic(n)

# ================================================================================================================
section('(1) benchmark: Salpeter formula (Eides Eq. totrecza5lamb; Pachucki et al. arXiv:2212.13782) for muH')
# Eides, Grotch, Shelyuto, hep-ph/0002158, REVIEW.TEX lines 4955-4967, Eq. (totrecza5lamb), coefficient of P:
massLog = -2 * (M**2 * sp.log(m / mr) - m**2 * sp.log(M / mr)) / (M**2 - m**2)
E_eides_S = (sp.Rational(2, 3) * sp.log(1 / Za) + sp.Rational(14, 3) * (sp.log(2 / n) + Hn + (2 * n - 1) / (2 * n))
             - sp.Rational(1, 9) + massLog) - sp.Rational(8, 3) * lk0
E_eides_L = -sp.Rational(8, 3) * lk0 - 7 / (3 * l * (l + 1) * (2 * l + 1))
# Pachucki et al., arXiv:2212.13782 (source muonic_codata4.tex, \label{46} and \label{47}), nuclear spin I = 1/2:
I_nuc = sp.Rational(1, 2)
a_n_S = -2 * (sp.log(2 / n) + Hn + 1 - 1 / (2 * n))
a_n_L = 1 / (l * (l + 1) * (2 * l + 1))
E_pach_S = (sp.Rational(2, 3) * sp.log(1 / Za) - sp.Rational(8, 3) * lk0 - sp.Rational(1, 9) - sp.Rational(7, 3) * a_n_S
            - 2 * sp.log(1 + m / M) + m**2 / (M**2 - m**2) * sp.log(M / m) * (2 + I_nuc * (2 * I_nuc - 1)))
E_pach_L = -sp.Rational(8, 3) * lk0 - sp.Rational(7, 3) * a_n_L
diffS = sp.simplify(sp.expand_log(E_eides_S - E_pach_S, force=True))
chk('(1a) Eides Eq. (totrecza5lamb) = Pachucki et al. Eq. \\label{46} symbolically in m, M, n (l = 0)', diffS == 0, str(diffS))
chk('(1b) same for l > 0 (symbolic l)', sp.simplify(E_eides_L - E_pach_L) == 0)
out['formulas'] = {'units_P': 'm_r^3 (Z alpha)^5/(pi n^3 m M)', 'Eides_totrecza5lamb_l0': str(E_eides_S),
                   'Eides_totrecza5lamb_l_gt_0': str(E_eides_L), 'Pachucki_eq46_l0': str(E_pach_S),
                   'Pachucki_eq46_l_gt_0': str(E_pach_L)}
LIT = {'lnk0_2S_Pachucki': ('2.8117698931', 'Pachucki et al. arXiv:2212.13782, \\label{40}'),
       'lnk0_2P_Pachucki': ('-0.0300167089', 'Pachucki et al. arXiv:2212.13782, \\label{41}'),
       'lnk0_EGS_TableI': ({'1S': '2.984128555765498', '2S': '2.811769893120563', '2P': '-0.030016708630213',
                            '3S': '2.767663612491822', '3P': '-0.038190229385312', '3D': '-0.005232148140883'},
                           'Eides-Grotch-Shelyuto hep-ph/0002158 Table I (from Drake-Swainson)'),
       'Antognini2013_item22': ('-0.04497 meV', 'Antognini et al. arXiv:1208.2637, Table 1, item #22 "Rel. RC (Z alpha)^5" '
                                '(attributed there to Indelicato 2012 Eq. (88) and Eides et al.)')}
out['literature'] = {k: {'value': v[0], 'source': v[1]} for k, v in LIT.items()}


def numeric_E(expr, nv, lv, lnk):
    sub = {m: m_mu, M: m_p, Za: Z_num * alpha_num, n: nv, lk0: lnk}
    if lv is not None:
        sub[l] = lv
    e = (PREF * expr).subs(sub)
    return mp.mpf(str(sp.N(e.rewrite(sp.log), 40))) * mp.mpf(10)**9      # MeV -> meV


def lamb(ES, EL, l2S, l2P):
    return numeric_E(EL, 2, 1, l2P) - numeric_E(ES, 2, None, l2S)


L_bench = lamb(E_eides_S, E_eides_L, sp.Float('2.8117698931', 30), sp.Float('-0.0300167089', 30))
say('muH Lamb shift, Salpeter term with Pachucki\'s Bethe logs:', mp.nstr(L_bench, 10), 'meV;  Antognini #22: -0.04497 meV')
out['muH_benchmark_meV'] = float(L_bench)
chk('(1c) benchmark: Salpeter formula for muH 2P1/2-2S1/2 = -0.04497 meV (Antognini 2013 #22, rounding 5e-6)',
    abs(L_bench + mp.mpf('0.04497')) < mp.mpf('5e-6'), mp.nstr(L_bench, 8))
if not ok:
    say('benchmark failed: stop'); save(); sys.exit(1)

# ================================================================================================================
section('(2) Bethe logarithms from the Coulomb Green\'s function (Sturmian representation, closed form)')
# Atomic units of the level: m_C(W_n) -> m_r = 1, Z alpha = 1, E_n = -1/2n^2. For E' = E_n - k = -lam^2/2 the l'-channel
# Green's function (H - E')^-1 = sum_j |S_j><S_j| / [((j+l'+1) lam - 1) N_j], S_j = r^l' e^{-lam r} L_j^{(2l'+1)}(2 lam r),
# N_j = <S_j|1/r|S_j> = (2 lam)^{-2l'-2} (j+2l'+1)!/j!  (Sturmians: (p^2/2 + lam^2/2) S_j = (j+l'+1) lam/r S_j).
# p|nl> -> radial g_+ = R' - lR/r (l' = l+1, weight (l+1)/(2l+1)), g_- = R' + (l+1)R/r (l' = l-1, weight l/(2l+1)).
# Overlaps <S_j|g> from the Laguerre generating function are rho^j x polynomial(j), rho = (lam - 1/n)/(lam + 1/n), so
# J(k) = <p (H - E_n + k)^-1 p> = sum of polylogarithms Li_{-k}(rho^2) and one Lerch transcendent Phi(rho^2, 1, l'+1-1/lam).
# Sum rule form:  S = sum |p_{mn}|^2 dE ln|dE| = -Int_0^K F dk + Int_K^oo (D/k - F) dk,  F(k) = <p^2> - k J(k),
# D = sum |p|^2 dE = 2/n^3 delta_l0; states below n (dE < 0) are taken out of F and added exactly (principal value).
# ln k0 = (n^3/2)(S + D ln 2).
rr = sp.Symbol('r', positive=True)
Xs = sp.Symbol('x')
_N = [sp.Integer(1)]
for _k in range(1, 16):
    _N.append(sp.expand(Xs * ((1 - Xs) * sp.diff(_N[-1], Xs) + _k * _N[-1])))
_Nc = [[sp.Rational(c) for c in reversed(sp.Poly(nk, Xs).all_coeffs())] for nk in _N]


def Sk(k, x):                       # sum_{j>=0} j^k x^j
    return mp.fsum(mp.mpf(c.p) / c.q * x**i for i, c in enumerate(_Nc[k])) / (1 - x)**(k + 1)


def pmul(a, b):
    o = [mp.mpf(0)] * (len(a) + len(b) - 1)
    for i, u in enumerate(a):
        for j, v in enumerate(b):
            o[i + j] += u * v
    return o


def padd(a, b):
    k = max(len(a), len(b)); a = a + [0] * (k - len(a)); b = b + [0] * (k - len(b))
    return [u + v for u, v in zip(a, b)]


def pdiv_lin(a, c):                 # a(j) = q(j) (j + c) + rem
    k = len(a) - 1; q = [mp.mpf(0)] * k; rem = a[k]
    for i in range(k - 1, -1, -1):
        q[i] = rem; rem = a[i] - c * rem
    return q, rem


def mpf_of(x):
    return mp.mpf(str(sp.N(x, 90)))


def radial_parts(nv, lv):
    R = R_nl(nv, lv, rr, 1)
    res = []
    for lp, g, w in ((lv + 1, sp.diff(R, rr) - lv * R / rr, sp.Rational(lv + 1, 2 * lv + 1)),
                     (lv - 1, sp.diff(R, rr) + (lv + 1) * R / rr, sp.Rational(lv, 2 * lv + 1))):
        if w == 0:
            continue
        poly = sp.expand(sp.simplify(g * sp.exp(rr / nv)))
        res.append((lp, {k[0]: v for k, v in sp.Poly(poly, rr).as_dict().items()}, w, poly))
    return res


def J_channel(lam, nv, lp, d):
    al = 2 * lp + 1
    sig0 = (lam + mp.mpf(1) / nv) / (2 * lam); rho = (lam - mp.mpf(1) / nv) / (lam + mp.mpf(1) / nv)
    A = [mp.mpf(0)]
    for p, dp in d.items():
        s = 2 + lp + p; e = s - al
        assert e >= 0
        Kp = mpf_of(dp) * (2 * lam)**(-(3 + lp + p)) * mp.factorial(s) * sig0**(-(s + 1))
        for t in range(e + 1):
            c = [mp.mpf(1)]
            for q in range(1, s + 1):
                c = pmul(c, [mp.mpf(q - t) / q, mp.mpf(1) / q])
            A = padd(A, [Kp * mp.binomial(e, t) * rho**(-t) * ci for ci in c])
    B = A                            # A(j) is divisible by (j+1)...(j+2l'+1): divide exactly
    for q in range(1, al + 1):
        B, rem = pdiv_lin(B, mp.mpf(q))
    Pn = [(2 * lam)**(2 * lp + 2) * u for u in pmul(B, B)]
    for q in range(1, al + 1):
        Pn = pmul(Pn, [mp.mpf(q), mp.mpf(1)])
    a = lp + 1 - 1 / lam
    Qd, Rm = pdiv_lin(Pn, a)
    x = rho**2
    return (mp.fsum(Qd[k] * Sk(k, x) for k in range(len(Qd))) + Rm * mp.lerchphi(x, 1, a)) / lam


class Level:
    def __init__(self, nv, lv):
        self.n, self.l = nv, lv
        self.parts = radial_parts(nv, lv)
        self.p2 = sum(w * sp.integrate(sp.exp(-2 * rr / nv) * poly**2 * rr**2, (rr, 0, sp.oo)) for _, _, w, poly in self.parts)
        self.low = []
        for lp, d, w, poly in self.parts:
            for n2 in range(lp + 1, nv):
                me = sp.integrate(R_nl(n2, lp, rr, 1) * poly * sp.exp(-rr / nv) * rr**2, (rr, 0, sp.oo))
                dE = sp.Rational(-1, 2 * n2**2) + sp.Rational(1, 2 * nv**2)
                self.low.append((mpf_of(w * me**2), mpf_of(dE)))
        self.D = mp.mpf(2) / nv**3 if lv == 0 else mp.mpf(0)
        self._c = {}
        self.Dr = self.D - mp.fsum(a * e for a, e in self.low)

    def F(self, k):                  # F(k) = sum |p|^2 dE/(dE + k), all intermediate states
        k = mp.mpf(k); lam = mp.sqrt(2 * k + mp.mpf(1) / self.n**2)
        with mp.workdps(30 + int(8 * max(0, mp.log10(lam)))):
            v = mpf_of(self.p2) - k * mp.fsum(mpf_of(w) * J_channel(lam, self.n, lp, d) for lp, d, w, _ in self.parts)
        return +v

    def Fr(self, k):                 # lower states removed (cached: the sigma check reuses the Bethe-log nodes)
        key = mp.nstr(k, 45)
        if key not in self._c:
            self._c[key] = self.F(k) - mp.fsum(a * e / (e + k) for a, e in self.low)
        return self._c[key]


def gauss_nodes(ng):
    xs, ws = [], []
    for i in range(1, ng + 1):
        x = mp.cos(mp.pi * (i - mp.mpf(1) / 4) / (ng + mp.mpf(1) / 2))
        for _ in range(100):
            p0, p1 = mp.mpf(1), x
            for k in range(2, ng + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = ng * (x * p1 - p0) / (x**2 - 1); dx = p1 / dp; x -= dx
            if abs(dx) < mp.mpf(10)**(-mp.mp.dps + 3):
                break
        xs.append(x); ws.append(2 / ((1 - x**2) * dp**2))
    return xs, ws


mp.mp.dps = 30
GL = {ng: gauss_nodes(ng) for ng in (20, 24)}


def int_F(L, kmax, ng=24, ratio=3, K=1):
    """Int_0^kmax F_rest dk, split at K; above K in t = 1/lam with geometric panels (integrand (D_r/k - F_r)/t^3)."""
    xs, ws = GL[ng]
    brk = sorted({mp.mpf(0), mp.mpf(min(K, kmax))} | {-e for a, e in L.low if 0 < -e < min(K, kmax)})
    I1 = mp.mpf(0)
    for a_, b_ in zip(brk[:-1], brk[1:]):
        I1 += (b_ - a_) / 2 * mp.fsum(w * L.Fr((b_ - a_) / 2 * x + (a_ + b_) / 2) for x, w in zip(xs, ws))
    if kmax <= K:
        return I1
    tK = 1 / mp.sqrt(2 * K + mp.mpf(1) / L.n**2); te = 1 / mp.sqrt(2 * mp.mpf(kmax) + mp.mpf(1) / L.n**2)
    kt = lambda t: (1 / t**2 - mp.mpf(1) / L.n**2) / 2
    g = lambda t: (L.Dr / kt(t) - L.Fr(kt(t))) / t**3
    I2, b_ = mp.mpf(0), tK
    while b_ > te * (1 + mp.mpf(10)**-20):
        a_ = max(b_ / ratio, te)
        I2 += (b_ - a_) / 2 * mp.fsum(w * g((b_ - a_) / 2 * x + (a_ + b_) / 2) for x, w in zip(xs, ws))
        b_ = a_
    return I1 + L.Dr * mp.log(kt(te) / K) - I2       # Int_K^kmax F = D_r ln(kmax/K) - Int (D_r/k - F_r)


def bethe_log(L, ng=24, ratio=3, teps=mp.mpf('1e-9'), K=1):
    """ln k0 = (n^3/2)(S + D ln2);  S = -Int_0^K F_r + Int_K^oo (D_r/k - F_r) + S_low; tail below teps: integrand ~ const."""
    xs, ws = GL[ng]
    I1 = int_F(L, K, ng, ratio, K)
    tK = 1 / mp.sqrt(2 * K + mp.mpf(1) / L.n**2)
    kt = lambda t: (1 / t**2 - mp.mpf(1) / L.n**2) / 2
    g = lambda t: (L.Dr / kt(t) - L.Fr(kt(t))) / t**3
    I2, b_ = mp.mpf(0), tK
    while b_ > teps:
        a_ = b_ / ratio
        I2 += (b_ - a_) / 2 * mp.fsum(w * g((b_ - a_) / 2 * x + (a_ + b_) / 2) for x, w in zip(xs, ws))
        b_ = a_
    tail = g(b_) * b_
    S = -I1 + I2 + tail + mp.fsum(a * e * mp.log(abs(e)) for a, e in L.low)
    return L.n**3 / 2 * (S + L.D * mp.log(2)), tail


LEV = {}
BL = {}
FAST = os.environ.get('MUH5_FAST') == '1'      # development only: skips the Bethe-log quadrature
for name, (nv, lv) in (() if FAST else (('1S', (1, 0)), ('2S', (2, 0)), ('2P', (2, 1)))):
    LEV[name] = Lv = Level(nv, lv)
    chk(f'(2a) {name}: <p^2> from the radial channels = 1/n^2 (atomic units)', sp.simplify(Lv.p2 - sp.Rational(1, nv**2)) == 0)
    kF = 10**8 * Lv.F(10**8)
    chk(f'(2b) {name}: k F(k) -> D = sum |p|^2 dE = 2/n^3 delta_l0 (k = 1e8)', abs(kF - Lv.D) < 2e-3, mp.nstr(kF, 8))
    v1, tail1 = bethe_log(Lv, ng=24, ratio=3)
    v2, _ = bethe_log(Lv, ng=20, ratio=2)
    BL[name] = v1
    ref = mp.mpf(LIT['lnk0_EGS_TableI'][0][name])
    say(f'   ln k0({name}) = {mp.nstr(v1, 16)}  (second quadrature {mp.nstr(v2, 16)}; tail {mp.nstr(tail1, 3)});'
        f'  EGS Table I {LIT["lnk0_EGS_TableI"][0][name]}')
    chk(f'(2c) {name}: two quadratures agree (< 1e-10)', abs(v1 - v2) < 1e-10, mp.nstr(v1 - v2, 3))
    chk(f'(2d) {name}: ln k0 computed = EGS Table I (Drake-Swainson) within 1e-10', abs(v1 - ref) < 1e-10, mp.nstr(v1 - ref, 3))
    out.setdefault('bethe_logs', {})[name] = {'computed': mp.nstr(v1, 15), 'EGS_TableI': LIT['lnk0_EGS_TableI'][0][name]}
if FAST:
    BL = {k: mp.mpf(v) for k, v in LIT['lnk0_EGS_TableI'][0].items()}
    LEV = {k: Level(*nl) for k, nl in (('2S', (2, 0)), ('2P', (2, 1)))}
    out['FAST_MODE_NOT_FOR_RESULTS'] = True
# Pachucki et al. print 10 digits followed by '...'. House rule (calc/muH_evp_cross.py): a literature number missed by more
# than one unit of its last digit counts as explained only if an independent computation confirms ours.
for name, pv in (('2S', '2.8117698931'), ('2P', '-0.0300167089')):
    d_ = BL[name] - mp.mpf(pv)
    expl = abs(BL[name] - mp.mpf(LIT['lnk0_EGS_TableI'][0][name])) < 1e-12
    chk(f'(2e) ln k0({name}) vs Pachucki et al. ({pv}...): within one unit of the last digit, or explained by the 15-digit '
        f'Drake-Swainson value (EGS Table I) agreeing with ours to 1e-12', abs(d_) <= 1e-10 or expl, mp.nstr(d_, 3))
    if abs(d_) > 1e-10:
        out['discrepancies'].append({'item': f'ln k0({name})', 'Pachucki_2212.13782_label41': pv,
                                     'EGS_TableI_Drake_Swainson': LIT['lnk0_EGS_TableI'][0][name], 'ours': mp.nstr(BL[name], 15),
                                     'resolution': 'Pachucki et al. print -0.030 016 708 9...; the 15-digit Drake-Swainson value '
                                     '-0.030016708630213 (EGS Table I) and ours agree to 1e-13, so the tenth decimal printed by '
                                     'Pachucki et al. is off by 3e-10 (truncation of ...7086 would give ...7086). Effect on the '
                                     'muH Salpeter term: 8/3 x 3e-10 x P ~ 1e-12 meV, invisible.'})
L_own = lamb(E_eides_S, E_eides_L, sp.Float(mp.nstr(BL['2S'], 20), 30), sp.Float(mp.nstr(BL['2P'], 20), 30))
say('muH Salpeter term with our Bethe logs:', mp.nstr(L_own, 10), 'meV')
out['muH_with_own_bethe_logs_meV'] = float(L_own)
save()

# ================================================================================================================
section('(3) Dirac algebra of the frozen projectors; relative-energy integrals by residues')
I2_, Z2_ = sp.eye(2), sp.zeros(2)
sig = [sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]])]
g0 = sp.diag(1, 1, -1, -1)
gam = [g0] + [sp.Matrix(sp.BlockMatrix([[Z2_, s_], [-s_, Z2_]])) for s_ in sig]
alph = [g0 * gam[i] for i in (1, 2, 3)]
E4 = sp.eye(4)
qs, q0, mm_ = sp.symbols('q q0 mm', positive=True)
Eq_ = sp.sqrt(mm_**2 + qs**2)
Hq = alph[2] * qs + mm_ * g0                                   # q along z (rotation invariance)
Lam = {s: (Eq_ * E4 + s * Hq) / (2 * Eq_) for s in (1, -1)}
Lp0, Lm0 = (E4 + g0) / 2, (E4 - g0) / 2
tr2 = lambda X: sp.simplify((X).trace() / 2)                   # normalized trace over the 2-dim image of Lambda_+(0)
zero = lambda X: all(sp.simplify(x) == 0 for x in X)
okC = all(zero(Lp0 * Lam[s] * Lp0 - (Eq_ + s * mm_) / (2 * Eq_) * Lp0) for s in (1, -1))
chk('(3a) Coulomb vertex: Lambda_+(0) Lambda_s(q) Lambda_+(0) = (E + s m)/(2E) Lambda_+(0)  [numerators n^C_s]', okC)
okT = all(sp.simplify(tr2(Lp0 * alph[i] * Lam[s] * alph[j] * Lp0) - (Eq_ - s * mm_) / (2 * Eq_) * (1 if i == j else 0)) == 0
          for s in (1, -1) for i in range(3) for j in range(3))
chk('(3b) transverse vertices: (1/2)Tr Lambda_+(0) alpha^i Lambda_s(q) alpha^j = (E - s m)/(2E) delta_ij  [numerators n^T_s]', okT)
okCT = all(sp.simplify(tr2(Lp0 * alph[i] * Lam[s] * Lp0) - s * (qs if i == 2 else 0) / (2 * Eq_)) == 0 and
           sp.simplify(tr2(Lp0 * Lam[s] * alph[i] * Lp0) - s * (qs if i == 2 else 0) / (2 * Eq_)) == 0 for s in (1, -1) for i in range(3))
chk('(3c) Coulomb-transverse: (1/2)Tr Lambda_+(0) alpha^i Lambda_s(q) = s q^i/(2E), longitudinal: killed by P_ij(q), so the '
    'spin-averaged CT box vanishes in the scattering approximation (Eides\' argument)', okCT)
PiP, PiM = sp.kronecker_product(Lp0, Lp0), sp.kronecker_product(Lm0, Lm0)
G00 = sp.kronecker_product(g0, g0)
okBlock = zero(PiP * G00 * PiM * G00 * PiP) and all(zero(PiP * sp.kronecker_product(alph[i], alph[j]) * PiP) for i in range(3) for j in range(3)) \
    and not zero(PiM * sp.kronecker_product(alph[0], alph[0]) * PiP)
chk('(3d) K_C is block diagonal (Pi_+ K_C Pi_- K_C Pi_+ = 0: G_C^{--} never enters between Pi_+ through K_C); '
    'Pi_+ (alpha x alpha) Pi_+ = 0 and Pi_- (alpha x alpha) Pi_+ != 0 (K_T at u.q = 0 maps Pi_+ onto Pi_-)', okBlock)

# relative-energy integral g = i Int dq0/2pi (...) = - sum of residues in the upper half plane (decay ~ 1/q0^2)
E1, E2 = sp.sqrt(m**2 + qs**2), sp.sqrt(M**2 + qs**2)


def upper_res(f, poles):
    tot = 0
    for p, k in poles:
        h = sp.cancel(f * (q0 - p)**k)
        tot += sp.diff(h, q0, k - 1).subs(q0, p) / sp.factorial(k - 1)
    return -tot


def sector(s1, s2, crossed, photon_power=0):
    """threshold kinematics xW = m, xbar W = M. Fermion factors S~^s(p0) = 1/(p0 - s E), pole location from s i0."""
    d1 = m + q0 - s1 * E1
    d2 = (M + q0 - s2 * E2) if crossed else (M - q0 - s2 * E2)
    poles = []
    if s1 == -1: poles.append((-E1 - m, 1))                       # p0 = -E + i0
    if crossed and s2 == -1: poles.append((-E2 - M, 1))
    if (not crossed) and s2 == 1: poles.append((M - E2, 1))       # xbar W - q0 = E2 - i0  ->  q0 = M - E2 + i0
    f = 1 / (d1 * d2)
    if photon_power:
        f = f / (q0**2 - qs**2)**photon_power
        poles.append((-qs, photon_power))                         # q0 = -q + i0
    return upper_res(f, poles)


nC = lambda s, mass, E: (E + s * mass) / (2 * E)
nT = lambda s, mass, E: (E - s * mass) / (2 * E)
save()

# ================================================================================================================
section('(4) CC: K_C (G_ET + G_X - G_C) K_C at threshold; the frozen subtraction; Eides Eq. (totcul)')
gC = {}
for cr in (False, True):
    for s1 in (1, -1):
        for s2 in (1, -1):
            gC[(cr, s1, s2)] = sp.simplify(nC(s1, m, E1) * nC(s2, M, E2) * sector(s1, s2, cr))
nonzero = [k_ for k_, v in gC.items() if v != 0]
chk('(4a) box: only ++ and -- survive (G_ET); crossed box: only +- and -+ (Z graphs)',
    sorted(nonzero) == sorted([(False, 1, 1), (False, -1, -1), (True, 1, -1), (True, -1, 1)]), str(nonzero))
Wv, sv = sp.symbols('W s', positive=True)
cplus = (Wv + m + M) * (Wv**2 - (M - m)**2) / (4 * Wv**2)          # coefficient of -i Pi_+ in phat^2 G_ET(P;0) = 2 m_C(W)
mC_W = cplus / 2
phat2 = (Wv**2 - (m + M)**2) * (Wv**2 - (M - m)**2) / (4 * Wv**2)
g_I_W = cplus / (phat2 - qs**2)                                    # i * Pi_+ coefficient of G_C, Eq. (GC)
g_I = sp.simplify(sp.limit(g_I_W, Wv, m + M))
chk('(4b) frozen iteration at threshold: g_C^{++} = 2 m_C/(phat^2 - q^2) -> -2 m_r/q^2; g_C^{--} drops out between Pi_+',
    sp.simplify(g_I + 2 * mr / qs**2) == 0, str(g_I))
gpp, gmm, gpm, gmp = gC[(False, 1, 1)], gC[(False, -1, -1)], gC[(True, 1, -1)], gC[(True, -1, 1)]
say('   g_box^{++} =', gpp, '\n   g_box^{--} =', gmm, '\n   g_X^{+-} =', gpm, '\n   g_X^{-+} =', gmp)
kk = sp.Symbol('k', positive=True)
fC = lambda z: 3 * sp.sqrt(1 + z**2) + 1 / sp.sqrt(1 + z**2)
eidesC = -(fC(mu_ * kk) - mu_ * fC(kk)) / (2 * (1 - mu_**2) * kk**2) / m      # Eides Eq. (skelcoul) integrand as m g(q)
gsum = gpp + gmm + gpm + gmp
dev = 0
for (mv, Mv, kv) in ((1, 3, '0.1'), (1, 3, 2), (1, 9, '0.37'), (1, sp.Rational(938272, 105658), 5), (2, 7, '0.01'), (1, sp.Rational(3, 2), 30)):
    a_ = sp.N(gsum.subs({m: mv, M: Mv, qs: sp.Float(kv, 50) * mv}), 40)
    b_ = sp.N(eidesC.subs({mu_: sp.Rational(mv) / Mv, kk: sp.Float(kv, 50), m: mv}), 40)
    dev = max(dev, abs(a_ / b_ - 1))
chk('(4c) box + crossed box (four sectors, exact Dirac propagators) = Eides\' skeleton integrand of Eq. (skelcoul), 6 points',
    dev < 1e-30, f'max rel dev {float(dev):.1e}')
ser = sp.series(gpp, qs, 0, 2).removeO()
pinch, c0 = sp.simplify(ser.coeff(qs, -2)), sp.simplify(ser.coeff(qs, 0))
c0_expected = mr / 2 * (1 / m**2 + 1 / M**2) - mr**2 / 2 * (1 / m**3 + 1 / M**3)
chk('(4d) the frozen iteration removes exactly the pinch: q^-2 coefficient of g^{++} = that of g_I = -2 m_r (Eides\' 4(1-mu)/k^4); '
    'G_C^{++} at threshold has no q^0 term', sp.simplify(pinch + 2 * mr) == 0 and sp.series(g_I, qs, 0, 2).removeO().coeff(qs, 0) == 0)
chk('(4e) remaining IR term (Eides\' -mu(1-mu)k^2/k^4, i.e. Int dk/k^2): c0 = (m_r/2)(1/m^2+1/M^2) - (m_r^2/2)(1/m^3+1/M^3) '
    '[spinor normalization (E+m)/2E ~ 1 - q^2/4m^2 and kinetic q^4/8m^3 of the Pi_+ block of G_R]',
    sp.simplify(c0 - c0_expected) == 0 and sp.simplify((m * c0).subs(M, m / mu_) - mu_ / (2 * (1 + mu_))) == 0, str(c0))
# soft region of K_C G_R^{++} K_C: q ~ Z alpha m_r, eps = W - m - M ~ (Z alpha)^2 m_r; G_R = G_ET - G_C at the level
lt, eps_ = sp.symbols('lambda_t epsilon', positive=True)
gR_soft_exact = (nC(1, m, E1) * nC(1, M, E2) / (eps_ - (E1 + E2 - m - M)) - cplus / (phat2 - qs**2)).subs(Wv, m + M + eps_)
gR_soft = sp.simplify(sp.series(gR_soft_exact.subs({qs: lt * qs, eps_: lt**2 * eps_}), lt, 0, 1).removeO())
chk('(4f) soft region: K_C G_R^{++} K_C is O(1) x (4 pi Z alpha/q^2)^2, i.e. (Z alpha)^4 (Breit terms of Sec. VII A, '
    'calc/muH_recoil.py); its large-q limit (q^2 >> eps) is c0: the Int dk/k^2 term of the hard integrand is the overlap, '
    'already counted at (Z alpha)^4', sp.simplify(sp.limit(gR_soft, qs, sp.oo) - c0) == 0, str(sp.factor(gR_soft)))
# Delta E_CC = |phi(0)|^2 Int d^3q/(2pi)^3 (4 pi Z alpha)^2/q^4 [g - g_I - c0] = P * 8 m M Int_0^oo dq [g - g_I - c0]/q^2
xx = sp.Symbol('x', positive=True)
Cint = sp.integrate((3 * sp.sqrt(1 + xx**2) + 1 / sp.sqrt(1 + xx**2) - 4 - xx**2) / xx**4, (xx, 0, sp.oo))
# subtracted Eides integrand separates: f(mu k) - mu f(k) - [4(1-mu) - mu(1-mu) k^2] = h(mu k) - mu h(k), h(x) = f(x) - 4 - x^2
CC_coef = sp.simplify(8 * m * M / m**2 * (-(mu_**3 * Cint - mu_ * Cint) / (2 * (1 - mu_**2)))).subs(M, m / mu_)
CC_coef = sp.simplify(CC_coef)
chk('(4g) Int_0^oo dx [3 sqrt(1+x^2) + 1/sqrt(1+x^2) - 4 - x^2]/x^4 = -1/3 (sympy), hence Delta E_CC = -(4/3) P for all m/M: '
    'Eides Eq. (totcul), -4 mu/3 (Z alpha)^5 m (m_r/m)^3/(pi n^3)', Cint == sp.Rational(-1, 3) and CC_coef == sp.Rational(-4, 3),
    f'C = {Cint}, coefficient {CC_coef}')
# numerical check with our own integrand and sector shares (mu of muH and mu = 1/2)
shares = {}
for lab, Mv in (('muH', sp.Rational(str(m_p)) / sp.Rational(str(m_mu))), ('mu=1/2', sp.Integer(2))):
    fs = {key: sp.lambdify(qs, expr.subs({m: 1, M: Mv}), 'mpmath') for key, expr in
          (('++ - I - c0', gpp - g_I - c0), ('--', gmm), ('X+-', gpm), ('X-+', gmp))}
    with mp.workdps(60):                                       # g and g_I ~ 1/q^2 cancel at small q: Gauss-Legendre, extra digits
        vals = {key: 8 * mpf_of(Mv) * mp.quad(lambda t: f_(t) / t**2, [0, mp.mpf('1e-3'), mp.mpf('0.1'), 1, 10, 100, mp.inf],
                                      method='gauss-legendre') for key, f_ in fs.items()}
    tot = mp.fsum(vals.values())
    shares[lab] = {kk_: float(v) for kk_, v in vals.items()}; shares[lab]['total'] = float(tot)
    chk(f'(4h) numerical Int of our sectors ({lab}): Delta E_CC/P = -4/3', abs(tot + mp.mpf(4) / 3) < 1e-12, mp.nstr(tot, 15))
say('   sector shares of Delta E_CC/P:', shares)
out['CC'] = {'coefficient_of_P_l0': '-4/3', 'coefficient_of_P_l_gt_0': '0', 'sector_shares_of_P': shares,
             'g_box_pp': str(gpp), 'g_box_mm': str(gmm), 'g_X_pm': str(gpm), 'g_X_mp': str(gmp), 'g_I_threshold': str(g_I),
             'c0_low_momentum_KC_GR_KC': str(c0_expected),
             'origin': 'K_C G_R K_C (Pi_+ and -- blocks of G_ET minus G_C^{++}) + K_C G_X K_C (crossed box, in K_R); '
                       'G_C^{--} does not enter (K_C block diagonal)'}
save()

# ================================================================================================================
section('(5) TT: two retarded transverse photons, K_T G_0 K_T = K_T G_R K_T + K_T G_C^{--} K_T; Eides Eqs. (transtrans), (tottrtr)')
g_C_mm = sp.I * (-sp.I / 8) * (Wv**2 - (M - m)**2) / Wv**2 * (-2 * (Wv - m - M)) / (phat2 - qs**2)
chk('(5a) frozen -- block: i G_C^{--} = -phat^2/((W+m+M)(phat^2-q^2)), weight vanishes at threshold, so the hard (scattering) '
    'TT is entirely K_T G_R K_T', sp.simplify(g_C_mm + phat2 / ((Wv + m + M) * (phat2 - qs**2))) == 0 and
    sp.simplify(g_C_mm.subs(Wv, m + M)) == 0)
gT = {}
for cr in (False, True):
    for s1 in (1, -1):
        for s2 in (1, -1):
            gT[(cr, s1, s2)] = nT(s1, m, E1) * nT(s2, M, E2) * sector(s1, s2, cr, photon_power=2)
T_ret = 2 * sum(gT.values())                       # factor 2 = P_ik(q) P_ik(q) after the spin average
fT = lambda z: 1 / z - 1 / sp.sqrt(1 + z**2)
eidesT = -mu_ * (fT(kk) - mu_**3 * fT(mu_ * kk)) / (4 * (1 - mu_**2) * m**3)   # Eides Eq. (transtrans) as q^2 T(q)
dev = 0
for (mv, Mv, kv) in ((1, 3, '0.1'), (1, 3, 2), (1, 9, '0.37'), (1, sp.Rational(938272, 105658), 5), (2, 7, '0.01'), (1, sp.Rational(3, 2), 30)):
    a_ = sp.N((qs**2 * T_ret).subs({m: mv, M: Mv, qs: sp.Float(kv, 60) * mv}), 40)
    b_ = sp.N(eidesT.subs({mu_: sp.Rational(mv) / Mv, kk: sp.Float(kv, 60), m: mv}), 40)
    dev = max(dev, abs(a_ / b_ - 1))
chk('(5b) retarded transverse box + crossed box (8 sectors, residues incl. the double photon pole) = Eides\' integrand of '
    'Eq. (transtrans), 6 points', dev < 1e-30, f'max rel dev {float(dev):.1e}')
# small q: the -- sector (both constituents in negative-energy states = seagull x seagull) gives the log; instantaneous
# photons iterated through the ET -- propagator would give a linear IR divergence, i.e. a (Z alpha)^4 term
T_mm = 2 * (gT[(False, -1, -1)] + gT[(True, -1, -1)])
T_inst = 2 * sum(nT(s1, m, E1) * nT(s2, M, E2) * sector(s1, s2, cr) for cr in (False, True) for s1 in (1, -1) for s2 in (1, -1)) / qs**4
vals5 = {}
for qv in ('1e-5', '1e-6'):
    sub = {m: 1, M: 9, qs: sp.Float(qv, 60)}
    vals5[qv] = [sp.N(e.subs(sub), 30) for e in (qs**3 * T_ret, qs**3 * T_mm, qs**4 * T_inst, qs**4 * T_ret)]
v6 = vals5['1e-6']
chk('(5c) small q: q^3 T -> -1/(4 m M), carried entirely by the -- sectors (box and crossed) [retarded seagull x seagull]',
    abs(v6[0] * 36 + 1) < 1e-5 and abs(v6[1] * 36 + 1) < 1e-5, f'q^3 T = {float(v6[0]):.8f}, -- part {float(v6[1]):.8f}, -1/36')
chk('(5d) instantaneous K_T iterated through G_ET would give q^4 T -> -1/(m+M) != 0 (Int dk/k^2, a spurious (Z alpha)^4 '
    'term); with retardation q^4 T -> 0', abs(v6[2] * 10 + 1) < 1e-5 and abs(v6[3]) < 1e-5,
    f'q^4 T_inst = {float(v6[2]):.8f} (-1/10), q^4 T_ret = {float(v6[3]):.2e}')
# hard part, momentum cutoff lambda = c m on the loop momentum (Delta E = -2/(1-mu^2) P Int_c^oo (f(k) - mu^3 f(mu k)) dk)
cc_ = sp.Symbol('c', positive=True)
antider = (1 - mu_**2) * sp.log(kk) - sp.asinh(kk) + mu_**2 * sp.asinh(mu_ * kk)
assert sp.simplify(sp.diff(antider, kk) - (fT(kk) - mu_**3 * fT(mu_ * kk))) == 0
Kb = sp.Symbol('K', positive=True)
upper = sp.limit(antider.subs(kk, Kb).rewrite(sp.log), Kb, sp.oo)
hard_int = sp.simplify(upper - sp.series(antider.subs(kk, cc_).rewrite(sp.log), cc_, 0, 1).removeO())
TT_hard = sp.simplify(sp.expand_log(-2 / (1 - mu_**2) * hard_int, force=True))
chk('(5e) hard TT with lower cutoff c = lambda/m: 2 ln(2c) - 2 mu^2 ln(mu)/(1-mu^2) (+O(c)) [units of P, x delta_l0]',
    sp.simplify(sp.expand_log(TT_hard - (2 * sp.log(2 * cc_) - 2 * mu_**2 * sp.log(mu_) / (1 - mu_**2)), force=True)) == 0, str(TT_hard))
# soft part: the -- sector with retarded photons of momenta q and Q - q, constituents static (seagulls 1/2m, 1/2M):
# w(q, Q) = -(4 pi Z alpha)^2 (1 + (qhat.q'hat)^2)/(4 m M a b (a+b)), a = |q|, b = |Q-q|  -> V(r) = C/r^3, C = -(Z alpha)^2/(2 pi m M)
# Int_{|q|<lambda} d^3q/(2pi)^3 w = 4 pi C [ln(lambda/Q) + c_s]:  c_s = (1/2)[Int_0^1 inner + Int_1^oo (inner - 2/a)]
mp.mp.dps = 30
fab = lambda a, b: (1 + ((1 - a**2 - b**2) / (2 * a * b))**2) / (a + b)
inner = lambda a: mp.quad(lambda b: fab(a, b), [abs(1 - a), 1 + a])
c_s = (mp.quad(inner, [0, mp.mpf('0.5'), 1]) + mp.quad(lambda a: inner(a) - 2 / a, [1, 2, 10, mp.inf])) / 2
c_s_closed = sp.Rational(7, 3) * sp.log(2) - sp.Rational(4, 3)
chk('(5f) soft matching constant c_s (2D quadrature) = (7/3) ln 2 - 4/3 (identified to 1e-12)',
    abs(c_s - mpf_of(c_s_closed)) < 1e-12, mp.nstr(c_s, 18))
# check the -- operator coefficient: Q -> 0 limit of w at large q equals 2 x T_mm(q) small-q form: -(4 pi Z alpha)^2/(4 m M q^3)
xs_ = sp.Symbol('x', positive=True)
sinint = sp.integrate(sp.sin(xs_) / xs_**2, (xs_, eps_, sp.oo))
one_m_gamma = sp.simplify(sp.series(sinint, eps_, 0, 1).removeO() + sp.log(eps_))
chk('(5g) coordinate cutoff r0: Int_{r>r0} d^3r e^{-iQr}/r^3 = 4 pi [-ln(Q r0) + 1 - gamma] (sympy)', sp.simplify(one_m_gamma - (1 - sp.EulerGamma)) == 0)


def A_n(nv):
    """Int_{r0}^oo R_n0^2/r dr = R(0)^2 [-ln r0 + A_n] + o(1), atomic units (r in 1/(m_r Z alpha))."""
    R = R_nl(nv, 0, rr, 1); R0 = R.subs(rr, 0)
    reg = sp.integrate(sp.expand(R**2 - R0**2 * sp.exp(-2 * rr / nv)) / rr, (rr, 0, sp.oo))
    return sp.nsimplify(sp.simplify(-sp.EulerGamma - sp.log(sp.Rational(2, nv)) + reg / R0**2))


r0_, lam_ = sp.symbols('r_0 lambda', positive=True)
okA, okTT = True, True
TT_S_sym = {}
for nv in (1, 2, 3, 4):
    An = sp.simplify(A_n(nv))
    okA &= sp.simplify(An - (-sp.log(sp.Rational(2, nv)) - sp.harmonic(nv) + sp.Rational(1, 2 * nv) + sp.Rational(1, 2) - sp.EulerGamma)) == 0
    An_phys = An - sp.log(mr * Za)                                   # r0 in physical units
    soft = -2 * (-sp.log(r0_) + An_phys) - 2 * (sp.log(lam_) + c_s_closed + sp.log(r0_) - 1 + sp.EulerGamma)
    TT_S = TT_hard.subs({cc_: lam_ / m, mu_: m / M}) + soft
    TT_S_sym[nv] = sp.simplify(sp.expand_log(TT_S, force=True))
    eides_tt = (2 * sp.log(2 * Za / nv) + 2 * sp.harmonic(nv) + sp.Rational(nv - 1, nv) + sp.Rational(8, 3) * (1 - sp.log(2)) + massLog)
    d_ = sp.simplify(sp.expand_log(TT_S - eides_tt, force=True))
    okTT &= d_ == 0
    say(f'   n = {nv}: A_n = {An};  TT_S/P - Eides(tottrtr) = {d_}')
chk('(5h) A_n = -ln(2/n) - H_n + 1/(2n) + 1/2 - gamma (regularized <1/r^3>, n = 1..4)', okA)
chk('(5i) TT (l = 0): hard + soft is independent of lambda and r0 and equals Eides Eq. (tottrtr), symbolic in m, M, Z alpha, '
    'n = 1..4', okTT)
okL = True
for nv, lv in ((2, 1), (3, 1), (3, 2), (4, 1), (4, 3)):
    r3 = sp.integrate(R_nl(nv, lv, rr, 1)**2 / rr, (rr, 0, sp.oo))
    okL &= sp.simplify(r3 - sp.Rational(2, nv**3 * lv * (lv + 1) * (2 * lv + 1))) == 0
TT_L = -1 / (l * (l + 1) * (2 * l + 1))                 # C <1/r^3>/P
chk('(5j) TT (l > 0): <C/r^3> = -P/(l(l+1)(2l+1)) [<r^-3> checked for (n,l) = (2,1),(3,1),(3,2),(4,1),(4,3)] = Eides (tottrtr)', okL)
TT_S_general = 2 * sp.log(2 * Za / n) + 2 * Hn + (n - 1) / n + sp.Rational(8, 3) * (1 - sp.log(2)) + massLog
out['TT'] = {'coefficient_of_P_l0': str(TT_S_general), 'coefficient_of_P_l_gt_0': str(TT_L), 'c_s': mp.nstr(c_s, 18),
             'soft_operator': 'V(r) = -(Z alpha)^2/(2 pi m M r^3) (retarded seagull x seagull, -- sector)',
             'hard_with_cutoff_lambda': str(TT_hard) + '  (c = lambda/m)',
             'origin': 'hard: K_T G_R K_T at threshold (G_C^{--} weight vanishes); soft: -- sector of G_0 with retarded photons '
                       '= K_T G_C^{--} K_T (second order, instantaneous) + [K_T G_R^{--} K_T]_soft (first order)'}
save()
a_, b_ = sp.symbols('a b', positive=True)
q0int = upper_res(1 / ((q0**2 - a_**2) * (q0**2 - b_**2)), [(-a_, 1), (-b_, 1)])
chk('(5k) soft kernel: i Int dq0/2pi 1/((q0^2-a^2+i0)(q0^2-b^2+i0)) = -1/(2ab(a+b)); spin-averaged P_ij(q)P_ij(q\') = 1 + (qhat.q\'hat)^2',
    sp.simplify(q0int + 1 / (2 * a_ * b_ * (a_ + b_))) == 0)
save()

# ================================================================================================================
section('(6) CT: one retarded transverse photon, convection currents from G_R, Coulomb ladder during its flight')
# (6a) the convection current: frozen spinors give Lambda_+(0) alpha Lambda_+(0) = 0; the momentum-dependent spinor
# u(k) = U_up + U_low that G_R supplies (its off-diagonal blocks) gives the NR current (k + k')/2m.
k1, k2, k3, kp1, kp2, kp3, ee = sp.symbols('k1 k2 k3 kp1 kp2 kp3 e', real=True)
sdot = lambda v: sum((v[i] * sig[i] for i in range(3)), sp.zeros(2))


def spinor(kv, mass):
    Ek = sp.sqrt(mass**2 + sum(c**2 for c in kv))
    return sp.sqrt((Ek + mass) / (2 * Ek)) * sp.Matrix.vstack(I2_, sdot(kv) / (Ek + mass))


uk, ukp = spinor([ee * k1, ee * k2, ee * k3], m), spinor([ee * kp1, ee * kp2, ee * kp3], m)
okJ = True
for i, kv_, kpv_ in ((0, k1, kp1), (1, k2, kp2), (2, k3, kp3)):
    cur = sp.series(((ukp.H * alph[i] * uk).trace() / 2), ee, 0, 2).removeO()
    okJ &= sp.simplify(cur - ee * (kv_ + kpv_) / (2 * m)) == 0
up0 = sp.Matrix.vstack(I2_, Z2_)
okJ &= zero(up0.H * alph[0] * up0)
chk('(6a) spin-averaged current between exact spinors = (k+k\')/2m + O(k^3); between frozen spinors it vanishes', okJ)
# (6b) NR retarded operator. Cross term of second order in H_I = -sum_a (e_a/m_a) p_a.A(r_a), Coulomb gauge, c.m. frame,
# intermediate state = atom (momentum -k) + photon:  Delta E = (e1 e2/mM) sum_eps Int d^3k/((2pi)^3 2k) [X_A + X_B],
# X_A = <(-eps.p) e^{-ibk.r} G_I e^{-iak.r} (eps*.p)>, a = m_r/m, b = m_r/M, G_I = 1/(E - k - H - k^2/2M_t).
# The c.m. kinetic energy and the multipole phase combine into the recoil of the emitter / absorber:
chk('(6b) a^2/(2 m_r) + 1/(2 M_t) = 1/(2m) and b^2/(2 m_r) + 1/(2 M_t) = 1/(2M) (exact identity, c.m. recoil + multipole phase)',
    sp.simplify((mr / m)**2 / (2 * mr) + 1 / (2 * (m + M)) - 1 / (2 * m)) == 0 and
    sp.simplify((mr / M)**2 / (2 * mr) + 1 / (2 * (m + M)) - 1 / (2 * M)) == 0)
# The instantaneous limit G_I -> -1/k is the Breit transverse (orbit-orbit) operator of the (Z alpha)^4 kernel H1:
# H_oo = -(Z alpha/2mM) p^i (delta_ij + rhat_i rhat_j)/r p^j. Check against paper Eq. (recoil), orbit-orbit entry m_r^3/(8mM).
def oo_expect(nv, lv):
    R = R_nl(nv, lv, rr, 1)
    if lv == 0:
        return sp.integrate(2 * rr * sp.diff(R, rr)**2, (rr, 0, sp.oo))
    f = R / rr; fp = sp.diff(f, rr)
    return sp.integrate(rr * (2 * fp**2 * rr**2 + 4 * f * fp * rr + 4 * f**2), (rr, 0, sp.oo))


d_oo = sp.simplify(-(oo_expect(2, 1) - oo_expect(2, 0)) / 2)        # in (Z alpha)^4 m_r^3/(mM)
chk('(6c) Breit limit of the retarded operator: <H_oo>(2P) - <H_oo>(2S) = +(Z alpha)^4 m_r^3/(8 mM) = orbit-orbit term of '
    'paper Eq. (recoil) (calc/muH_recoil.py): this is what is subtracted (already in (Z alpha)^4)', d_oo == sp.Rational(1, 8), str(d_oo))
# (6d) k < sigma (dipole): Delta E^< = (4 Z alpha/3 pi mM) sum |p|^2 dE ln((sigma + dE)/dE)
#      -> (8/3) [ln(2 sigma/(m_r (Z alpha)^2)) delta_l0 - ln k0] P.
# k > sigma: G_I + 1/k = (H_I - E)/k^2 + ...; using H|n> = E|n>:
#   Delta E^> = (4 pi Z alpha/mM) Int_{k>sigma} d^3k/((2pi)^3 2k^3) P_ij(k) 2 Re <p^i e^{-ik.r} [V, p^j]>,
#   m-averaged Re (d_i psi*) psi = R R' rhat_i/4pi (Unsoeld), Int dOmega_k/4pi (1-(khat.rhat)^2) e^{-ik.r} = 2 j1(kr)/(kr):
#   Delta E^> = -(4 (Z alpha)^2/(pi m M)) Int_0^oo dr R R' J(sigma r),  J(x) = Int_x^oo j1(y)/y^2 dy
#   = -4 n^3 P Int dr_a R_a R_a' J(s r_a),  s = sigma/(m_r Z alpha), atomic units.
th, ph = sp.symbols('theta phi', real=True)
Y1 = [sp.Ynm(1, mq, th, ph).expand(func=True) for mq in (-1, 0, 1)]
Rf = sp.Function('R')(rr)
# Unsoeld: sum_m |Y_1m|^2 = 3/4pi  ->  sum_m Re(psi* d_r psi) = R R' 3/4pi, angular derivatives drop out of the radial part
uns = sp.simplify(sum(sp.Abs(y)**2 for y in Y1).rewrite(sp.cos) - sp.Rational(3, 4) / sp.pi)
xk = sp.Symbol('x', positive=True); cth = sp.Symbol('c', real=True)
ang = sp.integrate((1 - cth**2) * sp.cos(xk * cth), (cth, -1, 1)) / 2
j1 = sp.sin(xk) / xk**2 - sp.cos(xk) / xk
chk('(6d) Unsoeld (sum_m |Y_1m|^2 = 3/4pi) and Int dOmega/4pi (1 - c^2) e^{-ixc} = 2 j1(x)/x', sp.simplify(uns) == 0 and
    sp.simplify(ang - 2 * j1 / xk) == 0)
Jser = sp.series(sp.integrate(j1 / xk**2, (xk, eps_, sp.oo)), eps_, 0, 1).removeO()
c1 = sp.simplify(Jser + sp.log(eps_) / 3)
chk('(6e) J(x) = -(1/3) ln x + c1 + O(x^2), c1 = 4/9 - gamma/3 (sympy)', sp.simplify(c1 - (sp.Rational(4, 9) - sp.EulerGamma / 3)) == 0, str(c1))
s_, sig_ = sp.symbols('s sigma', positive=True)


def rad_int(f, logpow=0):
    """Int_0^oo f(r) [ln r]^logpow dr for f = e^{-a r} x polynomial (exact, termwise: Gamma and digamma)."""
    f = sp.expand(f)
    a = sp.Wild('a', exclude=[rr])
    expo = [t for t in f.atoms(sp.exp)]
    assert len(expo) == 1, expo
    av = -sp.Poly(sp.log(expo[0]).expand(force=True), rr).coeff_monomial(rr)
    poly = sp.expand(sp.simplify(f / expo[0]))
    tot = 0
    for (k,), c in sp.Poly(poly, rr).as_dict().items():
        base = sp.factorial(k) / av**(k + 1)
        tot += c * (base if logpow == 0 else base * (sp.harmonic(k) - sp.EulerGamma - sp.log(av)))
    return sp.simplify(tot)


CT_S_sym, okCT, okCTL = {}, True, True
for nv in (1, 2, 3, 4):
    R = R_nl(nv, 0, rr, 1)
    IRR = rad_int(R * sp.diff(R, rr))
    Iln = rad_int(R * sp.diff(R, rr), 1)
    dE_gt = -4 * nv**3 * (-(sp.log(s_) * IRR + Iln) / 3 + c1 * IRR)
    dE_lt = sp.Rational(8, 3) * (sp.log(2 * s_ / Za) - lk0)                    # 2 sigma/(m_r (Z alpha)^2) = 2 s/(Z alpha)
    tot = sp.simplify(sp.expand_log(dE_lt + dE_gt, force=True))
    okCT &= sp.diff(tot, s_) == 0
    eides_ct = sp.Rational(8, 3) * (sp.log(sp.Rational(2, nv) / Za) + sp.harmonic(nv) - sp.Rational(1, 2 * nv) + sp.Rational(5, 6) + sp.log(2) - lk0)
    dd = sp.simplify(sp.expand_log(tot - eides_ct, force=True))
    okCTL &= dd == 0
    CT_S_sym[nv] = tot
    say(f'   n = {nv}: Delta E^>/P = {sp.simplify(dE_gt)};  CT/P - Eides(ctcontr) = {dd}')
chk('(6f) sigma-independence (symbolic): the ln sigma of Delta E^< cancels against Delta E^>, n = 1..4', okCT)
chk('(6g) CT (l = 0): Delta E^< + Delta E^> = Eides Eq. (ctcontr), n = 1..4', okCTL)
okL = True
for nv, lv in ((2, 1), (3, 1), (3, 2), (4, 3)):
    R = R_nl(nv, lv, rr, 1)
    dE_gt = -4 * nv**3 * (-rad_int(R * sp.diff(R, rr), 1) / 3)
    okL &= sp.simplify(dE_gt + sp.Rational(4, 3) / (lv * (lv + 1) * (2 * lv + 1))) == 0
CT_L = sp.Rational(8, 3) * (-lk0 - 1 / (2 * l * (l + 1) * (2 * l + 1)))
chk('(6h) CT (l > 0): Delta E^> = -(4/3)/(l(l+1)(2l+1)) P [operator -(2/3pi)(Z alpha)^2/(mM r^3)], no ln sigma; '
    'total = Eides (ctcontr)', okL)
CT_S_general = sp.Rational(8, 3) * (sp.log(2 / (n * Za)) + Hn - 1 / (2 * n) + sp.Rational(5, 6) + sp.log(2) - lk0)
save()

# (6i) numerical sigma-independence with the exact finite-sigma pieces (dipole Delta E^< through the Sturmian F(k);
# Delta E^> with the exact J), formal Z alpha = zeta, s = sigma/(m_r Z alpha), sigma_a = s/zeta in atomic units of energy.
hy = sp.series(1 / (3 * xk) - j1 / xk**2, xk, 0, 40).removeO()
Hpoly = sp.integrate(hy, (xk, 0, xk))                              # J(x) = -(1/3) ln x + c1 + H(x)
# Residual sigma dependence of the two-term matching: O(s^2) (multipoles below sigma) and, for S states, O((zeta/s)^(1/2))
# (the next term (H-E)^2/k^3 of the high-k expansion involves <|grad V|^2>, divergent for S states, i.e. the dipole sum
# converges only as (binding/sigma)^(1/2)). Hence two formal values of Z alpha: zeta = 1e-8 shows the square-root residual,
# zeta = 1e-16 is the check.
numsig = {}
for name in ('2S', '2P'):
    Lv = LEV[name]; nv = Lv.n
    R = R_nl(nv, Lv.l, rr, 1); RRp = R * sp.diff(R, rr)
    IRR = mpf_of(rad_int(RRp)); Iln = mpf_of(rad_int(RRp, 1))
    mom = {kq: mpf_of(rad_int(RRp * rr**kq)) for kq in range(2, 40, 2)}
    res = {}
    for zeta in (mp.mpf('1e-8'), mp.mpf('1e-16')):
        rows = []
        for s_v in (mp.mpf('1e-3'), mp.mpf('10')**mp.mpf('-2.5'), mp.mpf('1e-2')):
            sa = s_v / zeta
            low = int_F(Lv, sa) + mp.fsum(a * e * mp.log(abs((e + sa) / e)) for a, e in Lv.low)
            dlt = 4 * mp.mpf(nv)**3 / 3 * low
            Hs = mp.fsum(mpf_of(Hpoly.coeff(xk, kq)) * s_v**kq * mom[kq] for kq in range(2, 40, 2))
            dgt = -4 * mp.mpf(nv)**3 * (-(mp.log(s_v) * IRR + Iln) / 3 + mpf_of(c1) * IRR + Hs)
            rows.append((s_v, dlt, dgt, dlt + dgt))
        asym = mpf_of((CT_S_general if Lv.l == 0 else CT_L).subs({n: nv, l: Lv.l, Za: sp.Float(mp.nstr(zeta, 20), 30),
                                                                  lk0: sp.Float(mp.nstr(BL[name], 25), 30)}))
        for s_v, dlt, dgt, tt in rows:
            say(f'   {name}, zeta = {mp.nstr(zeta, 2)}: s = {mp.nstr(s_v, 3)}  Delta E^</P = {mp.nstr(dlt, 12)}  '
                f'Delta E^>/P = {mp.nstr(dgt, 12)}  sum - asymptotic = {mp.nstr(tt - asym, 4)}')
        res[float(zeta)] = rows
        numsig.setdefault(name, {})[mp.nstr(zeta, 2)] = {'rows_s_dlt_dgt_sum': [[float(x) for x in t] for t in rows],
                                                          'asymptotic': float(asym)}
        if zeta < 1e-10:
            spread = max(abs(t[3] - asym) for t in rows)
            move = abs(rows[0][1] - rows[-1][1])
            # l = 0: each piece carries (8/3) ln sigma, the sum must not; l > 0: no ln sigma in either piece (D = 0)
            chk(f'(6i) {name}: numerical sigma-independence (zeta = 1e-16): sum within 1e-3 of the asymptotic CT for s = 1e-3..1e-2 '
                f'(Delta E^< moves by {mp.nstr(move, 3)}' + (', expected (8/3) ln 10 = 6.14)' if Lv.l == 0 else ', no log for l > 0)'),
                spread < 1e-3 and (abs(move - 8 * mp.log(10) / 3) < 1e-2 if Lv.l == 0 else move < 1e-2), mp.nstr(spread, 3))
    if Lv.l == 0:
        r8, r16 = res[1e-8][0], res[1e-16][0]                     # s = 1e-3, where the O(s^2) residual is smallest
        a8 = mpf_of((CT_S_general).subs({n: nv, Za: sp.Float('1e-8', 30), lk0: sp.Float(mp.nstr(BL[name], 25), 30)}))
        a16 = mpf_of((CT_S_general).subs({n: nv, Za: sp.Float('1e-16', 30), lk0: sp.Float(mp.nstr(BL[name], 25), 30)}))
        ratio = (r8[3] - a8) / (r16[3] - a16)
        say(f'   {name}: residual ratio zeta = 1e-8 vs 1e-16 at s = 1e-3: {mp.nstr(ratio, 5)} (pure (zeta/s)^(1/2) scaling: 1e4)')
        numsig[name]['residual_ratio_zeta8_vs_zeta16_s1e-3'] = float(ratio)
out['CT'] = {'coefficient_of_P_l0': str(CT_S_general), 'coefficient_of_P_l_gt_0': str(CT_L), 'c1': str(c1),
             'sigma_check': numsig,
             'operator_high': 'Delta E^> = (4 pi Z alpha/mM) Int_{k>sigma} d^3k/((2pi)^3 2k^3) P_ij(k) 2Re<p^i e^{-ik.r}[V,p^j]>',
             'operator_low': 'Delta E^< = (4 Z alpha/(3 pi m M)) sum_m |p_mn|^2 (E_m-E_n) ln((sigma + E_m - E_n)/(E_m - E_n))',
             'origin': 'K_T (retarded, u.q != 0) in K_R; convection currents from the off-diagonal (Pi_+ <-> one flipped) blocks of '
                       'G_R; Coulomb ladder in the Pi_+ block of G_C^full during the flight; Breit (u.q = 0) part subtracted '
                       '(it is the orbit-orbit term of H1)'}
save()

# ================================================================================================================
section('(7) the -- sector: where it enters')
# (i) K_C never connects Pi_+ and Pi_- [(3d)]: K_C G_C^{--} K_C = 0 between Pi_+ at all orders. K_C G_ET^{--} K_C (Z graph
#     with both constituents at negative energy, numerator (E1-m)(E2-M)/4E1E2 = O(q^4)) is hard: its share of CC is in (4h).
# (ii) K_T at u.q = 0 maps Pi_+ onto Pi_- only [(3d)], so the second-order term K_T G_C K_T passes entirely through
#     G_C^{--} = -kappa^2/((W+m+M)(q^2+kappa^2)) (i x Pi_- coefficient, (5a)). Its value (instantaneous photons, nothing else
#     is possible with the frozen G_C) is computed here: X = (4 pi Z alpha)^2 Int d^3q/(2pi)^3 g_C^{--}(q) sum_ij |chi_ij(q)|^2,
#     chi_ij = FT[(delta_ij + rhat_i rhat_j) phi/(8 pi r)] (spin traces give delta_ik delta_jl). With the Yukawa Green's
#     function e^{-kappa R}/(4 pi R) = kappa sum_l (2l+1)/4pi i_l(kappa r<) k_l(kappa r>) P_l:
#     X = -(Z alpha)^4 m_r^2 Y/(8 n^2 (m+M)),  Y_S = Int Int r r' R R' kappa [(16/3) i_0 k_0 + (2/3) i_2 k_2],
#     Y_P(m-averaged) = Int Int r r' R R' kappa [(28/5) i_1 k_1 + (2/5) i_3 k_3]  (atomic units, kappa = 1/n).
cth2 = sp.Symbol('c', real=True)
okAng = sp.simplify((5 + cth2**2) - (sp.Rational(16, 3) + sp.Rational(2, 3) * sp.legendre(2, cth2))) == 0 and \
    sp.simplify((5 + cth2**2) * cth2 - (sp.Rational(28, 5) * sp.legendre(1, cth2) + sp.Rational(2, 5) * sp.legendre(3, cth2))) == 0
mp.mp.dps = 20
i_l = lambda L, x: mp.sqrt(mp.pi / (2 * x)) * mp.besseli(L + mp.mpf(1) / 2, x)
k_l = lambda L, x: mp.sqrt(2 / (mp.pi * x)) * mp.besselk(L + mp.mpf(1) / 2, x)
r1, r2, cg, kap = mp.mpf('0.7'), mp.mpf('1.9'), mp.mpf('0.3'), mp.mpf('0.6')
Rd = mp.sqrt(r1**2 + r2**2 - 2 * r1 * r2 * cg)
addth = kap * mp.fsum((2 * L + 1) / (4 * mp.pi) * i_l(L, kap * r1) * k_l(L, kap * r2) * mp.legendre(L, cg) for L in range(60))
chk('(7a) angular reduction (5 + c^2 = 16/3 + (2/3)P2; (5 + c^2) c = (28/5)P1 + (2/5)P3) and Yukawa addition theorem',
    okAng and abs(addth / (mp.exp(-kap * Rd) / (4 * mp.pi * Rd)) - 1) < 1e-15)


def Ymm(nv, lv):
    Rl = sp.lambdify(rr, R_nl(nv, lv, rr, 1), 'mpmath'); kap = mp.mpf(1) / nv
    terms = ((sp.Rational(16, 3), 0), (sp.Rational(2, 3), 2)) if lv == 0 else ((sp.Rational(28, 5), 1), (sp.Rational(2, 5), 3))
    tot = 0
    for cf, L in terms:
        inner_ = lambda rp: mp.quad(lambda x: x * Rl(x) * i_l(L, kap * x), [0, rp])
        tot += mpf_of(cf) * kap * 2 * mp.quad(lambda rp: rp * Rl(rp) * k_l(L, kap * rp) * inner_(rp), [0, nv, 4 * nv, 15 * nv, mp.inf])
    return tot


Yv = {name: Ymm(*nl) for name, nl in (('1S', (1, 0)), ('2S', (2, 0)), ('2P', (2, 1)))}
mr_mu = m_mu * m_p / (m_mu + m_p)
unit4 = (Z_num * alpha_num)**4 * mr_mu**2 / (m_mu + m_p) * 10**9          # meV
Xv = {k_: -Yv[k_] / (8 * (1 if k_ == '1S' else 4)) for k_ in Yv}           # units (Z alpha)^4 m_r^2/(m+M)
XL = (Xv['2P'] - Xv['2S']) * unit4
for k_ in Yv:
    say(f'   {k_}: Y = {mp.nstr(Yv[k_], 10)},  <K_T G_C^-- K_T> = {mp.nstr(Xv[k_], 10)} (Z alpha)^4 m_r^2/(m+M)')
say(f'   muH: 2P - 2S of K_T G_C^-- K_T = {mp.nstr(XL, 6)} meV (cancelled by the G_C^-- subtraction inside K_T G_R K_T)')
chk('(7b) second order in K_R through G_C^{--} is nonzero at (Z alpha)^4 m_r^2/(m+M) (not beyond (Z alpha)^4 by itself)',
    all(abs(Xv[k_]) > 1e-3 for k_ in Xv), ', '.join(f'{k_}: {mp.nstr(Xv[k_], 6)}' for k_ in Xv))
# (iii) K_T G_R K_T = K_T G_0 K_T - K_T G_C K_T identically (G_R = G_0 - G_C, (5a)), so its soft part contains -X; the sum
#      is the retarded 4D box, whose -- sector starts at (Z alpha)^5 [(5c),(5d): q^3 T finite, q^4 T -> 0].
out['minus_minus_sector'] = {
    'K_C': 'K_C is block diagonal: K_C G_C^{--} K_C = 0 between Pi_+ at all orders; K_C G_ET^{--} K_C (both constituents at '
           'negative energy, O(q^4) numerator) contributes only in the hard region, at (Z alpha)^5: share of CC in units of P = '
           + str(shares['muH']['--']) + ' (muH), ' + str(shares['mu=1/2']['--']) + ' (m/M = 1/2)',
    'K_T_second_order': 'K_T G_C^{--} K_T (frozen, instantaneous) = X = -(Z alpha)^4 m_r^2 Y/(8 n^2 (m+M)) != 0 at (Z alpha)^4',
    'X_units_(Zalpha)^4_mr^2/(m+M)': {k_: mp.nstr(v, 10) for k_, v in Xv.items()},
    'X_muH_2P_minus_2S_meV': float(XL),
    'cancellation': 'K_T G_R K_T contains -K_T G_C^{--} K_T exactly (G_R = G_0 - G_C); the sum is the retarded box K_T G_0 K_T, '
                    'whose -- sector (seagull x seagull) is (Z alpha)^5: soft V = -(Z alpha)^2/(2 pi m M r^3) and the ln Z alpha '
                    'of TT; with instantaneous photons the -- sector would give a spurious (Z alpha)^4 term (5d)',
    'CT': 'one K_T maps Pi_+ to Pi_-, K_C keeps Pi_-: the CT term does not reach Pi_+ through G_C^{--}; no -- contribution at (Z alpha)^5',
    'paper_SecVIIA_statement': 'correct for the sum (first-order K_T G_R K_T + second-order K_T G_C^{--} K_T), not term by term: '
                               'the second-order term alone is (Z alpha)^4. The muH_recoil.py (Z alpha)^4 total is unaffected because '
                               'it contains neither term.'}
save()

# ================================================================================================================
section('(8) total, limits, muH')
CC_S, CC_L = sp.Integer(-4) / 3, sp.Integer(0)
tot_S, tot_L = CC_S + TT_S_general + CT_S_general, CC_L + TT_L + CT_L
chk('(8a) CC + TT + CT (general n, l = 0) = Eides Eq. (totrecza5lamb) = Pachucki et al. \\label{46}',
    sp.simplify(sp.expand_log(tot_S - E_eides_S, force=True)) == 0 and sp.simplify(sp.expand_log(tot_S - E_pach_S, force=True)) == 0)
chk('(8b) CC + TT + CT (l > 0, symbolic l) = Eides = Pachucki', sp.simplify(tot_L - E_eides_L) == 0 and sp.simplify(tot_L - E_pach_L) == 0)
okn = all(sp.simplify(sp.expand_log(CC_S + TT_S_sym[nv] + CT_S_sym[nv] - E_eides_S.subs(n, nv), force=True)) == 0 for nv in (1, 2, 3, 4))
chk('(8c) the pieces as derived state by state (n = 1..4, cutoffs lambda, r0, sigma eliminated) sum to Eides', okn)
# limits
lim_S = sp.limit((PREF * tot_S * M).subs(n, 2), M, sp.oo)
lim_L = sp.limit((PREF * tot_L * M).subs({n: 2, l: 1}), M, sp.oo)
chk('(8d) M -> oo: the recoil vanishes as m/M (M x Delta E finite and nonzero, n = 2, l = 0 and l = 1)',
    all(not x.has(M, sp.oo, -sp.oo, sp.zoo, sp.nan) and sp.simplify(x) != 0 for x in (lim_S, lim_L)),
    f'{sp.simplify(lim_S)};  {sp.simplify(lim_L)}')
swap = {m: M, M: m}
chk('(8e) symmetry m <-> M of P x coefficient (l = 0 general n; l > 0)',
    sp.simplify(sp.expand_log((PREF * tot_S).xreplace(swap) - PREF * tot_S, force=True)) == 0 and
    sp.simplify((PREF * tot_L).xreplace(swap) - PREF * tot_L) == 0)
chk('(8f) l > 0: no delta_l0 terms (coefficient free of ln Z alpha, of n and of the masses)', tot_L.free_symbols <= {l, lk0},
    str(tot_L.free_symbols))
l2S, l2P = sp.Float(mp.nstr(BL['2S'], 25), 30), sp.Float(mp.nstr(BL['2P'], 25), 30)
pieces = {}
for lab, eS, eL in (('CC', CC_S, CC_L), ('TT', TT_S_general, TT_L), ('CT', CT_S_general, CT_L)):
    pS, pL = numeric_E(eS, 2, None, l2S), numeric_E(eL, 2, 1, l2P)
    coefS = sp.N(eS.subs({n: 2, m: m_mu, M: m_p, Za: Z_num * alpha_num, lk0: l2S}).rewrite(sp.log), 12)
    coefL = sp.N(eL.subs({n: 2, l: 1, lk0: l2P}), 12)
    pieces[lab] = {'2S_coef_of_P': str(coefS), '2P_coef_of_P': str(coefL), '2S_meV': float(pS), '2P_meV': float(pL),
                   'Lamb_2P_minus_2S_meV': float(pL - pS)}
    say(f'   {lab}: 2S {mp.nstr(pS, 8)} meV, 2P {mp.nstr(pL, 8)} meV, Lamb {mp.nstr(pL - pS, 8)} meV')
L_tot = sum(mp.mpf(v['Lamb_2P_minus_2S_meV']) for v in pieces.values())
P_muH = numeric_E(sp.Integer(1), 2, None, 0)
say(f'   P(n=2) for muH = {mp.nstr(P_muH, 10)} meV;  total Lamb shift (Z alpha)^5 recoil = {mp.nstr(L_tot, 10)} meV')
chk('(8g) muH: CC + TT + CT with our Bethe logs = -0.04497 meV (Antognini #22) and = benchmark formula',
    abs(L_tot + mp.mpf('0.04497')) < 5e-6 and abs(L_tot - L_bench) < 1e-9, mp.nstr(L_tot, 10))
out['pieces_n2'] = pieces
out['muH_Lamb_recoil5_meV'] = float(L_tot)
out['P_n2_muH_meV'] = float(P_muH)
out['formulas'].update({'CC_l0': str(CC_S), 'CC_l_gt_0': '0', 'TT_l0': str(TT_S_general), 'TT_l_gt_0': str(TT_L),
                        'CT_l0': str(CT_S_general), 'CT_l_gt_0': str(CT_L), 'total_l0': str(sp.simplify(tot_S)),
                        'total_l_gt_0': str(sp.simplify(tot_L))})
out['not_derived'] = [
    'CT: not evaluated from the 4D frozen kernels by residues. The frozen kernels were reduced to the NR retarded operator '
    '(second order in -(e_a/m_a) p_a.A, Coulomb gauge w.r.t. u, Coulomb ladder in the intermediate state) by argument, '
    'supported by checks (3c), (6a)-(6c); the operator itself was then evaluated exactly (Delta E^<, Delta E^>).',
    'TT soft kernel w(q,Q) at Q != 0 (static seagulls, retarded photons) was derived in the NR limit by hand; only its Q = 0 '
    'limit is checked against the 4D residue computation (5c); its q0 integral is checked in (5k).',
    'Bound-state perturbation theory (Lepage / Bodwin-Yennie-Gregorio form) and the normalization Delta E = <phi|U g U|phi> '
    'with nonrelativistic wave functions are taken over, not rederived; the "-iK -> potential" normalization is that of '
    'calc/muH_recoil.py.',
    'Method of regions (hard q ~ m vs soft q ~ m_r Z alpha) used for CC and TT without a formal proof that no further region '
    'contributes at (Z alpha)^5.',
    'Hyperfine centroid: only spin-averaged traces; spin-dependent (Z alpha)^5 terms are assumed to average out at the centroid.',
    'Gauge independence (Feynman vs u-Coulomb) of the (Z alpha)^5 total: not done (stretch goal).',
    'The (Z alpha)^4 value X of K_T G_C^{--} K_T uses W+m+M -> 2(m+M), kappa -> m_r Z alpha/n and G_C^full -> G_C in the Pi_- '
    'sector (Coulomb resummation there is of relative order (Z alpha)^2).']
out['discrepancies'] += [
    {'item': 'Pachucki et al. equation number', 'detail': 'the brief cites Eq. (54); the arXiv source labels the formula '
     '\\label{46} (with a_n in \\label{47}); its printed number was not verified (a count of numbered display lines in the '
     'source gives 62).'},
    {'item': 'Eides et al. Delta E^> (REVIEW.TEX ~l. 4905)', 'detail': 'the factor delta_l0 is printed after the whole bracket, '
     'which would kill the -(1-delta_l0)/(2l(l+1)(2l+1)) term; the l > 0 term is meant to stand alone, as in Eq. (ctcontr). '
     'Our Delta E^> for l > 0 is -(4/3)/(l(l+1)(2l+1)) P, confirming (ctcontr).'},
    {'item': '-- sector', 'detail': 'the second-order K_R term through G_C^{--} is (Z alpha)^4 '
     'by itself; only its sum with the first-order K_T G_R K_T is beyond (Z alpha)^4, see minus_minus_sector.'}]
save()
say(f'\n{"ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"}   runtime {time.time() - T0:.0f} s')
sys.exit(0 if ok else 1)
