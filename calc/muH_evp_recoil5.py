"""Electronic vacuum polarization in the recoil correction of order (Z alpha)^5 (m/M) m (Salpeter term), muH 2S, 2P and the
Lamb shift 2P - 2S; frozen split, exact in m/M. Target: Patkos, Pantak, Pachucki, arXiv:2611.06480 (Patkos:2026wfg),
Eqs. (deltaVPE5), (58) and Table LambShift (0.18 mueV) [LaTeX labels; printed Eqs. (67), (68), Table III].

Notation (Antognini review): m = muon, M = proton, m_r, Z alpha, beta = m_e/(m_r Z alpha) (reduced-mass atomic units).
Units of intermediate results: u/pi, u = m_r^3 (Z alpha)^5/(m M); <pi delta^3> = R(0)^2/4 in atomic units.

Dressed photon = massless + (alpha/pi) Int_2^oo dxi rho(xi) x [photon of mass lam = m_e xi],
rho = (2/(3 xi)) sqrt(1-4/xi^2)(1+2/xi^2). Massive mode in the static gauge C1 (Yukawa Coulomb + retarded spatial
P^lam_ij = delta_ij - q_i q_j/(q^2+lam^2)); in this gauge the static Breit operator is the whole (Z alpha)^4 term.
  Group 1: massless photons (CC + TT + CT of calc/muH_recoil5.py) with Uehling in H0, wave function, Bethe logarithm;
           CT Delta E^> for a general potential, -(4 Z alpha/(pi m M)) Int dr r^2 V' R R' J(sigma r). The result takes its
           linear response in alpha/pi, the order of group 2; the finite change is kept for comparison.
  Group 2 (first order in alpha/pi, Coulomb wave functions), per lam:
     CC_lam: box + crossed box, one Yukawa and one Coulomb photon, minus frozen iteration and c0 (Breit overlap);
     TT_lam: hard box (P^lam : T = 2) + seagull x seagull with static constituents, Int d^3r (|psi|^2-|psi(0)|^2) V_lam(r);
     CT_L,lam: hard box (Coulomb x longitudinal part of the massive photon) minus the NR pinch (iterated static Breit L term)
               minus its scattering limit 4/3, plus the middle operator with wave functions;
     CT_T,lam: middle operator, -(4 Z alpha/(pi m M)) Int dr r^2 V' R R' J_T(lam r).
Checks: limits lam -> 0 (Eides transtrans, tottrtr, totcul), scattering limit of the middle L operator, group 1 against
Eides' Salpeter term, and the static-proton limit against 2611.06480 Eq. (58) (exact for 2P; for 2S up to O(m_e/m),
verified by scaling Z alpha -> Z alpha/10 at fixed beta). At finite m/M the hard part of group 2 is compared, for each
photon mass, with the two-photon skeleton integral of Eides, Grotch, Shelyuto, exact in m/M (2d, 2e).
Writes results/muH_evp_recoil5.json and .log; exits non-zero if a check fails. Runtime ~1 min on 8 cores.
Radial integrals A_T, B1, B2 in closed form from calc/muH_evp_recoil5_radial.wl (Mathematica), checked here by quadrature (3c).
"""
import json, os, sys, time
import multiprocessing
import numpy as np
import mpmath as mp
from numpy.polynomial import chebyshev as Cheb

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
JSON = os.path.join(RES, 'muH_evp_recoil5.json')
LOG = open(os.path.join(RES, 'muH_evp_recoil5.log'), 'w')
T0 = time.time()
FORK = multiprocessing.get_context('fork')      # the loops over nodes run in parallel; map keeps the order, so sums are unchanged
NPROC = min(8, os.cpu_count() or 1)
out = {'script': 'calc/muH_evp_recoil5.py', 'checks': {}, 'not_derived': [], 'discrepancies': []}
ok = True


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


def save():
    out['runtime_s'] = round(time.time() - T0, 1); out['passed'] = bool(ok)
    json.dump(out, open(JSON, 'w'), indent=1, default=float)


def chk(name, cond, info=''):
    global ok
    ok &= bool(cond); out['checks'][name] = bool(cond)
    say(('PASS ' if cond else 'FAIL ') + name + (('   [' + info + ']') if info else '')); save()


def section(t):
    say('\n' + '=' * 100 + '\n' + t + f'   (t = {time.time() - T0:.0f} s)\n' + '=' * 100)


section('(0) inputs (calc/inputs.json, CODATA 2022)')
inp = json.load(open(os.path.join(HERE, 'inputs.json')))
al = 1 / float(inp['alpha_inv']['value'])
mm, Mp, me = (float(inp[k]['value']) for k in ('m_mu_MeV', 'm_p_MeV', 'm_e_MeV'))
Z = inp['Z_muH']['value']; ZA = Z * al; EP = al / np.pi
MU = mm * Mp / (mm + Mp); MUR = mm / Mp
BL = json.load(open(os.path.join(HERE, '..', 'checks', 'bethe_uehling', 'routeB_results.json')))
out['inputs'] = {k: inp[k] for k in ('alpha_inv', 'm_mu_MeV', 'm_p_MeV', 'm_e_MeV', 'Z_muH')}
LIT = {'eq58_m_units_2S': -1.735494714, 'eq58_m_units_2P': 0.01779723196,       # <lap V_SVP>/(alpha/pi), beta_m, Coulomb wf
       'lapVP_m_units_2S': 0.4844497322, 'lapVP_m_units_2P': -0.009710819792,
       'lapVP_red_2S': 0.4551298543, 'lapVP_red_2P': -0.008726341974,
       'table_deltaE_2S_meV': -0.000257, 'table_deltaE_2P_meV': -0.000005, 'table_Lamb_meV': 0.00018,
       'table_dVP_minus_E_2S_meV': 0.002661, 'source_SVP': 'two independent evaluations, agree to 1e-11',
       # 2611.06480: bound on higher-order recoil of delta E^(5), text after printed Eq. (69); previous estimate, Table III row
       # "Refs. [JentschuraWundt2011, Pachucki2024]" = RMP 96 (2024) 015001 Table I (lit/arxiv/2212.13782)
       'bound_higher_recoil_2P2S_meV': 0.00003, 'previous_estimate_meV': 0.00014, 'previous_estimate_unc_meV': 0.00014,
       # experiment: Antognini, Hagelstein, Pascalutsa, ARNPS 72 (2022) 389, Sec. 4 (lit/arxiv/2205.10076), from Antognini 2013
       'Lamb_exp_meV': 202.3706, 'Lamb_exp_unc_meV': 0.0023,
       'printed_equation_numbers': 'LaTeX labels deltaVPE5, 58 = printed Eqs. (67), (68); E5recVP, LambShift = Tables II, III'}
out['literature'] = LIT
say('alpha^-1 =', 1 / al, ' m_mu, m_p, m_e =', mm, Mp, me, 'MeV;  beta_red =', me / (ZA * MU), ' beta_m =', me / (ZA * mm))

# ================================================================================================================
# Numerov wave functions with the Uehling potential (log grid, Langer transform), as in calc/muH_evp_cross.py
_xg, _wg = np.polynomial.legendre.leggauss(80)
_br = [0, 1, 2, 4, 8, 16, 24, 32, 40, 48]
TG = np.concatenate([(_xg + 1) * (b - a) / 2 + a for a, b in zip(_br[:-1], _br[1:])])
TW = np.concatenate([_wg * (b - a) / 2 for a, b in zip(_br[:-1], _br[1:])])
WZ = np.tanh(TG)**2 * (1 + 0.5 / np.cosh(TG)**2) * TW          # w(z) dz, z = cosh t


def u_tab(r, beta):        # Uehling u(r): V = -1/r + (alpha/pi) u, u = -(2/3) Int w(z) e^{-2 beta z r}/r dz
    o = np.empty_like(r)
    for i0 in range(0, len(r), 4000):
        rb = r[i0:i0 + 4000]
        o[i0:i0 + 4000] = -(2 / (3 * rb)) * (np.exp(-2 * beta * np.outer(rb, np.cosh(TG))) @ WZ)
    return o


def r2up(r, beta):         # r^2 u'(r)
    o = np.empty_like(r); K = 2 * beta * np.cosh(TG)
    for i0 in range(0, len(r), 4000):
        rb = r[i0:i0 + 4000]
        o[i0:i0 + 4000] = (2 / 3) * (((1 + np.outer(rb, K)) * np.exp(-np.outer(rb, K))) @ WZ)
    return o


def numerov(g, h, f0, f1, rev=False):
    # summed form w = c f, w_{i+1} - w_i = D_i, D_i = D_{i-1} + h^2 g_i f_i.  The textbook recursion
    # (12 - 10 c_i) f_i - c_{i-1} f_{i-1} with c = 1 - h^2 g/12 ~ 1 - 6e-10 loses ~7 digits of h^2 g per step;
    # on the 2e5-point grid that gave KC wrong by 1.6e-6 and failed check (1a).  Summed form: 1e-9.
    if rev:
        return numerov(g[::-1], h, f0, f1)[::-1]
    N = len(g); f = np.zeros(N); c = 1 - h * h * g / 12; hg = h * h * g
    f[0], f[1] = f0, f1; w = c[1] * f1; D = w - c[0] * f0
    for i in range(1, N - 1):
        D += hg[i] * f[i]; w += D; f[i + 1] = w / c[i + 1]
    return f


def eigen(l, lv, x, rr, U, E0, im):
    h = x[1] - x[0]; V = -1 / rr + lv * U

    def mism(E):
        g = 2 * rr**2 * (V - E) + (l + 0.5)**2
        fo = numerov(g[:im + 2], h, rr[0]**(l + .5) * (1 - rr[0] / (l + 1)), rr[1]**(l + .5) * (1 - rr[1] / (l + 1)))
        k = np.sqrt(-2 * E); fa = lambda q: q**(1 / k - .5) * np.exp(-k * q)
        fi = numerov(g[im - 1:], h, fa(rr[-1]), fa(rr[-2]), rev=True)
        return (fo[im + 1] - fo[im - 1]) / fo[im] - (fi[2] - fi[0]) / fi[1], fo, fi
    E1, E2 = E0, E0 * (1 + 1e-6); m1, m2 = mism(E1)[0], mism(E2)[0]
    for _ in range(100):
        if m2 == m1: break
        E3 = E2 - m2 * (E2 - E1) / (m2 - m1)
        if abs(E3 - E2) < 2e-16 * abs(E2): E2 = E3; break
        E1, m1, E2 = E2, m2, E3; m2 = mism(E2)[0]
    _, fo, fi = mism(E2)
    return E2, np.concatenate([fo[:im + 1], fi[2:] * fo[im] / fi[1]])


def simpson(y, h):
    return h / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum())


def wf_pieces(lv, beta, NG=200001):
    """<pi delta^3>, <r^-3>_reg, I1 = Int r^2 V' R R' (Coulomb, Uehling parts), K = Int r^2 V' R R' ln r (parts)."""
    xg = np.linspace(np.log(1e-13), np.log(90.0), NG); rg = np.exp(xg); h = xg[1] - xg[0]
    Ug = u_tab(rg, beta); W = r2up(rg, beta); im = int(np.searchsorted(rg, 4.0)); res = {}
    for st, l in (('2S', 0), ('2P', 1)):
        E, f = eigen(l, lv, xg, rg, Ug, -0.125, im)
        f = f / np.sqrt(simpson(np.exp(2 * xg) * f * f, h))
        R = np.exp(-xg / 2) * f; Rp = np.gradient(R, xg, edge_order=2) / rg
        S = lambda y: simpson(y * rg, h)
        R0 = R[0] - (R[1] - R[0]) / (rg[1] - rg[0]) * rg[0] if l == 0 else 0.0
        res[st] = dict(E=E, pid=R0**2 / 4, r3=S(R * R / rg) + (R0**2 * (np.log(rg[0]) + np.euler_gamma) if l == 0 else 0),
                       I1C=S(R * Rp), I1U=S(W * R * Rp), KC=S(R * Rp * np.log(rg)), KU=S(W * R * Rp * np.log(rg)))
    return res


C1 = 4 / 9 - np.euler_gamma / 3                      # J(x) = -(1/3) ln x + c1 + O(x^2)  (calc/muH_recoil5.py, check 6e)


def F_ours(o, lv, lnk, n=2):
    """massless Salpeter (CC + TT + CT, frozen split, exact masses) for a general potential, units u/pi."""
    lap = -2 * (o['I1C'] + lv * o['I1U']); K = o['KC'] + lv * o['KU']
    return (-4 / 3 * o['pid'] - 0.5 * o['r3'] + o['pid'] * (2 * np.log(MU * ZA / mm) - 2 * MUR**2 * np.log(MUR) / (1 - MUR**2)
            + 14 / 3 - 8 / 3 * np.log(2)) + 2 / 3 * lap * np.log(2 / ZA) - 8 / (3 * n**3) * lnk + 4 / 3 * K + 2 * C1 * lap)


def F_ppp(o, lv, lnk, n=2):
    """2611.06480 Eq. (deltaVPE5), units u/pi."""
    lap = -2 * (o['I1C'] + lv * o['I1U'])
    return -7 / 6 * o['r3'] + (62 / 9 - 2 / 3 * np.log(ZA) - 2 * np.log(mm / MU)) * lap / 4 - 8 / (3 * n**3) * lnk


section('(1) group 1: massless photons with the Uehling potential in H0 (all orders in the wave function)')
beta_red = me / (ZA * MU)
with FORK.Pool(NPROC) as pool:
    W0, W1, Wm1, Wh, Wmh = pool.starmap(wf_pieces, [(x * EP, beta_red) for x in (0.0, 1.0, -1.0, 0.5, -0.5)])
UOPI = MU**3 * ZA**5 / (mm * Mp) / np.pi * 1e9          # u/pi in meV
out['u_over_pi_meV'] = UOPI
massLog = -2 * (Mp**2 * np.log(mm / MU) - mm**2 * np.log(Mp / MU)) / (Mp**2 - mm**2)
eides2S = (2 / 3 * np.log(1 / ZA) + 14 / 3 * (np.log(1) + 1.5 + 3 / 4) - 1 / 9 + massLog - 8 / 3 * BL['2S']['C']) / 8
chk('(1a) F(Coulomb, 2S) = Eides Eq. (totrecza5lamb) coefficient / n^3 (numerical wave function; tolerance 2e-6)',
    abs(F_ours(W0['2S'], 0, BL['2S']['C']) - eides2S) < 2e-6, f"{F_ours(W0['2S'], 0, BL['2S']['C']):.9f} vs {eides2S:.9f}")
chk('(1b) first-order <lap u> with Coulomb wave functions = muH_evp_cross values (2S 0.4551298543, 2P -0.008726341974; 1e-5 rel)',
    abs(-2 * W0['2S']['I1U'] / LIT['lapVP_red_2S'] - 1) < 1e-5 and abs(-2 * W0['2P']['I1U'] / LIT['lapVP_red_2P'] - 1) < 1e-5,
    f"{-2 * W0['2S']['I1U']:.10f}, {-2 * W0['2P']['I1U']:.10f}")
G1 = {}
for st in ('2S', '2P'):
    g1 = F_ours(W1[st], EP, BL[st]['CU']) - F_ours(W0[st], 0, BL[st]['C'])
    dvp = F_ppp(W1[st], EP, BL[st]['CU']) - F_ppp(W0[st], 0, BL[st]['C'])
    lapU, KU = -2 * EP * W1[st]['I1U'], EP * W1[st]['KU']
    pred = (4 / 3 * KU + lapU * (2 / 3 * np.log(2) - 0.5 * np.log(ZA) - 5 / 6 - 2 / 3 * np.euler_gamma + 0.5 * np.log(mm / MU))
            - 2 * MUR**2 * np.log(MUR) / (1 - MUR**2) * (W1[st]['pid'] - W0[st]['pid']))
    G1[st] = dict(group1=g1, deltaVP_2611=dvp, lapU=lapU, KU=KU)
    chk(f'(1c) {st}: group 1 - delta_VP(2611.06480) = (4/3) K_U + [(2/3)(ln2 - gamma) - 5/6 - (1/2)ln Z alpha + (1/2)ln(m/m_r)] '
        f'<lap V_U> + exact-mass log x d<pi delta> (analytic)', abs(g1 - dvp - pred) < 1e-9, f'{g1 - dvp:.10e} vs {pred:.10e}')
    say(f'   {st}: group 1 = {g1:.8e} u/pi = {g1 * UOPI * 1e3:.5f} mueV;  2611.06480 delta_VP - E_rec = {dvp * UOPI * 1e3:.5f} mueV')
def linear(F, st):              # d/dx at x = 0 of F with the potential V_C + x V_U (five-point), and its three-point version
    f = lambda o, x: F(o[st], x * EP, BL[st]['C'] + x * BL[st]['linear'])
    a, b = f(Wh, 0.5) - f(Wmh, -0.5), f(W1, 1.0) - f(Wm1, -1.0)
    return (8 * a - b) / 6, a


for st in ('2S', '2P'):
    (g1l, g13), (dvl, _) = linear(F_ours, st), linear(F_ppp, st)
    G1[st].update(group1_linear=g1l, deltaVP_2611_linear=dvl)
    chk(f'(1d) {st}: linear response of group 1, five- vs three-point derivative (1e-5 rel); within 1 % of the finite change',
        abs(g13 / g1l - 1) < 1e-5 and abs(G1[st]['group1'] / g1l - 1) < 1e-2, f"{g1l:.9e} vs {g13:.9e}; finite {G1[st]['group1']:.9e}")
out['group1'] = G1
save()

# ================================================================================================================
section('(2) hard boxes with one massive photon: threshold, exact Dirac propagators, residues')
mp.mp.dps = 40


def sector(s1, s2, cr, ws, m, M, q):
    """i Int dq0/2pi of prod 1/(linear factors) = - sum of upper-half-plane residues (fermion poles s i0; photons -w)."""
    E1, E2 = mp.sqrt(m * m + q * q), mp.sqrt(M * M + q * q)
    roots = [(s1 * E1 - m, s1 == -1)]; C = mp.mpf(1)
    if cr:
        roots.append((s2 * E2 - M, s2 == -1))
    else:
        roots.append((M - s2 * E2, s2 == 1)); C = -C
    for w in ws:
        roots += [(w, False), (-w, True)]
    return -mp.fsum(1 / (C * mp.fprod(z - z2 for j, (z2, _) in enumerate(roots) if j != i)) for i, (z, up) in enumerate(roots) if up)


SECT = [(cr, s1, s2) for cr in (False, True) for s1 in (1, -1) for s2 in (1, -1)]
nT = lambda s, mass, E: (E - s * mass) / (2 * E)


def T_lam(q, m, M, lam):       # TT box + crossed, one massless and one massive spatial photon (P^lam : T = 2)
    E1, E2, w = mp.sqrt(m * m + q * q), mp.sqrt(M * M + q * q), mp.sqrt(q * q + lam * lam)
    return 2 * mp.fsum(nT(s1, m, E1) * nT(s2, M, E2) * sector(s1, s2, cr, [q, w], m, M, q) for cr, s1, s2 in SECT)


def C_L(q, m, M, lam):         # Coulomb (1/q^2) x massive L photon (lam^2/w^2) qhat qhat; line traces s q/(2E) (muH_recoil5, 3c)
    E1, E2, w = mp.sqrt(m * m + q * q), mp.sqrt(M * M + q * q), mp.sqrt(q * q + lam * lam)
    return mp.fsum((lam**2 / (q * q * w * w)) * (s1 * q / (2 * E1)) * ((1 if cr else -1) * s2 * q / (2 * E2))
                   * sector(s1, s2, cr, [w], m, M, q) for cr, s1, s2 in SECT)


def C_pinNR(q, m, M, lam):     # static Breit L term (NR convection currents) iterated with Coulomb through -2 m_r/q^2
    w2 = q * q + lam * lam; mr = m * M / (m + M)
    return -(lam**2 / (4 * m * M * w2)) * (2 * mr / q**2) / w2


def T_eides(q, m, M):               # Eides Eq. (transtrans) as T(q)
    mu = m / M; k = q / m; fT = lambda z: 1 / z - 1 / mp.sqrt(1 + z * z)
    return -mu * (fT(k) - mu**3 * fT(mu * k)) / (4 * (1 - mu**2) * m**3) / q**2


def _gl(ng):
    xs = []
    for i in range(1, ng + 1):
        x = mp.cos(mp.pi * (i - mp.mpf(1) / 4) / (ng + mp.mpf(1) / 2))
        for _ in range(100):
            p0, p1 = mp.mpf(1), x
            for k in range(2, ng + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = ng * (x * p1 - p0) / (x**2 - 1); dx = p1 / dp; x -= dx
            if abs(dx) < mp.mpf(10)**(-mp.mp.dps + 3): break
        xs.append((x, 2 / ((1 - x**2) * dp**2)))
    return xs


XG, WG = zip(*_gl(24))


def qint(f, L):                # Int_0^oo dq in ln q panels of width ln 4 (integrand ~ q at small q, ~ q^-3 at large q)
    a, b = mp.log(mp.mpf('1e-9') * min(L, 1)), mp.log(mp.mpf('1e7')); nP = int(mp.ceil((b - a) / mp.log(4))); h = (b - a) / nP
    return mp.fsum(h / 2 * mp.fsum(w * mp.exp(a + k * h + h / 2 * (x + 1)) * f(mp.exp(a + k * h + h / 2 * (x + 1)))
                                   for x, w in zip(XG, WG)) for k in range(nP))


def hfun(x):                   # 3 sqrt(1+x^2) + 1/sqrt(1+x^2) - 4 - x^2 (= Eides' f - 4 - x^2)
    x = mp.mpf(x)
    if x < mp.mpf('0.02'):
        return -x**6 / 8 + mp.mpf(5) / 32 * x**8 - mp.mpf(21) / 128 * x**10
    return 3 * mp.sqrt(1 + x * x) + 1 / mp.sqrt(1 + x * x) - 4 - x * x


def H(s):                      # Int_0^oo h(x)/(x^2 (x^2+s^2)) dx
    s = mp.mpf(s)
    return mp.quad(lambda x: hfun(x) / (x * x * (x * x + s * s)), [0, s / 10, s, 1, 10, mp.inf] if s > 0 else [0, 1, 10, mp.inf])


one = mp.mpf(1); M_ = mp.mpf(Mp) / mp.mpf(mm)
devT = max(abs(T_lam(mp.mpf(q), one, M_, mp.mpf('1e-9')) / T_eides(mp.mpf(q), one, M_) - 1) for q in ('0.01', '1', '30'))
chk('(2a) T_lam -> Eides transtrans integrand as lam -> 0 (lam/m = 1e-9; q/m = 0.01, 1, 30)', devT < 1e-6, f'{float(devT):.1e}')
chk('(2b) H(0) = -1/3, so CC_lam -> -(8/3) P = 2 x Eides totcul (two assignments of the massive photon)',
    abs(H(0) + mp.mpf(1) / 3) < 1e-12, mp.nstr(H(0), 15))
CLs = {}
for lm in ('1e-3', '1e-2'):
    L = mp.mpf(lm); CLs[lm] = float(16 * M_ * qint(lambda q: q**2 * (C_L(q, one, M_, L) - C_pinNR(q, one, M_, L)), L))
chk('(2c) scattering limit: [CT_L hard - NR pinch]/P -> 4/3 as lam -> 0 (= R(0)^2/3 of the middle L operator, -2 k R^2 j1 term); '
    'deviation linear in lam', abs(CLs['1e-3'] - 4 / 3) < 1e-3 and abs((CLs['1e-2'] - 4 / 3) / (CLs['1e-3'] - 4 / 3) - 10) < 1.5,
    f"{CLs['1e-3']:.8f}, {CLs['1e-2']:.8f}")


def skeleton(L, mu, eides_sub=False):
    """Hard two-photon exchange with one photon of mass L m, units u/pi x |psi(0)|^2/(m_r Z alpha)^3 pi, from Eides et al.
    hep-ph/0002158 Eq. (skelrec), exact in mu = m/M, 1/k^4 -> 2/[k^2 (k^2 + L^2)]. Subtractions: the iterated pinch and the k^2 term
    (static Breit operators), as in group 2 (paper, App. G 1); or, eides_sub, theirs (heavy pole and leading low-momentum term)."""
    f = lambda x: (1 + x**4 / 8) * mp.sqrt(1 + x**2 / 4) - x**3 / 8 * (1 + x**2 / 2)      # paper, Eq. (hardmassive), k = q/m
    br = lambda k: mu * f(k) - f(mu * k)
    pre = 32 / (mu * (1 - mu**2)); c2 = mu * (1 - mu) / 8
    # the k^2 term is subtracted under the integral (qint drops q < 1e-9 L, where the integrand would be constant); its tail
    # above the upper limit 1e7 of qint is added
    v = pre * (qint(lambda k: (br(k) + 1 - mu - c2 * k**2) / (k**2 * (k**2 + L**2)), L) - c2 / mp.mpf('1e7'))
    return v + pre * (c2 * mp.pi / (2 * L) - mu * mp.pi / (2 * L**3)) if eides_sub else v


def hard_total(L, mu):             # CC + TT + CT_L hard parts of group 2 for one photon mass
    return (-(8 / (1 - mu**2)) * (mu**2 * H(L * mu) - H(L)) + 16 / mu * qint(lambda q: q**2 * T_lam(q, one, 1 / mu, L), L)
            + 16 / mu * qint(lambda q: q**2 * (C_L(q, one, 1 / mu, L) - C_pinNR(q, one, 1 / mu, L)), L))


def _dev(a):
    return float(hard_total(*a) / skeleton(*a) - 1)


def _pol(x):                       # node of the spectral integral at m_e = m, m/M -> 0
    return float(skeleton(2 * mp.cosh(x), mp.mpf('1e-8'), True))


xq, wq = np.polynomial.legendre.leggauss(12)
tq = [(a + (x + 1) / 2 * (b - a), w * (b - a) / 2) for a, b in ((0, 1), (1, 2), (2, 4), (4, 7), (7, 12)) for x, w in zip(xq, wq)]
pts = [(mp.mpf(L), mu) for mu in (1 / M_, mp.mpf(1) / 3) for L in ('0.0097', '0.3', '2', '20')]
with FORK.Pool(NPROC) as pool:
    devs, pol = pool.map(_dev, pts), pool.map(_pol, [x for x, _ in tq])
pol = sum(w * 2 / 3 * np.tanh(x)**2 * (1 + 0.5 / np.cosh(x)**2) * f for (x, w), f in zip(tq, pol))
chk('(2d) finite m/M: hard CC + TT + CT_L = skeleton of Eides et al., exact in m/M (m/M of muH and 1/3; lam/m = 0.0097, 0.3, 2, 20; 1e-9 rel)',
    max(map(abs, devs)) < 1e-9, f'{max(map(abs, devs)):.1e}')
chk('(2e) that skeleton gives their polarization radiative-recoil term 2 pi^2/9 - 70/27 (m_e = m, first order in m/M; 1e-6)',
    abs(pol - (2 * np.pi**2 / 9 - 70 / 27)) < 1e-6, f'{pol:.9f} vs {2 * np.pi**2 / 9 - 70 / 27:.9f}')
save()

# ================================================================================================================
section('(3) soft and middle operators with one massive photon (atomic units, Coulomb wave functions)')


def Yd(k, r):
    e = mp.exp(-k * r) / (4 * mp.pi)
    return e / r, -e * (1 + k * r) / r**2, e * (2 + 2 * k * r + (k * r)**2) / r**3


def DD(w, lam, r):             # D^lam_ij(w, r) D^0_ij(w, r), Euclidean photon energy w
    Mm = mp.sqrt(lam * lam + w * w)
    Yw, Yw1, Yw2 = Yd(w, r); Y0, Y01, Y02 = Yd(0, r); G1_, G2_ = Y01 - Yw1, Y02 - Yw2
    A0, B0 = Yw + G1_ / (w * w * r), (G2_ - G1_ / r) / (w * w)
    YM, YM1, YM2 = Yd(Mm, r); Yl, Yl1, Yl2 = Yd(lam, r); H1, H2 = Yl1 - YM1, Yl2 - YM2
    Al, Bl = YM + H1 / (w * w * r), (H2 - H1 / r) / (w * w)
    return 3 * Al * A0 + Al * B0 + Bl * A0 + Bl * B0


def Phi_exact(x):              # r^3 V_lam(r) at r = 1 (both assignments), V in units of u
    with mp.workdps(25):
        return -16 * mp.pi * mp.quad(lambda w: DD(w, x, mp.mpf(1)), [0, mp.mpf('0.1'), 1, 5, 20, mp.inf])


TA, TB, NPH = np.log(1e-6), np.log(90.0), 120
tn = np.cos(np.pi * (np.arange(NPH) + 0.5) / NPH)
PC = Cheb.chebfit(tn, np.array([float(Phi_exact(mp.mpf(float(x)))) for x in np.exp(TA + (tn + 1) * (TB - TA) / 2)]), NPH - 1)


def Phi(x):
    x = np.asarray(x, float); o = np.empty_like(x); lo, hi = x < 1e-6, x > 90; mid = ~(lo | hi)
    o[lo] = -1 / np.pi; o[hi] = 0.0; o[mid] = Cheb.chebval(2 * (np.log(x[mid]) - TA) / (TB - TA) - 1, PC)
    return o


chk('(3a) seagull x seagull potential, massless limit: Phi(0) = -1/pi (= 2 C/r^3, C = -(Z alpha)^2/(2 pi m M))',
    abs(float(Phi_exact(mp.mpf('1e-7'))) + 1 / np.pi) < 1e-10)
chk('(3b) Chebyshev table of Phi reproduces direct quadrature (x = 0.37, 3.3, 41; 1e-9)',
    max(abs(Phi(np.array([x]))[0] - float(Phi_exact(mp.mpf(x)))) for x in (0.37, 3.3, 41.0)) < 1e-9)
xl, wl = np.polynomial.legendre.leggauss(40)


def lint(f, lo, hi):           # Int_lo^hi f(r) dr in ln r panels of width 0.5
    a, b = np.log(lo), np.log(hi); P = int(np.ceil((b - a) / 0.5)); h = (b - a) / P; tot = 0.0
    for i in range(P):
        rr = np.exp(a + i * h + h * (xl + 1) / 2); tot += np.sum(wl * h / 2 * rr * f(rr))
    return tot


WFn = {'2S': (lambda r: (1 - r / 2) * np.exp(-r / 2) / np.sqrt(2), 0.5), '2P': (lambda r: r * np.exp(-r / 2) / (2 * np.sqrt(6)), 0.0)}
AT = {'2S': lambda k: (k * (10 + 1 / (1 + k * k)) - (11 + 4 * k * k) * np.arctan(k)) / (16 * k * k),
      '2P': lambda k: (k * (2 + 1 / (1 + k * k)) - 3 * np.arctan(k)) / (48 * k * k)}               # Int R R' j1(kr)/r dr
B1 = {'2S': lambda k: -((2 * k * (11 + 19 * k**2 + 7 * k**4)) / (1 + k * k)**2 - 22 * np.arctan(k)) / (16 * k**3),
      '2P': lambda k: -((2 * k * (3 + 5 * k**2 + k**4)) / (1 + k * k)**2 - 6 * np.arctan(k)) / (48 * k**3)}  # Int R R'(j0-2j1/x)
B2 = {'2S': lambda k: -((-2 * k * (4 + 7 * k**2 + 2 * k**4)) / (1 + k * k)**2 + 8 * np.arctan(k)) / (8 * k * k),
      '2P': lambda k: k / (12 * (1 + k * k)**2)}                                                     # Int R^2 j1(kr) dr
j0 = lambda x: np.sin(x) / x
# j1 by its series below x = 0.01: sin x/x^2 - cos x/x cancels to ~1e-16/x^2 absolute (0.03 at x = 3e-8), and a linear grid
# starting at r = 1e-7 gave that point weight h, so the first version of (3c) failed by 6e-6 for 2S (2P has R R' ~ r).
j1 = lambda x: np.where(x < 1e-2, x / 3 - x**3 / 30 + x**5 / 840, (np.sin(x) / x - np.cos(x)) / np.maximum(x, 1e-2))
okR, devR = True, 0.0
for st, (R, _) in WFn.items():
    Rp = (lambda R: (lambda r: (R(r + 1e-6) - R(r - 1e-6)) / 2e-6))(R)
    for kv in (0.3, 2.5):
        num = [lint(lambda r: R(r) * Rp(r) * j1(kv * r) / r, 1e-12, 80.0), lint(lambda r: R(r) * Rp(r) * (j0(kv * r) - 2 * j1(kv * r) / (kv * r)), 1e-12, 80.0),
               lint(lambda r: R(r)**2 * j1(kv * r), 1e-12, 80.0)]
        devR = max(devR, max(abs(a - b) for a, b in zip(num, (AT[st](kv), B1[st](kv), B2[st](kv)))))
okR = devR < 1e-8
chk('(3c) closed-form radial integrals A_T, B1, B2 (Mathematica) = quadrature (2S, 2P; k = 0.3, 2.5; 1e-8)', okR, f'{devR:.1e}')


def TT_soft(st, lam):
    R, R0s = WFn[st]
    return np.pi * lint(lambda r: (R(r)**2 - R0s) * Phi(lam * r) / r, 1e-9, max(200.0, 200 / lam))


def CT_T(st, lam):
    return -4 * lint(lambda k: k / (k * k + lam * lam)**1.5 * AT[st](k), 1e-5 * min(lam, 1), 1e6 * max(lam, 1))


def CT_Lmid(st, lam):
    return -0.5 * lint(lambda k: k * k * lam**2 / (k * k + lam * lam)**2.5 * (4 * B1[st](k) - 2 * k * B2[st](k)),
                       1e-5 * min(lam, 1), 1e6 * max(lam, 1))


chk('(3d) middle L operator at large lam -> R(0)^2/3 (its scattering limit, 2S; lam = 1e4)', abs(CT_Lmid('2S', 1e4) - 0.5 / 3) < 1e-4,
    f"{CT_Lmid('2S', 1e4):.8f}")
TTS = 2 * np.log(2 * ZA / 2) + 2 * 1.5 + 0.5 + 8 / 3 * (1 - np.log(2)) + massLog          # Eides tottrtr, n = 2
L6 = mp.mpf('1e-6'); TTh6 = float(16 * M_ * qint(lambda q: q**2 * T_lam(q, one, M_, L6), L6))
s6 = TTh6 / 8 + TT_soft('2S', 1e-6 * mm / (MU * ZA))
chk('(3e) TT_lam: hard + soft -> 2 x Eides tottrtr as lam -> 0 (2S, lam/m = 1e-6; 2e-6)', abs(s6 - 2 * TTS / 8) < 2e-6,
    f'{s6:.9f} vs {2 * TTS / 8:.9f}')
save()

# ================================================================================================================
section('(4) spectral integral over xi; exact masses, static-proton limit, and Z alpha -> Z alpha/10 at fixed beta')
PANELS = [0, 0.5, 1, 2, 3, 4.5, 6, 8, 10, 12.5, 15, 17.5]
xg12, wg12 = np.polynomial.legendre.leggauss(12)
PID = {'2S': 1 / 8, '2P': 0.0}


def _node(a):
    mur, Mratio, mu_over_m, za, m_e, t = a
    lm = 2 * np.cosh(t) * m_e / mm; L = mp.mpf(lm); lau = lm / (mu_over_m * za)
    CC = -(8 / (1 - mur**2)) * (mur**2 * float(H(L * mp.mpf(mur))) - float(H(L)))
    TTh = float(16 * Mratio * qint(lambda q: q**2 * T_lam(q, one, Mratio, L), L))
    CLh = float(16 * Mratio * qint(lambda q: q**2 * (C_L(q, one, Mratio, L) - C_pinNR(q, one, Mratio, L)), L))
    return {st: dict(CC=PID[st] * CC, TTh=PID[st] * TTh, CLh=PID[st] * (CLh - 4 / 3), TTs=TT_soft(st, lau), CTT=CT_T(st, lau),
                     CTL=CT_Lmid(st, lau)) for st in PID}


def group2(mur, Mratio, mu_over_m, za, m_e):
    """(alpha/pi) Int dxi rho(xi) [pieces], units u/pi; xi = 2 cosh t."""
    nodes = [((x + 1) * (b - a) / 2 + a, EP * w * (b - a) / 2) for a, b in zip(PANELS[:-1], PANELS[1:]) for x, w in zip(xg12, wg12)]
    with FORK.Pool(NPROC) as pool:
        vals = pool.map(_node, [(mur, Mratio, mu_over_m, za, m_e, t) for t, _ in nodes], 1)
    acc = {st: dict(CC=0.0, TTh=0.0, CLh=0.0, TTs=0.0, CTT=0.0, CTL=0.0) for st in PID}
    for (t, w), v in zip(nodes, vals):
        wt = w * (2 / 3) * np.tanh(t)**2 * (1 + 0.5 / np.cosh(t)**2)
        for st in PID:
            for key in acc[st]:
                acc[st][key] += wt * v[st][key]
    return acc


G2 = group2(MUR, M_, MU / mm, ZA, me)
say('   exact masses: group-2 pieces (u/pi):', {st: {k: f'{v:.5e}' for k, v in d.items()} for st, d in G2.items()})
G2inf = group2(0.0, mp.mpf(10)**7, 1.0, ZA, me)
G2inf10 = group2(0.0, mp.mpf(10)**7, 1.0, ZA / 10, me / 10)
beta_m = me / (ZA * mm)
Wm = wf_pieces(0.0, beta_m)
D58 = lambda za: 29 / 9 + np.pi**2 / 6 + 2 * np.log(beta_m * za) + np.log(beta_m * za)**2
res_inf = {}
for st in PID:
    extra = EP * (4 / 3 * Wm[st]['KU'] + 2 / 3 * (np.log(2) - np.euler_gamma) * (-2 * Wm[st]['I1U']))
    SVP = LIT['eq58_m_units_' + st]
    o_ = sum(G2inf[st].values()) + extra; t_ = EP * (-SVP - 4 / 3 * D58(ZA) * PID[st])
    o10 = sum(G2inf10[st].values()) + extra; t10 = EP * (-SVP - 4 / 3 * D58(ZA / 10) * PID[st])
    res_inf[st] = dict(ours=o_, eq58=t_, ours_Za10=o10, eq58_Za10=t10)
    say(f'   {st} static proton, [delta E - c_VP <lap V_VP>] in (m^2/M)(Z alpha)^5/pi: ours {o_:.8e}, Eq.(58) {t_:.8e}; '
        f'at Z alpha/10: ours {o10:.8e}, Eq.(58) {t10:.8e}')
out['static_limit_vs_eq58'] = res_inf
chk('(4a) static proton, 2P: our group 2 + (4/3)K_U + (2/3)(ln2-gamma)<lap V_U> = -<lap V_SVP> of 2611.06480 Eq. (58) (1e-6 rel)',
    abs(res_inf['2P']['ours'] / res_inf['2P']['eq58'] - 1) < 1e-6, f"{res_inf['2P']['ours'] / res_inf['2P']['eq58']:.9f}")
r1 = (res_inf['2S']['ours'] - res_inf['2S']['eq58']) / EP; r10 = (res_inf['2S']['ours_Za10'] - res_inf['2S']['eq58_Za10']) / EP
chk('(4b) static proton, 2S: ours - Eq. (58) is O(m_e/m) [beyond 2611.06480]: shrinks by ~10 when Z alpha -> Z alpha/10 at fixed beta '
    '(ratio 7..12) and is < 1 % of the braces', 7 < r1 / r10 < 12 and abs(r1 * EP / res_inf['2S']['eq58']) < 0.01,
    f'{r1:.6f} -> {r10:.6f} (alpha/pi units)')
save()

# ================================================================================================================
section('(5) result: eVP correction to the (Z alpha)^5 recoil, exact masses; comparison with 2611.06480')
RESv = {}
for st in PID:
    g2 = sum(G2[st].values())
    RESv[st] = dict(group1_meV=G1[st]['group1_linear'] * UOPI, group2_meV=g2 * UOPI, total_meV=(G1[st]['group1_linear'] + g2) * UOPI,
                    total_finite_group1_meV=(G1[st]['group1'] + g2) * UOPI,
                    deltaVP_2611_meV=G1[st]['deltaVP_2611'] * UOPI, deltaVP_2611_linear_meV=G1[st]['deltaVP_2611_linear'] * UOPI,
                    group2_pieces_u_over_pi=G2[st])
# 2611.06480 Eq. (58) as printed: m-units, prefactor m^2/M
eq58_meV = {'2S': -0.000222494, '2P': -6.210e-6}
for st in PID:
    RESv[st]['eq58_meV'] = eq58_meV[st]
    RESv[st]['ppp_formula_total_meV'] = RESv[st]['deltaVP_2611_meV'] + eq58_meV[st]          # their prescription: finite change
    RESv[st]['ppp_formula_linear_meV'] = RESv[st]['deltaVP_2611_linear_meV'] + eq58_meV[st]
    RESv[st]['ppp_table_total_meV'] = RESv[st]['deltaVP_2611_meV'] + LIT['table_deltaE_' + st + '_meV']
lamb = {k: RESv['2P'][k] - RESv['2S'][k] for k in ('total_meV', 'total_finite_group1_meV', 'ppp_formula_total_meV',
        'ppp_formula_linear_meV', 'ppp_table_total_meV', 'group1_meV', 'group2_meV')}
out['result'] = RESv; out['lamb_2P_minus_2S'] = lamb
for st in PID:
    say(f"   {st}: ours {RESv[st]['total_meV'] * 1e3:+.4f} mueV (group 1 {RESv[st]['group1_meV'] * 1e3:+.4f}, group 2 "
        f"{RESv[st]['group2_meV'] * 1e3:+.4f});  2611.06480 formula {RESv[st]['ppp_formula_total_meV'] * 1e3:+.4f}, table "
        f"{RESv[st]['ppp_table_total_meV'] * 1e3:+.4f} mueV")
say(f"   Lamb 2P-2S: ours {lamb['total_meV'] * 1e3:+.4f} mueV;  2611.06480 Eq. (58) as printed {lamb['ppp_formula_total_meV'] * 1e3:+.4f};"
    f"  their table {lamb['ppp_table_total_meV'] * 1e3:+.4f} (quoted 0.18)")
say(f"   first order in alpha throughout: ours {lamb['total_meV'] * 1e3:+.4f}, Eqs. (67) + (68) {lamb['ppp_formula_linear_meV'] * 1e3:+.4f} mueV; "
    f"with the finite change of the wave functions in group 1: {lamb['total_finite_group1_meV'] * 1e3:+.4f}")
chk('(5a) our delta_VP column reproduces 2611.06480 Table LambShift implicitly: table total 2P-2S = 0.18 mueV (rounding 0.005)',
    abs(lamb['ppp_table_total_meV'] - LIT['table_Lamb_meV']) < 5e-6, f"{lamb['ppp_table_total_meV'] * 1e3:.4f} mueV")
out['discrepancies'].append({'item': '2611.06480 Table E5recVP, delta E^(5)(muH 2S)', 'table': -0.000257, 'Eq58_as_printed': -0.000222494,
    'resolution': 'Eq. (58) confirmed independently by the frozen-split covariant calculation in the static-proton limit '
                  '(2P exact, 2S up to O(m_e/m)); the table entry does not follow from Eq. (58). Lamb: 0.147 (Eq. 58) vs 0.18 (table) mueV.'})
out['discrepancies'].append({'item': 'mass dependence of delta E^(5)', 'note': 'exact-mass result shifts the Lamb value from 0.147 to '
    f"{lamb['total_meV'] * 1e3:.3f} mueV, larger than the <0.03 mueV bound quoted in 2611.06480 for higher-order recoil"})
save()
say(f'\nall checks passed: {ok}   (runtime {time.time() - T0:.0f} s)')
sys.exit(0 if ok else 1)
