"""Relativistic (spin- and recoil-dependent) correction to the leading electronic vacuum polarization (eVP) in the
muonic-hydrogen Lamb shift E(2P_1/2) - E(2S_1/2), hyperfine centroid, order alpha (Z alpha)^4, in the frozen split.

Notation (Antognini-Hagelstein-Pascalutsa review): m = muon, M = proton, m_r = mM/(m+M), Z alpha. Bjorken-Drell.
Atomic units of the reduced mass inside: r in 1/(Z alpha m_r), energies in (Z alpha)^2 m_r; H0 = p^2/2 - 1/r, E_2 = -1/8.
Uehling potential (paper Sec. VII B, calc/muH_evp.py):  delta V = (alpha/pi)(Z alpha)^2 m_r u(r),
    u(r) = -(2/3) Int_1^oo dz w(z) y_lam(r),  y_lam = exp(-lam r)/r,  lam = 2 beta z,  beta = m_e/(Z alpha m_r),
    w(z) = sqrt(z^2-1)/z^2 (1 + 1/(2z^2))   [= Karshenboim et al. Int dv rho_e(v), lam^2 = 4 m_e^2/(1-v^2)].
Every quantity linear in u is computed per Yukawa y_lam in closed form (sympy) and then integrated over z (mpmath).

Frozen split (paper Secs. II, IV, V; calc/muH_evp.py, calc/muH_recoil.py). Zeroth order H0(W) = p^2/2m_C(W) + V;
first-order kernel H1(W) = [1/2m_r - 1/2m_C(W)] p^2 + H_B, H_B = Breit operators (Coulomb gauge w.r.t. u).
The eVP enters K_C as delta K = delta V(q_perp) uslash x uslash; its first-order shift <delta V>_{m_C(W_n)}/F0' is in
calc/muH_evp.py. The cross terms through alpha (Z alpha)^4 are:
 (a) eVP companions of the Breit operators: V -> delta V in the Pauli reduction of K_C between the spinors of G_R
     (Darwin_U of both particles, muon self spin-orbit_U) and in the static transverse photon of K_R
     (cross spin-orbit_U, orbit-orbit_U with the Coulomb-gauge projector T = 1 - qhat qhat). The eVP-dressed photon in
     the covariant Coulomb gauge is J0^2/(q^2_perp (1+Pi(q^2))) + transverse/(q^2 (1+Pi(q^2))): at u.q = 0 both
     components carry the same Uehling function, which is why V -> delta V in every static Breit term.
 (b) retardation of the eVP-corrected Coulomb exchange: Pi(q^2) depends on q0 = u.q, so the Coulomb exchange minus
     its value at u.q = 0 belongs to K_R. Iterated with the full Coulomb dynamics (ladder through G_R, crossed box in
     K_R) it gives, at alpha (Z alpha)^4, the operator -(alpha Z alpha/mM) Int dv rho_e lam^2 (p'^2-p^2)^2/(q^2(q^2+lam^2)^2),
     derived below (time-ordered form, expansion in (H0-E)/omega).
 (c) second order 2 <delta V G' H1>, reduced Coulomb Green's function, H1 including the l-independent p^2 term.
 (d) energy dependence of the zeroth order: d/dW of the eigenvalue of H0(W)+H1(W) vanishes at this order, which
     removes the 1/F0' of the first-order formula.
Breit-type organization (zeroth order p^2/2m_r + V, Karshenboim et al. arXiv:1112.2739, Jentschura arXiv:1107.1737):
 first order <H1^eVP> (C1eVP gauge, no retardation needed) + 2 <V_U G' H_B>. The script shows both give the same total.

Second order: Dalgarno-Lewis in radial form, delta R = (F - <F>) R, r^2 R^2 F' = 2 I_y, I_X(r) = Int_0^r s^2 R^2 (X-<X>),
so 2<A G' y> = -4 FP Int_0^oo I_A I_y/(r^2 R^2) dr (Hadamard finite part at the node of 2S). Independent check:
Hellmann-Feynman, d/dlam <O> for p^2/2 - 1/r + lam u with Numerov radial solutions of the full Uehling problem.
M -> oo at fixed m_r (Karshenboim's C0): checked against exact Dirac-Coulomb states with the Uehling potential.

Benchmarks: Jentschura Table I (all entries), Karshenboim et al. Eqs. (5), (6), (breit1c1/2), (grotch1c1), (breit2c1),
(grotch2c1), Tables I-III. A literature number we miss by more than one unit in its last digit counts as explained only
if the source's own numbers violate an exact identity (e.g. static C2eVP = C1eVP value + addition) by more than our
deviation while ours satisfies it, or an independent computation here (exact Dirac) confirms ours; all such cases are
listed in results/muH_evp_cross.json under "benchmarks". Jentschura's printed dw_3 carries 1/4 where 1/2 is meant
(lam -> 0 limit and his Table I); we use 1/2.

Writes results/muH_evp_cross.json; exits non-zero if any check fails. Runtime about 5 minutes.
"""
import json, os, sys, time
import numpy as np
import sympy as sp
import mpmath as mp

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
out, ok = {'script': 'calc/muH_evp_cross.py'}, True
T0 = time.time()


def chk(name, cond, info=''):
    global ok
    ok &= bool(cond)
    out.setdefault('checks', {})[name] = bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name + (('   [' + info + ']') if info else ''), flush=True)


# ---------------------------------------------------------------- inputs (single source) -------------------------------
inp = json.load(open(os.path.join(HERE, 'inputs.json')))
mp.mp.dps = 30
alpha = 1 / mp.mpf(str(inp['alpha_inv']['value']))
me, mmu, mpr = (mp.mpf(str(inp[k]['value'])) for k in ('m_e_MeV', 'm_mu_MeV', 'm_p_MeV'))
Z = inp['Z_muH']['value']
mr = mmu * mpr / (mmu + mpr)
beta = me / (Z * alpha * mr)
xr = mmu / mpr                                           # m/M
rm, rM = mr / mmu, mr / mpr                              # m_r/m, m_r/M
meV = mp.mpf(10)**9
unit4 = alpha / mp.pi * (Z * alpha)**4 * mr * meV        # (alpha/pi)(Z alpha)^4 m_r in meV
unit2 = alpha / mp.pi * (Z * alpha)**2 * mr * meV        # (alpha/pi)(Z alpha)^2 m_r in meV
out['inputs'] = {k: v['value'] for k, v in inp.items() if not k.startswith('_')}
out['parameters'] = dict(beta=float(beta), kappa=float(1 / beta), m_over_M=float(xr),
                         unit_alpha_pi_Za4_mr_meV=float(unit4), unit_alpha_pi_Za2_mr_meV=float(unit2))
print(f'beta = m_e/(Z alpha m_r) = {mp.nstr(beta, 10)} (Jentschura: 0.7373836),  m/M = {mp.nstr(xr, 8)},'
      f'  (alpha/pi)(Z alpha)^4 m_r = {mp.nstr(unit4, 10)} meV')

# ---------------------------------------------------------------- literature benchmarks (read from the LaTeX sources) ---
LIT = {
    'Karshenboim2012': dict(
        ref='S. G. Karshenboim, V. G. Ivanov, E. Yu. Korzinin, "Relativistic recoil corrections to the '
            'electron-vacuum-polarization contribution in light muonic atoms", PRA 85 (2012) 032509, arXiv:1112.2739 '
            '(lit/arxiv/1112.2739/vp_rec_rel19.tex)',
        convention='E = (alpha/pi)(Z alpha)^4 m_R [C0 + C1 m/M + C2 (m/M)^2], fixed kappa = Z alpha m_R/m_e (Eq. 4)',
        C0={'2s': -0.042224, '2p1/2': -0.0089077, '2p3/2': -0.00089011},          # Eq. (5) [allc0]
        E0_Lamb_meV=0.020843,                                                       # Eq. (6)
        C1_C1eVP={'2s': 0.038089, '2p1/2': 0.00090127, '2p3/2': 0.00090127},      # Eq. (breit1c1), Breit, C1eVP gauge
        C2_C1eVP={'2s': -0.07618, '2p1/2': 0.003542, '2p3/2': -0.004475},         # Eq. (breit1c2)
        C1_C2eVP_static={'2s': 0.063585, '2p1/2': 0.0028496},                      # Table I (t:1c), static, C2eVP
        C2_C2eVP_static={'2s': -0.1271, '2p1/2': -0.0003444, '2p3/2': -0.008362},  # Table II (t:2c) / Eq. (breit2c2)
        C1_twophoton={'2s': -0.025483, '2p1/2': -0.0019484},                       # Table I (t:1c)
        C2_retardation={'2s': 0.02548, '2p1/2': 0.001948},                         # Table II (t:2c)
        C2_twophoton={'2s': 0.02548, '2p1/2': 0.001948},                           # Table II (t:2c)
        static_C2eVP_Grotch_ErelminusE0_Lamb_meV=-0.0042785,                       # text after Eq. (grotch2c1)
        Lamb_meV=0.018759, FS_2p3_2p1_meV=0.0049638,                               # Table III (t:ls)
        old_values_meV={'Veitia-Pachucki 2004': 0.0169, 'Borie 2011 (Grotch, C2eVP static)': 0.0169},
        operators='Eq. (breit1): C1eVP Breit Hamiltonian; Eq. (addition): C2eVP - C1eVP static = '
                  '+alpha Z alpha/(Mm) Int rho_e lam^2 (p_i^2-p_f^2)^2/(k^2(k^2+lam^2)^2); Eq. (retard): retardation '
                  '1/M^2 x same; Eq. (twopho): two-photon -1/(M m_R) x same; Eq. (cancel): sum of the three = 0'),
    'Jentschura2011': dict(
        ref='U. D. Jentschura, "Relativistic reduced-mass and recoil corrections to vacuum polarization in muonic '
            'hydrogen, muonic deuterium and muonic helium ions", PRA 84 (2011) 012505, arXiv:1107.1737 '
            '(lit/arxiv/1107.1737/pra.tex)',
        convention='Table I; dE1_i = K[<dw_i>] (Eqs. dvvp, EE1), dE2_j = 2 K[<dH_j|dpsi>] (Eqs. EE2, wfcorr); '
                   'dH_1 = p^4, dH_2 = Darwin (with proton Darwin-Foldy, delta_I = 1), dH_3 = orbit-orbit, dH_4 = s.o.',
        table={'2P1/2': dict(d1_1=-0.000558, d1_2=0.000064, d1_3=-0.000290, d1_4=-0.002026, d1=-0.002811,
                             d2_1=-0.001124, d2_2=0.0, d2_3=-0.000269, d2_4=-0.001283, d2=-0.002676, tot=-0.005486),
               '2S1/2': dict(d1_1=0.029112, d1_2=-0.001928, d1_3=-0.002280, d1_4=0.0, d1=0.024904,
                             d2_1=-0.084996, d2_2=0.044911, d2_3=-0.009064, d2_4=0.0, d2=-0.049149, tot=-0.024245)},
        Lamb_meV=0.018759, beta_p=0.7373836),
    'Antognini2013': dict(ref='A. Antognini et al., Ann. Phys. 331 (2013) 127, arXiv:1208.2637, text near Table 1 '
                              '(lit/arxiv/1208.2637)', item2_meV=0.018759, item19_meV=-0.002084),
}
out['literature'] = LIT

# ======================================================================================================================
# 1. Closed forms per Yukawa y = exp(-lam r)/r, Coulomb states of unit reduced mass and charge (sympy)
# ======================================================================================================================
r, s, lam = sp.symbols('r s lam', positive=True)
Eb = sp.Rational(-1, 8)                                   # E_2 in units (Z alpha)^2 m_r
STATES = {'2S': (1 / sp.sqrt(2) * (1 - r / 2) * sp.exp(-r / 2), 0), '2P': (1 / (2 * sp.sqrt(6)) * r * sp.exp(-r / 2), 1)}
yuk = sp.exp(-lam * r) / r
LOGS = [sp.log(lam + 1), sp.log(lam), sp.log(2)]


def _terms(f):
    """f = sum coeff * r^k * exp(-c r): yields (coeff, k, c)."""
    for t in sp.Add.make_args(sp.expand(sp.powsimp(sp.expand(f), combine='exp'))):
        k, c, coeff = 0, 0, 1
        for fa in sp.Mul.make_args(t):
            if fa.func == sp.exp:
                cc = -sp.expand(fa.args[0]).coeff(r)
                assert sp.expand(fa.args[0] + cc * r) == 0
                c += cc
            elif fa == r:
                k += 1
            elif fa.is_Pow and fa.base == r:
                k += fa.exp
            else:
                assert not fa.has(r), fa
                coeff *= fa
        yield coeff, k, c


def tidy(e):
    """rational functions of lam times log(lam+1), log(lam), log 2: collect and cancel."""
    e = sp.expand(sp.expand_log(e, force=True))
    return sum(sp.factor(sp.cancel(cf)) * mon for mon, cf in sp.collect(e, LOGS, evaluate=False).items())


def is_zero(e):
    e = sp.expand(sp.expand_log(e, force=True))
    return all(sp.cancel(sp.together(cf)) == 0 for cf in sp.collect(e, LOGS, evaluate=False).values())


def Iinf(f):
    """Int_0^oo f dr, f = sum coeff r^k exp(-c r), c > 0, termwise Hadamard finite parts at r = 0,
    FP Int_0^oo r^(-m-1) e^(-c r) dr = (-c)^m/m! (H_m - gamma - ln c). The divergent parts (eps^-j, ln eps, gamma)
    cancel in the sum when f is integrable at 0, which is asserted through the ln c coefficients."""
    tot, logs = 0, 0
    for coeff, k, c in _terms(f):
        if k >= 0:
            tot += coeff * sp.factorial(k) / c**(k + 1)
        else:
            m = -k - 1
            tot += coeff * (-c)**m / sp.factorial(m) * (sp.harmonic(m) - sp.log(c))
            logs += coeff * (-c)**m / sp.factorial(m)
    assert sp.cancel(sp.together(sp.expand(logs))) == 0, 'not integrable at r = 0'
    return tidy(tot)


def I0(f):
    """Int_0^r f(s) ds, f = sum coeff s^k exp(-c s) with k >= 0."""
    tot = 0
    for coeff, k, c in _terms(f):
        assert k >= 0, 'integrand singular at 0'
        tot += (coeff * r**(k + 1) / (k + 1) if c == 0 else
                coeff * sp.factorial(k) / c**(k + 1) * (1 - sp.exp(-c * r) * sum((c * r)**j / sp.factorial(j) for j in range(k + 1))))
    return sp.expand(tot)


def radial_d(H):
    """d_i d_j H(r) = a delta_ij + b rhat_i rhat_j."""
    return sp.diff(H, r) / r, sp.diff(H, r, 2) - sp.diff(H, r) / r


# integrator self-test against adaptive quadrature (40 digits) on an integrand with termwise-divergent pieces
_f = r**2 * STATES['2S'][0]**2 * (yuk + sp.diff((1 - sp.exp(-lam * r)) / (lam**2 * r), r, 2))
_ff = sp.lambdify((r, lam), sp.expand(_f), 'mpmath')
with mp.workdps(40):
    _q = mp.quad(lambda x: _ff(x, mp.mpf('1.7')), [mp.mpf('1e-15'), 1, 5, 20, mp.inf])
chk('finite-part integrator = adaptive quadrature (lam = 1.7, termwise-divergent integrand), 1e-15',
    abs(_q / sp.N(Iinf(_f).subs(lam, sp.Rational(17, 10)), 30) - 1) < 1e-15)

SYM = {}
for st, (Rn, l) in STATES.items():
    rho = sp.expand(r**2 * Rn**2)
    Rp = sp.diff(Rn, r)
    assert Iinf(rho) == 1
    assert sp.simplify(sp.diff(Rn, r, 2) + 2 * Rp / r + (2 * (Eb + 1 / r) - l * (l + 1) / r**2) * Rn) == 0
    d = {}
    d['ybar'] = Iinf(rho * yuk)                                         # <y>
    R0sq = sp.limit(Rn, r, 0)**2
    d['darwin'] = tidy(lam**2 * d['ybar'] - R0sq)                       # <lap y> = lam^2 <y> - 4 pi |psi(0)|^2
    d['so'] = Iinf(rho * sp.diff(yuk, r) / r) if l > 0 else sp.Integer(0)   # <y'/r>
    d['ry'] = Iinf(rho * r * sp.diff(yuk, r))                           # <r y'>  (scaling identity)
    d['yE'] = Iinf(rho * yuk * (Eb + 1 / r))                            # <y (E + 1/r)>
    dens = Rp**2 + l * (l + 1) * Rn**2 / r**2                           # grad R . grad R (angular-averaged)
    # orbit-orbit kernel (k+k').T.(k+k')/4mM x v(q), v = y: operator (1/mM)[p_i A_ij p_j - (1/4) d_i d_j A_ij],
    # A_ij = FT[v(q) T_ij(q)] = delta_ij y + d_i d_j H.  Coulomb gauge T = 1 - qq/q^2: H = (1-exp(-lam r))/(lam^2 r),
    # d_i d_j A_ij = 0.  C1eVP (Jentschura, Karshenboim Eq. breit1): T = 1 - qq/(q^2+lam^2), H = exp(-lam r)/(2 lam),
    # d_i d_j A_ij = FT[-q_i q_j A_ij(q)] = -lam^2 (exp(-lam r)/r - lam exp(-lam r)/2).
    for gauge, H, ddA in (('ooC2', (1 - sp.exp(-lam * r)) / (lam**2 * r), 0),
                          ('ooC1', sp.exp(-lam * r) / (2 * lam), -lam**2 * (sp.exp(-lam * r) / r - lam * sp.exp(-lam * r) / 2))):
        a_, b_ = radial_d(H)
        d[gauge] = Iinf(((yuk + a_) * dens + b_ * Rp**2) * r**2 - ddA * rho / 4)
    # C2 - C1 static difference = -(lam^2/4mM)(p'^2-p^2)^2 G(q), G(q) = 4pi/(q^2(q^2+lam^2)^2) [Karshenboim Eq.
    # (addition) for v = -y]; on Coulomb eigenstates <[p^2,[p^2,G]]> = -4 m_r <G' V'>, V' = 1/r^2, so per 1/mM:
    # add = lam^2 <G'/r^2>, G(r) = FT[G(q)] = (1/r - exp(-lam r)/r - lam exp(-lam r)/2)/lam^4
    G = (1 / r - sp.exp(-lam * r) / r - lam * sp.exp(-lam * r) / 2) / lam**4
    d['add'] = Iinf(lam**2 * rho * sp.diff(G, r) / r**2)
    # Jentschura's split of the C1eVP orbit-orbit term, for v = +y: dw2 = +(lam^2/4) exp(-lam r)(1 - lam r/2)/r,
    # dw3 = +(1/2) p_i exp(-lam r)[delta_ij/r + (1+lam r) rhat_i rhat_j/r] p_j.  The source prints 1/4 in dw3; that is
    # a misprint: lam -> 0 must give his dH_3 (prefactor 1/2), and his Table I entries dE1_3 need 1/2 (checked below).
    d['jw2'] = Iinf(lam**2 / 4 * rho * sp.exp(-lam * r) * (1 - lam * r / 2) / r)
    d['jw3'] = Iinf(sp.exp(-lam * r) / 2 * (dens / r + (1 + lam * r) * Rp**2 / r) * r**2)
    # Dalgarno-Lewis building blocks: I_X(r) = Int_0^r s^2 R^2 (X - <X>) ds
    Nr = I0(rho)
    d['Iy'] = sp.expand(I0(rho * yuk) - d['ybar'] * Nr)
    Ops = {'P2': 2 * (Eb + 1 / r), 'P4c': (Eb + 1 / r)**2}
    if l > 0:
        Ops['SO'] = 1 / r**3
    Abar = {k: Iinf(rho * A) for k, A in Ops.items()}
    d['IA'] = {k: sp.expand(I0(rho * A) - Abar[k] * Nr) for k, A in Ops.items()}
    dbar = R0sq / (4 * sp.pi)
    d['IA']['D'] = sp.expand(dbar * (1 - Nr))                           # delta^3(r): jump dbar at r = 0+
    Abar['D'] = dbar
    w_oo = r * (2 * Rp**2 + l * (l + 1) * Rn**2 / r**2)                 # p.(1+rhat rhat)/r.p density, Int = <oo>
    Abar['OO'] = Iinf(w_oo)
    d['Joo'] = sp.expand(I0(w_oo) - Abar['OO'] * Nr)
    d['Koo'] = sp.expand(2 * r * Rn * Rp)
    d['Abar'], d['R'], d['Rp'], d['l'], d['R0sq'], d['N'] = Abar, Rn, Rp, l, R0sq, Nr
    SYM[st] = d
    print(f'{st}: <y> = {d["ybar"]};  <oo>_Coul = {Abar["OO"]};  <(E+1/r)^2> = {Abar["P4c"]}  ({time.time() - T0:.0f} s)',
          flush=True)

# checks of the closed forms
for st, d in SYM.items():
    chk(f'({st}) C2 - C1 orbit-orbit (A_ij forms) = Karshenboim Eq. (addition) via <[p^2,[p^2,G]]> = -4<G\'/r^2>, '
        f'all lam, symbolic', is_zero(d['ooC2'] - d['ooC1'] - d['add']))
    chk(f'({st}) C1eVP orbit-orbit (our A_ij form) = Jentschura dw2 + dw3, all lam, symbolic',
        is_zero(d['ooC1'] - d['jw2'] - d['jw3']))
    chk(f'({st}) lam -> 0: Yukawa orbit-orbit (both gauges) -> Coulomb (1/2)<p(1+rr)/r p>; <oo>_Coul = 3/8 (2S), 1/8 (2P) '
        f'as in results/muH_recoil.json', all(sp.limit(d[g], lam, 0) == d['Abar']['OO'] / 2 for g in ('ooC2', 'ooC1'))
        and d['Abar']['OO'] == {'2S': sp.Rational(3, 8), '2P': sp.Rational(1, 8)}[st])
    with mp.workdps(80):
        big = [float(abs(sp.lambdify(r, e, 'mpmath')(mp.mpf(150)))) for e in
               [d['Iy'].subs(lam, sp.Rational(3, 2))] + list(d['IA'].values()) + [d['Joo']]]
    chk(f'({st}) I_y(r), I_A(r), J_oo(r) vanish at r -> oo (orthogonality to the state), |.| < 1e-50 at r = 150',
        max(big) < 1e-50)
# (b) algebra of the time-ordered derivation (per Yukawa, v = +y normalization, a.u.).  Coulomb-gauge eVP exchange
# 4pi[1/q^2 - lam^2/(q^2 (omega^2 - q0^2))]; static part = Uehling; per ordering R0 (omega/2)/(omega + H - E) with
# R0 = -4pi lam^2/(q^2 omega^2); third term of the expansion with [H, e^{-iq.r1}] = e^{-iq.r1}(q^2 - 2q.p1)/2m,
# [e^{iq.r2}, H] = -e^{iq.r2}(2q.p2 + q^2)/2M, p1 = -p2 = p.
qq, q0, mm_, MM_ = sp.symbols('q q0 m M', positive=True)
pv, qv = sp.Matrix(sp.symbols('p1:4', real=True)), sp.Matrix(sp.symbols('k1:4', real=True))
om2 = qq**2 + lam**2
dot = lambda a_, b_: (a_.T * b_)[0]
ord1 = (dot(qv, qv) - 2 * dot(qv, pv)) * (2 * dot(qv, -pv) + dot(qv, qv))          # p' = p - q
ord2 = (dot(qv, qv) - 2 * dot(qv, -pv)) * (2 * dot(qv, pv) + dot(qv, qv))          # p' = p + q
pp1, pp2 = pv - qv, pv + qv
R0 = -4 * sp.pi * lam**2 / (qq**2 * om2)
# the same operator from the propagator: first order in q0^2, q0^2 -> (energy to particle 1)(energy to particle 2) = -(p'^2-p^2)^2/(4 mM)
x_, D_ = sp.symbols('x_ D_', positive=True)
prop_ = 4 * sp.pi * (1 / qq**2 - lam**2 / (qq**2 * (om2 - x_)))
chk('(b) replacement rule: first order of the eVP Coulomb propagator in (u.q)^2, with (u.q)^2 -> -(p\'^2-p^2)^2/(4 mM), = the time-ordered kernel',
    sp.simplify(sp.diff(prop_, x_).subs(x_, 0) * (D_ / (2 * mm_)) * (-D_ / (2 * MM_))
                - lam**2 * D_**2 / (4 * mm_ * MM_) * 4 * sp.pi / (qq**2 * om2**2)) == 0)      # = kernel of the next check
chk('(b) algebra: static part of the Coulomb-gauge eVP exchange = Uehling; both time orderings give (p\'^2-p^2)^2; '
    'kernel = -R0 (p\'^2-p^2)^2/(4 mM omega^2) = (lam^2/4mM) G(q) (p\'^2-p^2)^2 = -(C2 - C1 static), G = 4pi/(q^2(q^2+lam^2)^2)',
    sp.simplify(4 * sp.pi * (1 / qq**2 - lam**2 / (qq**2 * om2)) - 4 * sp.pi / om2) == 0
    and sp.expand(ord1 - (dot(pp1, pp1) - dot(pv, pv))**2) == 0 and sp.expand(ord2 - (dot(pp2, pp2) - dot(pv, pv))**2) == 0
    and sp.simplify(-R0 / (4 * mm_ * MM_ * om2) - lam**2 / (4 * mm_ * MM_) * 4 * sp.pi / (qq**2 * om2**2)) == 0)
out['closed_forms_per_yukawa'] = {st: {k: str(v) for k, v in d.items() if k in
                                       ('ybar', 'darwin', 'so', 'ooC2', 'ooC1', 'add', 'jw2', 'jw3')} for st, d in SYM.items()}
SYMf = {st: sp.lambdify(lam, d['ybar'], 'mpmath') for st, d in SYM.items()}

# ======================================================================================================================
# 2. First-order pieces: spectral integral over the Uehling weight, z = cosh(xi): w(z) dz = tanh^2 xi (1+1/(2cosh^2 xi)) dxi
# ======================================================================================================================
XI_BREAKS = [0, 1, 2, 4, 8, 16, 32, 48]                    # exp(-48) ~ 1e-21: the integrands decay at least like 1/z


def spec(f):
    """<u-quantity> = -(2/3) Int_1^oo w(z) f(lam = 2 beta z) dz, adaptive (mpmath)."""
    g = lambda t: mp.tanh(t)**2 * (1 + 1 / (2 * mp.cosh(t)**2)) * f(2 * beta * mp.cosh(t))
    return -mp.mpf(2) / 3 * mp.quad(g, XI_BREAKS)


FO = {}
for st, d in SYM.items():
    FO[st] = {k: spec(sp.lambdify(lam, d[k], 'mpmath')) for k in
              ('ybar', 'darwin', 'so', 'ry', 'yE', 'ooC2', 'ooC1', 'add', 'jw2', 'jw3') if d[k] != 0}
    FO[st]['so'] = FO[st].get('so', mp.mpf(0))
    print(f'{st}: <u> = {mp.nstr(FO[st]["ybar"], 15)};  <lap u> = {mp.nstr(FO[st]["darwin"], 12)};  '
          f'oo_C2[u] = {mp.nstr(FO[st]["ooC2"], 12)};  oo_C1[u] = {mp.nstr(FO[st]["ooC1"], 12)};  '
          f'add[u] = {mp.nstr(FO[st]["add"], 12)}  ({time.time() - T0:.0f} s)', flush=True)
E_NR_check = (FO['2P']['ybar'] - FO['2S']['ybar']) * unit2
chk('NR leading eVP, <u>_2P - <u>_2S, reproduces results/muH_evp.json E_NR (1e-9 relative)',
    abs(E_NR_check / mp.mpf(json.load(open(os.path.join(RES, 'muH_evp.json')))['E_NR_meV']) - 1) < 1e-9,
    f'{mp.nstr(E_NR_check, 12)} meV')

# ======================================================================================================================
# 3. Second order, Dalgarno-Lewis in radial form (closed-form I_y per Yukawa, fixed Gauss rule over xi for I_u)
# ======================================================================================================================
def gauss(breaks, n):
    xg, wg = np.polynomial.legendre.leggauss(n)
    X, Wt = [], []
    for a_, b_ in zip(breaks[:-1], breaks[1:]):
        X += list((xg + 1) * (b_ - a_) / 2 + a_); Wt += list(wg * (b_ - a_) / 2)
    return np.array(X), np.array(Wt)


RMAX = 60                                                  # R^2 ~ exp(-r): beyond r = 60 only the FP tail term survives


def DL(NXI, NR):
    """second-order quantities 2<X G' u> for X = P2 (p^2), P4c ((E+1/r)^2), D (delta^3), SO (1/r^3), OO (p(1+rr)/r p)."""
    xiN, xiW = gauss(XI_BREAKS, NXI)
    lamN = [2 * beta * mp.cosh(mp.mpf(t)) for t in xiN]
    wxiN = [mp.mpf(wt) * mp.tanh(mp.mpf(t))**2 * (1 + 1 / (2 * mp.cosh(mp.mpf(t))**2)) for t, wt in zip(xiN, xiW)]
    sg, ws = gauss([0, 1, 2, 4, 8, 16, 28, 40], NR)
    res = {}
    for st, d in SYM.items():
        rs = 2 if st == '2S' else 4                        # node of R_20 at r = 2 (finite-part point); 2P: plain split
        # r in (0, rs] as r = rs exp(-sigma); r in [rs, RMAX] by panels
        rB, wB = gauss([rs, rs + 0.5, rs + 1.5, rs + 3.5, rs + 7.5, rs + 15, rs + 30, RMAX], NR)
        rN, wN = np.concatenate([rs * np.exp(-sg), rB]), np.concatenate([rs * np.exp(-sg) * ws, wB])
        Iy = sp.lambdify((r, lam), d['Iy'], 'mpmath')
        IA = {k: sp.lambdify(r, v, 'mpmath') for k, v in d['IA'].items() if v != 0}
        Rf, Rpf = sp.lambdify(r, d['R'], 'mpmath'), sp.lambdify(r, d['Rp'], 'mpmath')
        Kf, Jf = sp.lambdify(r, d['Koo'], 'mpmath'), sp.lambdify(r, d['Joo'], 'mpmath')
        IU = lambda rr: -mp.mpf(2) / 3 * mp.fsum(wx * Iy(rr, lx) for wx, lx in zip(wxiN, lamN))

        def numer(rr, iu):                                 # 2<X G' u> = FP Int numer/(r^2 R^2) dr
            o = {k: -4 * f(rr) * iu for k, f in IA.items()}
            o['OO'] = 4 * iu * (Kf(rr) - Jf(rr))           # = 2<delta R|p(1+rr)/r p|R>
            return o
        if st == '2S':                                     # r^2 R^2 = D0 (r - r0)^2 [1 + O((r - r0)^2)], no simple pole
            r0 = mp.mpf(rs); D0 = (r0 * Rpf(r0))**2
            c = {k: v / D0 for k, v in numer(r0, IU(r0)).items()}
        else:
            c = {k: mp.mpf(0) for k in list(IA) + ['OO']}
        acc = {k: mp.mpf(0) for k in c}
        for rr_, ww in zip(rN, wN):
            rr = mp.mpf(rr_); nm = numer(rr, IU(rr)); den = (rr * Rf(rr))**2
            for k in acc:
                acc[k] += ww * (nm[k] / den - c[k] / (rr - rs)**2)
        for k in acc:                                      # FP Int_0^oo c/(r-r0)^2 = -c/r0, and its tail beyond RMAX
            acc[k] += -c[k] / rs - c[k] / (RMAX - rs)
        res[st] = acc
    return res


SO_ = DL(40, 24)
for st in SO_:
    print(st, {k: mp.nstr(v, 12) for k, v in SO_[st].items()}, f'({time.time() - T0:.0f} s)', flush=True)
SOc = DL(28, 16)
chk('Dalgarno-Lewis quadrature converged: rules (40, 24) and (28, 16) nodes per panel agree to 1e-10 relative',
    all(abs(SOc[st][k] / SO_[st][k] - 1) < 1e-10 for st in SO_ for k in SO_[st]),
    'max rel. diff %.1e' % max(float(abs(SOc[st][k] / SO_[st][k] - 1)) for st in SO_ for k in SO_[st]))

# ======================================================================================================================
# 4. Independent check: Hellmann-Feynman, 2 <O G' u> = d/dlam <O>_lam for H = p^2/2 - 1/r + lam u (full Uehling),
#    Numerov on x = ln r (double precision), 4-point central difference in lam
# ======================================================================================================================
bf = float(beta)
xgU, wgU = gauss([0, 1, 2, 4, 8, 16, 24, 32, 40, 48], 120)
wtU = np.tanh(xgU)**2 * (1 + 0.5 / np.cosh(xgU)**2) * wgU


def u_tab(rr):
    o = np.empty_like(rr)
    for i0 in range(0, len(rr), 4000):
        rb = rr[i0:i0 + 4000]
        o[i0:i0 + 4000] = -(2 / (3 * rb)) * (np.exp(-2 * bf * np.outer(rb, np.cosh(xgU))) @ wtU)
    return o


for rt in (1e-9, 0.01, 0.5, 3.0, 20.0):                    # tabulation against the adaptive spectral integral
    ref = spec(lambda L, x=mp.mpf(rt): mp.exp(-L * x) / x)
    assert abs(u_tab(np.array([rt]))[0] / float(ref) - 1) < 1e-12, (rt, u_tab(np.array([rt]))[0], ref)


def numerov(g, h, f0, f1, rev=False):
    N = len(g); f = np.zeros(N); c = 1 - h * h * g / 12
    if not rev:
        f[0], f[1] = f0, f1
        for i in range(1, N - 1):
            f[i + 1] = ((12 - 10 * c[i]) * f[i] - c[i - 1] * f[i - 1]) / c[i + 1]
    else:
        f[-1], f[-2] = f0, f1
        for i in range(N - 2, 0, -1):
            f[i - 1] = ((12 - 10 * c[i]) * f[i] - c[i + 1] * f[i + 1]) / c[i - 1]
    return f


def eigen(l, lv, x, rr, U, E0, im):
    """Eigenvalue near E0 of u'' = [l(l+1)/r^2 + 2(V - E)]u, V = -1/r + lv U, matched log-derivative at x[im]."""
    h = x[1] - x[0]; V = -1 / rr + lv * U

    def mism(E):
        g = 2 * rr**2 * (V - E) + (l + 0.5)**2
        fo = numerov(g[:im + 2], h, rr[0]**(l + .5) * (1 - rr[0] / (l + 1)), rr[1]**(l + .5) * (1 - rr[1] / (l + 1)))
        k = np.sqrt(-2 * E); fa = lambda q: q**(1 / k - .5) * np.exp(-k * q)
        fi = numerov(g[im - 1:], h, fa(rr[-1]), fa(rr[-2]), rev=True)
        return (fo[im + 1] - fo[im - 1]) / fo[im] - (fi[2] - fi[0]) / fi[1], fo, fi
    E1, E2 = E0, E0 * (1 + 1e-6); m1, m2 = mism(E1)[0], mism(E2)[0]
    for _ in range(100):
        if m2 == m1:
            break
        E3 = E2 - m2 * (E2 - E1) / (m2 - m1)
        if abs(E3 - E2) < 2e-16 * abs(E2):
            E2 = E3; break
        E1, m1, E2 = E2, m2, E3; m2 = mism(E2)[0]
    _, fo, fi = mism(E2)
    return E2, np.concatenate([fo[:im + 1], fi[2:] * fo[im] / fi[1]])


def simpson(y, h):
    return h / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum())


def observ(l, lv, E, f, x, rr, U):
    h = x[1] - x[0]
    f = f / np.sqrt(simpson(np.exp(2 * x) * f * f, h))
    R = np.exp(-x / 2) * f
    fp = np.gradient(f, h, edge_order=2)
    fp[2:-2] = (-f[4:] + 8 * f[3:-1] - 8 * f[1:-3] + f[:-4]) / (12 * h)
    dR = np.exp(-1.5 * x) * (fp - f / 2)
    w = np.exp(2 * x) * f * f                               # r^2 R^2 dr = w dx
    o = dict(E=E, P2=simpson(w * 2 * (-0.125 + 1 / rr), h), P4c=simpson(w * (-0.125 + 1 / rr)**2, h),
             P4=simpson(w * 4 * (E + 1 / rr - lv * U)**2, h),          # ||p^2 psi||^2 = <p^4>
             OO=simpson((2 * dR**2 + l * (l + 1) * R**2 / rr**2) * rr * rr, h))
    if l == 0:
        o['D'] = (R[0] - (R[1] - R[0]) / (rr[1] - rr[0]) * rr[0])**2 / (4 * np.pi)
    else:
        o['SO'] = simpson(w / rr**3, h)
    return o


HF, HSTEP = {}, 0.02
for NG in (60001, 120001):
    xg_ = np.linspace(np.log(1e-12), np.log(70.0), NG); rg_ = np.exp(xg_); Ug = u_tab(rg_)
    im = int(np.searchsorted(rg_, 4.0))
    for st, l in (('2S', 0), ('2P', 1)):
        res = {}
        for lv in (-2 * HSTEP, -HSTEP, HSTEP, 2 * HSTEP):
            E, f = eigen(l, lv, xg_, rg_, Ug, -0.125 + lv * float(FO[st]['ybar']), im)
            res[lv] = observ(l, lv, E, f, xg_, rg_, Ug)
        HF[(NG, st)] = {k: (8 * (res[HSTEP][k] - res[-HSTEP][k]) - (res[2 * HSTEP][k] - res[-2 * HSTEP][k]))
                        / (12 * HSTEP) for k in res[HSTEP]}
    print(f'HF Numerov N = {NG}: ', {k: {q: f'{v:.10g}' for q, v in HF[(NG, k)].items()} for k in ('2S', '2P')},
          f'({time.time() - T0:.0f} s)', flush=True)

# DL against HF, and the scaling identity for the l-independent p^2 operator
for st in ('2S', '2P'):
    q = SO_[st]
    q['P4'] = 4 * q['P4c'] - 8 * (FO[st]['yE'] - FO[st]['ybar'] / 8)       # 2<p^2 dpsi|p^2 psi>, <E + 1/r> = 1/8
    chk(f'({st}) DL: 2<p^2 G\' u> = 2<r u\'> (scaling of the Coulomb problem), 1e-10 relative',
        abs(q['P2'] / (2 * FO[st]['ry']) - 1) < 1e-10, f'{mp.nstr(q["P2"], 12)} vs {mp.nstr(2 * FO[st]["ry"], 12)}')
    for k in q:
        hf1, hf2 = HF[(120001, st)][k], HF[(60001, st)][k]
        chk(f'({st}) second order 2<{k} G\' u>: Dalgarno-Lewis = Hellmann-Feynman (Numerov), 1e-6 relative',
            abs(float(q[k]) / hf1 - 1) < 1e-6, f'DL {float(q[k]):.10g}, HF {hf1:.10g} (N/2 grid {hf2:.10g})')
    chk(f'({st}) first order <u>: d E/d lam (Numerov) = closed form, 1e-6 relative',
        abs(HF[(120001, st)]['E'] / float(FO[st]['ybar']) - 1) < 1e-6)

# ======================================================================================================================
# 5. Assembly. Units (alpha/pi)(Z alpha)^4 m_r; mass factors rm = m_r/m, rM = m_r/M; <sigma.L> = sL
# ======================================================================================================================
LEV = {'2S1/2': ('2S', 0), '2P1/2': ('2P', -2), '2P3/2': ('2P', 1)}
Xs = sp.Symbol('x', positive=True)                         # x = m/M at fixed m_r and beta (Karshenboim's expansion)
rm_s, rM_s = 1 / (1 + Xs), Xs / (1 + Xs)


def pieces(lev, rm_, rM_):
    st, sL = LEV[lev]; f, q = FO[st], SO_[st]
    pi_ = sp.pi if isinstance(rm_, sp.Basic) else mp.pi
    P = {}
    # (a) eVP companions of the Breit operators (first order in delta K, Coulomb gauge w.r.t. u)
    P['a_darwin_mu'] = rm_**2 / 8 * f['darwin']           # (1/8m^2) lap V_U : G_R, Pi_+ block + one-flip blocks
    P['a_darwin_p'] = rM_**2 / 8 * f['darwin']            # proton Darwin-Foldy companion
    P['a_so_self'] = rm_**2 / 4 * sL * f['so']            # (1/4m^2)(V_U'/r) s.L : one-flip blocks of G_R
    P['a_so_cross'] = rm_ * rM_ / 2 * sL * f['so']        # (1/2mM)(V_U'/r) s.L : K_R (static transverse, eVP)
    P['a_oo_C2'] = rm_ * rM_ * f['ooC2']                  # orbit-orbit, T = 1 - qhat qhat, eVP : K_R
    # (b) retardation of the eVP Coulomb exchange (q0 dependence of Pi), ladder through G_R + crossed box in K_R
    P['b_ret_2gamma'] = -rm_ * rM_ * f['add']
    # (c) second order 2 <delta V G' H_B> (Breit operators of calc/muH_recoil.py)
    P['c_p4'] = -(rm_**3 + rM_**3) / 8 * q['P4']
    P['c_darwin'] = pi_ / 2 * (rm_**2 + rM_**2) * q.get('D', 0)
    P['c_so'] = (rm_**2 / 4 + rm_ * rM_ / 2) * sL * q.get('SO', 0)
    P['c_oo'] = -rm_ * rM_ / 2 * q['OO']
    return P


def breit_C1(lev, rm_, rM_):
    """Breit-type organization (Karshenboim Eq. breit1 = Jentschura dw_i, C1eVP gauge) + second order."""
    st, sL = LEV[lev]; f = FO[st]; P = pieces(lev, rm_, rM_)
    J = dict(d1_1=P['a_darwin_mu'] + P['a_darwin_p'], d1_2=rm_ * rM_ * f['jw2'], d1_3=rm_ * rM_ * f['jw3'],
             d1_4=P['a_so_self'] + P['a_so_cross'], d2_1=P['c_p4'], d2_2=P['c_darwin'], d2_3=P['c_oo'], d2_4=P['c_so'])
    J['d1'] = J['d1_1'] + J['d1_2'] + J['d1_3'] + J['d1_4']; J['d2'] = J['d2_1'] + J['d2_2'] + J['d2_3'] + J['d2_4']
    J['tot'] = J['d1'] + J['d2']
    return J


PC = {lev: pieces(lev, rm, rM) for lev in LEV}
BJ = {lev: breit_C1(lev, rm, rM) for lev in LEV}
for lev in LEV:
    print(lev, {k: mp.nstr(v * unit4, 8) for k, v in PC[lev].items()}, flush=True)

# ---- first-order frozen eVP (as in calc/muH_evp.py), the l-independent second-order term (c_p2) and (d) -------------
n = 2
xn = (Z * alpha / n)**2
cubic = lambda w_: 16 * n**2 * w_**2 * (w_ - mmu - mpr) + (Z * alpha)**2 * (w_**2 - (mpr - mmu)**2) * (w_ + mmu + mpr)
W2 = mp.findroot(cubic, mmu + mpr - mr * xn / 2)
mCf = lambda w_: (w_ + mmu + mpr) * (w_**2 - (mpr - mmu)**2) / (8 * w_**2)
mC2, mCp = mCf(W2), mp.diff(mCf, W2)
F0p = 1 + xn / 2 * mCp                                     # = 1 - e0'(W_2)
e1p = xn * mCp * (mC2 / mr - mp.mpf(1) / 2)                # d/dW <[1/2m_r - 1/2m_C(W)] p^2>_{m_C(W)}
dVmu = lambda mu, st: alpha / mp.pi * (Z * alpha)**2 * mu * meV * (
    -mp.mpf(2) / 3 * mp.quad(lambda t: mp.tanh(t)**2 * (1 + 1 / (2 * mp.cosh(t)**2))
                             * SYMf[st](2 * me / (Z * alpha * mu) * mp.cosh(t)), XI_BREAKS))
FR = {}
for lev, (st, sL) in LEV.items():
    if st in FR:
        continue
    eNR, eC = dVmu(mr, st), dVmu(mC2, st)
    FR[st] = dict(E_NR=eNR, E_mC=eC, E_frozen=eC / F0p,
                  c_p2=unit2 * (1 - mr / mC2) / 2 * SO_[st]['P2'],     # 2<dV G' [1/2m_r - 1/2m_C(W_2)] p^2>
                  d=eC * (1 - 1 / F0p))                                 # removes 1/F0': d/dW[e0 + e1] = O((Z alpha)^4)
FRL = {k: FR['2P'][k] - FR['2S'][k] for k in FR['2S']}
mu_evp = json.load(open(os.path.join(RES, 'muH_evp.json')))
chk('first-order frozen eVP (Lamb) reproduces results/muH_evp.json E_frozen and E_NR (1e-9 relative)',
    abs(FRL['E_frozen'] / mp.mpf(mu_evp['E_frozen_meV']) - 1) < 1e-9 and abs(FRL['E_NR'] / mp.mpf(mu_evp['E_NR_meV']) - 1) < 1e-9)
chk('(d) W-independence of H0 + H1: |e0\' + e1\'| = O((Z alpha)^4) << F0\' - 1 = c (Z alpha/2)^2',
    abs(1 - F0p + e1p) < 1e-3 * abs(F0p - 1), f'1 - e0\' - e1\' - 1 = {mp.nstr(-(F0p - 1) + e1p, 4)}, F0\' - 1 = {mp.nstr(F0p - 1, 6)}')
chk('(c_p2) + (d) cancel the frozen-minus-NR difference of the first order: E_frozen + c_p2 + d - E_NR = O(alpha (Z alpha)^6) '
    '(< 1e-8 meV)', abs(FRL['E_frozen'] + FRL['c_p2'] + FRL['d'] - FRL['E_NR']) < 1e-8,
    f'c_p2 = {mp.nstr(FRL["c_p2"], 10)}, wave-function part of E_frozen - E_NR = {mu_evp["dE_wavefunction_meV"]:.10g}; '
    f'd = {mp.nstr(FRL["d"], 10)}, energy-dependence part = {mu_evp["dE_energy_dependence_meV"]:.10g}')

# ---- totals --------------------------------------------------------------------------------------------------------
meVd = lambda D: {k: v * unit4 for k, v in D.items()}
PCm = {lev: meVd(PC[lev]) for lev in LEV}
for lev in LEV:
    st = LEV[lev][0]
    PCm[lev]['c_p2'], PCm[lev]['d'] = FR[st]['c_p2'], FR[st]['d']
LAMB = {k: PCm['2P1/2'][k] - PCm['2S1/2'][k] for k in PCm['2S1/2']}
FS = {k: PCm['2P3/2'][k] - PCm['2P1/2'][k] for k in PCm['2S1/2']}
cross_sum = {lev: mp.fsum(PCm[lev].values()) for lev in LEV}
cross_L = mp.fsum(LAMB.values())
breit_L = (BJ['2P1/2']['tot'] - BJ['2S1/2']['tot']) * unit4
frozen_rel_L = FRL['E_frozen'] + cross_L - FRL['E_NR']
print(f'Lamb shift: frozen cross terms (a)+(b)+(c)+(d) = {mp.nstr(cross_L, 10)} meV;  relativistic eVP correction: '
      f'frozen {mp.nstr(frozen_rel_L, 10)} meV, Breit-type {mp.nstr(breit_L, 10)} meV', flush=True)

K12, J11 = LIT['Karshenboim2012'], LIT['Jentschura2011']
chk('total relativistic eVP correction to E(2P1/2) - E(2S1/2) = 0.018759 meV (Jentschura Table I; Karshenboim Table III), '
    '|diff| < 1e-6 meV', abs(frozen_rel_L - K12['Lamb_meV']) < 1e-6, f'{mp.nstr(frozen_rel_L, 10)} meV')
chk('frozen-split total = Breit-type total (zeroth order p^2/2m_r + V), |diff| < 1e-8 meV',
    abs(frozen_rel_L - breit_L) < 1e-8, f'diff = {mp.nstr(frozen_rel_L - breit_L, 3)} meV')
pred = K12['Lamb_meV'] - mu_evp['dE_meV']
chk('cross-term sum (a)+(b)+(c)+(d) = 0.018759 - (E_frozen - E_NR) = %.6f meV (prediction of muH_evp), |diff| < 1e-6 meV'
    % pred, abs(cross_L - pred) < 1e-6, f'{mp.nstr(cross_L, 10)} meV')
chk('fine structure E(2P3/2) - E(2P1/2), relativistic eVP = 0.0049638 meV (Karshenboim Table III), |diff| < 1e-7 meV',
    abs(mp.fsum(FS.values()) - K12['FS_2p3_2p1_meV']) < 1e-7, f'{mp.nstr(mp.fsum(FS.values()), 10)} meV')

# ---- Jentschura Table I, piece by piece ----------------------------------------------------------------------------
JT = {}
for lev, key in (('2S1/2', '2S1/2'), ('2P1/2', '2P1/2')):
    JT[lev] = {k: float(v * unit4) for k, v in BJ[lev].items()}
    bad = {k: (JT[lev][k], J11['table'][key][k]) for k in J11['table'][key]
           if abs(JT[lev][k] - J11['table'][key][k]) > 0.6e-6}
    chk(f'({lev}) all 15 entries of Jentschura Table I (first-order dw_1..4, second-order dH_1..4, sums), '
        f'|diff| <= 0.6e-6 meV', not bad, str(bad) if bad else '')

# ---- Karshenboim et al.: expansion in m/M at fixed m_R and kappa (Eq. 4) -------------------------------------------
def C_of(lev, drop=()):
    """[C0, C1, C2] of Karshenboim Eq. (4): expansion in x = m/M at fixed m_r and beta of the sum of the pieces."""
    Psym = pieces(lev, rm_s, rM_s)
    ser = sp.series(sum(v for k, v in Psym.items() if k not in drop), Xs, 0, 3).removeO()
    return [float(ser.coeff(Xs, k)) for k in range(3)]


CK = {lev: dict(total=C_of(lev), static_C2=C_of(lev, drop=('b_ret_2gamma',))) for lev in LEV}
aK = {lev: float(FO[LEV[lev][0]]['add']) for lev in LEV}   # coefficient of the common operator of Eqs. addition/retard/twopho
kl = {'2S1/2': '2s', '2P1/2': '2p1/2', '2P3/2': '2p3/2'}
E0L = (CK['2P1/2']['total'][0] - CK['2S1/2']['total'][0]) * unit4


# ---- independent check of the M -> oo limit (fixed m_r): exact Dirac-Coulomb states with the Uehling potential -------
def dirac_u(Za_, kap, b_):
    """first-order Uehling shift of the n = 2 Dirac-Coulomb state kappa, unit mass, all orders in Za_, in units of
    (alpha/pi) Za_^2 m_r; electron mass b_ Za_ m_r.  G, F = r^gam exp(-lD r) (a0 + a1 r), (b0 + b1 r)."""
    gam = mp.sqrt(kap**2 - Za_**2); E = 1 / mp.sqrt(1 + (Za_ / (2 - abs(kap) + gam))**2); lD = mp.sqrt(1 - E**2)
    a0 = mp.mpf(1); b0 = (gam + kap) / Za_                 # G' = -(kap/r) G + (E+1+Za/r) F, F' = (kap/r) F - (E-1+Za/r) G
    a1, b1 = mp.lu_solve(mp.matrix([[gam + 1 + kap, -Za_], [Za_, gam + 1 - kap]]),
                         mp.matrix([lD * a0 + (E + 1) * b0, lD * b0 - (E - 1) * a0]))
    sc = 1e-20 * (lD * abs(a0) + abs(lD * a1) + abs((E + 1) * b1))
    assert abs(lD * a1 + (E + 1) * b1) < sc and abs(lD * b1 - (E - 1) * a1) < sc, \
        'not an eigenfunction'                             # top power r^(gam+1) of both radial equations
    cs = [a0**2 + b0**2, 2 * (a0 * a1 + b0 * b1), a1**2 + b1**2]
    mom = lambda L, k: mp.gamma(2 * gam + k + 1) / (2 * lD + L)**(2 * gam + k + 1)
    norm = mp.fsum(c_ * mom(0, k) for k, c_ in enumerate(cs))
    yD = lambda L: mp.fsum(c_ * mom(L, k - 1) for k, c_ in enumerate(cs)) / norm
    return -mp.mpf(2) / 3 * mp.quad(lambda t: mp.tanh(t)**2 * (1 + 1 / (2 * mp.cosh(t)**2)) * yD(2 * b_ * Za_ * mp.cosh(t)),
                                    XI_BREAKS) / Za_


KAP = {'2S1/2': -1, '2P1/2': 1, '2P3/2': -2}
def relD(lev, Za_):
    with mp.workdps(45):                                   # (Z alpha)^2-suppressed difference
        return (dirac_u(mp.mpf(Za_), KAP[lev], beta) - FO[LEV[lev][0]]['ybar']) / Za_**2
C0D, E0D_all = {}, None
for lev in LEV:                                            # Richardson in (Z alpha)^2 at fixed beta
    R1, R2 = relD(lev, Z * alpha / 16), relD(lev, Z * alpha / 32)
    C0D[lev] = (4 * R2 - R1) / 3
chk('M -> oo at fixed m_r: C0 of the Breit-type sum = (Z alpha)^4 coefficient of the exact Dirac-Uehling energy (reduced '
    'mass, Richardson in Z alpha at fixed beta), all three levels, 1e-8 relative',
    all(abs(C0D[l_] / CK[l_]['total'][0] - 1) < 1e-8 for l_ in LEV),
    ', '.join(f'{l_}: {mp.nstr(C0D[l_], 10)} vs {CK[l_]["total"][0]:.10g}' for l_ in LEV))
E0D_all = (relD('2P1/2', Z * alpha) - relD('2S1/2', Z * alpha)) * unit4
print(f'M -> oo (fixed m_r): (Z alpha)^4 term {mp.nstr(E0L, 8)} meV; exact Dirac-Uehling, all orders in Z alpha: '
      f'{mp.nstr(E0D_all, 8)} meV', flush=True)

# ---- literature comparisons. A miss counts as explained only when the source's own numbers violate an exact identity
#      (C1/C2 static C2eVP = C1eVP value + addition, Eq. (4) with Eq. (5), ...) by more than our deviation, and ours
#      satisfies that identity with the source's other numbers.
BENCH = {}


def ulp(v):                                                # one unit in the last quoted digit
    return 10.0**(-len(repr(abs(v)).split('.')[-1]))


def bench(name, ours, theirs, explain=None, tol=None):
    tol = ulp(theirs) if tol is None else tol
    agree = abs(float(ours) - theirs) <= tol
    ex_ok = bool(explain) and bool(explain[1])
    BENCH[name] = dict(ours=float(ours), theirs=theirs, tol=tol, agree=bool(agree),
                       explanation=None if agree else (explain[0] if explain else 'none'), explained=ex_ok)
    chk(f'benchmark {name}: ' + ('agrees' if agree else 'differs, explained' if ex_ok else 'DIFFERS'), agree or ex_ok,
        f'ours {float(ours):.8g}, theirs {theirs}, tol {tol:g}' + ('' if agree else '; ' + (explain[0] if explain else '')))


xf, u4 = float(xr), float(unit4)
# C0, Eq. (5)
for l_ in LEV:
    t_ = K12['C0'][kl[l_]]
    bench(f'Karshenboim Eq.(5) C0({kl[l_]})', CK[l_]['total'][0], t_,
          (f'exact Dirac (Z alpha)^4 coefficient {float(C0D[l_]):.9g} = ours; Eq. (5) is off by '
           f'{abs(float(C0D[l_]) - t_):.1e}', abs(float(C0D[l_]) - t_) > ulp(t_) and abs(C0D[l_] - CK[l_]['total'][0]) < 1e-9))
# E^(0), Eq. (6) = M -> oo limit of the Lamb-shift correction
E0_eq5 = (K12['C0']['2p1/2'] - K12['C0']['2s']) * u4
bench('Karshenboim Eq.(6) E0(2p1/2-2s1/2) = M -> oo limit [meV]', E0L, K12['E0_Lamb_meV'],
      (f'Eq. (6) is inconsistent with Eq. (5) x prefactor = {E0_eq5:.7f} meV by {abs(E0_eq5 - 0.020843):.1e} meV; ours = '
       f'Dirac (Z alpha)^4 term; exact Dirac to all orders in Z alpha gives {float(E0D_all):.7f} meV',
       abs(E0_eq5 - K12['E0_Lamb_meV']) > abs(float(E0L) - K12['E0_Lamb_meV']) and
       abs((C0D['2P1/2'] - C0D['2S1/2']) * unit4 - E0L) < 1e-11))
# C1, C1eVP gauge: Breit (Eq. breit1c1) and Grotch (Eq. grotch1c1) evaluations of the same coefficient
C1G = {'2s': 0.038087, '2p1/2': 0.00090127, '2p3/2': 0.00090127}
for l_ in LEV:
    B_, G_ = K12['C1_C1eVP'][kl[l_]], C1G[kl[l_]]
    o_ = CK[l_]['total'][1]
    bench(f'Karshenboim Eq.(breit1c1) C1({kl[l_]}), C1eVP', o_, B_,
          (f'their Breit {B_} and Grotch {G_} evaluations differ by {abs(B_ - G_):.0e}; ours agrees with Grotch',
           abs(B_ - G_) > ulp(B_) and abs(o_ - G_) <= ulp(G_) and abs(o_ - B_) <= abs(B_ - G_)))
    bench(f'Karshenboim Eq.(grotch1c1) C1({kl[l_]}), C1eVP', o_, G_)
# C2, C1eVP gauge (Eq. breit1c2)
for l_ in LEV:
    bench(f'Karshenboim Eq.(breit1c2) C2({kl[l_]}), C1eVP', CK[l_]['total'][2], K12['C2_C1eVP'][kl[l_]])
# a: coefficient of retardation (C2) and two-photon (C1: -a, C2: +a), Tables I, II
for l_ in ('2S1/2', '2P1/2'):
    bench(f'Karshenboim Table I two-photon C1({kl[l_]}) = -a', -aK[l_], K12['C1_twophoton'][kl[l_]])
    bench(f'Karshenboim Table II retardation C2({kl[l_]}) = +a', aK[l_], K12['C2_retardation'][kl[l_]])
# static one-photon in the C2eVP gauge (= frozen (a) + (c)): identity C1_st = C1_C1eVP + a, C2_st = C2_C1eVP - 2a
aT = {'2s': 0.025483, '2p1/2': 0.0019484, '2p3/2': 0.0019484}
C1stB = {'2s': 0.06357, '2p1/2': 0.002845}                 # Eq. (breit2c1), Breit-type
for l_ in ('2S1/2', '2P1/2'):
    k_ = kl[l_]; o_ = CK[l_]['static_C2'][1]
    for lab, t_ in ((f'Eq.(breit2c1) Breit', C1stB[k_]), (f'Table I / Eq.(grotch2c1) Grotch', K12['C1_C2eVP_static'][k_])):
        idv = (C1G if 'Grotch' in lab else K12['C1_C1eVP'])[k_] + aT[k_]
        bench(f'Karshenboim {lab} static C2eVP C1({k_})', o_, t_,
              (f'their value violates their identity C1_static = C1_C1eVP + a = {idv:.7g} by {abs(t_ - idv):.1e}; ours '
               f'satisfies it', abs(t_ - idv) > ulp(t_) and abs(o_ - idv) <= ulp(t_) + ulp(idv)))
for l_ in LEV:
    k_ = kl[l_]; o_ = CK[l_]['static_C2'][2]; t_ = K12['C2_C2eVP_static'][k_]
    idv = K12['C2_C1eVP'][k_] - 2 * aT[k_]
    bench(f'Karshenboim Table II / Eq.(breit2c2) static C2eVP C2({k_})', o_, t_,
          (f'their value violates their identity C2_static = C2_C1eVP - 2a = {idv:.7g} by {abs(t_ - idv):.1e}; ours '
           f'satisfies it', abs(t_ - idv) > ulp(t_) and abs(o_ - idv) <= ulp(K12['C2_C1eVP'][k_]) + 2 * ulp(aT[k_])))
# Table I/II totals (static + retardation + two-photon, C2eVP)
TT = {('2s', 1): 0.038102, ('2p1/2', 1): 0.0009012, ('2s', 2): -0.07618, ('2p1/2', 2): 0.003552, ('2p3/2', 2): -0.004465}
for (k_, c_), t_ in TT.items():
    l_ = [q for q in LEV if kl[q] == k_][0]
    eqs = [K12['C1_C1eVP'][k_], C1G[k_]] if c_ == 1 else [K12['C2_C1eVP'][k_]]   # Breit (and Grotch) equation values
    bench(f'Karshenboim Table {"I" if c_ == 1 else "II"} total C{c_}({k_})', CK[l_]['total'][c_], t_,
          (f'Table total = their static entry + retardation + two-photon and inherits the static entry\'s violation of '
           f'the identity; their equation value(s) {eqs} differ from the table and agree with ours',
           any(abs(CK[l_]['total'][c_] - e_) <= ulp(e_) for e_ in eqs) and all(abs(t_ - e_) > ulp(t_) for e_ in eqs)))
# relativistic eVP correction (Lamb), all orders in m/M: Karshenboim text after Eq. (choice2), 7 digits
bench('Karshenboim (C1eVP, Breit) Lamb 0.0187589 meV', frozen_rel_L, 0.0187589)
# control: drop (b) and truncate at O(m/M) = static one-photon in the C2eVP gauge, Grotch-type (their -0.0042785 meV)
stat1 = (CK['2P1/2']['static_C2'][1] - CK['2S1/2']['static_C2'][1]) * xr * unit4
idc = ((C1G['2p1/2'] + aT['2p1/2']) - (C1G['2s'] + aT['2s'])) * xf * u4
bench('control: frozen split without (b), O(m/M): E_rel - E^(0) = -0.0042785 meV (Karshenboim, static C2eVP, Grotch)',
      stat1, K12['static_C2eVP_Grotch_ErelminusE0_Lamb_meV'],
      (f'their number uses the Grotch static C1(2s) = 0.063585, which violates C1_static = C1_C1eVP + a; with their '
       f'identity-consistent values it is {idc:.7f} meV', abs(float(stat1) - idc) < 2e-7 and
       abs(idc - K12['static_C2eVP_Grotch_ErelminusE0_Lamb_meV']) > 1e-7))
noB_L = frozen_rel_L - LAMB['b_ret_2gamma']
chk('control: dropping (b) moves the result from 0.018759 toward the old 0.0169 meV of the static C2eVP calculations '
    '(O(m/M): within 5e-4 of 0.0169; all orders: within 1e-3), i.e. the old value lacks (b)',
    abs(E0L + stat1 - mp.mpf('0.0169')) < 0.0005 and abs(noB_L - mp.mpf('0.0169')) < 0.001 and
    abs(noB_L - K12['Lamb_meV']) > 0.001, f'all orders in m/M: {mp.nstr(noB_L, 8)} meV; O(m/M): {mp.nstr(E0L + stat1, 8)} meV')

# ======================================================================================================================
# 6. Output
# ======================================================================================================================
INFO = {
    'a_darwin_mu': ('(1/8m^2) lap(dV)', '(a) dK = dV uslash x uslash with G_R: Pi_+ block (spinor normalization) and '
                    'one-flip blocks (K_C G_R K_C G_R K_C with one K_C -> dK), muon line'),
    'a_darwin_p': ('(1/8M^2) lap(dV)', '(a) as above, proton line: eVP companion of the Darwin-Foldy term'),
    'a_so_self': ('(1/4m^2)(dV\'/r) s_mu.L', '(a) dK with the one-flip blocks of G_R'),
    'a_so_cross': ('(1/2mM)(dV\'/r) s_mu.L', '(a) static eVP transverse photon of K_R with the one-flip blocks of G_R'),
    'a_oo_C2': ('(1/mM) p_i A_ij p_j, A_ij = FT[dV(q)(delta_ij - qhat_i qhat_j)]',
                '(a) static eVP transverse photon of K_R, Coulomb gauge w.r.t. u'),
    'b_ret_2gamma': ('-(alpha Z alpha/mM) Int dv rho_e lam^2 (p\'^2 - p^2)^2/(q^2 (q^2+lam^2)^2)',
                     '(b) q0 = u.q dependence of Pi(q^2) in the Coulomb exchange (K_R), iterated with the Coulomb ladder '
                     'through G_R and in the crossed box (K_R); = Karshenboim retardation (1/M^2) + two-photon (-1/(M m_R))'),
    'c_p4': ('2<dV G\' [-(1/8)(1/m^3+1/M^3) p^4]>', '(c) G_R, Pi_+ block (energy denominators)'),
    'c_darwin': ('2<dV G\' (pi Z alpha/2)(1/m^2+1/M^2) delta^3(r)>', '(c) Darwin terms of H_B (both particles)'),
    'c_so': ('2<dV G\' (Z alpha/r^3)(1/4m^2+1/2mM) s.L>', '(c) self + cross spin-orbit of H_B'),
    'c_oo': ('2<dV G\' [-(Z alpha/2mM) p(1+rhat rhat)/r p]>', '(c) orbit-orbit of H_B'),
    'c_p2': ('2<dV G\' [1/2m_r - 1/2m_C(W_n)] p^2>', '(c) l-independent p^2 term of H1 (G_R, energy dependence of m_C)'),
    'd': ('<dV>_{m_C(W_n)} (1 - 1/F0\'(W_n))', '(d) W-dependence of the zeroth order: d/dW of the eigenvalue of '
          'H0(W) + H1(W) vanishes at (Z alpha)^4, so the 1/F0\' of the first-order formula is removed'),
}
f8 = lambda v: float(v)
out['frozen_split'] = dict(
    first_order_meV={lev: dict(E_NR=f8(FR[LEV[lev][0]]['E_NR']), E_frozen=f8(FR[LEV[lev][0]]['E_frozen'])) for lev in LEV},
    first_order_Lamb_meV=dict(E_NR=f8(FRL['E_NR']), E_frozen=f8(FRL['E_frozen'])),
    pieces={k: dict(operator=INFO[k][0], origin=INFO[k][1], meV={lev: f8(PCm[lev][k]) for lev in LEV},
                    Lamb_meV=f8(LAMB[k]), FS_2P3_2P1_meV=f8(FS[k])) for k in INFO},
    groups_Lamb_meV=dict(a=f8(sum(v for k, v in LAMB.items() if k.startswith('a_'))), b=f8(LAMB['b_ret_2gamma']),
                         c_Breit=f8(sum(v for k, v in LAMB.items() if k.startswith('c_') and k != 'c_p2')),
                         c_p2=f8(LAMB['c_p2']), d=f8(LAMB['d'])),
    cross_sum_Lamb_meV=f8(cross_L), prediction_meV=pred,
    relativistic_eVP_Lamb_meV=f8(frozen_rel_L), breit_type_Lamb_meV=f8(breit_L),
    FS_2P3_2P1_meV=f8(mp.fsum(FS.values())),
    static_without_b_Lamb_meV=dict(all_orders=f8(noB_L), O_m_over_M=f8(E0L + stat1)),
    W2_minus_threshold_meV=f8((W2 - mmu - mpr) * meV), mC_over_mr_minus1=f8(mC2 / mr - 1), F0prime_minus1=f8(F0p - 1),
    one_minus_e0p_minus_e1p_minus1=f8(-(F0p - 1) + e1p))
out['equivalence'] = ('Frozen: E_frozen + (a)+(b)+(c)+(d). Breit-type: <dV>_{m_r} + <H1^eVP>_{C1eVP} + 2<dV G\' H_B>. '
                      '(c_p2) + (d) = <dV>_{m_r} - E_frozen + O(alpha (Z alpha)^6) [W-independence of H0 + H1, and the '
                      'p^2 term turns m_C into m_r]; (a)_oo,C2 + (b) = <oo>_{C1eVP} identically (symbolic, all lam); the '
                      'rest coincide operator by operator.')
out['derivation_b'] = (
    'Covariant Coulomb gauge w.r.t. u, eVP-dressed: J0^2/(q_perp^2 (1+Pi(q^2))) + transverse. Per spectral mass lam '
    '(omega^2 = q^2 + lam^2, a.u.): Coulomb-eVP exchange = g/q^2 - g lam^2/(q^2 (omega^2 - q0^2)). Its value at u.q = 0 '
    'is the Uehling potential (K_C); the q0 dependence is K_R. With instantaneous Coulomb photons the iterations are '
    'time ordered: per ordering R0 (omega/2) <psi| e^{iq.r_b} [omega + H - E]^{-1} e^{-iq.r_a} |psi>, R0 = static part, '
    'H the full Coulomb two-body Hamiltonian (Coulomb exchanges during the flight = crossed graphs). Expanding in '
    '(H - E)/omega: O(1) = static potential; O(1/omega^2) vanishes since <e^{-iq.r}(q^2 - 2q.p)> = 0; O(1/omega^3): '
    '<[e_b, H][H, e_a]> = -(p\'^2 - p^2)^2/(4mM) for both orderings. Result: -R0 (p\'^2-p^2)^2/(4 mM omega^2) = '
    '-(alpha Z alpha/mM) Int dv rho_e lam^2 (p\'^2-p^2)^2/(q^2(q^2+lam^2)^2). Only 1/(mM) survives; the ladder-only and '
    'crossed-only parts separately contain alpha (Z alpha)^3 m and non-recoil alpha (Z alpha)^4 terms that cancel.')
out['benchmarks'] = BENCH
out['dirac_check'] = dict(C0_dirac={l_: float(v) for l_, v in C0D.items()}, E0_Lamb_Za4_meV=float(E0L), E0_Lamb_dirac_all_orders_meV=float(E0D_all))
out['karshenboim_C'] = {lev: dict(total=CK[lev]['total'], static_C2eVP=CK[lev]['static_C2'], a_retard_twophoton=aK[lev])
                        for lev in LEV}
out['jentschura_table_ours_meV'] = JT
out['second_order_DL'] = {st: {k: f8(v) for k, v in q.items()} for st, q in SO_.items()}
out['second_order_HF'] = {f'{st}_N{N}': {k: float(v) for k, v in HF[(N, st)].items()} for (N, st) in HF}
out['first_order_per_unit_u'] = {st: {k: f8(v) for k, v in FO[st].items()} for st in FO}
out['units'] = ('pieces in meV; first_order_per_unit_u and second_order_* in a.u. of m_r (u = Uehling/((alpha/pi)(Z alpha)^2 '
                'm_r)); karshenboim_C in (alpha/pi)(Z alpha)^4 m_r, expansion in m/M at fixed m_r and beta')
out['not_computed'] = [
    'hyperfine-dependent pieces (spin-spin with eVP, proton self spin-orbit): traceless at the centroid',
    'alpha (Z alpha)^5 and higher: transverse eVP retardation, seagull/two-photon log terms (Jentschura Eq. radrec, '
    '~0.0003 meV), finite proton size in the eVP-Breit terms',
    'the ladder/crossed split of (b) inside the frozen split (only their sum is order alpha (Z alpha)^4 clean)',
    'M -> oo at fixed m (instead of fixed m_r): not the benchmark of Karshenboim Eq. (6)']
out['passed'] = bool(ok)
json.dump(out, open(os.path.join(RES, 'muH_evp_cross.json'), 'w'), indent=1, default=str)
print(f'Lamb shift, alpha (Z alpha)^4 eVP: cross terms {mp.nstr(cross_L, 8)} meV; total relativistic correction '
      f'{mp.nstr(frozen_rel_L, 8)} meV;  ({time.time() - T0:.0f} s)')
print('PASS' if ok else 'FAIL')
raise SystemExit(0 if ok else 1)
