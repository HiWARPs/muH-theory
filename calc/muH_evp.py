"""Leading electronic vacuum polarization (eVP, Uehling) in the muonic-hydrogen Lamb shift E(2P) - E(2S), in the frozen
split (spin 1/2, paper Secs. IV-V).

The one-loop electron polarization in the exchanged photon has, at u.q = 0, the Dirac structure of K_C:
delta K = delta V(q_perp) u-slash x u-slash. It enters the zeroth-order equation (paper Eq. 3D) as V -> V + delta V:
    [k_vec^2/(2 m_C(W)) + V + delta V] phi = (phat^2(W)/(2 m_C(W))) phi .
For spin 1/2, phat^2/(2 m_C) = W - m - M exactly (checked below), so the level condition is
    F(W) = W - m - M + m_C(W) (Z alpha/n)^2 / 2 - <delta V>_{m_C(W)} = 0,
and first-order perturbation theory gives
    delta W_n = <delta V>_{mu = m_C(W_n)} / F0'(W_n),   F0'(W) = 1 + (Z alpha/n)^2 m_C'(W)/2,
with <.>_mu the expectation value in the Coulomb state of reduced mass mu (Bohr momentum Z alpha mu/n); the zeroth-order
wave functions of the paper (Eqs. wf, Fnl) are exactly these with mu = m_C(W_n). The nonrelativistic limit (mu = m_r,
F0' = 1) is the standard leading eVP, benchmark 205.0074 meV: Antognini et al., Ann. Phys. 331 (2013) 127, Table 1 #1.

Uehling potential: delta V(r) = -(Z alpha/r)(2 alpha/3 pi) Int_1^inf dz sqrt(z^2-1)/z^2 (1 + 1/(2 z^2)) exp(-2 m_e z r),
a superposition of Yukawa potentials, whose expectation values in 2S and 2P are computed in closed form (sympy).
"""
import json, os
import sympy as sp
import mpmath as mp

HERE = os.path.dirname(os.path.abspath(__file__))
inp = json.load(open(os.path.join(HERE, 'inputs.json')))
mp.mp.dps = 40
alpha = 1 / mp.mpf(str(inp['alpha_inv']['value']))
me, mmu, mpr = (mp.mpf(str(inp[k]['value'])) for k in ('m_e_MeV', 'm_mu_MeV', 'm_p_MeV'))
Z = inp['Z_muH']['value']
ok, out = True, {'inputs': {k: v['value'] for k, v in inp.items() if not k.startswith('_')}}


def chk(name, cond):
    global ok
    ok &= bool(cond); out.setdefault('checks', {})[name] = bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)


# --- 1. spin-1/2 zeroth order: phat^2/(2 m_C) = W - m - M, and the first-order denominator ---------------------------
W, m, M, x = sp.symbols('W m M x', positive=True)
mC = (W + m + M) * (W**2 - (M - m)**2) / (8 * W**2)                    # paper Eq. (mC), spin 1/2
ph2 = (W**2 - (m + M)**2) * (W**2 - (M - m)**2) / (4 * W**2)
chk('phat^2/(2 m_C) = W - m - M (spin 1/2)', sp.simplify(ph2 / (2 * mC) - (W - m - M)) == 0)
F0p = sp.diff(W - m - M + mC * x / 2, W)                               # x = (Z alpha/n)^2
# expansion around the level: m_C(W_n) = m_r (1 - c x) + O(x^2), F0' = 1 + c x + O(x^2), c = (m^2-mM+M^2)/(4(m+M)^2)
c = (m**2 - m * M + M**2) / (4 * (m + M)**2)
Wn = sp.symbols('Wn')
# W_n = m + M - m_r x/2 + O(x^2) from the cubic (paper Eq. spechalf); use it to expand
Wser = m + M - m * M / (m + M) * x / 2
mC_ser = sp.series(mC.subs(W, Wser), x, 0, 2).removeO()
F0p_ser = sp.series(F0p.subs(W, Wser), x, 0, 2).removeO()
chk('m_C(W_n) = m_r (1 - c x) + O(x^2)', sp.simplify(mC_ser - m * M / (m + M) * (1 - c * x)) == 0)
chk("F0'(W_n) = 1 + c x + O(x^2)", sp.simplify(F0p_ser - (1 + c * x)) == 0)
out['formulas'] = {'phat2_over_2mC': 'W - m - M', 'F0prime': str(sp.simplify(F0p)), 'c': str(c),
                   'deltaW': "<deltaV>_{mu=m_C(W_n)} / F0'(W_n)"}

# --- 2. Yukawa expectation values <exp(-lam r)/r> in 2S and 2P, Bohr radius a (closed form) ----------------------------
r, a, lam = sp.symbols('r a lam', positive=True)
R20 = 1 / sp.sqrt(2) * a**sp.Rational(-3, 2) * (1 - r / (2 * a)) * sp.exp(-r / (2 * a))
R21 = 1 / (2 * sp.sqrt(6)) * a**sp.Rational(-3, 2) * (r / a) * sp.exp(-r / (2 * a))
for Rn in (R20, R21):
    assert sp.simplify(sp.integrate(r**2 * Rn**2, (r, 0, sp.oo)) - 1) == 0
Y = {lab: sp.simplify(sp.integrate(r * Rn**2 * sp.exp(-lam * r), (r, 0, sp.oo), conds='none'))
     for lab, Rn in (('2S', R20), ('2P', R21))}
out['yukawa'] = {k: str(v) for k, v in Y.items()}
Yf = {k: sp.lambdify((lam, a), v, 'mpmath') for k, v in Y.items()}
# independent check of the closed forms by direct quadrature
for lab, Rn in (('2S', R20), ('2P', R21)):
    fnum = sp.lambdify((r, lam, a), r * Rn**2 * sp.exp(-lam * r), 'mpmath')
    qv = mp.quad(lambda rr: fnum(rr, mp.mpf('0.7'), mp.mpf('1.3')), [0, 5, 50, mp.inf])
    chk(f'<exp(-lam r)/r>_{lab}: closed form = quadrature', abs(qv / Yf[lab](mp.mpf('0.7'), mp.mpf('1.3')) - 1) < 1e-25)
chk('Coulomb limit lam -> 0: <1/r> = 1/(4a) in both states',
    all(sp.simplify(Y[k].subs(lam, 0) - 1 / (4 * a)) == 0 for k in Y))


def evp(mu):
    """E(2P) - E(2S) from the Uehling potential, Coulomb states of reduced mass mu (MeV)."""
    aB = 1 / (Z * alpha * mu)
    w = lambda z: mp.sqrt(z**2 - 1) / z**2 * (1 + 1 / (2 * z**2))
    d = lambda z: w(z) * (Yf['2P'](2 * me * z, aB) - Yf['2S'](2 * me * z, aB))
    return -Z * alpha * (2 * alpha / (3 * mp.pi)) * mp.quad(d, [1, 2, 10, 100, mp.inf])


# --- 3. numbers -------------------------------------------------------------------------------------------------------
mr = mmu * mpr / (mmu + mpr)
meV = mp.mpf(10)**9
E_NR = evp(mr) * meV
print(f'nonrelativistic leading eVP (mu = m_r): {mp.nstr(E_NR, 10)} meV')
chk('benchmark: NR leading eVP = 205.0074 meV (Antognini et al. 2013, Table 1 #1), within the quoted digits',
    abs(E_NR - mp.mpf('205.0074')) < mp.mpf('0.00005'))
n = 2
xn = (Z * alpha / n)**2
cubic = lambda w_: 16 * n**2 * w_**2 * (w_ - mmu - mpr) + (Z * alpha)**2 * (w_**2 - (mpr - mmu)**2) * (w_ + mmu + mpr)
W2 = mp.findroot(cubic, mmu + mpr - mr * xn / 2)
mCn = (W2 + mmu + mpr) * (W2**2 - (mpr - mmu)**2) / (8 * W2**2)
F0n = 1 + xn / 2 * mp.diff(lambda w_: (w_ + mmu + mpr) * (w_**2 - (mpr - mmu)**2) / (8 * w_**2), W2)
E_mC = evp(mCn) * meV
E_F = E_mC / F0n
print(f'n=2 level: W_2 - m - M = {mp.nstr((W2 - mmu - mpr) * meV, 12)} meV;  m_C(W_2)/m_r - 1 = {mp.nstr(mCn / mr - 1, 6)};'
      f"  F0'(W_2) - 1 = {mp.nstr(F0n - 1, 6)}")
print(f'frozen split: <dV> with m_C(W_2): {mp.nstr(E_mC, 10)} meV;  / F0\': {mp.nstr(E_F, 10)} meV')
dE, dE_wf, dE_F = E_F - E_NR, E_mC - E_NR, E_F - E_mC
print(f'difference to NR: {mp.nstr(dE * 1000, 6)} micro-eV x 1000 = {mp.nstr(dE, 6)} meV '
      f'(wave-function scale {mp.nstr(dE_wf, 6)}, energy dependence {mp.nstr(dE_F, 6)})')
# leading-order analytic form: dE = -c x E_NR (1 + dlnE/dln mu), check against the exact numbers
cnum = (mmu**2 - mmu * mpr + mpr**2) / (4 * (mmu + mpr)**2)
dlnE = mp.diff(lambda mu: mp.log(evp(mu)), mr) * mr
pred = -cnum * xn * E_NR * (1 + dlnE)
print(f'O(x) prediction -c x E (1 + dlnE/dlnmu): {mp.nstr(pred, 6)} meV  (dlnE/dlnmu = {mp.nstr(dlnE, 6)}, c = {mp.nstr(cnum, 6)})')
chk('exact difference agrees with its O((Z alpha)^2) form to 1e-3 relative', abs(dE / pred - 1) < 1e-3)
out.update(n=2, W2_minus_threshold_meV=float((W2 - mmu - mpr) * meV), mC_over_mr_minus1=float(mCn / mr - 1),
           F0prime_minus1=float(F0n - 1), E_NR_meV=float(E_NR), E_frozen_meV=float(E_F), dE_meV=float(dE),
           dE_wavefunction_meV=float(dE_wf), dE_energy_dependence_meV=float(dE_F), c=float(cnum), dlnE_dlnmu=float(dlnE),
           literature={'NR_LO_eVP_meV': 205.0074, 'rel_recoil_corr_full_mass_dep_meV': 0.018759,
                       'rel_corr_infinite_mass_meV': 0.020843,
                       'source': 'Antognini et al., Ann. Phys. 331 (2013) 127, Table 1 #1, #2, #19 and text (lit/arxiv/1208.2637)'})
out['passed'] = bool(ok)
json.dump(out, open(os.path.join(HERE, '..', 'results', 'muH_evp.json'), 'w'), indent=1, default=str)
print('PASS' if ok else 'FAIL')
raise SystemExit(0 if ok else 1)
