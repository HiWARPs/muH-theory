#!/usr/bin/env python3
"""Retardation and recoil in the proton charge form factor, by the dispersion relation of Ref. Antognini:2022xoo (Sec. 2, Eqs. for V_eFF and G_E):
    G_E(Q^2)/Q^2 = 1/Q^2 - (1/pi) int dt/t Im G_E(t)/(t + Q^2),   V_eFF = (1/pi) int dt/t Im G_E(t) 4 pi Zal/(q^2 + t):
the eVP formulas with lam^2 -> t and al rho_e(v) dv -> - Im G_E(t) dt/t. App. H of the paper. Proton: Dirac particle with the form factor on gamma^mu.
Moments: <r_E> = (2/pi) int dt Im G_E/t^(3/2),  <r_E^2> = (6/pi) int dt Im G_E/t^2.
 S1  operator: first order of the propagator in q0^2, q0^2 -> -(k'^2-k^2)^2/4mM: (Zal/mM) int dt Im G_E (k'^2-k^2)^2/[q^2 (q^2+t)^2], Eq. (H1) mapped
 S2  levels from the closed forms per photon mass (results/muH_evp_cross.json): nS -> (Zal)^5 m_r^3 <r_E>/[n^3 (m+M)], 2P -> (Zal)^6 m_r^5 <r_E^2>/(144 mM)
     (S2 also with the next term in Zal m_r/sqrt(t), which contains ln[sqrt(t)/(Zal m_r)])
 S3  gauge: per photon mass it is the difference of the orbit-orbit terms in the Coulomb and the static gauge
 S4  exact propagators (App. G, Eq. hardmassive): recoil part of the elastic box = kernel k(t) = I(t/m^2)/m^2 - I(t/M^2)/M^2, I in closed form, against quadrature
 S5  sqrt(t) << m: the recoil part tends to -(Zal)^5 m_r^3 <r_E>/[n^3 (m+M)], opposite to the retardation in the Coulomb gauge
 S6  M -> oo: no recoil part
 S8  physical magnetic moment, G_M = mu_p G: the elastic kernel of arXiv:2607.07658 against Eq. (elastic) of Carlson:2011zd plus the non-pole Born term
 S7  the integrand of the box against the elastic kernel U of Hagelstein:2026mek (arXiv:2607.07658, Eq. LSweighting) at F_2 = 0
 S9  m << sqrt(t) << M, mu = 1: recoil part -> -(Zal)^5 m_r^3 (m/M) r_p^2 [<ln t/m^2> - 5/2]/(pi n^3), average over Im G_E^2(t)/t^2; no term linear in the radius
 S10 the contact coupling vanishes with the lepton mass; hydrogen 1S numbers
Numbers: muonic hydrogen, dipole with the CODATA radius (a model for Im G_E: double pole at t = 12/r^2). Exit status 1 on any failure."""
import json, os, sys
import mpmath as mp
import sympy as sp

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
mp.mp.dps = 30
inp = {k: mp.mpf(str(v['value'])) for k, v in json.load(open(ROOT + '/calc/inputs.json')).items() if isinstance(v, dict)}
al, m, M = 1/inp['alpha_inv'], inp['m_mu_MeV'], inp['m_p_MeV']
hbarc = inp['h_Js']/(2*mp.pi)*inp['c_m_s']/inp['e_C']*mp.mpf(10)**9    # MeV fm
r2 = (inp['r_p_fm']/hbarc)**2                                          # MeV^-2
mr, L2, ueV = m*M/(m + M), 12/r2, mp.mpf(10)**12                       # Z = 1; dipole Lambda^2; MeV -> micro-eV
RES, OK = {}, [True]


def record(name, passed, **info):
    RES[name] = dict(passed=bool(passed), **{k: str(v) for k, v in info.items()})
    OK[0] &= bool(passed)
    print('PASS' if passed else 'FAIL', name, info, flush=True)


# (1/pi) int dt/t Im G_E(t) F(t) for the dipole
disp = lambda F: F(L2) - L2*mp.diff(F, L2, h=L2*mp.mpf(10)**-8)
G = lambda Q: (1 + Q*Q/L2)**-2
rE = 2*disp(lambda t: t**mp.mpf('-.5'))
record('S0_dipole_moments', abs(6*disp(lambda t: 1/t)/r2 - 1) < 1e-10 and abs(rE*mp.sqrt(L2)/3 - 1) < 1e-10
       and all(abs((G(Q) - 1)/Q**2 + disp(lambda t: 1/(t + Q*Q)))*Q**2 < 1e-10 for Q in (50, 700, 4000)), rE_fm=mp.nstr(rE*hbarc, 6))

# S1
Z, ms, Ms, t, q2, D, x = sp.symbols('Z m M t q2 D x', positive=True)
prop = 4*sp.pi*Z*(q2 - x)/(q2*(q2 - x + t))                            # x = q0^2; at x = 0 the Yukawa potential
ret = sp.diff(prop, x).subs(x, 0)*(D/(2*ms))*(-D/(2*Ms))
record('S1_operator', sp.simplify(ret - sp.pi*Z/(ms*Ms)*t*D**2/(q2*(q2 + t)**2)) == 0)

# S2, S3: V = w exp(-sqrt(t) r)/r gives -(m_r^2/mM) w (Zal)^4... add(lam), lam = sqrt(t)/(Zal m_r)
cf = json.load(open(ROOT + '/results/muH_evp_cross.json'))['closed_forms_per_yukawa']
lam = sp.symbols('lam', positive=True)
cf = {s: {k: sp.sympify(v, locals=dict(lam=lam)) for k, v in d.items()} for s, d in cf.items()}
lim = {s: sp.limit(-cf[s]['add']*lam**p, lam, sp.oo) for s, p in (('2S', 1), ('2P', 2))}
record('S2_large_t_limits', lim['2S'] == sp.Rational(1, 4) and lim['2P'] == sp.Rational(1, 24), limits=lim)
record('S3_gauge_identity_for_every_t', all(sp.simplify(cf[s]['ooC2'] - cf[s]['ooC1'] - cf[s]['add']) == 0 for s in cf))
u4 = al**4*mr*mr**2/(m*M)*ueV
E = {}
for s in ('2S', '2P'):
    add = sp.lambdify(lam, -cf[s]['add'], 'mpmath')
    E[s] = u4*disp(lambda tt: add(mp.sqrt(tt)/(al*mr)))
lead = {'2S': al**5*mr**3*rE/(8*(m + M))*ueV, '2P': al**6*mr**5*r2/(144*m*M)*ueV}
nxt = {'2S': (1 + (sp.Rational(9, 2) - 4*sp.log(lam))/lam)/(4*lam), '2P': (1 - 3/lam)/(24*lam**2)}          # next term in Zal m_r/sqrt(t)
record('S2_next_order_symbolic', all(sp.limit((-cf[s]['add'] - nxt[s])*lam**p, lam, sp.oo) == 0 for s, p in (('2S', 2), ('2P', 3))))
E2 = {s: u4*disp(lambda tt, g=sp.lambdify(lam, nxt[s], 'mpmath'): g(mp.sqrt(tt)/(al*mr))) for s in nxt}
record('S2_levels', all(abs(E[s]/E2[s] - 1) < 1e-3 for s in E), retardation_ueV={s: mp.nstr(v, 5) for s, v in E.items()},
       two_terms={s: mp.nstr(v, 5) for s, v in E2.items()}, leading={s: mp.nstr(v, 5) for s, v in lead.items()})

# S2, any n: <D^2 F> = -4 m_r <F' V'>, F = FT of 4 pi t/[q^2 (q^2+t)^2]: shift -(Zal^2 m_r/mM) <F'/r^2>, in Bohr units
r = sp.symbols('r', positive=True)
F_ = (1 - sp.exp(-lam*r))/(lam**2*r) - sp.exp(-lam*r)/(2*lam)
dF_ = sp.lambdify((lam, r), sp.diff(F_, r), 'mpmath')
dF = lambda l_, x: dF_(l_, x) if l_*x > 1e-8 else -l_*x/6           # 1/z^2 cancellation at small z = lam r
R2 = {1: lambda x: 4*mp.exp(-2*x), 2: lambda x: (1 - x/2)**2*mp.exp(-x)/2, 3: lambda x: mp.mpf(4)/27*(1 - 2*x/3 + 2*x*x/27)**2*mp.exp(-2*x/3)}
sh = lambda n, l_: mp.quad(lambda x: -dF(l_, x)*R2[n](x), sorted([mp.mpf(0)] + [mp.mpf(10)**j/l_ for j in range(-1, 9) if mp.mpf(10)**j/l_ < 1] + [1, 10, 40, 120]))
record('S2_nS_scaling', abs(sh(2, mp.mpf(1000))/sp.lambdify(lam, -cf['2S']['add'], 'mpmath')(mp.mpf(1000)) - 1) < 1e-8
       and all(abs(sh(n, mp.mpf(10)**6)*mp.mpf(10)**6*n**3/2 - 1) < 1e-4 for n in R2), ratios=[mp.nstr(sh(n, mp.mpf(10)**6)*mp.mpf(10)**6*n**3/2, 8) for n in R2])

# S4-S6: recoil part of the elastic box, first order in Im G_E and second order
f = lambda y: (1 + y**4/8)*mp.sqrt(1 + y*y/4) - y**3/8*(1 + y*y/2)
def I(b):
    """int_0^oo dy [f(y) - 1]/[y^2 (y^2 + b)]"""
    z = mp.sqrt(mp.mpc((1 - b/4)/b))
    return mp.re(mp.mpf(1)/16 - 1/(2*b) + mp.pi/(2*b**1.5) - (1/b + b/8)*z*mp.atan(2*z) + (1 - b/2)*mp.log(b)/16)
quad = lambda g, s=1: mp.quad(g, [0] + [s*mp.mpf(10)**j for j in (-3, -2, -1, 0, 1, 2, 3, 5, 8)])
def small(y, g):                                                       # f(y) - 1 loses digits at both ends
    with mp.workdps(60):
        return g(mp.mpf(y))
dev = max(abs(I(b)/quad(lambda y: small(y, lambda z: (f(z) - 1)/(z*z*(z*z + b)) if z > 1e-12 else 1/(8*b))) - 1) for b in map(mp.mpf, ('.05', '1.7', '7', '60')))
record('S4_kernel_closed_form', dev < 1e-8, deviation=mp.nstr(dev, 2))
k = lambda tt, m_, M_: I(tt/m_**2)/m_**2 - I(tt/M_**2)/M_**2
pref = lambda m_, M_: 16*m_*M_/(M_**2 - m_**2)*(m_*M_/(m_ + M_))**3*al**5/(8*mp.pi)*ueV          # 2S
one = lambda m_, M_: -2*pref(m_, M_)*disp(lambda tt: k(tt, m_, M_))
B = lambda Q, m_, M_: small(Q, lambda z: m_*(f(z/m_) - 1) - M_*(f(z/M_) - 1))
def both(m_, M_):                                                      # G^2 - 1 = 2(G - 1) + (G - 1)^2
    return pref(m_, M_)*quad(lambda Q: B(Q, m_, M_)*(G(Q)**2 - 1)/Q**4 if Q > 1e-6 else -(M_ - m_)/(8*m_*M_)*r2/3, 100)
def second(m_, M_):
    return pref(m_, M_)*quad(lambda Q: B(Q, m_, M_)*(G(Q) - 1)**2/Q**4 if Q > 1e-6 else mp.mpf(0), 100)
e1, e2, e12 = one(m, M), second(m, M), both(m, M)
record('S4_recoil_of_the_box', abs((e1 + e2)/e12 - 1) < 1e-6, first_order=mp.nstr(e1, 5), second_order=mp.nstr(e2, 5), sum_ueV=mp.nstr(e12, 5))
tt = mp.mpf('1e-6')
soft = k(tt*m*m, m, M)*mp.sqrt(tt)*m/(mp.pi/16*(1/m - 1/M))
record('S5_small_t_opposite_to_the_retardation', abs(soft - 1) < .01, ratio=mp.nstr(soft, 6))      # -2 pref k -> -(Zal)^5 m_r^3/(8(m+M)) * 2/sqrt(t)
record('S5_coefficient', abs(2*pref(m, M)*mp.pi/16*(1/m - 1/M)/(al**5*mr**3*2/(8*(m + M))*ueV) - 1) < 1e-20)
record('S6_static_limit', abs(both(m, mp.mpf(10)**9)/e12) < 1e-3, ratio=mp.nstr(both(m, mp.mpf(10)**9)/e12, 3))

# S7: 8 (m/M) u/Q^3 of arXiv:2607.07658 (the massless photon in place of the polarized one, one half of the factor 16) at G_E = G_M = F_1 = G
def u(Q, g2):
    tau, tl = Q*Q/(4*M*M), Q*Q/(4*m*m); v, vl = mp.sqrt(1 + 1/tau), mp.sqrt(1 + 1/tl)
    c = (1 + vl)*(1 + v)
    return (((tau + (3 + 2*tau)/c)*g2 - (1 - 1/c)/tau*(g2 - 1))/((1 + tau)*(vl + v)) - (vl + 2)/(1 + vl)**2*(g2 - 1))
r7 = [8*m/M*(u(Q, G(Q)**2) - u(Q, mp.mpf(1)))/Q**3/(16*m*M/(M*M - m*m)*(m*f(Q/m) - M*f(Q/M))*(G(Q)**2 - 1)/Q**4) for Q in map(mp.mpf, (30, 300, 900, 3000))]
record('S7_integrand_against_2607_07658', max(abs(x_ - 1) for x_ in r7) < 1e-12, ratios=[mp.nstr(x_, 8) for x_ in r7])

mp.mp.dps = 40
friar = -16*mr*mr**3*al**5/(8*mp.pi)*ueV*quad(lambda Q: (G(Q)**2 - 1 + Q*Q*r2/3)/Q**4 if Q > 1 else 10/L2**2, 100)                # (1+x)^-4 = 1 - 4x + 10x^2
mp.mp.dps = 50                                                         # cancellations in 1/Q^4 at small Q
# S8: elastic box with G_E = G, G_M = mu G(r_M), point Dirac proton and the r_p^2 pole subtracted
C2S = al**5*mr**3/(8*mp.pi)*ueV
pts = [mp.mpf('.01'), 1, 10, 100, 300, 1000, 3000, 10**4, 10**5, 10**6]
def elastic(kernel):
    h = lambda Q: kernel(Q) - 16*mr*C2S*r2/3/Q**2                      # constant integrand below 0.01 MeV
    return h(pts[0])*pts[0] + mp.quad(h, pts) - 16*mr*C2S*r2/3/pts[-1]
def ffs(Q, mu, scale):
    tau = Q*Q/(4*M*M); GE, GM = G(Q), mu*G(scale*Q)
    return tau, Q*Q/(4*m*m), GE, GM, (GE + tau*GM)/(1 + tau)
def hagelstein(Q, mu, scale=1):
    tau, tl, GE, GM, F1 = ffs(Q, mu, scale); v, vl = mp.sqrt(1 + 1/tau), mp.sqrt(1 + 1/tl); c = (1 + vl)*(1 + v)
    return C2S*8*m/M/Q**3*(((tau + (3 + 2*tau)/c)*(GM**2 - 1) - (1 - 1/c)/tau*(GE**2 - 1))/((1 + tau)*(vl + v)) - (vl + 2)/(1 + vl)**2*(F1**2 - 1))
g1 = lambda x_: (1 - 2*x_)*(mp.sqrt(1 + x_) - mp.sqrt(x_)) + mp.sqrt(x_)
g2 = lambda x_: (1 + x_)**1.5 - x_**1.5 - 1.5*mp.sqrt(x_)
def carlson(Q, mu):
    tau, tl, GE, GM, F1 = ffs(Q, mu, 1); d1, d2 = (g(tau)/mp.sqrt(tau) - g(tl)/mp.sqrt(tl) for g in (g1, g2)); vl = mp.sqrt(1 + 1/tl)
    pole = -al**5*mr**3*m/(8*mp.pi*M*(M*M - m*m))*2/Q*(d2*((GE**2 - 1) + tau*(GM**2 - 1))/(tau*(1 + tau)) - d1*(GM**2 - 1))*ueV
    return pole - C2S*8*m/M/Q**3*(vl + 2)/(1 + vl)**2*(F1**2 - 1)
mup = inp['mu_p']
EL = {mu: elastic(lambda Q: hagelstein(Q, mu)) for mu in (mp.mpf(1), mup)}
record('S8_two_published_kernels', all(abs(elastic(lambda Q: carlson(Q, mu))/EL[mu] - 1) < 1e-6 for mu in EL), elastic_ueV=[mp.nstr(v_, 6) for v_ in EL.values()])
record('S8_box_at_mu_1', abs(EL[mp.mpf(1)]/(friar + e12) - 1) < 1e-6, deviation=mp.nstr(EL[mp.mpf(1)]/(friar + e12) - 1, 3))
rec = {sc: elastic(lambda Q: hagelstein(Q, mup, mp.mpf(sc))) - friar for sc in ('0.95', '1', '1.05')}      # G_M radius 5% smaller, equal, larger
print('recoil part with mu_p, magnetic radius scaled:', {k_: mp.nstr(v_, 4) for k_, v_ in rec.items()})

# S9: large-b form of I(b); for b > 4, z atan(2z) = -(1/2) sqrt(1-4/b) ln{[1 + sqrt(1-4/b)] sqrt(b)/2}
xx, LL = sp.symbols('x L', positive=True)                               # x = 1/b, L = ln b
sq = sp.sqrt(1 - 4*xx)
Ib = sp.Rational(1, 16) - xx/2 + (xx + 1/(8*xx))*sq/2*(sp.log((1 + sq)/2) + LL/2) + (1 - 1/(2*xx))*LL/16      # without pi x^(3/2)/2
ser = sp.expand(sp.series(Ib, xx, 0, 2).removeO())
record('S9_large_b_series', sp.simplify(ser - xx*(3*LL/16 - sp.Rational(15, 32))) == 0
       and abs(mp.mpf(sp.N(Ib.subs({LL: sp.log(1/xx)}).subs(xx, sp.Rational(1, 50)), 40)) + mp.pi/2*mp.mpf(50)**-1.5 - I(mp.mpf(50))) < 1e-25, series=ser)
def recoil(m_, M_, n=1):                                               # mu = 1, all orders in G, MeV
    kk = lambda Q: (m_*(f(Q/m_) - 1) - M_*(f(Q/M_) - 1))*(G(Q)**2 - 1)/Q**4
    lo = m_/1000 if m_ < 1 else mp.mpf('.01')
    grid = [lo*mp.mpf(10)**j for j in range(0, 14) if lo*mp.mpf(10)**j < 10**8] + [mp.mpf(10)**8]
    return 16*m_*M_/(M_**2 - m_**2)*(m_*M_/(m_ + M_))**3*al**5/(mp.pi*n**3)*(kk(lo)*lo + mp.quad(kk, grid))
def asym(m_, M_, n=1):                                                 # dipole squared: <ln t> = ln Lambda^2 - (1/2 + 1/3 + 1/4)
    return -al**5*(m_*M_/(m_ + M_))**3*m_/M_*r2/(mp.pi*n**3)*(mp.log(L2/m_**2) - mp.mpf(13)/12 - mp.mpf(5)/2)
# the average: moments of (1+x)^-4, x = Q^2/Lambda^2
mom = lambda s0: mp.quad(lambda x_: ((1 + x_)**-4 - 1)*x_**(s0 - 2), [0, 1, 10, 1000, mp.inf])/(-mp.pi/mp.sin(mp.pi*s0))      # Int dt W(t) t^(s0-1), W = Im G^2/(pi t), Lambda = 1
ga = lambda s0: mp.gamma(5 - s0)*mp.gamma(1 + s0)/mp.gamma(4)/(mp.gamma(1 + s0)*mp.gamma(2 - s0))
record('S9_log_average_of_the_squared_dipole', abs(mom(mp.mpf('.5'))/ga(mp.mpf('.5')) - 1) < 1e-8 and abs(-mp.diff(lambda s0: mp.log(ga(s0)), 0) - mp.mpf(13)/12) < 1e-12,
       moment_ratio=mp.nstr(mom(mp.mpf('.5'))/ga(mp.mpf('.5')), 12))
# next term, pi x^(3/2)/2 in I: the Friar term with m_r^4 (m/M), i.e. m_r -> m in the static term
nx = lambda m_, M_: -al**5*(m_*M_/(m_ + M_))**3*m_**2/M_*mp.mpf(35)*mp.sqrt(3)/16*r2**1.5/3
far = [(recoil(m_, mp.mpf(10)**7) - nx(m_, mp.mpf(10)**7))/asym(m_, mp.mpf(10)**7) for m_ in (mp.mpf(1), mp.mpf('.01'))]
record('S9_asymptotic_formula', all(abs(v_ - 1) < 1e-4 for v_ in far), ratios=[mp.nstr(v_, 8) for v_ in far])

# S10
lin = lambda m_, M_, n=1: al**5*(m_*M_/(m_ + M_))**3*rE/(n**3*(m_ + M_))                               # Eq. (ffret) at sqrt(t) << m
co = [recoil(m_, M)/lin(m_, M) for m_ in (mp.mpf('1'), mp.mpf('.1'), mp.mpf('.01'))]
record('S10_coupling_vanishes_with_m', abs(co[0]) > 5*abs(co[1]) > 25*abs(co[2]), in_units_of_the_linear_term=[mp.nstr(v_, 4) for v_ in co])
me = inp['m_e_MeV']; kHz = inp['e_C']/inp['h_Js']*mp.mpf(1000)
def elastic_H(mu):                                                     # as elastic(hagelstein) for the electron, 1S
    mre = me*M/(me + M); C1 = al**5*mre**3/mp.pi*kHz; P = [me/1000*mp.mpf(10)**j for j in range(0, 11)]
    def h(Q):
        tau, tl = Q*Q/(4*M*M), Q*Q/(4*me*me); GE, GM = G(Q), mu*G(Q); F1 = (GE + tau*GM)/(1 + tau); v, vl = mp.sqrt(1 + 1/tau), mp.sqrt(1 + 1/tl); c = (1 + vl)*(1 + v)
        return C1*8*me/M/Q**3*(((tau + (3 + 2*tau)/c)*(GM**2 - 1) - (1 - 1/c)/tau*(GE**2 - 1))/((1 + tau)*(vl + v)) - (vl + 2)/(1 + vl)**2*(F1**2 - 1)) - 16*mre*C1*r2/3/Q**2
    return h(P[0])*P[0] + mp.quad(h, P) - 16*mre*C1*r2/3/P[-1]
frH = -(al**5*(me*M/(me + M))**4*mp.mpf(35)*mp.sqrt(3)/16*r2**1.5/3)*kHz                                 # Friar moment of the dipole, 35 sqrt(3)/16 r_p^3
H = dict(linear=float(lin(me, M)*kHz), friar=float(frH), recoil=float(recoil(me, M)*kHz), recoil_mu_p=float(elastic_H(mup) - frH), asymptotic=float(asym(me, M)*kHz), radius=float(2*al**4*(me*M/(me + M))**3*r2/3*kHz))
record('S10_hydrogen_two_ways', abs((elastic_H(mp.mpf(1)) - frH)/(recoil(me, M)*kHz) - 1) < 1e-6, kHz_1S=H)

out = dict(all_passed=OK[0], checks=RES, micro_eV=dict(retardation_2S=float(E['2S']), retardation_2P=float(E['2P']), box_static_2S=float(friar), box_recoil_2S=float(e12),
           box_recoil_first_order_2S=float(e1), box_recoil_second_order_2S=float(e2), box_recoil_mu_p_2S=float(rec['1']), box_recoil_mu_p_rM_minus5pct_2S=float(rec['0.95']), box_recoil_mu_p_rM_plus5pct_2S=float(rec['1.05'])), hydrogen_1S_kHz=H, rE_fm=float(rE*hbarc), model='dipole', r_p_fm=float(inp['r_p_fm']))
json.dump(out, open(ROOT + '/results/formfactor_retardation.json', 'w'), indent=1)
print(json.dumps(out['micro_eV'], indent=1)); print('ALL PASS' if OK[0] else 'FAILURES')
sys.exit(0 if OK[0] else 1)
