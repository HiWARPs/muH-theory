#!/usr/bin/env python3
"""Closed forms of the radiative factors b_nS, c_nS of the paper against the numerical values used in the prediction (results/nS_hfs_onephoton.json, results/H_hfs.json).
Wave function: |phi_nS(0)|^2 -> |phi_nS(0)|^2 [1 + al/pi C_1(nS)], C_1 = int_0^1 dv v^2 (1 - v^2/3)/(1 - v^2) w_n(x), x = m_e a_B/sqrt(1 - v^2) for 1S and twice that for 2S; for m_e a_B >> 1 it gives 3/8 al Zal m_r/m_e.
Loop, dipole form factors, Lambda = 35/(8 r_Z): eVP 4 al/(3 pi) [ln(Lambda/m_e) - 317/210]; self-energy -al/pi [5/4 - (16 pi/35)(57/4 - 16 ln 2) x + x^2 (11/2 ln(1/x) - 524/315) + O(x^3)], x = m/Lambda.
The linear term is the momentum region k ~ m, T = int dk (k^2 t - 10) with t the lepton line at zero energy; T = 16 pi^2 ln 2 - 57 pi^2/4 is identified from its numerical value. The quadratic term is the region k ~ Lambda, t -> 10/k^2 - (44/3 ln k + 20/9)/k^4."""
import json, math, os, sys
import mpmath as mp
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); sys.path.insert(0, ROOT + '/calc')
import H_hfs_lib as L
al, me, mmu, M, hbarc, rZ = L.al, L.me, L.mmu, L.M, L.hbarc, L.inp['r_Z_fm']; H = json.load(open(ROOT + '/results/H_hfs.json')); one = json.load(open(ROOT + '/results/nS_hfs_onephoton.json'))['relative']; RES, OK = {}, [True]
def record(name, passed, **info):
    RES[name] = dict(passed=bool(passed), **info); OK[0] &= bool(passed); print('PASS' if passed else 'FAIL', name, info, flush=True)
mr = {'H': me*M/(me + M), 'mu': mmu*M/(mmu + M)}
def w1(x): u = 1 + x; return 2/u + (3 + 2*np.log(u))/u**2 - 2/u**3
def w2(x): u = 1 + x; l = np.log(u); return 4/u + (8*l - 4)/u**2 - (16*l + 8)/u**3 + (12*l + 23)/u**4 - 12/u**5
Y, wY = L.S.nodes(1e-6, 45, 60)                                                                            # v = tanh Y
def C1(n, mred): v, s = np.tanh(Y), 1/np.cosh(Y); x = n*me/(al*mred)/s; return float((wY*v**2*(1 - v**2/3)*(w1 if n == 1 else w2)(x)).sum())
for n in (1, 2): record(f'C_1({n}S)', abs(C1(n, mr['mu']) - one[str(n)]['c1']) < 2e-5, closed=C1(n, mr['mu']), numerical=one[str(n)]['c1'])
a, b = al/math.pi*C1(1, mr['H']), 3/8*al*al*mr['H']/me; record('wave_function_H', abs(a/b - 1) < .03 and abs(b - 2e-5) < 1e-7, integral=a, closed=b)
Lam = 35/(8*rZ/hbarc); F = H['factorization']['loop']; e = 4*al/(3*math.pi)*(math.log(Lam/me) - 317/210); record('eVP_in_the_loop', abs(e - F['eVP']['muH']) < 1e-5, closed=e, numerical=F['eVP']['muH'])
# self-energy: lepton line at zero energy, mass 1
def J(K):
    def f(u): r = u*K*K; z = 1 - u*r; return 1/r if abs(z) < mp.mpf(10)**(-mp.mp.dps//2) else mp.log1p(z/r)/z
    return mp.quad(f, sorted({mp.mpf(0), min(1/K**2, mp.mpf(1)), min(1/K, mp.mpf(1)), mp.mpf(1)}))
def t(K): D = -K*K; return 2*(-4/D - J(K)*(mp.mpf(1)/2 + 8/D) - (1 + 8/D + 1/(2*(1 + D)*D) - 1/(2*D))*mp.log(K*K) + (2 + 18/D + 16/((D - 4)*D))*mp.sqrt(1 + 4/K**2)*mp.asinh(K/2))
record('lepton_line', all(abs(float(t(mp.mpf(k))) - L.S.tse(np.array([k]), np.array([0.]))[0][0]) < 1e-9 for k in (.7, 3.)))
mp.mp.dps = 36; A, B = -mp.mpf(44)/3, -mp.mpf(20)/9; K = mp.mpf(10)**5; record('lepton_line_large_k', abs(K*K*(K*K*t(K) - 10) - A*mp.log(K) - B) < 1e-6)
X = mp.mpf(10)**6; gx, gw = np.polynomial.legendre.leggauss(16); n_ = 36; h = 2*mp.log(X)/n_; T = mp.mpf(0)
for i in range(n_):
    for x, w in zip(gx, gw): K = mp.exp(-mp.log(X) + h*(i + (mp.mpf(float(x)) + 1)/2)); T += h/2*float(w)*K*(K*K*t(K) - 10)
T += -14/X + (A*(mp.log(X) + 1) + B)/X; ex = mp.pi**2*(16*mp.log(2) - mp.mpf(57)/4); record('self_energy_linear_term', abs(T - ex) < 1e-9, numerical=float(T), closed=float(ex))
def se(m): x = m/Lam; return -al/math.pi*(5/4 - 16*math.pi/35*(57/4 - 16*math.log(2))*x + x*x*(11/2*math.log(1/x) - 524/315))
def full(m):
    """the whole integral in high precision, dipole form factors"""
    x, lo, hi, n = mp.mpf(m/Lam), 1/X, X, 44; h = mp.log(hi/lo)/n; N = D = mp.mpf(0)
    for i in range(n):
        for u, w in zip(gx, gw): K = lo*mp.exp(h*(i + (mp.mpf(float(u)) + 1)/2)); q = h/2*float(w)*K*((1 + (K*x)**2)**-4 - 1); N += q*t(K); D += q/K**2
    N += 16*x*x*lo - 10/hi; D += -4*x*x*lo - 1/hi; return float(-al/mp.pi*N/D/8)                           # ends: (g-1) t -> 16 x^2 and -10/k^2
S = {k: full(m) for k, m in (('H', me), ('muH', mmu))}; c3 = {k: (S[k] - se(m))*math.pi/al*(Lam/m)**3 for k, m in (('H', me), ('muH', mmu))}
record('self_energy_expansion', abs(S['H'] - se(me)) < 1e-10 and abs(se(mmu)/S['muH'] - 1) < .03 and all(abs(z) < 20 for z in c3.values()), integral=S, closed=dict(H=se(me), muH=se(mmu)), remainder_over_x3=c3)
record('self_energy_stored_values', all(abs(S[k] - F['SE'][k]) < 1e-7 for k in S), stored=F['SE'])                 # double precision at large k; 1e-7 is 0.001 ppm in muH
# the square brackets: with one self-energy in both atoms the first-order terms cancel, and what is left is the product of the wave-function and loop corrections, absent if b is written as a product
rb = lambda w: 1 + w + .01846 - 5*al/(4*math.pi); q = {n: -(w - 2e-5)*(rb(0) - 1)/rb(2e-5) for n, w in ((1, .00402), (2, .00326))}
record('brackets_of_2205.10076_are_second_order', all(abs(q[n] - H['factorization']['bracket_review'][str(n)]) < 1e-12 for n in q), product=q)
d = F['SE']['muH'] - F['SE']['H']; record('brackets_are_the_self_energy', all(abs(z/d - 1) < .1 for z in H['factorization']['bracket'].values()), difference=d, brackets=H['factorization']['bracket'])
json.dump(dict(all_passed=OK[0], checks=RES), open(ROOT + '/results/check_radiative_factors.json', 'w'), indent=1); print('ALL PASS' if OK[0] else 'FAILURES'); sys.exit(0 if OK[0] else 1)
