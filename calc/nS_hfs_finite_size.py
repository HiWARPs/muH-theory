#!/usr/bin/env python3
"""Finite size in the nS hyperfine splitting for a static proton: Dirac equation with dipole charge and magnetization densities, finite elements; no expansion in Zal or m r_p.
Relative to E_F: [finite size - point] = -2 Zal m r_Z + (Zal)^2 R_n(m r_p) + ...; compared with 4/3 (m r_p)^2 [gamma - 1 + ln(2 m r_pp Zal) + 1/4], the leading term for m r_p -> 0,
and the 2S - 1S difference with (Zal m r_p)^2 [4/3 (3/2 - ln 2) - 1/4]."""
import json, math, os, sys
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); RES, OK = {}, [True]
def record(name, passed, **info):
    RES[name] = dict(passed=bool(passed), **{k: str(z) for k, z in info.items()}); OK[0] &= bool(passed); print('PASS' if passed else 'FAIL', name, info, flush=True)
inp = {k: float(z['value']) for k, z in json.load(open(ROOT + '/calc/inputs.json')).items() if isinstance(z, dict)}; al, m = 1/inp['alpha_inv'], inp['m_mu_MeV']; hbarc = inp['h_Js']/(2*math.pi)*inp['c_m_s']/inp['e_C']*1e9
pl = open(ROOT + '/calc/muH_P_levels.py').read(); G = dict(np=np, math=math, XE=None, x=None)
exec(pl[pl.index('def panels'):pl.index('\n\n', pl.index('def panels'))], G); exec(pl[pl.index('def elements'):pl.index('FEM = elements()')], G)
def grid(p, k0=-30):
    X = [0] + [2.**k for k in range(k0, 3)] + [6, 8, 10, 13, 16, 20, 25, 30, 36, 43, 51, 60, 70, 80, 90]; x, w = G['panels'](X, p + 6); u, du = G['elements'](p, X, x); return x, w, u, du - u/x
def hfs(n, a, L, g):
    """n^3 int P Q (-dG/dr)/norm, relative to its nonrelativistic point value; L = Lambda in units m Zal (None: point); r in units 1/(m Zal)"""
    x, w, u, D = g; e = np.exp(-L*x) if L else 0*x; Lx = L*x if L else 0*x; small = Lx < 1e-2
    pot = np.where(small & (Lx > 0), (L or 0)*(.5 - Lx**2/12 + Lx**3/24), (1 - e*(1 + Lx/2))/x)
    fld = np.where(small & (Lx > 0), (L or 0)**2*(Lx/6 - Lx**2/8 + Lx**3/20), (1 - e*(1 + Lx + Lx**2/2))/x**2)              # -dG/dr
    E = -.5/n**2; N = (u*w) @ u.T
    for _ in range(15):
        M_ = 2 + a*a*(E + pot); H = (D*w/M_) @ D.T - (u*w*pot) @ u.T; T = H + N; s = 1/np.sqrt(np.diag(T)); Ch = np.linalg.inv(np.linalg.cholesky(T*np.outer(s, s))); ew, y = np.linalg.eigh(Ch @ (N*np.outer(s, s)) @ Ch.T)
        E0 = E; E = 1/ew[-n] - 1; y = s*(Ch.T @ y[:, -n])
        if abs(E - E0) < 1e-13: break
    P, Q = y @ u, (y @ D)/M_; return -n**3*(fld*P*Q*w).sum()/((P*P + a*a*Q*Q)*w).sum()
g1, g2 = grid(8), grid(10); nr = hfs(1, 1e-4, None, g1); print('normalisation', nr, hfs(2, 1e-4, None, g1))
for n, b in ((1, 1.5), (2, 17/8)): c = (hfs(n, .02, None, g1)/hfs(n, 1e-4, None, g1) - 1)/.02**2; record(f'Breit_{n}S', abs(c - b) < 5e-3, coefficient=c)
def R(n, a, mrp, g):                                                                                      # (Zal)^2 coefficient; dipole: r_p^2 = 12/Lambda^2, r_Z = 35/(8 Lambda)
    Lam = math.sqrt(12)/mrp; return ((hfs(n, a, Lam/a, g) - hfs(n, a, None, g))/nr*1. + 2*a*35/(8*Lam))/a**2
f = lambda a, z: 4/3*z*z*(0.5772156649015329 - 1 + math.log(2*5.274565*z*a) + .25); mrp = m*inp['r_p_fm']/hbarc; dif = lambda z: z*z*(4/3*(1.5 - math.log(2)) - .25)
out = {}
for z in (mrp/10, mrp/3, mrp):
    r1, r2 = R(1, al, z, g1), R(2, al, z, g1); r1b = R(1, al, z, g2); out[round(z, 4)] = (r1, r2); print(f'm r_p = {z:.4f}: 1S {r1:.5f} (finer basis {r1b:.5f}), expansion {f(al, z):.5f}, ratio {r1/f(al, z):.4f};  2S - 1S {r2 - r1:.5f}, expansion {dif(z):.5f}')
    record(f'basis_{z:.3f}', abs(r1 - r1b) < 1e-3*abs(r1) + 1e-5)
# the leading term holds for Zal -> 0 at fixed m r_p: the rest is of relative order Zal (terms (Zal)^3 m r_p ln in the splitting) and m r_p
for z in (mrp/10, mrp):
    A = np.array([4*al, 2*al, al]); d1 = np.array([R(1, a, z, g1) - f(a, z) for a in A]); d2 = np.array([R(2, a, z, g1) - R(1, a, z, g1) - dif(z) for a in A])
    e1, e2 = 2*d1[1:] - d1[:-1], 2*d2[1:] - d2[:-1]; print(f'm r_p = {z:.4f}: numerical - expansion at Zal = 4, 2, 1 alpha: 1S', d1, ' 2S - 1S', d2, ' extrapolated linearly', e1, e2)
    B = np.array([A**0, A, A*np.log(A)]).T; q1, q2 = np.linalg.solve(B, d1), np.linalg.solve(B, d2); print('   fit 1, a, a ln a:', q1, q2); record(f'leading_term_{z:.3f}', abs(q1[0]/f(al, z)) < .1 and abs(q2[0]/dif(z)) < .1, remainder_1S=q1[0]/f(al, z), remainder_diff=q2[0]/dif(z))
r1, r2 = out[round(mrp, 4)]; print('muH, ppm: 1S', r1*al**2*1e6, 'expansion', f(al, mrp)*al**2*1e6, ' 2S - 1S', (r2 - r1)*al**2*1e6, 'expansion', dif(mrp)*al**2*1e6)
json.dump(dict(all_passed=OK[0], checks=RES, m_rp=mrp, ppm=dict(R1=r1*al**2*1e6, R2=r2*al**2*1e6, R1_expansion=f(al, mrp)*al**2*1e6, diff_expansion=dif(mrp)*al**2*1e6)), open(ROOT + '/results/nS_hfs_finite_size.json', 'w'), indent=1)
print('ALL PASS' if OK[0] else 'FAILURES'); sys.exit(0 if OK[0] else 1)
