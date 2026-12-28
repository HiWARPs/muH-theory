#!/usr/bin/env python3
"""D21 = 8 E_hfs(2S) - E_hfs(1S) at (Zal)^6 for two particles of arbitrary masses and anomalous moments, closed form.
Terms proportional to |phi_n(0)|^2 (all hard contact terms, and every divergence) cancel in D21. With both wave functions normalised to phi(0) = 1 the n-dependence of phi^2 starts at r^2,
so that the difference of the matrix elements is an integral of ordinary functions; a cut-off at r = delta drops out (checked: coefficients of 1/delta, ln delta vanish).
First order: the momentum-polynomial operators H6 of calc/alpha6_P_states.py on S states. Second order: H4 with S and D intermediate states.
Checks: static 5/8; point Dirac with exact masses, Eq. (hfstarget) of the paper; first order in m/M for any moment (Hevler, Maron, Pachucki, 2602.15616) against the older result (hep-ph/0109273)."""
import json, math, os, sys
from fractions import Fraction as Fr
import numpy as np, sympy as sp
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
RES, OK = {}, [True]
def record(name, passed, **info):
    RES[name] = dict(passed=bool(passed), **{k: str(z) for k, z in info.items()}); OK[0] &= bool(passed); print('PASS' if passed else 'FAIL', name, info, flush=True)
src = open(ROOT + '/calc/alpha6_P_states.py').read(); src = src[:src.index('# ---------- second order in the')]
os.environ['LSTATE'] = '1'
def space(n, part):
    """operators of alpha6_P_states on the nS state normalised to n^3 <..>; part = 0: rational part, 1: coefficient of ln 2, 2: of ln delta, 3: of 1/delta"""
    G = {}; exec(src, G); a = Fr(2, n)
    def integ(f):
        rad, tot = {}, Fr(0)
        for (i, j, k, N), u in f.items():
            if i % 2 or j % 2 or k % 2: continue
            z = i + j + k + N + 2; rad[z] = rad.get(z, 0) + u*Fr(G['dfac'](i-1)*G['dfac'](j-1)*G['dfac'](k-1), G['dfac'](i+j+k+1))
        la = {1: 1, 2: 0}[n]                                                  # ln a = ln(2/n) in units of ln 2; Euler gamma is common to both states and dropped with its coefficient (that of ln delta)
        for z, c in rad.items():
            if c == 0: continue
            if z >= 0: tot += c*math.factorial(z)/a**(z + 1) if part == 0 else 0
            elif z == -1: tot += c*{0: 0, 1: -la, 2: -1, 3: 0}[part]            # int_delta e^{-a r}/r = -gamma - ln a - ln delta
            elif z == -2: tot += c*{0: -a, 1: a*la, 2: a, 3: 1}[part]          # int_delta e^{-a r}/r^2 = 1/delta + a (ln a + ln delta + gamma - 1)
            else: raise ValueError(z)
        return tot
    G.update(integ=integ, BAS=[{(0, 0, 0, 0): Fr(1)} if n == 1 else {(0, 0, 0, 0): Fr(1), (0, 0, 0, 1): Fr(-1, 2)}], NRM=[1.], DB=range(1), GAM=Fr(1, n), DIM=4, N0=.25)
    G['Lm'] = [np.zeros((1, 1)) for _ in range(3)]
    G['dpsi'].cache_clear(); G['orb'].cache_clear()                          # filled for the P states on loading
    return G
SP = {(n, p): space(n, p) for n in (1, 2) for p in range(4)}
SS = sum(np.kron(x, x) for x in SP[1, 0]['s'])
def first(m1, m2, k1, k2):
    """[ordinary, ln 2, ln delta, 1/delta] parts of the coefficient of s1.s2 in 8<H6>_2S - <H6>_1S, term by term"""
    o = {}
    for p in range(4):
        a, b = SP[2, p]['H6'](m1, m2, k1, k2, True)[1], SP[1, p]['H6'](m1, m2, k1, k2, True)[1]
        for k in a: o.setdefault(k, []).append((np.trace((a[k] - b[k]) @ SS)/12).real)
    return o
# second order, differences n^3<..>(2S) - n^3<..>(1S) of the reduced Green function 1/(E-H)', as (rational, ln 2); closed forms from the l = 0 matrix elements of 2602.15616, App. B; tested below by finite elements with smeared operators
CL = {'dd': (1.5, -1), 'dp4': (4.5, -8), 'doo': (2.25, -4), 'TT': (-17/12, 20/9)}            # <pi delta G pi delta>, <pi delta G p^4>, <pi delta G p_i(d+nn)/r p_j>, <r^-3 G_D r^-3>
def second_numeric(d):
    """the same four numbers with regulated operators (range d Bohr radii) on a finite-element basis; pi delta -> smeared, p^4 phi = 4(E+1/r)^2 phi + 4(H-E)(1/r) phi"""
    pl = open(ROOT + '/calc/muH_P_levels.py').read(); G = dict(np=np, math=math, XE=None, x=None)
    exec(pl[pl.index('def panels'):pl.index('\n\n', pl.index('def panels'))], G); exec(pl[pl.index('def elements'):pl.index('FEM = elements()')], G)
    XE = [0] + [2.**k for k in range(-26, 3)] + [6, 8, 10, 13, 16, 20, 25, 30, 36, 43, 51, 60, 70, 80, 90]; x, w = G['panels'](XE, 16); u, du = G['elements'](9, XE, x)
    K = ((du*w) @ du.T)/2; out = []
    f = lambda k: 1 - np.exp(-x/d)*sum((x/d)**j/math.factorial(j) for j in range(k))                       # ~ r^k at the origin
    for n in (1, 2):
        P = 2*x*(np.exp(-x) if n == 1 else (1 - x/2)*np.exp(-x/2)); E = -.5/n**2                            # u with phi(0) normalised: n^3 <V> = int P^2 V (u'(0) = 2)
        dl = np.exp(-x/d)/(8*d**3); nrm = float((P*P*w).sum())                                              # pi delta -> pi e^{-r/d}/(8 pi d^3)
        def G0(src, l):                                                                                     # 1/(E-H)' src
            H = K + (u*w*(l*(l + 1)/(2*x*x) - 1/x - E)) @ u.T; b = -(u*w) @ src; c = (u*w) @ P
            if l == 0: b = b + c*float((P*src*w).sum())/nrm; H = H + np.outer(c, c)
            s = 1/np.sqrt(abs(np.diag(H)) + np.diag(K)); y = s*np.linalg.solve(H*np.outer(s, s), s*b); y = y @ u
            return y - P*float((P*y*w).sum())/nrm if l == 0 else y
        me = lambda A, B, l=0: float((A*G0(B, l)*w).sum()); av = lambda V: float((P*P*V*w).sum())
        ir = f(2)/x; dP = np.gradient                                                                       # regulated 1/r
        psi = P/(2*x); d1 = -np.exp(-x) if n == 1 else (-1 + x/4)*np.exp(-x/2); d2 = np.exp(-x) if n == 1 else (.75 - x/8)*np.exp(-x/2)
        # 4 G'(H-E)(1/r) phi = -4 (1/r - <1/r>) phi ; the delta x 1/r term is common to all n
        p4 = me(P*dl, 4*P*(E + ir)**2) + 4*av(dl)/n**2; oo = me(P*dl, -2*2*x*(d2 + d1*ir)*ir)
        out.append([me(P*dl, P*dl), p4, oo, me(P*f(5)/x**3, P*f(5)/x**3, 2)])
    return np.array(out[1]) - np.array(out[0])
def second(m1, m2, k1, k2):
    g1, g2, c1, c2 = 1 + k1, 1 + k2, 1 + 2*k1, 1 + 2*k2; tF = 2*g1*g2/(3*m1*m2); X0 = c1/(2*m1**2) + c2/(2*m2**2); t = g1*g2/(4*m1*m2)
    return np.array([2*tF*(-(1/m1**3 + 1/m2**3)/8*CL['dp4'][i] - CL['doo'][i]/(2*m1*m2) + X0*CL['dd'][i]) - 2*tF**2*CL['dd'][i] + 2*t*t*CL['TT'][i] for i in (0, 1)])
def D21(m1, m2, k1, k2, parts=False):
    """coefficients (rational, ln 2) of D21/[(Zal)^2 E_F]; masses in any unit"""
    mu = m1*m2/(m1 + m2); a, b = m1/mu, m2/mu; f = first(a, b, k1, k2); s = second(a, b, k1, k2); EF = 2*(1 + k1)*(1 + k2)/(3*a*b)
    tot = np.sum(list(f.values()), 0); lead = abs(tot[2]) + abs(tot[3]); r = (tot[:2] + s)/EF
    return (r, lead, {k: np.array(z)/EF for k, z in f.items()}, s/EF) if parts else r

if __name__ == '__main__':
    ds = [4e-3, 2e-3, 1e-3]; q = [second_numeric(d) for d in ds]; ex = np.array([a + b*math.log(2) for a, b in CL.values()]); e1 = 2*np.array(q[1:]) - np.array(q[:-1]); print('second order, numerical (d -> 0):', q[-1], e1[-1], 'closed', ex)
    record('second_order_elements', abs(e1[-1] - ex).max() < 3e-3, numerical=e1[-1], closed=ex)
    r, lead, f, s = D21(1., 1e8, 0., 0., True); record('cut_off_cancels', max(D21(1., x, y, z, True)[1] for x, y, z in ((1e8, 0., 0.), (3., .3, 1.7), (1., 0., 2.))) < 1e-10)
    val = lambda r: r[0] + r[1]*math.log(2)
    print('static:', r); record('static_5_8', abs(val(r) - .625) < 1e-6 and abs(r[1]) < 1e-6, value=r)
    for M in (1., 2.5, 8.88, 300.):
        nu = M/(1 + M)**2; r = D21(1., M, 0., 0.); print(M, r, (5/8 - 3.5*nu, 2*nu)); record(f'point_Dirac_exact_masses_{M}', abs(r[0] - 5/8 + 3.5*nu) < 1e-10 and abs(r[1] - 2*nu) < 1e-10)
    for k in (0., 1.79284734463, -.5, 5.):
        M = 1e5; r = (D21(1., M, 0., k) - np.array([5/8, 0]))*M; g = 2*(1 + k)
        new = np.array([-19/8 + 73/32*(g-1)/g - 145/128*g, 2 - 3.5*(g-1)/g + 7/8*g]); old = np.array([-9/8 - 7/32*(g-1)/g - 145/128*g, .5*(g-1)/g + 7/8*g])
        print(k, 'first order in m/M:', r, 'Hevler et al.', new, 'older', old); record(f'first_order_recoil_kappa_{k}', abs(r - new).max() < 1e-3, ours=r, Hevler=new)
    record('exchange_symmetry', abs(D21(1., 3., .3, 1.7) - D21(3., 1., 1.7, .3)).max() < 1e-10)
    json.dump(dict(all_passed=OK[0], checks=RES), open(ROOT + '/results/nS_hfs_D21.json', 'w'), indent=1); print('ALL PASS' if OK[0] else 'FAILURES'); sys.exit(0 if OK[0] else 1)
