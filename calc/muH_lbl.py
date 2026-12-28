#!/usr/bin/env python3
"""Light-by-light contribution of the electron loop to the Lamb shift 2P - 2S of muonic hydrogen, al^5 m_r, static muon and proton.
Vacuum energy of the electron field in the static potential U = U_p + U_mu at fourth order: E4 = (1/4) int dw/2pi Tr[G(iw) U]^4 = (1/12) int U U U U B, B = sum over the three orderings of the closed loop with four Coulomb vertices.
With Feynman parameters x the loop integral is elementary; the coefficient of the logarithm vanishes, the regulator leaves a constant fixed by B = 0 at zero momentum:
   B = 1/(4 pi^2) int d^3x sum [2 c2/D + N0/D^2 - 1],  D = m_e^2 + sum x_i s_i^2.
 1:3 (one photon on the muon; Wichmann-Kroll) = -(1/3)(4 pi)^4 al (Zal)^3,  2:2 (virtual Delbrueck) = +(1/2)(4 pi)^4 al^2 (Zal)^2,  3:1 = 1:3/Z^2.
1:3 and 3:1 from the exact Wichmann-Kroll potential of order al (Zal)^3 in the form of Blomqvist, Nucl. Phys. B 48 (1972) 95 (formula typed from memory, tested below by its short-distance limit, the Euler-Heisenberg limit, and the published fits to Vogel's table);
2:2 by integration of B, and the same integration of 1:3 as a test of B. Photon momenta in prolate spheroidal coordinates, where the Coulomb propagators cancel against the measure; nine-dimensional lattice rule with random shifts.
Checks: Euler-Heisenberg limit (normalisation and sign), gauge invariance, Korzinin et al., 1812.09159, and Karshenboim et al., 1005.4880."""
import json, math, os, sys
from multiprocessing import Pool
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); P = math.pi
inp = {k: float(z['value']) for k, z in json.load(open(ROOT + '/calc/inputs.json')).items() if isinstance(z, dict) and z.get('value') is not None}
al, me, m, M = 1/inp['alpha_inv'], inp['m_e_MeV'], inp['m_mu_MeV'], inp['m_p_MeV']; b = me*(m + M)/(m*M*al)                        # m_e a_B
dot = lambda a, c: (a*c).sum(0)


def loop(K, x):
    """integrand of 4 pi^2 B at the Feynman parameters x (4, N) for the momenta K (4, 3, N), sum zero; m_e = 1"""
    tot = 0
    for o in ((0, 1, 2), (0, 1, 3), (0, 2, 1)):
        k2 = K[o[0]]; k3 = k2 + K[o[1]]; k4 = k3 + K[o[2]]; kb = x[1]*k2 + x[2]*k3 + x[3]*k4; s = [-kb, k2 - kb, k3 - kb, k4 - kb]
        D = 1 + sum(x[i]*dot(s[i], s[i]) for i in range(4)); n = {(i, j): dot(s[i], s[j]) + 1 for i in range(4) for j in range(i + 1, 4)}
        A = dot(s[0] + s[1], s[2] + s[3]) - dot(s[0] + s[2], s[1] + s[3]) + dot(s[0] + s[3], s[1] + s[2])
        c2 = -sum(n.values())/4 + 3/4*(n[0, 1] + n[2, 3] - n[0, 2] - n[1, 3] + n[0, 3] + n[1, 2] + A/3)
        tot = tot + 2*c2/D + (n[0, 1]*n[2, 3] - n[0, 2]*n[1, 3] + n[0, 3]*n[1, 2])/D**2 - 1
    return tot


def F(q):
    """Fourier transforms of the densities of 2P and 2S"""
    a = (q*b)**2; d = (1 + a)**4; return np.array([(1 - a)/d, (1 - 3*a + 2*a*a)/d])


def simplex(u):
    a = 1 - u[0]**(1/3); c = (1 - a)*(1 - np.sqrt(u[1])); d = (1 - a - c)*u[2]; return np.array([a, c, d, 1 - a - c - d])


def pair(q, s, v, f):
    """photons k and q - k, axis along q: k, measure of q/2 d^3k/(k^2 (q-k)^2), |k|, |q-k|, k|q-k|/(q/2)^2"""
    c = 1 + 2/q; sm = c*s/(1 - s); cm = np.sqrt(1 + sm*sm); sn, cn = np.sin(P*v), np.cos(P*v); r = q/2*sm*sn
    return np.array([r*np.cos(2*P*f), r*np.sin(2*P*f), q/2*(1 + cm*cn)]), c/(1 - s)**2/cm*2*P*P*sm*sn/(sm*sm + sn*sn), q/2*(cm + cn), q/2*(cm - cn), sm*sm + sn*sn


def f22(u):
    q = u[0]/(1 - u[0])/b; k, w1 = pair(q, u[1], u[2], 0*q)[:2]; p, w2 = pair(q, u[3], u[4], u[5])[:2]; z = np.array([0*q, 0*q, q])
    return F(q)/(1 - u[0])**2/b*w1*w2*loop(np.array([k, z - k, -p, p - z]), simplex(u[6:]))/6/P**6


def f13(u):
    q = u[0]/(1 - u[0])/b; k, w1, ka, Qa, d1 = pair(q, u[1], u[2], 0*q); z = np.array([0*q, 0*q, q]); e3 = (z - k)/Qa; e1 = np.array([e3[2], 0*q, -e3[0]]); e1 = e1/np.sqrt(dot(e1, e1)); e2 = np.cross(e3, e1, axis=0)
    p, w2 = pair(Qa, u[3], u[4], u[5])[:2]; p = p[0]*e1 + p[1]*e2 + p[2]*e3; x = simplex(u[6:])                                      # subtraction at q = 0: zero after the integration over x
    return F(q)/(1 - u[0])**2/b*q/ka*w1*d1*w2*(loop(np.array([z, -k, -p, p + k - z]), x) - loop(np.array([0*z, -k, -p, p + k]), x))/6*(-1/(6*P**6))


def wichmann_kroll(h, n=60):
    """X[h] = int f(x)/x^2 g(x) dx - pi^2/12 g(1), g(x) = int_0^1 ds s sqrt(1 - s^2) h(x/s); principal value at x = 1, where f = ln 2/(1 - x); V(r) = al (Zal)^3/(pi r) X[exp(-2 m_e r t)]"""
    from mpmath import mp, mpf, log, polylog, quad, re, inf, fsum, sqrt, pi
    mp.dps = 25; Li = lambda x: re(polylog(2, x)); T, W = np.polynomial.legendre.leggauss(n); T, W = [(mpf(z) + 1)/2 for z in T], [mpf(z)/2 for z in W]
    def f(x):
        if x < 1:
            a, c = log(1 - x*x), log((1 + x)/(1 - x))
            return -2*x*Li(x*x) - x*a*a + (1 - x*x)/x**2*a*c + (1 - x*x)/(4*x)*c*c + (2 - x*x)/(x*(1 - x*x))*a + (3 - 2*x*x)/(1 - x*x)*c - 3*x
        a, c, y = log(1 - 1/x**2), log((x + 1)/(x - 1)), 3*x*x + 1
        return (Li(1/x**2)/x**2 - y/(2*x)*(Li(1/x) - Li(-1/x)) - (2*x*x - 1)/(2*x*x)*(a*a + c*c) - (2*x - 1)*a*c + y/(4*x)*c*c - 2*log(x)*a - y/(2*x)*log(x)*c + (5 - x*(3*x*x - 2)/(x*x - 1))*a
                + ((3*x*x + 2)/x - (3*x*x - 2)/(x*x - 1))*c + 3*log(x) - 3)
    g = lambda x: 2*fsum(w*z*z*sqrt(2 - z*z)*(1 - z*z)*h(x/(1 - z*z)) for z, w in zip(T, W)); H = lambda x: f(x)/x**2*g(x); wichmann_kroll.f = f
    return quad(H, [mpf(10)**-5, .25, .5]) + quad(lambda y: H(1 - y) + H(1 + y), [mpf(10)**-9, mpf(10)**-6, mpf(10)**-3, .03, .2, .5]) + quad(H, [1.5, 3, 10, 100, 1000, inf]) - pi**2/12*g(mpf(1))


def part(a):
    f, i, n, sh = a; u = (np.outer(np.sqrt([2., 3, 5, 7, 11, 13, 17, 19, 23]) % 1, np.arange(i, i + n, dtype=float)) + sh[:, None]) % 1
    return f(np.clip(1 - np.abs(2*u - 1), 1e-12, 1 - 1e-12)).sum(1)


if __name__ == '__main__':
    RES, OK = {}, [True]
    def record(name, passed, **info):
        RES[name] = dict(passed=bool(passed), **{k: str(z) for k, z in info.items()}); OK[0] &= bool(passed); print('PASS' if passed else 'FAIL', name, info, flush=True)
    t, w = np.polynomial.legendre.leggauss(14); t, w = (t + 1)/2, w/2; a, c, d = np.array(np.meshgrid(t, t, t, indexing='ij')).reshape(3, -1); J = np.einsum('i,j,k', w, w, w).ravel()*(1 - a)**2*(1 - c); c = (1 - a)*c; d = (1 - a - c)*d; X = np.array([a, c, d, 1 - a - c - d])
    B = lambda k: (loop(np.vstack([k, -k.sum(0)])[:, :, None]*np.ones(len(J)), X)*J).sum()/(4*P*P); k0 = np.array([[.3, -.8, .5], [1., .2, -.4], [-.6, .7, .9]])
    def EH(k): g = np.vstack([k, -k.sum(0)]); g = g @ g.T; return -(g[0, 1]*g[2, 3] + g[0, 2]*g[1, 3] + g[0, 3]*g[1, 2])/(90*P*P)
    r = [B(e*k0)/EH(e*k0) for e in (.1, .05)]; record('Euler_Heisenberg', abs((4*r[1] - r[0])/3 - 1) < 1e-3, ratio_extrapolated=(4*r[1] - r[0])/3)
    h = B(k0*[[1e-3], [1], [1]]); record('gauge_invariance', abs(h/B(k0)) < 3e-3 and abs(B(k0*[[1e-4], [1], [1]])/h - .1) < .01, B_at_small_k1=h, B=B(k0))
    from mpmath import exp
    X0 = float(wichmann_kroll(lambda t: 1)); x0 = -2/3*1.2020569031595943 + P*P/6 - 7/9; f0 = float(wichmann_kroll.f(.01)/.01**5); record('Wichmann_Kroll_limits', abs(X0/x0 - 1) < 1e-6 and abs(f0/(14/45) - 1) < 1e-3, short_distance=X0, exact=x0, soft=f0, Euler_Heisenberg=14/45)
    fit = lambda x: P*(5.026 + .02676*x + .2829*x**2)/(240 + 725.4*x + 542.2*x**2 + 649.8*x**3 + 150.2*x**4 + 9.457*x**5 + 100*x**6)                            # 1812.09159, Eq. (fit:wk), 1e-3 for 0.1 < x < 1
    dv = {x: fit(x)/float(wichmann_kroll(lambda t: exp(-2*x*t))) - 1 for x in (.1, .5, 1.)}; record('Wichmann_Kroll_fit', max(map(abs, dv.values())) < 2e-3, fit_over_exact_minus_1=dv)
    lev = {'2S': lambda l: 1/(2*(1 + l)**2) - 1/(1 + l)**3 + 3/(4*(1 + l)**4), '2P': lambda l: 1/(4*(1 + l)**4)}                                                       # <exp(-l r)/r>, Bohr units
    WK = {k: al**4*(me/b)/P*1e9*float(wichmann_kroll(lambda t, h=h: h(2*b*t))) for k, h in lev.items()}; WK['2P-2S'] = WK['2P'] - WK['2S']; print('1:3, exact potential, meV', WK, flush=True)
    N, ch, R, rng = {'2:2': 40000000, '1:3': 15000000}, 100000, 8, np.random.default_rng(5); E = {}
    with Pool(min(10, os.cpu_count())) as pool:
        for nm, f in (('2:2', f22), ('1:3', f13)):
            s = np.array([sum(pool.imap_unordered(part, [(f, i, ch, sh) for i in range(0, N[nm], ch)])) for sh in rng.random((R, 9))])/N[nm]*al**4*me*1e9
            s = np.c_[s, s[:, 0] - s[:, 1]]; E[nm] = {k: (float(y), float(z)) for k, y, z in zip(('2P', '2S', '2P-2S'), s.mean(0), s.std(0, ddof=1)/R**.5)}; print(nm, 'integration, meV', E[nm], flush=True)
    for k in WK: z = E['1:3'][k]; record(f'amplitude_against_Wichmann_Kroll {k}', abs(z[0] - WK[k]) < 3*z[1] and z[1] < 6e-6, integration='%.6f(%.0e)' % z, exact=WK[k])
    L22 = E['2:2']['2P-2S']; tot, err = 2*WK['2P-2S'] + L22[0], L22[1]
    for k, v, e in (('2S', -.001793, 3e-6), ('2P', -.000642, 2e-6), ('2P-2S', .001151, 4e-6)): z = E['2:2'][k]; record(f'literature 2:2 {k}', abs(z[0] - v) < 3*math.hypot(z[1], e) and z[1] < 3e-6, ours='%.6f(%.0e)' % z, literature=v)
    record('literature 1:3 2P-2S', abs(WK['2P-2S'] + .001018) < 4e-6, ours=WK['2P-2S'], Karshenboim_et_al='-0.001018(4)')
    print(f"  single levels of 1:3 against the direct integration quoted in 1812.09159, 2S 0.0012472(7), 2P 0.00022887(4): ratio {WK['2S']/.0012472:.4f}, {WK['2P']/.00022887:.4f}; theirs is above the exact potential by more than its quoted error")
    record('total', abs(tot + .00089) < 2e-5, ours=tot, integration_error=err, table_of_2212_13782='-0.00089(2)')
    print(f'light-by-light, 2P - 2S: {tot:.6f}({err:.0e}) meV; beyond the static muon +-0.00002 (1005.4880)')
    json.dump(dict(all_passed=OK[0], checks=RES, parts_meV={'1:3': WK['2P-2S'], '2:2': L22[0], '3:1': WK['2P-2S']}, levels_meV=dict(WK=WK, integration=E), total_meV=tot, integration_error_meV=err), open(ROOT + '/results/muH_lbl.json', 'w'), indent=1); print('ALL PASS' if OK[0] else 'FAILURES'); sys.exit(0 if OK[0] else 1)
