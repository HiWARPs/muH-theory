#!/usr/bin/env python3
"""Independent test of the pi N part of calc/muH_polarizability_chpt.py; no code in common.
1. T1, T2(0, Q^2) as printed in J. M. Alarcon, V. Lensky, V. Pascalutsa, 1312.1219, App. A.
2. Energy dependence from dispersion relations with the tree cross sections of gamma* p -> pi+ n, pi0 p (Dirac traces with FORM): the parts T1(nu) - T1(0) and T2 of the 2S energy.
3. Heavy-baryon limit (nucleon mass in the loops X M with X = 200 ... 1600, extrapolated; Coulomb factor physical; at X > 3000 the traces are lost to rounding) against D. Nevado, A. Pineda, Phys. Rev. C 77 (2008) 035202 (0712.1294): -0.147614/n^3 meV, and -0.132339/n^3 meV with m_mu = m_pi in the kernel.
   They do not print g_A; 1.25 reproduces both numbers. The ratio of the two is independent of g_A and f_pi."""
import json, math, os, re, subprocess, sys, tempfile
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); RES, OK = {}, [True]
def record(name, passed, **info):
    RES[name] = dict(passed=bool(passed), **{k: str(z) for k, z in info.items()}); OK[0] &= bool(passed); print('PASS' if passed else 'FAIL', name, info, flush=True)
inp = {k: float(z['value']) for k, z in json.load(open(ROOT + '/calc/inputs.json')).items() if isinstance(z, dict) and z.get('value') is not None}; R = json.load(open(ROOT + '/results/muH_polarizability_chpt.json')); assert R['all_passed'] is True
al, m, M0, P = 1/inp['alpha_inv'], inp['m_mu_MeV'], inp['m_p_MeV'], math.pi; hbarc = inp['h_Js']/(2*P)*inp['c_m_s']/inp['e_C']*1e9; phi2 = (al*m*M0/(m + M0))**3/(8*P)
def gl(n, e):
    x, w = np.polynomial.legendre.leggauss(n); X = [((b - a)/2*x + (a + b)/2, (b - a)/2*w) for a, b in zip(e, e[1:])]; return np.concatenate([z[0] for z in X]), np.concatenate([z[1] for z in X])
# ---- 1. printed amplitudes, in units of the nucleon mass
def printed(Q, gA, f, mpi):
    x, wx = gl(20, 1 - np.array([1, .6, .3, .15, .07, .03, .01, .003, .0005, 0])); y, wy = gl(24, [0, .05, .2, .5, .8, .95, 1]); x, y, X = x[:, None], y[None], x[:, None] - 1; m2, q2, L = (mpi/M0)**2, (Q/M0)**2, np.log; s = math.sqrt(4*m2/q2 + 1)
    D1, D2, D3, D4, D0 = X*(q2*X*y*y + q2*y - x + 1) - m2*x, X**2*(q2*(y - 1)*y - 1) - m2*x, x*x*(q2*y*y - 1) - x*(m2 + q2*y - 2) - 1, x*x*(q2*(y - 1)*y - 1) - (m2 - 2)*x - 1, x*x + (m2 - 2)*x + 1
    t1 = s*math.log((s + 1)/(s - 1)) + 3*X/q2*(L(-q2*X*x + m2*x + X**2) - L(D0)) - 2*X**2*x*(X**2*(q2*y*y - 1) - m2*x)/(D2*D1) + X**2*(y - 1)*(X*(q2*X*y*y - q2*(x - 2)*y + x - 1) - m2*x*x)/D1**2 - 4*x*x*X*(y - 1)/D3 - 4*x*X**2/D4 + 2*x*X/D0 - 2
    t2 = X**2*x*(y - 1)*(X*(-q2*y + 2*x - 2) + m2*x)/D1**2 + 4*X*x*x*y*(x*x*(q2*(y - 1)*y + 1) - (m2 + 2)*x + 1)/((x*(-m2 + x*(q2*(y - 1)*y - 1) + 2) - 1)*D3) + 4*x/q2*(L(q2*x*y*(1 - x*y) + m2*x + X**2) - L(x*(m2 + x*(1 - q2*(y - 1)*y) - 2) + 1)) \
        + 4*X*x**3*(y - 1)*(q2*y*(x*y - 1) - m2)/(x*(m2 - q2*x*y*y + q2*y + x - 2) + 1)**2 + 2*X/q2*(X**2*(q2*(y - 1)*y + 1)/D2 - X**2*(q2*(y - 1)*y + 1)/D1 - L(q2*(1 - x)*y*(X*y + 1) + m2*x + X**2) + L(m2*x - X**2*(q2*(y - 1)*y - 1))) \
        - 3/q2**2*(-2*q2*x*X**2/(x*(m2 + x - 2) + 1) - ((q2 - 2)*x + 2)*L(x*(m2 + x - 2) + 1) + ((q2 - 2)*x + 2)*L(x*(m2 + q2*(1 - x) + x - 2) + 1))
    w, c = wx[:, None]*wy[None], -al*gA**2*M0/(P*f*f)/(4*P*Q*Q*1e-4/hbarc**3); return c/2*(t1*w).sum(), c*(t2*w).sum()
G = [inp[k] for k in ('chpt_g_A', 'chpt_f_pi_MeV', 'chpt_m_pi_MeV')]; i = [k for k, q in enumerate(R['Q_MeV']) if 40 < q < 2500]; d = max(abs(a/R[n]['pi N loops'][k] - 1) for k in i for n, a in zip(('T1_0', 'T2_0'), printed(R['Q_MeV'][k], *G)))
record('printed_amplitudes_1312_1219', d < 3e-4, largest_relative_difference=d, points=len(i))
# ---- 2. cross sections; ch 0: pi0 p, ch 1: pi+ n; the current is gauge invariant for virtual photons
def amp(ch, mu, conj):
    e = f'(2*p({mu})+q({mu}))*is' + (f'+(2*pp({mu})-q({mu}))*iu' if ch == 0 else f'+(2*p({mu})-2*pp({mu})+q({mu}))*it'); g = '(is+iu)' if ch == 0 else '(is)'; s = f'(g_(1,q)*g_(1,{mu})-g_(1,{mu})*g_(1,q))/2'; return f'g5_(1)*(-1)*(({e})*gi_(1)-{g}*{s})' if conj else f'(({e})*gi_(1)+{g}*{s})*g5_(1)'
src = '#-\nOff statistics;\nSymbols M,m2,is,iu,it,s,t,u,Q2;\nVectors p,pp,q;\nIndices mu,nu;\n' + ''.join(f"Local W{n}{ch}={c}*(g_(1,pp)+M*gi_(1))*{amp(ch, 'mu', 0)}*(g_(1,p)+M*gi_(1))*{amp(ch, 'nu', 1)};\n" for ch in (0, 1) for n, c in (('g', '(-d_(mu,nu))'), ('p', 'p(mu)*p(nu)')))
src += 'trace4,1;\ncontract;\nid p.p=M^2; id pp.pp=M^2; id q.q=-Q2; id p.q=(s-M^2+Q2)/2; id pp.q=-(u-M^2+Q2)/2; id p.pp=(2*M^2-t)/2;\n.sort\nFormat nospaces;\n' + ''.join(f'#write <{n}{ch}.txt> "%E",W{n}{ch}\n' for ch in (0, 1) for n in 'gp') + '.end\n'
with tempfile.TemporaryDirectory() as t_:
    open(t_ + '/w.frm', 'w').write(src); r = subprocess.run(['form', 'w.frm'], cwd=t_, capture_output=True, text=True); assert r.returncode == 0, r.stdout[-1500:]
    W = {k: compile(re.sub(r'\bis\b', 'is_', re.sub(r'\s+', '', open(f'{t_}/{k}.txt').read()).replace('^', '**')), k, 'eval') for k in ('g0', 'p0', 'g1', 'p1')}
z_, wz = gl(16, [-1, -.99, -.9, -.4, .4, .9, .99, .999, .99999, 1])
def sigma(nu, Q2, M, gA, f, mpi):
    """sigma_T, sigma_L with the flux nu"""
    nu, Q2 = np.broadcast_arrays(nu, Q2); e = lambda a: a[..., None]; s = M*M + 2*M*nu - Q2; rs = np.sqrt(s); q0 = (s - M*M - Q2)/2/rs; ki = np.sqrt(q0*q0 + Q2); w0 = (s - M*M + mpi**2)/2/rs; kf = np.sqrt(np.maximum(w0*w0 - mpi**2, 0)); t = -e(Q2) + mpi**2 - 2*(e(q0*w0) - e(ki*kf)*z_); u = 2*M*M + mpi**2 - e(Q2) - e(s) - t
    g, ST, SL = dict(M=M, m2=mpi**2, s=e(s), t=t, u=u, Q2=e(Q2), it=1/(t - mpi**2), iu=1/(u - M*M), is_=1/e(s - M*M)), 0, 0
    for ch, iso in (('0', 1), ('1', 2)): c = iso*4*P*al*(gA*M/f)**2/2; Wg, Wp = c*eval(W['g' + ch], g), c*eval(W['p' + ch], g); WL = e(Q2/(nu*nu + Q2))*Wp/M**2; ps = kf/(4*P*rs)/(8*M*nu); ST = ST + ps*((Wg + WL)/2*wz).sum(-1); SL = SL + ps*(WL*wz).sum(-1)
    return ST, SL
c_, wc = gl(30, [0, .02, .1, .3, 1]); y_, wy = gl(12, np.log([1e-4, 1e-2, .1, .3, 1, 3, 10, 100, 1e4, 1e7])); y_ = np.exp(y_)
def parts(eQ, M, gA, f, mpi, mk, T1_0=lambda q: 0*q):
    """2S energy, micro-eV: T1(0, Q^2), T1(nu) - T1(0), T2; mk: lepton mass in the kernel"""
    Q, w = gl(8, np.log(eQ)); Q = np.exp(Q); w = w*Q; n0 = mpi + (mpi**2 + Q*Q)/2/M; nu = n0[:, None]*(1 + y_**2); wn = n0[:, None]*2*y_**2*wy; q2 = Q[:, None]**2; sT, sL = sigma(nu, q2, M, gA, f, mpi); K = nu**2*q2/(nu**2 + q2); tot = 0
    for i, q in enumerate(Q):
        n2 = -(q*c_)**2; de = nu[i]**2 - n2[:, None]; dT1, T2 = 2*n2/P*(wn[i]*sT[i]/de).sum(1), 2/P*(wn[i]*K[i]*(sT[i] + sL[i])/de).sum(1); k = 4*al*mk*phi2/P**2*q*wc*np.sqrt(1 - c_*c_)/(q**4 + 4*mk*mk*q*q*c_*c_)*1e12; tot = tot + w[i]*np.array([(k*(1 + 2*c_*c_)).sum()*T1_0(q), (k*(1 + 2*c_*c_)*dT1).sum(), -(k*(1 - c_*c_)*T2).sum()])
    return tot
a, b = parts([1e-3, .05, .5, 5, 20, 50, 100, 200, 300, 450, inp['m_rho_MeV']], M0, *G, m), R['piN']['parts_cutoff_m_rho']; record('dispersion_relations_piN', max(abs(a[k]/b[k] - 1) for k in (1, 2)) < 1e-3, dispersive=a[1:].round(4), loops=np.round(b[1:], 4))
# ---- 3. heavy-baryon limit; T1(0, Q^2): Eq. for the HB limit in 1312.1219
hb = lambda gA, f, mpi: (lambda q: al*gA**2/4/f**2*mpi*(1 - math.atan(q/2/mpi)/(q/2/mpi))); g = (1.25, 92.4, 139.57); e = [1e-3, .05, .5, 5, 20, 50, 100, 200, 300, 450, 777, 1500, 4000, 2e4, 1e5]
X = np.array([200., 400., 800., 1600.]); lim = lambda mk: np.linalg.solve(np.stack([X**0, 1/X, np.log(X)/X, 1/X**2], 1), [parts(e, x*M0, *g, mk, hb(*g)).sum() for x in X])[0]
h1, h2 = lim(m), lim(g[2])*m/g[2]; record('heavy_baryon_limit', abs(h1/-18.45175 - 1) < 4e-3 and abs(h2/-16.542375 - 1) < 4e-3 and abs(h1/h2/(.147614/.132339) - 1) < 1e-3, ours=h1, Nevado_Pineda=-18.45175, Peset_Pineda_1403_3408=-18.51, ours_equal_masses=h2, Nevado_Pineda_equal_masses=-16.542375, ratio_ours=h1/h2, ratio=.147614/.132339)
json.dump(dict(all_passed=OK[0], checks=RES, heavy_baryon_microeV=h1), open(ROOT + '/results/check_polarizability_chpt.json', 'w'), indent=1, default=float); print('ALL PASS' if OK[0] else 'FAILURES'); sys.exit(0 if OK[0] else 1)
