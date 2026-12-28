#!/usr/bin/env python3
"""Dispersive evaluation of calc/muH_polarizability_chpt.py from the tree-level gamma* p -> pi+ n, pi0 p, pi Delta cross sections, with a form factor at each vertex.
Graphs: photon on the incoming proton (F1), on the pion (Fp), contact (Fc), and for pi0 p on the final proton. pi Delta: the neutral-Delta set of the loops, no photon-Delta coupling. The pi Delta curves in the appendix of 2005.09518 contain that coupling (their graph D) and are not a test of the loops.
1. Point-like: current conservation; sigma_T and sigma_L against App. B of Alarcon, Lensky, Pascalutsa (1312.1219), one misprint in sigma_L corrected; moments against the supplement of Alarcon, Hagelstein, Lensky, Pascalutsa (2005.09518).
2. Point-like dispersion integrals against the loops: pi N with T1 subtracted at nu = 0; pi Delta, where sigma_T grows like nu, with T1 and T2 subtracted once more. The spin-3/2 numerator cancels the Delta propagator in part of the pion-pole graph; what is left is a pion loop without a cut in nu, derived in notes/piDelta_pion_loop.tex. 3. Form factors at the vertices against the squared pion form factor on the whole amplitude.
With unequal form factors q.J is not zero; J -> J - q (q.J)/q^2, as usual in electroproduction. Then sigma_L grows like nu if the pion and contact form factors are not matched, and the integral over T2 has no limit in W (about 0.006 micro-eV per factor 3); hence W < 5 GeV also for pi N. The subtraction function T1(0, Q^2) does not follow from the cross sections."""
import json, math, os, re, subprocess, sys, tempfile
from multiprocessing import get_context
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); sys.path.insert(0, ROOT + '/calc'); import muH_polarizability_chpt as C
P, al, M, mpi, MD, gl, fm = C.P, C.al, C.M, C.mpi, C.MD, C.gl, C.hbarc; MA, mup = C.inp['axial_mass_MeV'], C.inp['mu_p']; RES, OK = {}, [True]
def record(name, passed, **info): RES[name] = dict(passed=bool(passed), **info); OK[0] &= bool(passed); print('PASS' if passed else 'FAIL', name, info, flush=True)
# ---- tree cross sections; pion momentum k, l = k - q, w = 2k - q; the conjugate amplitude has the Rarita-Schwinger index b
def amp(ch, mu, bar):
    S, Sp, a, g = '(g_(1,p)+g_(1,q)+M*gi_(1))', '(g_(1,p)-g_(1,k)+M*gi_(1))', 'b' if bar else 'a', f'g_(1,{mu})'; o = lambda *x: '*'.join(x[::-1] if bar else x); v = 'g_(1,k)*g5_(1)'
    if ch == 'D': return f'(is*F1*k({a})*{o(S, g)}+it*Fp*l({a})*w({mu})*gi_(1)-Fc*d_({a},{mu})*gi_(1))'
    return f'(is*F1*{o("X", S, g)}+it*Fp*w({mu})*g_(1,l)*g5_(1)-Fc*{g}*g5_(1))'.replace('X', v) if ch == '+' else f'(is*F1*{o("X", S, g)}+iu*F1*{o(g, Sp, "X")})'.replace('X', v)
CON = {'gg': ('mu', 'mu'), 'pp': ('p', 'p'), 'qq': ('q', 'q'), 'pq': ('p', 'q')}
def cross():
    R = lambda i: f'(p({i})+q({i})-k({i}))'; B = '(g_(1,p)+g_(1,q)-g_(1,k)+MB*gi_(1))'; D = B + f"*(-d_(b,a)*gi_(1)+g_(1,b)*g_(1,a)/3+(g_(1,b)*{R('a')}-g_(1,a)*{R('b')})/3/MB+2*{R('b')}*{R('a')}/3/MB^2*gi_(1))"
    e = {f'W{i}{c}': f"(g_(1,p)+M*gi_(1))*{amp(ch, y, 1)}*{D if ch == 'D' else B}*{amp(ch, x, 0)}" for i, ch in enumerate('D+0') for c, (x, y) in CON.items()}
    s = '#-\nOff statistics;\nSymbols M,MB,m2,is,iu,it,s,t,u,Q2,F1,Fp,Fc;\nVectors p,q,k,l,w;\nIndices mu,a,b;\n' + ''.join(f'Local {n}={z};\n' for n, z in e.items())
    s += 'trace4,1;\nid l=k-q; id w=2*k-q;\ncontract;\nid p.p=M^2; id q.q=-Q2; id k.k=m2; id p.q=(s-M^2+Q2)/2; id q.k=(m2-Q2-t)/2; id p.k=(M^2+m2-u)/2;\n.sort\nFormat nospaces;\n' + ''.join(f'#write <{n}.txt> "%E",{n}\n' for n in e) + '.end\n'
    with tempfile.TemporaryDirectory() as d:
        open(d + '/w.frm', 'w').write(s); r = subprocess.run(['form', 'w.frm'], cwd=d, capture_output=True, text=True); assert r.returncode == 0 and 'rror' not in r.stdout, r.stdout[-1500:]
        return {n: compile(re.sub(r'\bis\b', 'is_', re.sub(r'\s+', '', open(f'{d}/{n}.txt').read()).replace('^', '**')), n, 'eval') for n in e}
W, (Z, WZ) = cross(), gl(16, [-1, -.99, -.9, -.4, .4, .9, .99, .999, .99999, 1]); CH = {'D': (0, MD, 4/3*(C.hA/2/C.fpi)**2), '+': (1, M, 2*(C.gA/2/C.fpi)**2), '0': (2, M, (C.gA/2/C.fpi)**2)}; ONE = (1., 1., 1.)
nu0 = lambda ch, Q2: ((CH[ch][1] + mpi)**2 - M*M + Q2)/2/M
def sigma(ch, nu, Q2, F=ONE):
    """sigma_T, sigma_L in MeV^-2 with the flux nu, and |q.W.q/W.g| before J is projected"""
    i, MB, c = CH[ch]; e = lambda a: np.asarray(a)[..., None]; s = M*M + 2*M*nu - Q2; rs = np.sqrt(s); q0, w0 = (s - M*M - Q2)/2/rs, (s - MB*MB + mpi**2)/2/rs; qi, kf = np.sqrt(q0*q0 + Q2), np.sqrt(np.maximum(w0*w0 - mpi**2, 0)); t = -Q2 + mpi**2 - 2*(e(q0*w0) - e(qi*kf)*Z); u = M*M + MB*MB + mpi**2 - Q2 - e(s) - t
    g = dict(M=M, MB=MB, m2=mpi**2, s=e(s), t=t, u=u, Q2=Q2, it=1/(t - mpi**2), iu=1/(u - M*M), is_=1/e(s - M*M), F1=F[0], Fp=F[1], Fc=F[2]); w = {k: c*2*P*al*eval(W[f'W{i}{k}'], g) for k in CON}; pq = e(M*nu); gauge = abs(w['qq']).max()/abs(w['gg']).max()
    if Q2 > 0: w['gg'] = w['gg'] + w['qq']/Q2; w['pp'] = w['pp'] + 2*pq/Q2*w['pq'] + (pq/Q2)**2*w['qq']
    WL = e(Q2/(nu*nu + Q2))*w['pp']/M**2; ps = kf/(4*P*rs)/(8*M*nu); return ps*((WL - w['gg'])/2*WZ).sum(-1), ps*(WL*WZ).sum(-1), gauge
def grid(ch, Q2, n=12, top=None):
    n0 = nu0(ch, Q2); e = [1e-4, 1e-2, .1, .3, 1, 3, 10, 100]; x = math.sqrt(max(top/n0 - 1, 1e-12)) if top else 1e6; y, w = gl(n, np.log([z for z in e if z < x] + ([x] if top else [1e3, 1e4, 1e6]))); y = np.exp(y); return n0*(1 + y*y), 2*n0*y*y*w
def printed(ch, nu, Q2):
    """sigma_T of 1312.1219, App. B, in units of the proton mass"""
    at, n, Q2 = np.arctanh, nu/M, Q2/M/M; s, mu2 = 1 + 2*n - Q2, (mpi/M)**2; bb = (s - 1 - Q2)*(s - 1 + mu2)/4/s/s; lg, lp = np.sqrt((s - 1 - Q2)**2 + 4*s*Q2)/2/s, np.sqrt((s - 1 + mu2)**2 - 4*s*mu2)/2/s; c = al*C.gA**2*lp/(C.fpi/M)**2/(s - 1 + Q2)/M**2; X, Y = 1 + s*(2*bb - 1), Q2 + 2*s*bb
    if ch == '+': return c/(4*s*s*lg**3)*(2*s*lg/(s - 1)**2*(2*mu2*((s - 1)**2 - Q2*s*lg**2) + (1 - s)*(Q2**2 + 2*Q2*s*bb + 2*s*(1 - s + 2*s*bb)*lg**2)) + (2*mu2*(1 - s)*Y + Q2*(Y*Y - 4*s*s*lp**2*lg**2))/(s - 1)/lp*at(2*s*lp*lg/Y))
    return c/2/(s - 1)**2*(((1 - s)*(Q2*(s - 1 - 2*s*bb) - 2*s*(s - 1 + 2*s*bb)*lg**2)*(X*X - 4*s*s*lp**2*lg**2) + 2*mu2*(-(s - 1)**2*X*X + 2*s*(Q2*(1 + 2*s*(bb - 1) + s*s*(1 + 2*bb*(bb - 1))) + 2*(s - 1)**2*s*lp**2)*lg**2 - 4*Q2*s**3*lp**2*lg**4))/(8*s**3*lp**2*lg**4 - 2*s*X*X*lg**2)
                              + (1 - s)/(4*s*s*lp*lg**3)*(2*s*((s - 1)**2 + 2*Q2*(mu2 + s*lp**2))*lg**2 - ((2*mu2 + Q2)*(1 - s) + 2*Q2*s*bb)*X)*at(2*s*lp*lg/X))
def printed_L(ch, nu, Q2, literal=False):
    """sigma_L of 1312.1219, App. B, transcribed. In the source of the arXiv version one factor of pi+ n reads beta_gamma (Q^2 + 2 s beta_gamma beta_pi) + 2 s (alpha_pi - 1) lambda_pi^2; it must be lambda_gamma^2 (literal: as printed)"""
    n,Q2=nu/M,Q2/M/M; Q4,Q6,Q8=Q2**2,Q2**3,Q2**4; s=1+2*n-Q2; mu2=(mpi/M)**2; ap=(s+1-mu2)/2/s; bg=(s-1-Q2)/2/s; bp=(s-1+mu2)/2/s; lg=np.sqrt((s-1-Q2)**2+4*s*Q2)/2/s; lp=np.sqrt((s-1+mu2)**2-4*s*mu2)/2/s; b=bg*bp; c=al*C.gA**2*lp/(C.fpi/M)**2/Q2/(s-1+Q2)/(s-1)**2/lg**3/M**2
    if ch=='+':
        Y=Q2+2*s*b; D=Y*Y-4*s*s*lp**2*lg**2
        r1=-Q2*(1-s)*(bg**2*Y+(1+s*(-1+2*bg*(-1+2*ap+bp)))*lg**2)*D
        r2=mu2*(-2*(s-1)**2*bg**2*Y*Y+(Q8+4*Q6*s*b-4*Q2*(1-s)*s*bg*((1-s)*(-1+ap)+4*s*b)+4*Q4*s*bg*(s-1+s*bg*bp**2)+4*s*s*(s-1)*bg**2*(2*bp*((1-s)*(-1+ap)+2*s*b)+(s-1)*lp**2))*lg**2-4*s*s*((1+s*s)*(ap-1)**2+Y*Y+(Q4+4*s*s*bg)*lp**2-2*s*((ap-1)**2+2*bg*lp**2))*lg**4+16*s**4*lp**2*lg**6)
        f1=bg*Y+2*s*(ap-1)*(lp if literal else lg)**2; f2=bg*(Q4+2*mu2*(1-s)+2*Q2*s*b)+2*s*(2*mu2+Q2*ap)*lg**2
        return c/2*(2*lg*(r1+r2)/D+(1-s)/s/lp*f1*f2*np.arctanh(2*s*lp*lg/Y))
    X=1+s*(-1+2*b); D=X*X-4*s*s*lp**2*lg**2
    r1=4*mu2*lg*(-(1-s)**2*bg**2*X*X+(-2*s*(1+ap)*bg+(Q4+2*s*s*bg*(3+3*ap-4*b-2*ap*b+bg*lp**2))+s*s*(Q4*(1+2*b*(-1+b))+2*s*s*bg*(ap-2*ap*b+(1-2*b)**2+bg*lp**2))-2*s*(Q4*(1-b)+s*s*bg*(3+ap*(3-4*b)+2*bg*(2*bp*(b-2)+lp**2))))*lg**2-2*s*s*((1+ap**2)+Q4*lp**2-2*s*(1+ap**2-2*b+2*bg*lp**2)+s*s*(ap**2+(1-2*b)**2+4*bg*lp**2))*lg**4+8*s**4*lp**2*lg**6)
    r2=-2*Q2*(1-s)*lg*(s*bg**2*(-1+2*b)+s*(1+2*bg*(-2+2*ap+bp))*lg**2+bg**2-lg**2)*(1+s*(-1+2*b-2*lp*lg))*(1+s*(-1+2*b+2*lp*lg))
    g=2*mu2*(-Q4*lg**2+((1-s)*bg+2*s*lg**2)*(bg+s*bg*(-1+2*b)+2*s*ap*lg**2))+Q2*((bg-lg)+s*(bg*(-1+2*b)+lg+2*(ap-1)*lg**2))*((bg+lg)+s*(bg*(-1+2*b)+lg*(-1+2*(ap-1)*lg)))
    return c/4*((r1+r2)/D+(1-s)/s/lp*g*np.arctanh(2*s*lp*lg/X))
def moments(ch):
    """alpha + beta (pi N only), M1(4), alpha_L at Q^2 = 0 and their slopes, 10^-4 fm^n"""
    def m(Q2): nu, w = grid(ch, Q2, 16, 1e6); T, L, _ = sigma(ch, nu, Q2); return np.array([(T/nu**2*w).sum()*fm**3, (T/nu**4*w).sum()*fm**5, ((L/nu**2*w).sum() + (L[-1]/1e6 if ch == 'D' else 0))/Q2*fm**5])/2/P**2*1e4
    x = np.array([2e3, 4e3, 7e3, 1.1e4]); c = np.polyfit(x, np.array([m(a) for a in x]), 3)[::-1]; return c[0], c[1]*fm**2
def amps(ch, Q, c2, F, top=None):
    """T1(nu) - T1(0) and T2 at nu^2 = -Q^2 c2"""
    nu, w = grid(ch, Q*Q, top=top); T, L, _ = sigma(ch, nu, Q*Q, F); d = nu**2 + Q*Q*c2[:, None]; return -2*Q*Q*c2/P*(w*T/d).sum(1), 2/P*(w*nu**2*Q*Q/(nu**2 + Q*Q)*(T + L)/d).sum(1)
def point(a):
    ch, F, top, Q = a; T1, T2 = amps(ch, Q, C.c_**2, FF[F](Q), top and (top**2 - M*M + Q*Q)/2/M); k = C.ker(Q); return (k*(1 + 2*C.c_**2)*T1).sum(), -(k*(1 - C.c_**2)*T2).sum()
FPI = lambda Q: 1/(1 + Q*Q/C.Lpi2)
def F1P(Q): t = Q*Q/4/M/M; return (1 + mup*t)/(1 + t)/(1 + Q*Q/C.L2)**2                                                      # dipole Sachs form factors
FF = {'point': lambda Q: ONE, 'pion': lambda Q: (FPI(Q),)*3, 'proton': lambda Q: (F1P(Q),)*3, 'vertices, contact axial': lambda Q: (F1P(Q), FPI(Q), 1/(1 + Q*Q/MA**2)**2), 'vertices, contact pion': lambda Q: (F1P(Q), FPI(Q), FPI(Q)), 'vertices, contact proton': lambda Q: (F1P(Q), FPI(Q), F1P(Q))}
QL = np.array([60., 100., 140., 180., 300., 600., 1000.]); CL = np.array([.03, .2, .4, .6, .8])
def loop(Q): return LD.T(Q, Q*np.sqrt(CL))
if __name__ == '__main__':
    J = json.load(open(ROOT + '/results/muH_polarizability_chpt.json')); LD = C.Loop('D'); x = np.array([1.05, 1.5, 3, 10, 30]); QS = (0., 300., 1000.)
    # ---- 1. cross sections
    record('current_conservation', max(r := [sigma(c, nu0(c, q*q)*x, q*q)[2] for c in 'D+0' for q in QS]) < 1e-5, largest=float(max(r)))
    record('sigma_T_1312_1219', max(r := [abs(sigma(c, nu0(c, q*q)*x, q*q)[0]/printed(c, nu0(c, q*q)*x, q*q) - 1).max() for c in '+0' for q in QS]) < 1e-6, largest_deviation=float(max(r)))
    L = lambda c, q, lit=False: abs(printed_L(c, nu0(c, q*q)*x, q*q, lit)/sigma(c, nu0(c, q*q)*x, q*q)[1] - 1)
    record('sigma_L_1312_1219', max(r := [L(c, q).max() for c in '+0' for q in QS[1:]]) < 1e-5 and min(L('+', q, True).max() for q in QS[1:]) > .1, largest_deviation=float(max(r)), note='pi+ n: lambda_pi^2 -> lambda_gamma^2 in one factor; as printed the formula does not agree')
    a, b, d = moments('+'), moments('0'), moments('D'); v = [*(a[0] + b[0]), *(a[1] + b[1])]; ref = [5.097597, 2.952376, 2.215599, -.735878, -1.155842, -1.618204]
    record('pi_N_moments_2005_09518', max(abs(np.array(v)/ref - 1)) < 5e-3, alpha_plus_beta_M14_alphaL_and_slopes=[round(float(z), 4) for z in v], published=ref)
    record('pi_Delta_M14_2005_09518', abs(d[0][1]/.1251616 - 1) < 5e-3 and abs(d[1][1]/-.0194382 - 1) < 2e-2, M14=float(d[0][1]), slope=float(d[1][1]), published=[.1251616, -.0194382])
    # ---- 2. and 3. energies
    TASKS = [(c, f, None) for c in '+0' for f in FF if 'contact' not in f] + [(c, f, 5000.) for c in '+0' for f in FF if c == '+' or 'contact' not in f] + [('D', f, t) for t in (2000., 3000., 5000.) for f in FF]
    with get_context('fork').Pool(8) as p: lp = p.map_async(loop, QL, chunksize=1); e = np.array(p.map(point, [(*t, Q) for t in TASKS for Q in np.r_[C.ql, C.Q]], chunksize=16)).reshape(len(TASKS), -1, 2); lp = np.array(lp.get())
    E = {t: (z*np.r_[C.wl*C.ql, C.WQ][:, None]).sum(0) for t, z in zip(TASKS, e)}; S = lambda c, f, t=None: float(E[c, f, t].sum()); piN = lambda f, g: S('+', f, 5000.) + S('0', g, 5000.)
    got = E['+', 'point', None] + E['0', 'point', None]; ref = np.array(J['piN']['parts_no_form_factor'][1:]); record('pi_N_loops_from_cross_sections', max(abs(got/ref - 1)) < 1e-3, dispersive=[float(z) for z in got], loops=[float(z) for z in ref])
    dev, c, a = [], [], []
    for Q, (T1, T2) in zip(QL, lp):                                                                                         # nu^2 = -Q^2 c^2
        D1, D2 = amps('D', Q, CL, ONE, 1e7); X, Y = (T1 - D1)/Q**2, (T2 - D2)/Q**2; z = np.polyfit(CL, X, 1); dev.append(max(abs(np.polyval(z, CL) - X).max()/abs(T1/Q**2 - np.polyval(np.polyfit(CL, T1/Q**2, 1), CL)).max(), abs(Y - Y.mean()).max()/abs(T2/Q**2 - (T2/Q**2).mean()).max())); c.append(Y.mean()/C.unit); a.append(-z[0]/C.unit)
    record('pi_Delta_loops_from_cross_sections', max(dev) < 5e-3, meaning='T1 up to b(Q^2) + a(Q^2) nu^2 and T2 up to c(Q^2) Q^2', largest_deviation=float(max(dev)))
    # a and c: notes/piDelta_pion_loop.tex
    A = float(al*C.hA**2*M/(144*P**2*C.fpi**2*MD**2)*fm**3*1e4); u = np.array([1e6, 3e6]); h = sigma('D', u, 0.)[0]/u/2/P**2*fm**3*1e4; h = float((3*h[1] - h[0])/2); record('pi_Delta_high_energy_cross_section', abs(h/A - 1) < 1e-4, meaning='lim sigma_T/(2 pi^2 nu) = A = alpha hA^2 M/(144 pi^2 f_pi^2 MD^2), 10^-4 fm^3', numerical=h, A=A)
    x, w = gl(40, [0, .01, .1, .5, .9, .99, 1]); I = lambda g: (g*np.log(1 + x*(1 - x)*(QL*QL)[:, None]/mpi**2)*w).sum(1); k = np.r_[np.array(c) - A*I((1 - 2*x)**2), np.array(a) - 2*A*I(x*(1 - x))]
    record('pi_Delta_pion_loop_without_cut', np.ptp(k) < 1e-3*A, meaning='c = A int (1-2x)^2 L, a = 2 A int x(1-x) L up to one common constant, L = ln[1 + x(1-x)Q^2/m_pi^2]', constant=float(k.mean()), spread=float(np.ptp(k)), Q_MeV=QL.tolist(), c=[float(z) for z in c], a=[float(z) for z in a])
    z = float(d[0][2] - A*fm**2/30/mpi**2); record('pi_Delta_alpha_L_2005_09518', abs(z/.0592594 - 1) < 1e-2, sum_rule=float(d[0][2]), with_the_remainder=z, published=.0592594)
    tab = {'pi N': {f: S('+', f) + S('0', f) for f in FF if 'contact' not in f}, 'pi N, W < 5 GeV': dict(point=piN('point', 'point'), pion=piN('pion', 'pion'), **{f: piN(f, 'proton') for f in FF if 'contact' in f}, proton=piN('proton', 'proton'))} | {f'pi Delta, W < {t/1e3:.0f} GeV': {f: S('D', f, t) for f in FF} for t in (2000., 3000., 5000.)}
    for k, z in tab.items(): print(f'  {k:22s}', ' '.join(f'{f}: {u:.3f};' for f, u in z.items()))
    r = {k: [z[f]/z['pion'] - 1 for f in FF if 'contact' in f] for k, z in tab.items() if 'W <' in k}; record('squared_pion_form_factor_on_the_whole_amplitude', max(abs(u) for z in r.values() for u in z) < .03, relative_change_with_vertex_form_factors={k: [round(u, 4) for u in z] for k, z in r.items()})
    json.dump(dict(all_passed=OK[0], checks=RES, inelastic_energy_microeV=tab), open(ROOT + '/results/check_polarizability_dispersive.json', 'w'), indent=1); print('ALL PASS' if OK[0] else 'FAILURES'); sys.exit(0 if OK[0] else 1)
