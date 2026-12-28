#!/usr/bin/env python3
"""Gauge invariance of the pi Delta loops of calc/muH_polarizability_chpt.py. That script contracts the amplitude with g and with v v (v = p/M) and assumes q_mu T^{mu nu} = 0; here it is tested.
1. Electromagnetic: all graphs with the photon indices contracted with A (absorbed) and B (emitted), A, B = q or v. The spin-averaged forward amplitude has the tensors g, vv, qq, vq + qv, so that q q and q v are the complete test. In d dimensions, at finite eps, real and imaginary nu.
   Signs from the Lagrangian: D = d + ieA on the pion field, also in the pi N Delta coupling (d_mu Delta_nu) gamma^{mu nu lambda} D_lambda pi. Delta0 is neutral.
2. The same graphs with A = B = v against the production code. 3. Broken versions must fail.
4. Spin-3/2: the Delta line used is gamma^{mu nu lambda} P_mu S_{nu rho}(P) gamma^{alpha rho sigma} P_alpha with the full Rarita-Schwinger propagator in d dimensions, and it is transverse to P and to gamma."""
import json, os, re, subprocess, sys, tempfile
from multiprocessing import get_context
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); sys.path.insert(0, ROOT + '/calc'); import muH_polarizability_chpt as C
RES, OK = {}, [True]
def record(name, passed, **info):
    RES[name] = dict(passed=bool(passed), **{k: str(z) for k, z in info.items()}); OK[0] &= bool(passed); print('PASS' if passed else 'FAIL', name, info, flush=True)
def graphs(kind):
    """class_A_B_n; loop: both photons on the loop, in: A on the incoming proton, out: B on the outgoing proton"""
    pr, pq = '(g_(1,p)+M*gi_(1))', '(g_(1,p)+g_(1,q)+M*gi_(1))'; o, piq, ln = ((0, 0), 'pi'), ((0, -1), 'pi'), ((1, 0), 'L'); d4, d3, da, db, dc = [(o, 2), (piq, 1), (ln, 1)], [(o, 1), (piq, 1), (ln, 1)], [(o, 2), (ln, 1)], [(o, 1), (ln, 1)], [(piq, 1), (ln, 1)]
    X, j, E = lambda l, r: C.pair(kind, l, r), lambda A: f'(2*k.{A}+q.{A})', {}
    for A in 'qv':
        for B in 'qv':
            g = {'pion': (f"{pr}*{j(A)}*{j(B)}*{X('k', 'k')}", d4), 'contactA': (f"{pr}*(-1)*{j(B)}*{X('k', A)}", d3), 'contactB': (f"{pr}*(-1)*{j(A)}*{X(B, 'k')}", d3), 'contactAB': (f'{pr}*{X(B, A)}', dc), 'seagull': (f"{pr}*(-1)*{A}.{B}*{X('k', 'k')}", da),
                 'in1': (f"{pr}*{j(B)}*{X('k', 'Kq')}*{pq}*g_(1,{A})", d3), 'in2': (f"{pr}*(-1)*{X('k', B)}*{pq}*g_(1,{A})", db), 'in3': (f"{pr}*(-1)*{X(B, 'Kq')}*{pq}*g_(1,{A})", dc),
                 'out1': (f"{pr}*g_(1,{B})*{pq}*{j(A)}*{X('Kq', 'k')}", d3), 'out2': (f"{pr}*(-1)*g_(1,{B})*{pq}*{X(A, 'k')}", db), 'out3': (f"{pr}*(-1)*g_(1,{B})*{pq}*{X('Kq', A)}", dc)}
            E |= {f'{n}_{A}{B}': z for n, z in g.items()}
    return E | {'SA': (f"g_(1,p)*{X('k', 'k')}", db), 'SB': (X('k', 'k'), db)}
class Open(C.Loop):
    def __init__(s, kind): s.kind, s.g = kind, graphs(kind); s.code = C.form({k.replace('_', ''): z for k, z in s.g.items()}); s.code = {k: s.code[k.replace('_', '')] for k in s.g}; s.ms = {'pi': (C.mpi/1e3)**2, 'L': ((C.MD if kind == 'D' else C.M)/1e3)**2}
    def parts(s, A, B, q, nu, eps, mass=True, only_se=False):
        """eps * contraction, by class, for the graph with q absorbed first; nu may be complex"""
        m = C.M/1e3; one = np.ones(1); qq, pq = -q*q*one, m*nu*one; D = qq + 2*pq; W = lambda n: s.val(f'{n}_{A}{B}', m*m*one, pq, qq, eps)/(4*m); AB = lambda pp: (s.val('SA', pp, 0*pp, 0*pp, eps)/(4*pp), s.val('SB', pp, 0*pp, 0*pp, eps)/4)
        A0, B0 = AB(np.array([m*m])); a, b = AB(m*m + D); b = b - (m*A0 + B0 if mass else 0); p2 = m*m + D; a, b = a*(p2 + m*m) + 2*m*b, 2*m*a*p2 + b*(p2 + m*m)
        dp = {'q': pq, 'v': m*one}; dq = {'q': qq, 'v': pq/m}; ab = {'qq': qq, 'vv': one, 'qv': pq/m, 'vq': pq/m}[A + B]; se = (a*(dp[B]*(dp[A] + dq[A]) + dp[A]*(dp[B] + dq[B]) - (m*m + pq)*ab) + b*m*ab)/m/D**2
        if only_se: return se
        return dict(loop=sum(W(n) for n in ('pion', 'contactA', 'contactB', 'contactAB', 'seagull')), pion=W('pion') + W('seagull'), vertex=sum(W(n + i) for n in ('in', 'out') for i in '123')/D, self_energy=se)
    def classes(s, A, B, q, nu, eps):
        """direct plus crossed graph for each class; crossed: q -> -q, A <-> B, and a contraction with q changes sign"""
        x, y, sg = s.parts(A, B, q, nu, eps), s.parts(B, A, q, -nu, eps), (-1)**(A + B).count('q'); z = {k: (x[k] + sg*y[k])[0] for k in x}; z['no_mass_counterterm'] = (s.parts(A, B, q, nu, eps, False, True) + sg*s.parts(B, A, q, -nu, eps, False, True))[0]; return z
D = Open('D'); PTS = [(q, nu, e) for q in (.05, .3, 1.) for nu in (.8j*q, .3j*q, .1) for e in (.3, -.35, .02)]
def job(a): return D.classes(*a)
if __name__ == '__main__':
    # ---- 1. contraction with q
    keys = [(A, B, *z) for z in PTS for A, B in ('qq', 'qv', 'vq')]
    with get_context('fork').Pool(8) as pool: Z = pool.map(job, keys, chunksize=1)
    def residual(w): return max(abs(sum(c*z[k] for k, c in w.items()))/sum(abs(c*z[k]) for k, c in w.items()) for z in Z)
    good = dict(loop=1, vertex=1, self_energy=1); r = residual(good); record('photon_momentum_contraction', r < 1e-5, largest_sum_over_sum_of_absolute_values_of_the_classes=float(f'{r:.1e}'), median=float(f"{np.median([abs(z['loop'] + z['vertex'] + z['self_energy'])/(abs(z['loop']) + abs(z['vertex']) + abs(z['self_energy'])) for z in Z]):.1e}"), contractions=len(keys), Q_MeV='50, 300, 1000', nu='0.8iQ, 0.3iQ, 100 MeV', eps='0.3, -0.35, 0.02')
    z = Z[keys.index(('q', 'v', .3, .3j*.8, .02))]; print('  example, Q = 300 MeV, nu = 240i MeV, eps = 0.02, q_mu v_nu:', {k: complex(f'{z[k]:.8g}') for k in good}, ' sum', f"{abs(sum(z[k] for k in good)):.1e}")
    # ---- 2. v v against the production code: T_vv = -r(-T1 + r T2) up to the Born part and Z, both removed here as in the production code
    P = C.Loop('D'); d = 0
    for q, n in ((.05, .03), (.3, .24), (1., .3)):
        for e in (.02, -.04): W = lambda nm: sum(P.val(k, *(np.array([z], complex) for z in ((C.M/1e3)**2, 1j*C.M/1e3*n, -q*q)), e) for k in P.g if k.startswith(nm))[0]/(4*C.M/1e3); x = D.parts('v', 'v', q, 1j*n, e); Dn = -q*q + 2j*C.M/1e3*n; d = max(d, abs(x['loop'][0]/W('P2') - 1), abs(x['vertex'][0]/(2*W('P1')/Dn) - 1))
    record('same_graphs_as_production', d < 1e-10, largest_relative_difference=float(d))
    # ---- 3. broken versions
    b = {'true isospin factors of the reducible graphs, no photon on the Delta': dict(loop=1, vertex=-.5, self_energy=1.5), 'no contact terms on the loop': dict(pion=1, vertex=1, self_energy=1), 'no mass counterterm': dict(loop=1, vertex=1, no_mass_counterterm=1)}
    b = {k: residual(w) for k, w in b.items()}; record('broken_versions_fail', min(b.values()) > .05, **{k: float(f'{z:.1e}') for k, z in b.items()})
    # ---- 4. the Delta line: traces with 1, a, ab, abc (all slashed) of the difference; zero for arbitrary a, b, c is the matrix identity
    g3 = lambda x, y, z: f'(g_(1,{x})*g_(1,{y})*g_(1,{z})-g_(1,{z})*g_(1,{y})*g_(1,{x}))/2'
    rs = '(g_(1,P)+ML*gi_(1))*(-d_(nu,ro)*gi_(1)+i1*g_(1,nu)*g_(1,ro)+i1*im*(g_(1,nu)*P(ro)-g_(1,ro)*P(nu))+(d-2)*i1*im^2*P(nu)*P(ro)*gi_(1))'
    G = ['gi_(1)', 'g_(1,a)', 'g_(1,a)*g_(1,b)', 'g_(1,a)*g_(1,b)*g_(1,c)']; X = {'equals_vertex_propagator_vertex': f"({g3('P', 'nu', 'l')})*{rs}*({g3('P', 'ro', 'r')})-SG*({C.pair('D', 'l', 'r')})", 'transverse_to_P_left': C.pair('D', 'P', 'r'), 'transverse_to_P_right': C.pair('D', 'l', 'P'), 'gamma_traceless_left': f"g_(1,mu)*{C.pair('D', 'mu', 'r')}", 'gamma_traceless_right': f"{C.pair('D', 'l', 'mu')}*g_(1,mu)"}
    # without the (d-4) term of the projector the P-transversality must fail
    X['control'] = X['transverse_to_P_left'].replace('-(d-4)*i1*', '-0*i1*'); assert X['control'] != X['transverse_to_P_left']
    src = '#-\nOff statistics;\nSymbols d,ML,i1,im,SG;\nDimension d;\nIndices mu,nu,ro;\nVectors P,l,r,a,b,c;\n' + ''.join(f'Local X{i}n{j}=({e})*{g};\n' for i, e in enumerate(X.values()) for j, g in enumerate(G)) + 'tracen,1;\ncontract;\nrepeat;\nid d*i1=1+i1;\nid im*ML=1;\nendrepeat;\n.sort\nFormat nospaces;\n' + ''.join(f'#write <o.txt> "X{i}n{j} %E",X{i}n{j}\n' for i in range(len(X)) for j in range(len(G))) + '.end\n'
    with tempfile.TemporaryDirectory() as t: open(t + '/s.frm', 'w').write(src); q = subprocess.run(['form', 's.frm'], cwd=t, capture_output=True, text=True); assert q.returncode == 0 and 'rror' not in q.stdout, q.stdout[-2000:]; o = ''.join(open(t + '/o.txt').read().split()).replace('^', '**'); print('  size of the FORM output', len(o))
    out = {(int(i), int(j)): e for i, j, e in re.findall(r'X(\d)n(\d)(.*?)(?=X\dn|$)', o)}; zero = {}
    rng = np.random.default_rng(1); val = [{'d': 3.7, 'ML': 1.3, 'i1': 1/2.7, 'im': 1/1.3, 'SG': sg} for sg in (1, -1)]
    def number(e, v): f = dict(zip(sorted(set(re.findall(r'[Plrabc]\.[Plrabc]', e))), rng.uniform(.5, 2, 40))); n = re.sub(r'[Plrabc]\.[Plrabc]', lambda m: repr(float(f[m[0]])), e); return abs(eval(n, dict(v)))
    for i, k in enumerate(X): zero[k] = [all(out[i, j] == '0' or number(out[i, j], v) < 1e-9 for j in range(4)) for v in val]
    record('spin_3_2_line', any(zero['equals_vertex_propagator_vertex']) and all(all(zero[k]) for k in X if k.startswith(('trans', 'gamma'))) and not any(zero['control']), **zero)
    json.dump(dict(all_passed=OK[0], checks=RES), open(ROOT + '/results/check_piDelta_gauge_invariance.json', 'w'), indent=1); print('ALL PASS' if OK[0] else 'FAILURES'); sys.exit(0 if OK[0] else 1)
