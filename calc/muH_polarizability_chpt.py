#!/usr/bin/env python3
"""Polarizability part of the forward two-photon exchange in the 2S level of muonic hydrogen, in baryon chiral perturbation theory at O(p^4/Delta).
Recalculation and extension of J. M. Alarcon, V. Lensky, V. Pascalutsa, Eur. Phys. J. C 74 (2014) 2852 (1312.1219), who include the pi N loops only.
1. Non-Born forward amplitudes T1, T2(nu, Q^2) of the pi N and pi Delta loops: Dirac traces in d dimensions (FORM), Feynman parameters, MS-bar at the scale M, on-shell wave function and mass; the Born part has the one-loop F1, F2.
   Graphs and couplings as in the ComptonBChPT project: in the pi Delta loops the photons couple to the pion and to the pi N Delta vertex, all graphs with the weight of pi+ Delta0, so that the sum is gauge invariant.
2. Delta exchange with g_M, g_E and a dipole form factor (amplitudes of 2005.09518, App. B). Two counterterms, constant in Q^2, fix the static alpha_E1, beta_M1 to the BChPT fit of the Compton data.
3. E(2S) = al m phi^2/(2 pi^3) int d^4Q [(Q^2 - 2 nu^2) T1 - (Q^2 + nu^2) T2]/(Q^4 (Q^4 - 4 m^2 nu^2)), nu = i Q c: energy dependence kept.
4. Final value: the renormalized four-dimensional Compton amplitude (MS-bar at M in the pi Delta loops, alpha_E1 and beta_M1 fixed, as in ComptonBChPT) with the pion form factor squared in the integral over Q, which then converges: no subtraction, no scale.
   Uncertainty from high Q: the full difference from a sharp cutoff at m_rho without form factor.
   For comparison, without form factor: the integral over Q in d dimensions, MS-bar at mu, the divergence absorbed by the lepton-nucleon contact term with its finite part set to zero; other schemes with the loops at finite eps.
Independent test of the pi N part, dispersive, and of the heavy-baryon limit: checks/check_polarizability_chpt.py."""
import json, math, os, re, subprocess, sys, tempfile
from multiprocessing import get_context
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); RES, OK = {}, [True]
def record(name, passed, **info):
    RES[name] = dict(passed=bool(passed), **{k: str(z) for k, z in info.items()}); OK[0] &= bool(passed); print('PASS' if passed else 'FAIL', name, info, flush=True)
raw = {k: z for k, z in json.load(open(ROOT + '/calc/inputs.json')).items() if isinstance(z, dict)}; inp = {k: float(z['value']) for k, z in raw.items() if z.get('value') is not None}
al, m, M, P = 1/inp['alpha_inv'], inp['m_mu_MeV'], inp['m_p_MeV'], math.pi; hbarc = inp['h_Js']/(2*P)*inp['c_m_s']/inp['e_C']*1e9; mr = m*M/(m + M); phi2 = (al*mr)**3/(8*P); mrho = inp['m_rho_MeV']
gA, fpi, mpi, hA, MD, gM, gE, gC = (inp['chpt_' + k] for k in ('g_A', 'f_pi_MeV', 'm_pi_MeV', 'h_A', 'M_Delta_MeV', 'g_M', 'g_E', 'g_C')); L2, Lpi2 = inp['dipole_Lambda2_GeV2']*1e6, inp['pion_FF_Lambda2_GeV2']*1e6
def gl(n, e):
    x, w = np.polynomial.legendre.leggauss(n); e = np.asarray(e, float); a, b = e[:-1, None], e[1:, None]; return ((b - a)/2*x + (a + b)/2).ravel(), ((b - a)/2*w).ravel()

# ---- 1. loops. v = p/M, k: pion momentum, P = p - k: baryon, Kq = k + q, w = 2k + q; ML: baryon mass in the loop; im1, im2 = 1/M, 1/M^2; i1 = 1/(d-1)
dot = lambda x, y: 'd_(mu,mu)' if x == y == 'mu' else f"{y if x == 'mu' else x}(mu)" if 'mu' in (x, y) else f'{x}.{y}'
def pair(kind, l, r):
    """baryon line between pion vertices with the pion indices contracted with l and r"""
    if kind == 'N': return f"g_(1,{l})*(g_(1,P)-ML*gi_(1))*g_(1,{r})"
    return f"(-1)*(g_(1,P)+ML*gi_(1))*(P.P*{dot(l, r)}*gi_(1)-P.P*i1*g_(1,{l})*g_(1,{r})-i1*(g_(1,P)*g_(1,{l})*{dot('P', r)}+{dot('P', l)}*g_(1,{r})*g_(1,P))-(d-4)*i1*{dot('P', l)}*{dot('P', r)}*gi_(1))"
def graphs(kind):
    """name: (trace, propagators ((a, b): momentum k - a p - b q, mass, power)); 2: two photons on the loop, 1: one photon outside; P: contracted with v v, G: with g; V: on-shell vertex; S: self-energy"""
    pr, pq = '(g_(1,p)+M*gi_(1))', '(g_(1,p)+g_(1,q)+M*gi_(1))'; o, piq = ((0, 0), 'pi'), ((0, -1), 'pi')
    if kind == '0':
        K, S, Sq, V = 'g_(1,k)', '(g_(1,P)-ML*gi_(1))', '(g_(1,P)+g_(1,q)-ML*gi_(1))', 'g_(1,v)'; ln, lq = ((1, 0), 'L'), ((1, 1), 'L'); d3 = [(o, 1), (ln, 1), (lq, 1)]
        return {'P2': (f'{pr}*{K}*{S}*{V}*{Sq}*{V}*{S}*{K}', [(o, 1), (ln, 2), (lq, 1)]), 'G2': (f'{pr}*{K}*{S}*g_(1,mu)*{Sq}*g_(1,mu)*{S}*{K}', [(o, 1), (ln, 2), (lq, 1)]), 'P1': (f'{pr}*{V}*{pq}*{K}*{Sq}*{V}*{S}*{K}', d3),
                'V': (f'{pr}*{pq}*{K}*{Sq}*{V}*{S}*{K}', d3), 'G1': (f'{pr}*g_(1,mu)*{pq}*{K}*{Sq}*g_(1,mu)*{S}*{K}', d3), 'SA': (f'g_(1,p)*{K}*{S}*{K}', [(o, 1), (ln, 1)]), 'SB': (f'{K}*{S}*{K}', [(o, 1), (ln, 1)])}
    X = lambda l, r: pair(kind, l, r); ln = ((1, 0), 'L'); d4, d3, da, db, dc = [(o, 2), (piq, 1), (ln, 1)], [(o, 1), (piq, 1), (ln, 1)], [(o, 2), (ln, 1)], [(o, 1), (ln, 1)], [(piq, 1), (ln, 1)]
    E = {'P2a': (f"{pr}*(2*k.p+q.p)^2*im2*{X('k', 'k')}", d4), 'P2b': (f"{pr}*(-1)*(2*k.p+q.p)*im1*({X('k', 'v')}+{X('v', 'k')})", d3), 'P2c': (f"{pr}*{X('v', 'v')}", dc), 'P2d': (f"{pr}*(-1)*{X('k', 'k')}", da),
         'G2a': (f"{pr}*(4*k.k+4*k.q+q.q)*{X('k', 'k')}", d4), 'G2b': (f"{pr}*(-1)*({X('k', 'w')}+{X('w', 'k')})", d3), 'G2c': (f"{pr}*{X('mu', 'mu')}", dc), 'G2d': (f"{pr}*(-1)*d*{X('k', 'k')}", da), 'SA': (f"g_(1,p)*{X('k', 'k')}", db), 'SB': (X('k', 'k'), db)}
    for n, pre in (('P1', f'{pr}*g_(1,v)*{pq}'), ('V', f'{pr}*{pq}')): E |= {n + 'a': (f"{pre}*(2*k.p+q.p)*im1*{X('Kq', 'k')}", d3), n + 'b': (f"{pre}*(-1)*{X('v', 'k')}", db), n + 'c': (f"{pre}*(-1)*{X('Kq', 'v')}", dc)}
    pre = f'{pr}*g_(1,mu)*{pq}'; return E | {'G1a': (f"{pr}*(2*g_(1,k)+g_(1,q))*{pq}*{X('Kq', 'k')}", d3), 'G1b': (f"{pre}*(-1)*{X('mu', 'k')}", db), 'G1c': (f"{pre}*(-1)*{X('Kq', 'mu')}", dc)}
def form(E):
    """traces, shift k = l + a p + b q, tensor reduction; J(j,n): the integral of (l^2)^j over the n-th tensor denominator d(d+2)..."""
    s = '#-\nOff statistics;\nSymbols d,M,ML,i1,im1,im2,a,b,pp,pq,qq,L2,n,m;\nDimension d;\nIndex mu;\nVectors k,l,p,q,v,P,Kq,w;\nTensor T;\nCFunction r,J;\n' + ''.join(f'Local {n}={e};\n' for n, (e, _) in E.items())
    s += 'id P=p-k; id Kq=k+q; id w=2*k+q;\nid v=p*im1;\n.sort\ntracen,1;\nid P=p-k; id Kq=k+q; id w=2*k+q; id v=p*im1;\n.sort\nid k=l+a*p+b*q;\nid l.l=L2;\nid p.p=pp; id p.q=pq; id q.q=qq;\n.sort\nToTensor,T,l;\nid T(?a)=T(?a)*r(nargs_(?a));\nid r(n?odd_)=0;\nid T(?a)=dd_(?a);\n'
    s += 'id p.p=pp; id p.q=pq; id q.q=qq;\n.sort\nmultiply J(0,0);\nid J(0,0)*r(n?)=J(n/2,n/2);\nrepeat id J(n?,m?)*L2=J(n+1,m);\n.sort\nFormat nospaces; Format 200;\n'
    with tempfile.TemporaryDirectory() as t:
        open(t + '/x.frm', 'w').write(s + ''.join(f'#write <{n}.txt> "%E",{n}\n' for n in E) + '.end\n'); r = subprocess.run(['form', 'x.frm'], cwd=t, capture_output=True, text=True); assert r.returncode == 0 and 'rror' not in r.stdout, r.stdout[-2000:]
        return {n: compile(re.sub(r'\s+', '', open(f'{t}/{n}.txt').read()).replace('^', '**'), n, 'eval') for n in E}
HE = .02; ST = np.array([-3, -2, -1, 1, 2, 3]); CS = np.array([-1, 9, -45, 45, -9, 1])/60                                     # six-point derivative: in eps = 2 - d/2 of eps*F(eps) at 0, the finite part; and for Z
U, WU = gl(6, [0, .003, .03, .15, .5, .85, .97, .997, 1]); V, WV = gl(6, [0, .003, .03, .2, .8, .97, .997, 1])
class Loop:
    """GeV; nu = i n with a real array n"""
    def __init__(s, kind): s.kind, s.g = kind, graphs(kind); s.code = form(s.g); s.ms = {'pi': (mpi/1e3)**2, 'L': ((MD if kind == 'D' else M)/1e3)**2}; c = {'N': 2, '0': 1}.get(kind); c = c*gA**2/(4*(fpi/1e3)**2) if c else 4/3*hA**2/(4*(fpi/1e3)**2*(MD/1e3)**2); s.c = -c/(16*P*P)*4*P*al/1e3
    def val(s, n, pp, pq, qq, eps):
        den, d = s.g[n][1], 4 - 2*eps; pp, pq, qq = (np.asarray(z, complex)[..., None, None] for z in np.broadcast_arrays(pp, pq, qq))
        if len(den) == 2: x, w = [1 - U[:, None], U[:, None]], WU[:, None]
        elif s.kind == '0': x, w = [1 - U[:, None], U[:, None]*V, U[:, None]*(1 - V)], U[:, None]*WU[:, None]*WV
        else: x, w = [(1 - U[:, None])*V, (1 - U[:, None])*(1 - V), U[:, None]], (1 - U[:, None])*WU[:, None]*WV
        N = sum(k for _, k in den); w = w*math.gamma(N)
        for z, (_, k) in zip(x, den): w = w*z**(k - 1)/math.gamma(k)
        a, b = (sum(z*r[0][i] for z, (r, _) in zip(x, den)) for i in (0, 1)); sq = lambda u, v: u*u*pp + 2*u*v*pq + v*v*qq; D = sq(a, b) - sum(z*(sq(*r[0]) - s.ms[r[1]]) for z, (r, _) in zip(x, den)); lg = np.log(D/(M/1e3)**2); mem = {}
        def J(j, n):
            if (j, n) not in mem:
                z = (-1)**(N + j)/math.gamma(N)*D**(j + 2 - N)*np.exp(-eps*lg); e = N - j - 2
                for i in range(j): z = z*(d/2 + i)
                for i in range(n): z = z/(d + 2*i)
                if e > 0: z = z*eps*math.gamma(e + eps)/math.gamma(1 + eps)
                for i in range(1, 1 - e): z = z/(eps - i)
                mem[j, n] = z
            return mem[j, n]
        return (eval(s.code[n], dict(a=a, b=b, pp=pp, pq=pq, qq=qq, M=M/1e3, ML=math.sqrt(s.ms['L']), i1=1/(d - 1), im1=1e3/M, im2=1e6/M**2, d=d, J=J))*w).sum((-1, -2))
    def eps_T(s, q, n, eps):
        """eps * (T1, T2), the overall Gamma(1 + eps) left out"""
        d, mm, one = 4 - 2*eps, M/1e3, np.ones(1); qq = -q*q*one; W = lambda nm, pq: sum(s.val(k, mm*mm*one, pq*one, qq, eps) for k in s.g if k.startswith(nm)); AB = lambda pp: (s.val('SA', pp, 0*pp, 0*pp, eps)/(4*pp), s.val('SB', pp, 0*pp, 0*pp, eps)/4)
        A0, B0 = AB(np.array([mm*mm])); h = 1e-3; A, B = AB(mm*mm + ST*h); dm = mm*A0 + B0; Z = A0 + 2*mm*(mm*(CS*A).sum() + (CS*B).sum())/h                                                      # mass shift, wave function
        aV, aG = W('V', -qq/2), W('G1', -qq/2); m11, m12, m21, m22 = 8*mm*mm - 2*qq, 2*qq - qq*qq/(2*mm*mm), 4*((2 - d)*(mm*mm - qq/2) + d*mm*mm), 2*qq*(d - 1); det = m11*m22 - m12*m21; F1, F2 = (aV*m22 - m12*aG)/det + Z, (m11*aG - m21*aV)/det
        pq = 1j*mm*n; D = qq + 2*pq; p2 = mm*mm + D; A, B = AB(p2); B = B - dm; a, b = A*(p2 + mm*mm) + 2*mm*B, 2*mm*A*p2 + B*(p2 + mm*mm); pp = mm*mm + pq; vP, pq2, vq = pp/mm, qq + pq, pq/mm; tv, tg = (2*vP*mm - pp) + mm*mm, (2 - d)*pp + d*mm*mm
        x = W('P2', pq)/(4*mm) + 2*W('P1', pq)/(4*mm)/D + (a*(2*vP*mm - pp) + b*mm)/mm/D**2 + Z*tv/mm/D - 2*(F1*tv/mm - F2*(2*vP*pq - mm*pq2 + mm*pq - (mm*vP + mm*mm)*vq)/mm/(2*mm))/D                    # v v contraction, Born part subtracted
        y = W('G2', pq)/(4*mm) + 2*W('G1', pq)/(4*mm)/D + ((2 - d)*a*pp + d*b*mm)/mm/D**2 + Z*tg/mm/D - 2*(F1*tg/mm + F2*(mm*(pq2 + pq) - mm*((2 - d)*pq2 + d*pq))/mm/(2*mm))/D                            # g contraction
        x, y, r = -2*x.real, -2*y.real, 1 - n*n/(q*q); T1 = (x/r - y)/(d - 2); return np.array([T1, (x/r + T1)/r])                                                                              # crossed graph: the complex conjugate
    def T(s, Q, n):
        """T1, T2 in 1/MeV at nu = i n"""
        return s.c*sum(z*s.eps_T(Q/1e3, n/1e3, k*HE) for z, k in zip(CS/HE, ST))
C2 = np.array([.03, .12, .25, .4, .55, .7, .82]); LQ, WQ = gl(4, np.log([20, 50, 120, 250, 450, mrho, 1300, 2500, 6000, 1.2e4, 3e4, 1e5])); Q = np.exp(LQ); WQ = WQ*Q; LOOPS = {}; IV = np.linalg.inv(np.vander(C2, len(C2), increasing=True))
def job(a): return LOOPS[a[0]].T(a[1], a[1]*np.sqrt(C2))
unit = 4*P*1e-4/hbarc**3                                                                                                  # T/(unit Q^2) in 1e-4 fm^3

# ---- 2. Delta exchange, 2005.09518, App. B
def delta(q, n2, gM, gE, gC):
    """T1(0, Q^2), T1, T2 at nu^2 = n2"""
    q2, Mp, De, s = q*q, M + MD, MD - M, MD**2; wp, nd = (s - M*M + q2)/(2*MD), (s - M*M + q2)/(2*M); k2 = nd*nd + q2; k = math.sqrt(k2); c = 2*P*P*al/(M*Mp**2*k)
    T10 = 4*P*al*q2*q2/(MD*Mp*wp)*(gM**2/q2 - gE**2*De/(M*M*Mp) - gC**2*De*(M*M - q2)/(M*M*s*Mp) + gM*gE/(M*Mp) + gM*gC/(M*Mp) + 2*gE*gC*(M*De + q2)/(M*M*MD*Mp))
    sT = c*(gM**2*k2*(nd + Mp) + gE**2*(nd - De)*(M*nd - q2)**2/M**2 + gC**2*q2**2*s*(nd - De)/(M*M*s) - gM*gE*k2*(M*nd - q2)/M + gM*gC*k2*q2/M + 2*gE*gC*q2*(M*nd - q2)*(s - MD*(M + nd))/(M*M*MD))
    sL = c/M**2*(gE**2*(nd - De)*(M*M*k2 - (q2 - M*nd)**2) + gC**2*q2*(nd - De)*(M*M*k2 - q2*s)/s - 2*gE*gC*q2*(M*nd - q2)*(s - MD*(M + nd))/MD); g = gM**2 + gE**2 - gM*gE
    return T10, 2*n2/P*sT*k/nd/(nd*nd - n2) - 4*P*al*n2/(M*Mp**2)*g, 2/P*q2*nd/k*(sT + sL)/(nd*nd - n2) - 4*P*al*q2/(M*Mp**2)*(g + gC**2*q2/s)

# ---- 3. energy of the 2S level, micro-eV
c_, wc = gl(30, [0, .02, .1, .3, 1]); ker = lambda q: 4*al*m*phi2/P**2*q*wc*np.sqrt(1 - c_*c_)/(q**4 + 4*m*m*q*q*c_*c_)*1e12; VC = np.vander(c_*c_, len(C2), increasing=True) @ IV; ql, wl = gl(6, np.log([1e-3, .1, 2, 20])); ql = np.exp(ql); QA, WA = np.r_[ql, Q], np.r_[wl*ql, WQ]
def split(k, T10, T1, T2): return [(k*(1 + 2*c_*c_)).sum()*T10, (k*(1 + 2*c_*c_)*(T1 - T10)).sum(), -(k*(1 - c_*c_)*T2).sum()]
def density(T):
    """T[Q, i, c^2]; per node of QA: T1(0, Q^2), T1(nu) - T1(0), T2. Below 20 MeV T/Q^2 is linear in Q^2"""
    t = T/(Q*Q)[:, None, None]; t = np.concatenate([[t[0] + (t[1] - t[0])*(x*x - Q[0]**2)/(Q[1]**2 - Q[0]**2) for x in ql], t]); return np.array([split(ker(q)*w*q*q, IV[0] @ y[0], VC @ y[0], VC @ y[1]) for q, w, y in zip(QA, WA, t)])
def zero_energy(T, F): return (WA*al/P*phi2*(np.sqrt(1 + QA**2/4/m**2) - QA/2/m)*1e12*F(QA)*np.concatenate([np.full(len(ql), 1.)*((T[0, 0] - T[0, 1]) @ IV[0])/Q[0]**2, ((T[:, 0] - T[:, 1]) @ IV[0])/Q**2])).sum()
QD, WD = gl(12, np.log([1, 10, 30, 100, 200, 400, 800, 1600, 3200, 12800, 1e5, 1e7])); QD = np.exp(QD); WD = WD*QD; dip = lambda q: 1/(1 + q*q/L2)**2
def E_delta(F, G, gM=gM, gE=gE, gC=0.): return np.sum([split(ker(q)*w, *(lambda t: (t[0], t[0] + t[1], t[2]))(delta(q, -q*q*c_*c_, gM*F(q), gE*F(q), gC*F(q)))) for q, w in zip(QD[QD > 0], WD*G(QD))], axis=0)
FF = {'pion form factor squared': lambda q: 1/(1 + q*q/Lpi2)**2, 'cutoff 450 MeV': lambda q: 1.*(q < 450), 'cutoff m_rho': lambda q: 1.*(q < mrho), 'cutoff 1300 MeV': lambda q: 1.*(q < 1300)}
one = lambda q: 1. + 0*q

# ---- 4. the Q integral in d = 4 - 2 eps dimensions. A local amplitude (beta, s, a): T1 = 4 pi Q^2 (beta - a c^2), T2 = 4 pi Q^2 s; s = a = alpha + beta. Lepton tensor in d dimensions: [Q^2 - (d - 2) nu^2] T1 - (Q^2 + nu^2) T2
QH, EH = np.geomspace(1e5, 2e6, 5), np.array([-.2, -.1, .1, .2]); e_ = [0, *np.geomspace(1e-11, .1, 11)]; FINE = gl(8, e_ + [.3, .5, .7] + [1 - z for z in e_[::-1]]); CH = np.array([.1, .4, .8]); IH = np.linalg.inv(np.vander(CH, 3, increasing=True))
def hard(a):
    """eps*(beta, s, a) of the pi Delta loops at Q, eps"""
    global U, WU, V, WV; q, e = a; old = U, WU, V, WV; U, WU = V, WV = FINE; y = LOOPS['D'].eps_T(q/1e3, q/1e3*np.sqrt(CH), e)*LOOPS['D'].c/(unit*q*q); U, WU, V, WV = old; return np.array([IH[0] @ y[0], IH[0] @ y[1], -IH[1] @ y[0]])
bub = lambda e: math.gamma(1 - e)**2/math.gamma(2 - 2*e)/(3 - 2*e)**2                                                     # massless bubble/(d - 1)^2
def taylor(f): x = np.linspace(-.2, .2, 9); return np.polyfit(x, np.array([f(z) for z in x]), 8)[::-1]
def tail(X, k, n, mu, L):
    """coefficient of eps^n of int_L^inf dQ/Q (Q/mu)^(-2 k eps) eps X(eps) with the angular average and the measure in d dimensions; T1(0, Q^2), T1(nu) - T1(0), T2; micro-eV"""
    def f(e): d = 4 - 2*e; b, s, a = X(e); return np.array([b*(2*d - 2)/d, -a*(1/d + 3*(d - 2)/d/(d + 2)), -s*(1 - 1/d)])*al*m*phi2/P*unit*1e12/math.gamma(2 - e)/math.gamma(1 + e)/(2*k)
    t, l = taylor(f), -2*k*math.log(L/mu); return sum(t[j]*l**(n - j)/math.factorial(n - j) for j in range(n + 1))

if __name__ == '__main__':
    LOOPS.update({k: Loop(k) for k in 'N0D'})
    with get_context('fork').Pool(12) as pool: rh = pool.map_async(hard, [(q, e) for e in EH for q in QH] + [(30., e) for e in EH] + [(1e5, 0.)], chunksize=1); r = pool.map(job, [(k, q) for k in 'N0D' for q in Q], chunksize=1); rh = np.array(rh.get())
    r = np.array(r).reshape(3, len(Q), 2, len(C2)); T = {'pi N loops': r[0] + r[1], 'pi Delta loops': r[2]}; low = {}
    for k, t in T.items():                                                                                                # small Q: beta, alpha + beta, their slopes, fourth-order Baldin sum rule
        i = Q < 120; y = t[i]/(unit*Q[i]**2)[:, None, None]; x = (Q[i]/hbarc)**2; fit = lambda z, n: np.polynomial.polynomial.polyfit(x, z, n); b, ab, m4 = fit(y[:, 0] @ IV[0], 4), fit(y[:, 1] @ IV[0], 4), fit((y[:, 0] @ IV[2])/x, 2); low[k] = dict(beta=b[0], alpha=ab[0] - b[0], beta_slope=b[1], sum_slope=ab[1], M4=m4[0])
    pub = {'pi N loops': dict(beta=-1.8327, alpha=6.9303, M4=2.95), 'pi Delta loops': dict(beta=-1.44653, alpha=4.42500, beta_slope=-.095676, sum_slope=-.261552, M4=.13)}; tol = dict(beta=1e-3, alpha=1e-3, beta_slope=1e-3, sum_slope=1e-3, M4=.02)
    for k in pub: record('low_Q_' + k.replace(' ', '_'), all(abs(low[k][j] - z) < tol[j] for j, z in pub[k].items()), ours={j: round(float(z), 5) for j, z in low[k].items()}, paper_2005_09518=pub[k])
    d0 = delta(1., 0., gM, gE, 0.); aD, bD = (d0[2] - d0[0])/unit, d0[0]/unit; record('Delta_static', abs(aD + .11) < .01 and abs(bD - 7.17) < .03, alpha=aD, beta=bD, ComptonBChPT='-0.11, 7.17')
    e1, e2 = E_delta(one, one, gE=0.).sum(), E_delta(dip, one, gE=0.).sum(); record('Delta_exchange_magnetic', abs(e1 - 1.50) < .01 and abs(e2 - .92) < .01, no_form_factor=e1, dipole=e2, paper_1712_03886='1.50, 0.92')
    z0, z1 = zero_energy(T['pi N loops'], one), zero_energy(T['pi N loops'], FF['pion form factor squared']); record('zero_energy_formula', abs(z1 + 5.86) < .01, with_pion_form_factor=z1, thesis_1710_00874=-5.86, without=z0, paper_1312_1219='-8.20')
    # counterterms: static alpha_E1, beta_M1 of the fit
    aF, bF = inp['alpha_E_p_fit_fm3']*1e4, inp['beta_M_p_fit_fm3']*1e4; da, db = (f - sum(low[k][j] for k in T) - x for f, j, x in ((aF, 'alpha', aD), (bF, 'beta', bD))); q2 = (Q*Q*unit)[:, None]
    ct = lambda a, b: np.stack([q2*(b - (a + b)*C2), q2*(a + b)*np.ones_like(C2)], axis=1); T['counterterms'] = ct(da, db); D = {k: density(t) for k, t in T.items()}; ua, ub = density(ct(1, 0)), density(ct(0, 1)); ED = E_delta(dip, one); out = {}
    for n, F in FF.items():
        e = {k: (z*F(QA)[:, None]).sum(0) for k, z in D.items()} | {'Delta exchange': ED}; s = sum(e.values()); out[n] = dict(parts={k: float(z.sum()) for k, z in e.items()}, subtraction=float(s[0]), inelastic=float(s[1] + s[2]), total=float(s.sum()))
    # large Q: eps*(beta, s, a) = H(eps) (Q/M)^(-2 eps) + O(1/Q^2), H = polynomial * bub; no constant term, so H(0) is the pole
    x, pole, H = QH/M, rh[-1], []
    for e, y in zip(EH, rh[:-5].reshape(len(EH), len(QH), 3)): w = 1/abs(y[:, :1]); H.append(np.linalg.lstsq(np.array([x**(-j - 2*e*i) for i, j in ((1, 0), (1, 2), (0, 2), (1, 4))]).T*w, y*w, rcond=None)[0][0]/bub(e))
    pH = np.polyfit(EH, np.array(H), 3)[::-1]; hs = 9*pole[1]*np.array([[1, -2, 1, 0], [1, -3, 3, -1]]).T; record('large_Q_form', abs(pH[0]*bub(0)/pole - 1).max() < 1e-5 and abs(pH[:, 1:] - hs).max() < 1e-4 and abs(pole[1]/pole[2] - 1) < 1e-8, pole=pole, H_over_bubble_beta=pH[:, 0], deviation_of_s_and_a_from_closed_form=abs(pH[:, 1:] - hs).max())
    hq, cs = (lambda e: bub(e)*np.array([1, e, e*e, e**3]) @ pH), (lambda b, ab: (lambda e: (b, ab, ab))); pa, pb = pole[1] - pole[0], pole[0]; up = lambda z, L: z[QA < L].sum(0)
    def ms(mu, L=1e5):
        """MS-bar at mu, static polarizabilities fixed: pi Delta loops, counterterms"""
        t = 2*math.log(mu/M); A, B = da - pa*t, db - pb*t; return up(D['pi Delta loops'] + t*(pa*ua + pb*ub), L) + tail(hq, 2, 2, mu, L) - tail(cs(pole[0], pole[1]), 1, 2, mu, L), up(A*ua + B*ub, L) + tail(cs(B, A + B), 1, 1, mu, L)
    hD = taylor(hq)[1]
    def four(mu, L=1e5):
        """renormalized four-dimensional amplitude, MS-bar at mu in the Q integral: pi Delta loops, counterterms. Large Q: hD - 2 pole ln(Q/M)"""
        return up(D['pi Delta loops'], L) + tail(lambda e: hD - 2*pole*math.log(L/M), 1, 1, mu, L) - tail(lambda e: pole, 1, 2, mu, L), up(da*ua + db*ub, L) + tail(cs(db, da + db), 1, 1, mu, L)
    # the tail against an integral in closed form: beta = Q^2/(Q^2 + m0^2) [((Q^2 + m0^2)/M^2)^(-eps) - 1]/eps
    m0, G, K0 = 600., math.gamma, al*m*phi2/P*unit*1e12; one_b = lambda e: (1., 0., 0.); num = (1.5*K0*WA*QA/(QA**2 + m0*m0)*-np.log((QA**2 + m0*m0)/M**2)).sum() + (tail(one_b, 2, 2, M, 1e5) - tail(one_b, 1, 2, M, 1e5))[0]
    ex = taylor(lambda e: K0*(6 - 4*e)/(4 - 2*e)/G(2 - e)/G(1 + e)/2*((M/m0)**(4*e)*G(1 - e)*G(1 + 2*e)/2/G(1 + e) - (M/m0)**(2*e)*G(1 - e)*G(1 + e)))[2]; record('MS_bar_tail_closed_form', abs(num/ex - 1) < 1e-3, split=num, exact=ex)
    lo = D['pi N loops'].sum(0); cut = (D['pi N loops']*FF['cutoff m_rho'](QA)[:, None]).sum(0); a, b = (sum(z).sum() for z in (four(M), four(M, 3e4))); record('independent_of_the_matching_point', abs(a - b) < .05, from_100_GeV=a, from_30_GeV=b, rest='O(1/Q^2)')
    for n, mu in (('MS-bar, mu = M/2', M/2), ('MS-bar, mu = 2M', 2*M), ('MS-bar, mu = M', M)):
        z = four(mu); e = {'pi N loops': lo, 'pi Delta loops': z[0], 'counterterms': z[1], 'Delta exchange': ED}; s = sum(e.values()); out = {n: dict(parts={k: float(z.sum()) for k, z in e.items()}, subtraction=float(s[0]), inelastic=float(s[1] + s[2]), total=float(s.sum()))} | out
    out = {k: out[k] for k in ('pion form factor squared',)} | out; X = out['pion form factor squared']; F = FF['pion form factor squared'](QA)[:, None]; st = [abs((z*F).sum())*raw[k]['unc']*1e4 for z, k in ((ua, 'alpha_E_p_fit_fm3'), (ub, 'beta_M_p_fit_fm3'))]
    u = dict(high_Q=abs(out['cutoff m_rho']['total'] - X['total']), static_polarizabilities=sum(st), Delta_exchange=inp['E_2S_Delta_exchange_unc_meV']*1e3); unc = math.sqrt(sum(z*z for z in u.values()))
    record('inelastic_part_against_data', abs(X['inelastic'] - inp['E_2S_inel_meV']*1e3) < math.hypot(unc, raw['E_2S_inel_meV']['unc']*1e3), ours=X['inelastic'], Carlson_Vanderhaeghen_2011='-12.7(5)')
    print(f"\ncounterterms: d alpha = {da:.3f}, d beta = {db:.3f}\n{'2S, micro-eV':26s}" + ''.join(f'{k:>16s}' for k in list(T) + ['Delta exchange', 'subtraction', 'inelastic', 'total'])); [print(f'{n:26s}' + ''.join(f'{z:16.2f}' for z in [*o['parts'].values(), o['subtraction'], o['inelastic'], o['total']])) for n, o in out.items()]
    print(f"pi N loops alone: {lo.sum():.3f} (1312.1219: -8.16); Delta with g_C: {E_delta(dip, one, gC=gC).sum():.3f}\nE(2S) = {X['total']:.2f}({unc:.2f}) micro-eV, uncertainty {({k: round(z, 2) for k, z in u.items()})}")
    # schemes without form factor, static polarizabilities fixed. The scheme of the one-loop Compton amplitude then drops out; they differ by the finite part of the lepton-nucleon contact term
    x2 = np.polyfit(np.r_[EH, 0.], np.array([*rh[-5:-1], pole]), 4)[::-1][2]; two = lambda mu: sum(z.sum() for z in ms(mu))                                  # x2: static, O(eps)
    sch = {n: {k: float(f(mu) + lo.sum() + ED.sum()) for k, mu in (('M/2', M/2), ('m_rho', mrho), ('M', M), ('2M', 2*M))} for n, f in (('MS-bar in both loops', two), ('four-dimensional renormalized Compton amplitude, MS-bar in the Q integral', lambda mu: sum(z.sum() for z in four(mu))), ('alpha_E1, beta_M1 on shell in d dimensions, MS-bar', lambda mu: two(mu) - tail(lambda e: (x2[0], x2[1], x2[1]), 1, 0, mu, 1e5).sum()))}
    print('schemes, total in micro-eV:'); [print(f'  {n:75s}', {k: round(y, 2) for k, y in z.items()}) for n, z in sch.items()]
    json.dump(dict(schemes=sch, all_passed=OK[0], checks=RES, E_2S_microeV=X['total'], unc_microeV=unc, unc_parts=u, subtraction_microeV=X['subtraction'], inelastic_microeV=X['inelastic'], prescriptions=out, counterterms=dict(d_alpha=da, d_beta=db), low_Q=low, piN=dict(exact=float(lo.sum()), zero_energy=float(z0), zero_energy_pion_form_factor=float(z1), parts_no_form_factor=lo.tolist(), parts_cutoff_m_rho=cut.tolist()),
        T1_0={k: (t[:, 0] @ IV[0]/(unit*Q*Q)).tolist() for k, t in T.items()}, T2_0={k: (t[:, 1] @ IV[0]/(unit*Q*Q)).tolist() for k, t in T.items()}, Q_MeV=Q.tolist()), open(ROOT + '/results/muH_polarizability_chpt.json', 'w'), indent=1, default=float)
    print('ALL PASS' if OK[0] else 'FAILURES'); sys.exit(0 if OK[0] else 1)
