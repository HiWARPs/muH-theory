#!/usr/bin/env python3
"""The four 2P levels of muonic hydrogen: 2P1/2 (F=0,1), 2P3/2 (F=1,2), with the F=1 mixing by diagonalization in L x s_mu x s_p (12 states).
 (Zal)^4            Breit-Pauli operators, exact masses, a_mu and the proton magnetic moment; Breit-Pauli form for a general potential V(r)
 eVP                V = Coulomb + one loop (Uehling) + two loops (irreducible, and the chain), solved with finite elements: iterations to all orders;
                    the same V in the spin-dependent operators. Spin-independent relativistic part: results/muH_evp_cross.json
 (Zal)^5            Bethe logarithm and Salpeter term for l = 1
 (Zal)^6            exact masses, point-like with magnetic moments. Spin-dependent part: direct l = 1 calculation, calc/alpha6_P_states.py.
                    Spin-independent part: Zatorski:2022sze (arXiv:2207.14155), Eqs. (E6spin00), (spinspin). That formula is derived for l > 1;
                    at l = 1 it fails for anomalous moments: contact terms, and the channel l' = l-2 leaves 36(l-1)/[48(l-1)] at l -> 1
 al(Zal)^6          muon self-energy, A61 and A60;  finite size: dipole form factors;  proton polarizability
Two-loop spectral function f(v): Martynenko, hep-ph/0610226, Eq. (18). Energies relative to -m_r (Zal)^2/8. Exit status 1 on any failed check."""
import json, math, os, sys
import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
inp = {k: float(v['value']) for k, v in json.load(open(ROOT + '/calc/inputs.json')).items() if isinstance(v, dict)}
al, me, m, M, mup, amu = 1/inp['alpha_inv'], inp['m_e_MeV'], inp['m_mu_MeV'], inp['m_p_MeV'], inp['mu_p'], inp['a_mu']
kp = mup - 1
hbarc = inp['h_Js']/(2*math.pi)*inp['c_m_s']/inp['e_C']*1e9
rE = inp['r_p_fm']/hbarc
mr, ueV = m*M/(m + M), 1e12
U4 = mr**3*al**4*ueV                                                   # MeV^2 x micro-eV
RES, OK = {}, [True]


def record(name, passed, **info):
    RES[name] = dict(passed=bool(passed), **{k: str(v) for k, v in info.items()}); OK[0] &= bool(passed)
    print('PASS' if passed else 'FAIL', name, info, flush=True)


# ---------------------------------------------------------------- angular algebra
def spin(j):
    d = int(2*j + 1); mm = [j - i for i in range(d)]
    p = np.zeros((d, d), complex)
    for i in range(1, d):
        p[i - 1, i] = math.sqrt(j*(j + 1) - mm[i]*(mm[i] + 1))
    return [(p + p.conj().T)/2, (p - p.conj().T)/2j, np.diag(mm).astype(complex)]


e2, e3 = np.eye(2), np.eye(3)
kron = lambda a, b, c: np.kron(np.kron(a, b), c)
L = [kron(x, e2, e2) for x in spin(1)]; S1 = [kron(e3, x, e2) for x in spin(.5)]; S2 = [kron(e3, e2, x) for x in spin(.5)]
one = np.eye(12); dot = lambda a, b: sum(x @ y for x, y in zip(a, b))
LS1, LS2, SS = dot(L, S1), dot(L, S2), dot(S1, S2)
LL2 = sum(((L[i] @ L[j] + L[j] @ L[i])/2 - (i == j)*2/3*one) @ S1[i] @ S2[j] for i in range(3) for j in range(3))      # (L^i L^j)^(2) s1^i s2^j
TEN = -6/5*LL2                                                         # 3 (s1.n)(s2.n) - s1.s2 for l = 1
F = [L[i] + S1[i] + S2[i] for i in range(3)]; F2 = dot(F, F); Pj = (one - 2*LS1)/3                    # Pj: projector on 2P1/2


def levels(H):
    """eigenvalues {(j, F)}, diagonal elements {(j, F)} (no j mixing)"""
    ev, dg = {}, {}
    for f in (0, 1, 2):
        w, v = np.linalg.eigh(F2); B = v[:, abs(w - f*(f + 1)) < 1e-8]; b = B.conj().T @ H @ B
        P = B.conj().T @ Pj @ B
        for j, p in ((.5, P), (1.5, np.eye(len(P)) - P)):
            if np.trace(p).real > .5:
                dg[j, f] = (np.trace(p @ b)/np.trace(p)).real
        w2 = np.linalg.eigvalsh(b); n = 2*f + 1
        ev.update({(.5, f): w2[0]} if f == 0 else {(1.5, f): w2[-1]} if f == 2 else {(.5, 1): w2[0], (1.5, 1): w2[-1]})
        assert len(w2) in (n, 2*n)
    return ev, dg


def summary(H):
    ev, dg = levels(H)
    fs = 3/2*np.trace(H @ LS1).real/np.trace(LS1 @ LS1).real            # coefficient of L.s_mu: no coupling to the proton spin
    e12 = np.trace(H).real/12 - 2/3*fs                                  # 2P1/2 without the proton spin (convention of the CREMA analysis)
    return dict(FS=fs, hfs12=dg[.5, 1] - dg[.5, 0], hfs32=dg[1.5, 2] - dg[1.5, 1], mix=ev[1.5, 1] - dg[1.5, 1], E12=e12,
                CL=ev[1.5, 1]/4 + 3*ev[1.5, 2]/4 - e12, CH=ev[1.5, 1] - ev[1.5, 2], ev=ev)


# ---------------------------------------------------------------- radial problem, x = r m_r Zal, energies in m_r (Zal)^2
def panels(edges, n):
    t, w = np.polynomial.legendre.leggauss(n); a, b = np.array(edges[:-1]), np.array(edges[1:])
    return ((a + b)[:, None]/2 + (b - a)[:, None]/2*t).ravel(), ((b - a)[:, None]/2*w).ravel()


XE = [0] + [2.**k for k in range(-6, 3)] + [6, 8, 10, 13, 16, 20, 25, 30, 36, 43, 51, 60, 70, 80, 90]
x, wx = panels(XE, 24)
Y, wY = panels([0, .5, 1, 2, 3, 4.5, 6, 9], 40)                        # v = tanh Y, lambda = 2 m_e cosh Y
v = np.tanh(Y); s2 = 1/np.cosh(Y)**2; lx = 2*me*np.cosh(Y)/(al*mr)
def li2(z):                                                            # |z| <= 1
    z = np.asarray(z, float); out = np.empty_like(z); big = z > .5
    ser = lambda u: sum(u**k/k**2 for k in range(1, 60))
    out[~big] = np.where(z[~big] < -.5, 0, ser(z[~big])); neg = z < -.5
    out[neg] = -ser(z[neg]/(z[neg] - 1)) - .5*np.log(1 - z[neg])**2
    out[big] = math.pi**2/6 - np.log(z[big])*np.log1p(-z[big] + 1e-300) - ser(1 - z[big])
    return out
q = np.exp(-2*Y); lg = 2*Y                                             # q = (1-v)/(1+v)
rho = v**2*(1 - v**2/3)                                                # rho_e (1 - v^2) = rho_e dv/dY
ReP = -8/9 + v**2/3 + v*(1/2 - v**2/6)*lg                              # one-loop polarization at s = lambda^2, in al/pi
f2 = v*((3 - v**2)*(1 + v**2)*(li2(-q) + 2*li2(q) + 1.5*lg*np.log((1 + v)/2) - lg*np.log(v))
        + (11/16*(3 - v**2)*(1 + v**2) + v**4/4)*lg + 1.5*v*(3 - v**2)*np.log(s2/4) - 2*v*(3 - v**2)*np.log(v) + 3/8*v*(5 - 3*v**2))
W1, W2 = al/math.pi*rho*wY, (al/math.pi)**2*(2*ReP*rho + 2/3*f2)*wY    # V = -(1/x) sum W exp(-lx x)


def pot(W, mu):
    """v, v'/x, v''-v'/x, lap v for v = -sum W exp(-mu x)/x"""
    z = np.outer(x, mu); e = np.exp(-z)*W
    return np.array([-e.sum(1)/x, ((1 + z)*e).sum(1)/x**3, -((3 + 3*z + z*z)*e).sum(1)/x**3, -(z*z*e).sum(1)/x**3])


COUL = np.array([-1/x, 1/x**3, -3/x**3, 0*x])
V1, V2 = pot(W1, lx), pot(W2, lx)


def elements(p=11, XE=XE, x=x):
    """continuous piecewise polynomials on the panels of x (the Uehling potential makes u non-analytic at 0: a global basis converges slowly)"""
    lg_ = np.polynomial.legendre; n = len(x)//(len(XE) - 1); tn = -np.cos(np.pi*np.arange(p + 1)/p); tg = lg_.leggauss(n)[0]
    Vi = np.linalg.inv(lg_.legvander(tn, p)); b = lg_.legvander(tg, p) @ Vi
    db = np.array([lg_.legval(tg, lg_.legder(np.eye(p + 1)[k])) if k else 0*tg for k in range(p + 1)]).T @ Vi
    B, dB = np.zeros((2, (len(XE) - 1)*p + 1, len(x)))
    for e in range(len(XE) - 1):
        B[e*p:e*p + p + 1, e*n:e*n + n] = b.T; dB[e*p:e*p + p + 1, e*n:e*n + n] = db.T*2/(XE[e + 1] - XE[e])
    return B[1:-1], dB[1:-1]


FEM = elements()


def solve(vp, l=1, fem=None):
    """lowest state with the potential -1/x + vp: shift from the Coulomb level, as <u0|vp|u>/<u0|u> (no subtraction of eigenvalues); density"""
    u, du = fem or FEM
    N = (u*wx) @ u.T; H = ((du*wx) @ du.T)/2 + (u*wx*(l*(l + 1)/2/x**2 - 1/x + vp)) @ u.T
    Ch = np.linalg.inv(np.linalg.cholesky(N)); w, y = np.linalg.eigh(Ch @ H @ Ch.T)
    g = (Ch.T @ y[:, 0]) @ u
    return (w[0] if not np.any(vp) else (UC*vp*g*wx).sum()/(UC*g*wx).sum()), g*g


UC = x**2*np.exp(-x/2)/math.sqrt(24)
av = lambda d, g: float((g*wx*d).sum())
E0, g0 = solve(0*x); E1, g1 = solve(V1[0]); E2, g2 = solve(V1[0] + V2[0])
record('basis_Coulomb', abs(E0 + .125) < 1e-12 and abs(av(1/x**3, g0)*24 - 1) < 1e-10, E=E0)
unitE = mr*al**2*1e9                                                   # meV
record('Uehling_2P_first_order', abs(av(V1[0], g0)*unitE + 14.57658491) < 1e-6, meV=round(av(V1[0], g0)*unitE, 6))
r2s = x**2*(1 - x/2)**2*np.exp(-x)/2; r2p = x**4*np.exp(-x)/24
ks = av(V2[0], r2p - r2s)*unitE
record('two_loop_slope_41_27', abs((f2*s2*wY).sum()*27/41 - 1) < 1e-6)
record('two_loop_2P_2S_first_order', abs(ks - 1.5079) < 1e-4, meV=round(ks, 5))

# ---------------------------------------------------------------- spin-dependent operators for a general potential
def spin_H(d, g, a=amu, k=kp, pm=None, pmg=None):
    """d = (v, v'/x, v''-v'/x, lap v); pm: the same for the magnetic form factor of the proton (default d); micro-eV"""
    so, te, la = (av(d[i], g) for i in (1, 2, 3)); dm = d if pm is None else pm
    som, tem, lam_ = (av(dm[i], g) for i in (1, 2, 3))
    return U4*(so*((1 + 2*a)/(2*m*m) + (1 + a)/(m*M))*LS1 + (som*(1 + k)/(m*M) + (2*som*(1 + k) - so)/(2*M*M))*LS2
               + (1 + a)*(1 + k)/(m*M)*(-tem/3*TEN + 2/3*lam_*SS))


# ---------------------------------------------------------------- (Zal)^6, Zatorski et al.
def E6(m1, m2, G1, G2, n=2, l=1):
    """operator in L, s1, s2 (l = 1), units of energy of m1; g-factors G1, G2"""
    mu = m1*m2/(m1 + m2); ll = l*(l + 1); a3 = (2*l - 1)*(2*l + 3); o = 2*l + 1
    l0 = a3/o; l1 = 3/(2*ll) + 4/o**2; l2 = -3/(4*l*l) + 13/(4*ll) - 3/(4*(l + 1)**2) + 8/o**2; l3 = -3/a3 + 1/(2*o**2)
    l4 = -3/(4*ll) - 3/a3 - 3/(2*o**2); l5 = 3/(2*l*l) - 1/(2*ll) + 3/(2*(l + 1)**2)
    l6 = 3/(4*l*l) - 9/(4*ll) + 3/(4*(l + 1)**2) + 4/a3 - 6/o**2; l7 = -4/a3 + 2/(3*o**2)
    l8 = -3/l**2 + 7/ll - 3/(l + 1)**2 - 72/a3 + 20/o**2; l9 = -1/l**2 + 3/ll - 1/(l + 1)**2 - 12/a3 + 8/o**2
    l10 = -3/l**2 + 13/ll - 3/(l + 1)**2 + 36/a3 + 32/o**2
    l11 = 15/l**2 - 29/ll + 15/(l + 1)**2 - 12/(2*l - 1)**2 + 116/a3 - 96/o**2 - 12/(2*l + 3)**2
    def half(m1, m2, g1, g2):                                          # the terms to be symmetrized
        p, r = mu/m1, mu/m2; r4 = p*p*r*r
        A = [ll*(g1 - 2)/4*((g1 + 2)/2*p**2 + (g1 - 1)*p**3) + r4*ll/2,
             -3*l0/16 - 3*l0/4*(g1 - 2)*((g1 + 2)/2*p**2 - p**3) - r4*3/(8*o)*(4*ll + 3*g1**2*g2**2/16 - 3),
             (l1 - 3)/8 + (g1 - 2)/4*((g1 + 2)/2*(-9 + 2*l1)*p**2 - (-9 + 3*g1 + 2*l1)*p**3) + r4/2*(-9/2 + l3 + g1**2*g2**2*l4/16 - l4)]
        D = [0, -p**2*r*(g1 - 2)*l0 - p*r/2*l0*(2*(1 - g1) + g1*g2) - r4*(3*(g1**2*g2**2 - 16) + 64*ll)/(32*o),
             p**2*r*2*(g1 - 2)*(l1 - 3)/3 + p*r/12*(24*(g1 - 1) - 15*g1*g2 + 4*(2*(1 - g1) + g1*g2)*l1) + r4/2*((g1**2*g2**2 - 16)*l4/12 - 6 + l7)]
        Fc = [1/a3*(p**2*r*9/4*(g1 - 2)*(4 - 6*g2 + 3*g1*g2 + 16*ll) + p*r/2*(18*(1 - g1) - 45/4*g1*g2 + ll*(47*g1*g2 + 72*(1 - g1)))
                    + r4*(l0*(5 - 3*g1*g2)*o + 6 + 9/2*g1*g2 - 9/8*g1**2*g2**2)),
              -p**2*r*3*(g1 - 2)/(4*ll*o)*(24 - 18*g2 + 9*g1*g2 + 16*ll) + p*r*3/(8*ll*o)*(48*(g2 - 1) - 15*g1*g2 + ll*(32*(g2 - 1) - 28*g1*g2))
              + 3*r4/2*((48 - 72*g1*g2 + 15*g1**2*g2**2 + ll*(12*g1**2*g2**2 - 64))/(16*ll*o) - 3*g1**2*g2**2/(4*l0)),
              p**2*r/4*(g1 - 2)*(8*l8 + 9*(g1 - 2)*g2*l9)
              + p*r/8*(300*g1*g2/(l0*o) - g1*(7*g2 - 4)*l10 - 8*(g1 - 2)*l8 + 36*(g1 - 1)*g2*l9)
              + r4/2*(-l10 - 12/(l0*o) + 9/2*g1*g2*(l9 + 4/(l0*o)) + g1**2*g2**2*l11/16)]
        return np.array([A, D, Fc])
    def so(m1, m2, g1, g2):
        p, r = mu/m1, mu/m2; r4 = p*p*r*r
        return np.array([p**2/8*(24*(g1 - 1) - 6*g1**2 - 3*g1*g2*(1 - g2) + 16*ll*(2 - g1)) + p*r/8*g1*(48 + 3*g2*(1 - g2) - 64*ll)
                         - 3*p**3/8*(12*(1 - g1) - g1*g2*(1 - g2) - 16*ll*(1 - g1)) + r4*(-9/2 - 3/8*g1*g2 + 3/32*g1**2*g2**2 + 6*ll),
                         3/(8*ll)*(p**2*l0*(2*(g1**2 - 1) + g1*g2*(1 - g2) + 8*ll*(g1 - 1)) + p*r*g1*l0*(g2*(g2 - 1) + 8*ll)
                                   + p**3*l0*(4*(1 - g1) - g1*g2*(1 - g2)) + r4*(9*g1**2*g2**2 + (g1*g2 + 2)*(32*ll - 24))/(8*o)),
                         p**2/2*(-6 + (2*g1*(g1 - 1) + g1*g2*(1 - g2))*l2 + (1 - g1)*l5) + p*r/2*g1*(12 - (2 + g2*(1 - g2))*l2 - l5)
                         + p**3/2*(12*(g1 - 1) + (4*(1 - g1) - g1*g2*(1 - g2))*l2) + r4/2*(-6 + (2 + g1*g2)*l2 + 3/8*g1**2*g2**2*l6)])
    nn = np.array([n**-5., n**-4., n**-3.]); p, r = mu/m1, mu/m2
    A, D, Fc = (half(m1, m2, G1, G2) + half(m2, m1, G2, G1)) @ nn
    D += (p*r*ll*G1*G2/6 + p*p*r*r*4*ll/3)*nn[0]
    f6 = -5/(16*n**6) + 3/(2*o*n**5) - 3/(2*o**2*n**4) - 1/(o**3*n**3)
    sl = f6 + p*r*(3/(16*n**6) - (8*ll - 3)/(2*a3*o*n**5) + 6/(a3*o*n**3)) - (p*r)**2/(16*n**6)
    return mu*al**6*(sl*one + (A*one + so(m1, m2, G1, G2) @ nn*LS1 + so(m2, m1, G2, G1) @ nn*LS2 + D*SS + Fc*LL2)/(ll*a3*o))


# limits of the (Zal)^6 formula
f6j = lambda j, n=2: -5/(16*n**6) + 3/(2*(2*j + 1)*n**5) - 3/(2*(2*j + 1)**2*n**4) - 1/((2*j + 1)**3*n**3)
big = 1e7
s6 = E6(1., big, 2., 0.)/al**6; pr = [np.trace(P @ s6).real/np.trace(P).real for P in (Pj, one - Pj)]
record('E6_Dirac_limit', abs(pr[0]/f6j(.5) - 1) < 1e-5 and abs(pr[1]/f6j(1.5) - 1) < 1e-5, E=[pr[0], pr[1]], Dirac=[f6j(.5), f6j(1.5)])
d6 = (E6(1., big, 2., 2e3) - E6(1., big, 2., -2e3))/4e3/al**6*big       # linear in g2, first order in m/M: hyperfine structure of a Dirac particle
lin4 = lambda g: (LS2*(g/2) + g/2*TEN)/24
rel = [(levels(d6)[1][j, f1] - levels(d6)[1][j, f0])/((levels(lin4(1.))[1][j, f1] - levels(lin4(1.))[1][j, f0])) for j, f1, f0 in ((.5, 1, 0), (1.5, 2, 1))]
record('E6_hyperfine_Dirac_47_24_and_7_24', abs(rel[0]*24/47 - 1) < 1e-3 and abs(rel[1]*24/7 - 1) < 1e-3, times24=[rel[0]*24, rel[1]*24])
record('E6_symmetric_in_the_particles', np.allclose(np.sort(np.linalg.eigvalsh(E6(m, M, 2., 2*mup))), np.sort(np.linalg.eigvalsh(E6(M, m, 2*mup, 2.))), rtol=1e-10))

fs6 = lambda b: 3/2*np.trace(E6(1., b, 2., 2.) @ LS1).real/np.trace(LS1 @ LS1).real/al**6
record('E6_fine_structure_first_order_recoil_minus_1_64', abs((fs6(1e5) - 5/256)*1e5*64 + 1) < 1e-3, times64=(fs6(1e5) - 5/256)*1e5*64)
# positronium 2P, Khriplovich, Milstein, Yelkhovsky, hep-ph/9309302: totals in MHz, their E_rad added; its printed spin part of E_MC does not reproduce its own totals
S12 = [a + b for a, b in zip(S1, S2)]; SL, S2t = dot(L, S12), dot(S12, S12); MHz = al**6*me*1e6*inp['e_C']/inp['h_Js']/1e6
rad = -(1/(8*240*math.pi**2))*((.75 + 4*.328)*SL + (1 - 8*.328)*(1.5*SL @ SL - S2t))
w, y = np.linalg.eigh(F2 + 100*S2t); ps = np.diag(y.conj().T @ (E6(1., 1., 2., 2.)/al**6 + rad) @ y).real*MHz
ps = {(S, J): ps[abs(w - J*(J + 1) - 200*S) < 1e-6].mean() for S, J in ((0, 1), (1, 2), (1, 1), (1, 0))}
record('E6_positronium_2P_published_totals', all(abs(ps[k_] - t) < h for k_, t, h in (((0, 1), .06, .005), ((1, 2), .08, .005), ((1, 1), .025, .0005), ((1, 0), -.58, .005))),
       MHz={f'S={k_[0]} J={k_[1]}': round(z, 4) for k_, z in ps.items()})
sing = 1/8*(-1022/17280 - 16/384 + 102/1280 - 45/2048 + (8 - 17/4 + 75/64)/960 - (5/6)/320 + (5/6)/160 + (17/3 - 11/4 + 5/8)/160 + (14 - 7.5 + 13/8)/480
            + (-13 + 15 - 13/4)/480 + 7.5/480 - (5/6)/40 + 7.5/240)
record('E6_positronium_2_1P1_closed_form', abs(ps[0, 1]/MHz - sing) < 1e-12, formula=sing, ours=ps[0, 1]/MHz)

# ---------------------------------------------------------------- (Zal)^6 at l = 1 directly, anomalous moments included
import alpha6_P_states as A6
Lc = [np.kron(z, np.eye(4)) for z in A6.Lm]; c1, c2 = ([np.kron(e3, z)/2 for z in S] for S in (A6.S1, A6.S2))         # Cartesian orbital basis
cart = [np.eye(12), dot(Lc, c1), dot(Lc, c2), dot(c1, c2), sum(((Lc[i] @ Lc[j] + Lc[j] @ Lc[i])/2 - (i == j)*2/3*np.eye(12)) @ c1[i] @ c2[j] for i in range(3) for j in range(3))]
gram = np.array([[np.trace(a @ b).real for a in cart] for b in cart])
less = lambda h: h - np.trace(h).real/12*one


def E6spin(m1, m2, k1, k2):
    """spin-dependent part, units al^6 x energy of m1"""
    h = A6.E6(m1, m2, k1, k2); c = np.linalg.solve(gram, [np.trace(a @ h).real for a in cart])
    assert abs(sum(z*o for z, o in zip(c, cart)) - h).max() < 1e-9*abs(h).max()
    return less(sum(z*o for z, o in zip(c, (one, LS1, LS2, SS, LL2))))


pub = lambda m1, m2, k1, k2: less(E6(m1, m2, 2*(1 + k1), 2*(1 + k2)))/al**6
dev = lambda a: abs(E6spin(*a) - pub(*a)).max()/abs(E6spin(*a)).max()
record('E6_direct_equals_published_for_Dirac_particles', max(dev((1., b, 0., 0.)) for b in (1., 3., 9.)) < 1e-12)
# muon without anomalous moment: the two differ on the 2P1/2, F = 0 level only (the only state with F = 0), by the closed form printed in the paper
F0 = (F2 - 2*one) @ (F2 - 6*one)/12
corr = lambda m1, m2, k2: -3*(m1*m2/(m1 + m2))**5*k2*(k2*m2 - 2*m1)/(64*m1**2*m2**3)
pts = [(1., b, k) for b in (1., 3., 8.9, 40.) for k in (-2., .5, 1.793)]
record('E6_direct_minus_published_closed_form_F0_only', max(abs(E6spin(*p_[:2], 0., p_[2]) - pub(*p_[:2], 0., p_[2]) - less(corr(*p_)*F0)).max()/abs(E6spin(*p_[:2], 0., p_[2])).max()
                                                            for p_ in pts) < 1e-12, muH_ueV=round(corr(m, M, kp)*al**6*ueV, 5))
code = "import sys; sys.path[:0] = ['checks/P_levels']; import zpp_formula as z, alpha6 as a, numpy as n; f = lambda e: n.sort(n.linalg.eigvalsh(e)); " \
       "d = [abs(f(a.E6(*q) - a.np.trace(a.E6(*q)).real/20*n.eye(20)) - f(z.zpp(*q) - n.trace(z.zpp(*q)).real/20*n.eye(20))).max() for q in ((1., 3., .5, .7), (1., 9., 0., 1.79))]; print(max(d))"
import subprocess
l2 = subprocess.run([sys.executable, '-c', code], cwd=ROOT, env={**os.environ, 'LSTATE': '2'}, capture_output=True, text=True)
record('E6_direct_equals_published_for_l_2_with_anomalous_moments', l2.returncode == 0 and float(l2.stdout) < 1e-12, max_dev=(l2.stdout + l2.stderr[-300:]).strip())


def G33(lp):
    """<r^-3 G' r^-3> in 2P, intermediate wave lp"""
    u, du = FEM; b = (u*wx) @ (UC/x**3); H = ((du*wx) @ du.T)/2 + (u*wx*(lp*(lp + 1)/2/x**2 - 1/x + .125)) @ u.T
    if lp == 1:
        c0 = (u*wx) @ UC; b = b - c0*av(1/x**3, UC**2); H = H + np.outer(c0, c0)
    return -b @ np.linalg.solve(H, b)


# quadratic in the moment of a heavy particle 2: the static dipole in second order (P and F waves); A^2 is spin-independent
GP, GF = G33(1), G33(3); quad = {}
for k1 in (0., 1., -.6):
    o1 = LS2 + (1 + k1)*TEN; ex = less(GP*o1 @ o1 + GF*(1 + k1)**2*((6*one + 8*SS - 8*TEN)/16 - TEN @ TEN))
    quad[k1] = [abs((f(1., 1e6, k1, 1e6 - 1) + f(1., 1e6, k1, -1e6 - 1) - 2*f(1., 1e6, k1, -1.))/2 - ex).max()/abs(ex).max() for f in (E6spin, pub)]
record('E6_quadratic_in_heavy_moment_second_order_sum', all(z[0] < 1e-5 for z in quad.values()), direct=[f'{z[0]:.0e}' for z in quad.values()], published=[f'{z[1]:.2f}' for z in quad.values()])


# fine structure (centroids over the proton spin): its excess over first order in m/M is the part quadratic in mu_p
fp = [summary(E6spin(m, M, 0., t_ - 1))['FS']*al**6*ueV for t_ in (0., 1., 2., mup)]
FS6 = np.polyfit([0, 1, 2], fp[:3], 2)[::-1]; fm = (5*m/256 - m*m/(64*M))*al**6*ueV
record('E6_fine_structure_quadratic_in_mu_p', abs(np.polyval(FS6[::-1], mup)/fp[3] - 1) < 1e-10 and abs(FS6[0]/fm - 1) < .01 and FS6[2]*mup**2 > .9*(fp[3] - fm),
       coefficients_ueV=[round(z, 5) for z in FS6], first_order_in_m_over_M=round(fm, 4), total=round(fp[3], 4))
h_a = summary(E6spin(m, M, amu, kp) - E6spin(m, M, 0., kp)); E6amu = {k_: h_a[k_]*al**6*ueV for k_ in ('FS', 'hfs12', 'hfs32')}


def dirac_pauli(kD, a, k1, Lam):
    """2P1/2 (kD = 1) or 2P3/2 (kD = -2) of a particle with Pauli moment k1 (mass 1) in the potential -al G, G = 1/r with the form factor (1+q^2/Lam^2)^-2;
    small component eliminated, lowest state by iteration in the energy. Energy/a^2, and first order in a static dipole with the same form factor, /a^3; x = al r"""
    z = Lam/a*X6; e = np.exp(-z); t = np.where(z < 1, e*sum(z**k/math.factorial(k) for k in range(3, 22)), 1 - e*(1 + z + z*z/2))
    G, G1 = (1 - e*(1 + z/2))/X6, -t/X6**2; G2_ = -(Lam/a)**3*e/2 - 2*G1/X6
    u, du = FEM6; D = du + (kD/X6 + k1*a*a*G1/2)*u; E = -.125
    for _ in range(12):
        M_ = 2 + a*a*(E + G); H = (D*W6/M_) @ D.T - (u*W6*G) @ u.T; N = (u*W6) @ u.T
        Ch = np.linalg.inv(np.linalg.cholesky(N)); w, y = np.linalg.eigh(Ch @ H @ Ch.T); y = Ch.T @ y[:, 0]; w0, E = E, w[0]
        if abs(E - w0) < 1e-12: break
    P, Q = y @ u, y @ D/M_                                             # Q/al
    sz, sl, nz = (-1/3, 1, 1/3) if kD == 1 else (1, -3/5, 1/5); b1, b2 = -(G2_ + G1/X6), G2_ - G1/X6
    d = 2*G1*P*Q*(nz - sz) - k1/2*(P*P*(b1*sz + b2*nz) - a*a*Q*Q*(b1*sl + b2*nz))
    return E, (d*W6).sum()/((P*P + a*a*Q*Q)*W6).sum()


XE6 = [0] + [2.**k for k in range(-10, 3)] + XE[-15:]; X6, W6 = panels(XE6, 24); FEM6 = elements(11, XE6, X6)
als, Ls, lin = (.01, .015, .02, .03), (1., 1.5, 2.5), {}
for k1 in (0., 1., -.6):
    lead = (-(2 + k1)/36, -(1 - (1 + k1)/5)/24, (1 + 2*k1)/32); T = []
    for Lam in Ls:
        t = []
        for a in als:
            p, q_ = dirac_pauli(1, a, k1, Lam), dirac_pauli(-2, a, k1, Lam); t.append([(z/z0 - 1)/a**2 for z, z0 in zip((p[1], q_[1], (q_[0] - p[0])/a**2), lead)])
        T.append(np.polyfit(als, np.array(t), 2)[-1])
    lin[k1] = [np.polyfit(np.array(Ls)**-2., np.array(T), 1)[-1]]
    so1 = lambda b: LS1*((1 + 2*k1)/2 + (1 + k1)/b)/24
    for f in (E6spin, pub):
        h6, h4 = summary(f(1., 1e8, k1, 1e2) - f(1., 1e8, k1, -1.)), summary((LS2 + (1 + k1)*TEN)*101/1e8/24)
        lin[k1].append(np.array([h6['hfs12']/h4['hfs12'], h6['hfs32']/h4['hfs32'], summary(f(1., 1e9, k1, -1.))['FS']/summary(so1(1e9))['FS']]))
record('E6_linear_in_heavy_moment_and_fine_structure_Dirac_Pauli_equation', all(abs(z[0] - z[1]).max() < .01 for z in lin.values()),
       **{f'k1={k1}': [np.round(t, 3).tolist() for t in z] for k1, z in lin.items()})

# ---------------------------------------------------------------- pieces (operators, micro-eV)
dg = (solve(1e-4*V1[0])[1] - solve(-1e-4*V1[0])[1])/2e-4                # first-order change of the density
C = {}
C['Breit (Zal)^4, a_mu = 0'] = spin_H(COUL, g0, a=0) + U4*(3/(8*16)/mr**2 - 1/(8*16*m*M) - 1/(3*8*mr**2))*one
C['a_mu'] = spin_H(COUL, g0) - spin_H(COUL, g0, a=0)
C['eVP one loop, operators'] = spin_H(V1, g0)
C['eVP one loop, wave function'] = spin_H(COUL, dg)
C['eVP one loop squared'] = spin_H(COUL + V1, g1) - spin_H(COUL, g0) - spin_H(V1, g0) - spin_H(COUL, dg)      # and higher
C['eVP two loops'] = spin_H(COUL + V1 + V2, g2) - spin_H(COUL + V1, g1)
e6p = E6(m, M, 2., 2*mup)
C['(Zal)^6'] = E6spin(m, M, 0., kp)*al**6*ueV + np.trace(e6p).real/12*ueV*one
A61, A60 = {.5: 103/180, 1.5: 29/90}, {.5: -0.998904402, 1.5: -0.503373465}      # A60: Eides, Grotch, Shelyuto, hep-ph/0002158, Table IV (-0.99891, -0.50337); further digits irrelevant
se = {j: al/math.pi*al**6*mr**3/m**2/8*(A61[j]*math.log(m/mr/al**2) + A60[j])*ueV for j in A61}
C['al (Zal)^6'] = se[.5]*Pj + se[1.5]*(one - Pj)
def dip(Lam):                                                          # potential of a dipole form factor minus Coulomb: +(1 + Lam x/2) exp(-Lam x)/x
    z = Lam*x; e = np.exp(-z); d1 = -(1 + z + z*z/2)*e/x**2; d2 = ((2 + 2*z + z*z + z**3/2)*e)/x**3
    return np.array([(1 + z/2)*e/x, d1/x, d2 - d1/x, d2 + 2*d1/x])
rM = inp['r_p_fm']/hbarc                                               # magnetic radius = charge radius
rP = math.sqrt(rE**2 - 3*kp/(2*M*M))                                   # the point-like Pauli proton of (Zal)^6 already has the radius of G_E = 1 - kp Q^2/(4 M^2)
dE, dM = dip(math.sqrt(12)/rP/(al*mr)), dip(math.sqrt(12)/rM/(al*mr))
C['finite size'] = spin_H(dE, g0, pm=dM) + (av(dE[0], g0)*mr*al**2*ueV + U4*av(dE[3], g0)/(8*m*m))*one
z6 = al**6*mr**3*rP**2*ueV/64
fsz = [np.trace(P @ (av(dE[1], g0)/(2*m*m)*LS1 + av(dE[3], g0)/(8*m*m)*one)).real/np.trace(P).real*U4 for P in (Pj, one - Pj)]
C['spin-independent'] = 0*one
cen = (lambda c: (c['2P1/2'] + 2*c['2P3/2'])/3)
cross = json.load(open(ROOT + '/results/muH_evp_cross.json'))['frozen_split']['pieces']                                  # exact masses
relevp = {s: 1e3*sum(p['meV'][s] for p in cross.values() if isinstance(p, dict) and 'meV' in p) for s in ('2P1/2', '2P3/2')}
lnk0 = float(json.load(open(ROOT + '/results/muH_recoil5.json'))['bethe_logs']['2P']['computed'])
SI = {'eVP, nonrelativistic (one loop, iterated)': E1*unitE*1e3, 'eVP, nonrelativistic (two loops)': (E2 - E1)*unitE*1e3,
      'eVP, relativistic, centroid': cen(relevp),
      'Bethe logarithm': -4*al/(3*math.pi)*al**4*mr**3/8*(1/m + 1/M)**2*lnk0*ueV,
      'Salpeter, -7/3 term': -7/(3*math.pi)*al**5*mr**3/(m*M)/(6*8)*ueV,
      'eVP with recoil (Zal)^5': json.load(open(ROOT + '/results/muH_evp_recoil5.json'))['result']['2P']['total_meV']*1e3,
      'proton polarizability': -al/2*(inp['alpha_E_p_fit_fm3']/hbarc**3)*(al*mr)**4/24*ueV}
C['spin-independent'] = sum(SI.values())*one

# ---------------------------------------------------------------- checks of the assembly
fs0 = U4*(1/(2*m*m) + 1/(m*M))/16
s4 = summary(spin_H(COUL, g0, a=0))
record('FS_leading', abs(s4['FS']/fs0 - 1) < 1e-9, ueV=round(s4['FS'], 3))
fsVP = summary(spin_H(V1, g0, a=0))['FS'] + 0
fsVP2 = summary(spin_H(COUL, dg + g0, a=0))['FS'] - s4['FS']
fine = solve(V1[0], fem=elements(13))
record('radial_basis_converged', abs(fine[0] - E1)*unitE < 1e-8 and abs(av(1/x**3, fine[1] - g1))*24 < 1e-8)
record('eVP_in_FS_against_muH_evp_cross', abs(fsVP + fsVP2 - (relevp['2P3/2'] - relevp['2P1/2'])) < 1e-3 and abs(fsVP + fsVP2 - 4.9638) < 1e-3,
       ueV=round(fsVP + fsVP2, 4), first=round(fsVP, 4), second=round(fsVP2, 4))
record('finite_size_2P12_1_64_and_2P32_0', abs(fsz[0]/z6*(m/mr)**2 - 1) < .02 and abs(fsz[1]) < .02*z6, ueV=[round(t, 5) for t in fsz], leading=round(z6, 5))

# ---------------------------------------------------------------- result
H = sum(C.values()); R = summary(H)
print(f"\n{'contribution, micro-eV':34s}{'FS':>11s}{'hfs 2P1/2':>11s}{'hfs 2P3/2':>11s}")
rows = {}
for k_, h in C.items():
    t = summary(h); rows[k_] = [t['FS'], t['hfs12'], t['hfs32']]; print(f'{k_:34s}' + ''.join(f'{z:11.4f}' for z in rows[k_]))
print(f"{'sum':34s}{R['FS']:11.4f}{R['hfs12']:11.4f}{R['hfs32']:11.4f}   mixing {R['mix']:.4f}")
for k_, z in SI.items(): print(f'{k_:44s}{z:14.5f}')
print('levels, micro-eV above -m_r (Zal)^2/8:', {f'2P{int(2*j)}/2 F={f}': round(e, 3) for (j, f), e in sorted(R['ev'].items())})
print('2P1/2 without proton spin:', round(R['E12'], 4), '  CREMA constants, meV:', round(R['CL']/1e3, 6), round(R['CH']/1e3, 6))
lit = dict(FS=8352.082, hfs12=7964.364, hfs32=3392.588, mix=144.56, CL=8812.3, CH=-3248.0)
print('minus the values used by CREMA:', {k_: round(R[k_] - lit[k_], 3) for k_ in ('FS', 'hfs12', 'hfs32', 'mix')},
      {'CL': round(R['CL'] - (8352.082 + 3392.588/8 + 144.56/4), 3), 'CH': round(R['CH'] - (-3392.588 + 144.56), 3)})
# Martynenko, hep-ph/0610226, Tables I and II, micro-eV: entries in the order of the tables, printed totals
evp2_mart = {k_: sum(z) for k_, z in dict(FS=(.002, .002, .021, -.002, .022), hfs12=(.002, .003, .026, -.001, .017), hfs32=(.002, .00004, .008, -.0003, .007)).items()}
mart = dict(FS=([8329.150, 17.637, .312, -.028, 3.046, 1.928, -.008, .002, .002, .021, -.002, .022], 8352.082),
            hfs12=([7953.195, 4.432, 1.092, 3.830, 1.838, .002, .003, .026, -.001, .017], 7964.364),
            hfs32=([3392.112, -.886, .065, .497, .783, .002, .00004, .008, -.0003, .007], 3392.588))
msum = {k_: sum(e_) for k_, (e_, t_) in mart.items()}
print('Martynenko, sum of the entries and printed total:', {k_: (round(msum[k_], 3), t_) for k_, (e_, t_) in mart.items()})
json.dump(dict(all_passed=OK[0], E6_F0_correction_ueV=corr(m, M, kp)*al**6*ueV, E6_FS_in_powers_of_mu_p_ueV=list(FS6), E6_a_mu_part_ueV=E6amu, E6_published_ueV=dict(FS=.312 - .028, hfs12=1.092, hfs32=.065),
               Martynenko=dict(entries_sum=msum, eVP_second_order=evp2_mart, printed_total={k_: t_ for k_, (e_, t_) in mart.items()}, mixing=lit['mix']), checks=RES, contributions_ueV=rows, spin_independent_ueV=SI, levels_ueV={f'2P{int(2*j)}/2,F={f}': float(e) for (j, f), e in R['ev'].items()},
               FS=R['FS'], hfs12=R['hfs12'], hfs32=R['hfs32'], mixing=R['mix'], E12_no_proton_spin=R['E12'], C_L_meV=R['CL']/1e3, C_HFS_meV=R['CH']/1e3),
          open(ROOT + '/results/muH_P_levels.json', 'w'), indent=1, default=float)
print('ALL PASS' if OK[0] else 'FAILURES'); sys.exit(0 if OK[0] else 1)
