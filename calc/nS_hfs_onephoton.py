#!/usr/bin/env python3
"""Hyperfine splitting of the 1S and 2S states of muonic hydrogen, one-photon part, relative to E_F(nS) = (8/3)(Zal)^4 m_r^3 mu_p/(m M n^3):
 (1) electronic vacuum polarization in the contact interaction and in the wave function, first order and with one- and two-loop potentials to all orders;
 (2) the same with the Dirac equation (static nucleus): relativistic correction to the eVP, alpha (Zal)^2;
 (3) c_1 and c_2 of the density at the origin.
Checks: closed form of the first order for 1S (Maron, Pantak, Pachucki, 2604.06930, Eq. (13)), densities of Ivanov et al. (0906.2632), Breit 3/2 and 17/8."""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(HERE + '/..'); __file__ = HERE + '/muH_P_levels.py'
src = open(__file__).read(); exec(src[:src.index('# ---------------------------------------------------------------- angular')])
exec(src[src.index('# ---------------------------------------------------------------- radial problem'):src.index('COUL = ')]); exec(src[src.index('def elements'):src.index('FEM = elements()')])
# wider spectral grid: v = tanh Y, lambda = 2 m_e cosh Y; S states need the tail
Y, wY = panels([0, .5, 1, 2, 3, 4.5, 6, 8, 10, 12, 14, 17, 20], 30); v = np.tanh(Y); s2 = 1/np.cosh(Y)**2; lx = 2*me*np.cosh(Y)/(al*mr)
q = np.exp(-2*Y); lg = 2*Y; rho = v**2*(1 - v**2/3); ReP = -8/9 + v**2/3 + v*(1/2 - v**2/6)*lg
f2 = v*((3 - v**2)*(1 + v**2)*(li2(-q) + 2*li2(q) + 1.5*lg*np.log((1 + v)/2) - lg*np.log(v))
        + (11/16*(3 - v**2)*(1 + v**2) + v**4/4)*lg + 1.5*v*(3 - v**2)*np.log(s2/4) - 2*v*(3 - v**2)*np.log(v) + 3/8*v*(5 - 3*v**2))
W1, W2 = al/math.pi*rho*wY, (al/math.pi)**2*(2*ReP*rho + 2/3*f2)*wY
XE = [0] + [2.**k for k in range(-26, 3)] + [6, 8, 10, 13, 16, 20, 25, 30, 36, 43, 51, 60, 70, 80, 90]
x, wx = panels(XE, 16); u_, du_ = elements(9, XE, x); Z = np.exp(-np.outer(x, lx))
pot1 = lambda W: -(Z*W).sum(1)/x


def lowest(H, N, n):
    """n-th eigenvalue of H y = E N y from the inverse problem N y = (H + N) y/(E + 1): well conditioned on a grid refined at the origin"""
    s = 1/np.sqrt(np.diag(H + N)); Ch = np.linalg.inv(np.linalg.cholesky((H + N)*np.outer(s, s))); w, y = np.linalg.eigh(Ch @ (N*np.outer(s, s)) @ Ch.T)
    y = s*(Ch.T @ y[:, -n]); return 1/w[-n] - 1, y/math.sqrt(y @ N @ y)


def state(n, vp):
    """nS with -1/x + vp: energy, |phi(0)|^2/phi_C^2(0), u^2"""
    w, g = lowest(((du_*wx) @ du_.T)/2 + (u_*wx*(-1/x + vp)) @ u_.T, (u_*wx) @ u_.T, n); g = g @ u_
    d0 = np.polyfit(x[:40], g[:40]/x[:40], 1)[-1]                          # u'(0): u/x is linear for x < 2^-24
    return w, d0*d0*n**3/4, g*g/d0**2


def contact(W, r):
    """int of the smeared contact, relative to |phi(0)|^2: sum W int lam^2 x exp(-lam x) (1 - phi^2/phi^2(0)); r = phi^2/phi^2(0) as u^2/(u'(0)^2 x^2)"""
    return float((W*lx**2*((Z*x[:, None]*(wx*(1 - r/x**2))[:, None]).sum(0) + (1 + lx*XE[-1])*np.exp(-lx*XE[-1])/lx**2)).sum())


out = {}
for n in (1, 2, 3):
    E0, d00, r0 = state(n, 0*x); V1, V2 = pot1(W1), pot1(W2); h = 1e-3
    c1 = (state(n, h*V1)[1] - state(n, -h*V1)[1])/(2*h)
    first = contact(W1, r0) + c1
    s1, s2w = state(n, V1), state(n, V1 + V2)
    allo = s2w[1]*(1 + contact(W1 + W2, s2w[2])) - 1
    c2 = ((state(n, V1)[1] + state(n, -V1)[1])/2 - 1 + (state(n, h*V2)[1] - state(n, -h*V2)[1])/(2*h))/(al/math.pi)**2
    out[n] = dict(op=contact(W1, r0), wf=c1, first=first, all_orders=allo, second=allo - first, c1=c1/(al/math.pi), c2=c2)
    if n < 3: record(f'S_basis_{n}S', abs(E0 + .5/n**2) < 1e-10 and abs(d00 - 1) < 1e-8, dE=E0 + .5/n**2, d=d00 - 1)
    record(f'Ivanov_et_al_{n}S', n > 2 or (abs(first/(al/math.pi) - {1: 2.61419, 2: 2.31451}[n]) < 2e-5 and abs(out[n]['c1'] - {1: 1.73115, 2: 1.40425}[n]) < 2e-5 and abs(out[n]['c2'] - {1: 7.2558, 2: 5.5552}[n]) < 2e-3),
           one_loop=first/(al/math.pi), two_loop=(allo - first)/(al/math.pi)**2, c1=out[n]['c1'], c2=out[n]['c2'])
    print(n, {k: float(f'{z:.7g}') for k, z in out[n].items()})
# closed form for 1S
b = lx; an = float((W1*(8/(b + 2) + (8 + 8*np.log(1 + b/2))/(b + 2)**2 - 16/(b + 2)**3)).sum())
record('eVP_first_order_1S_closed_form', abs(an - out[1]['first']) < 2e-8, closed=an, numerical=out[1]['first'])
print('Maron et al., 1S: first order 0.00607529, second 0.00006125; ours', out[1]['first'], out[1]['second'], '(their Eq. (13) integrated with their Eq. (10) gives the closed form above)')

# (2) Dirac equation, static nucleus; coupling a at fixed eVP range in Bohr radii
XD = [0] + [2.**k for k in range(-34, 3)] + [6, 8, 10, 13, 16, 20, 25, 30, 36, 43, 51, 60, 70, 80, 90]
X6, W6 = panels(XD, 14); uD, dD = elements(8, XD, X6); ZD = np.exp(-np.outer(X6, lx)); W0 = W1/(al/math.pi)*(al/math.pi)
U0, U1 = (ZD*W0).sum(1)/X6, -((1 + np.outer(X6, lx))*ZD*W0).sum(1)/X6**2
def dirac(n, a, ep):
    G, G1 = 1/X6 + ep*U0, -1/X6**2 + ep*U1; D = dD - uD/X6; E = -.5/n**2; N = (uD*W6) @ uD.T
    for _ in range(12):
        M_ = 2 + a*a*(E + G); H = (D*W6/M_) @ D.T - (uD*W6*G) @ uD.T
        w0 = E; E, y = lowest(H, N, n)
        if abs(E - w0) < 1e-13: break
    P, Q = y @ uD, y @ D/M_; return n**3*(G1*P*Q*W6).sum()/((P*P + a*a*Q*Q)*W6).sum()
als = np.array([.02, .03, .04, .05]); h = 1.
for n, br in ((1, 1.5), (2, 17/8)):
    v0 = np.array([dirac(n, a, 0.) for a in als]); vs = np.array([(dirac(n, a, h) - dirac(n, a, -h))/(2*h) for a in als])
    B = np.array([np.ones(4), als**2, als**4]).T; f0 = np.linalg.lstsq(B, v0, rcond=None)[0]; f1 = np.linalg.lstsq(B, vs, rcond=None)[0]
    out[n]['rel_evp'] = f1[1]/f0[0]*al**2; out[n]['breit'] = br*al**2
    record(f'Dirac_Breit_{n}S', abs(f0[1]/f0[0] - br) < .01, coefficient=f0[1]/f0[0]); record(f'Dirac_eVP_leading_{n}S', abs(f1[0]/f0[0]/out[n]['first'] - 1) < 1e-3, ratio=f1[0]/f0[0]/out[n]['first'])
    print(n, 'relativistic eVP, ppm', out[n]['rel_evp']*1e6)
be = 1 + lx/2; L_ = np.log(be)
cl = float((W1*((8 + 4*L_)/be + (3 + 6*L_ + 2*L_**2)/be**2 - (2 + 2*L_)/be**3)).sum())*al**2
print('closed form of 2604.06930 Eq. (33), ppm', cl*1e6)
record('relativistic_eVP_1S', abs(out[1]['rel_evp']/cl - 1) < .03, numerical=out[1]['rel_evp'], closed=cl)
EF = {n: 8/3*al**4*mr**3*mup/(m*M)*1e9/n**3 for n in (1, 2, 3)}; print('E_F, meV', EF)
json.dump(dict(all_passed=OK[0], checks=RES, E_F_meV=EF, relative=out), open(ROOT + '/results/nS_hfs_onephoton.json', 'w'), indent=1, default=float)
print('ALL PASS' if OK[0] else 'FAILURES'); sys.exit(0 if OK[0] else 1)
