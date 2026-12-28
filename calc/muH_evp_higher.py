#!/usr/bin/env python3
"""Lamb shift of muonic hydrogen, 2P1/2 - 2S1/2: three contributions of electronic vacuum polarization (eVP) of higher order.
1. Muon self-energy in the Coulomb + eVP potential, al^2 (Zal)^4: 2212.13782, equation of Sec. "Muon self-energy combined with the eVP", with the Bethe logarithms of checks/bethe_uehling.
   Checked term by term against Ohayon, Jentschura, 2409.18308, who correct the older -0.00254 meV.
2. Relativistic correction with two loops, al^2 (Zal)^4: Breit-Pauli Hamiltonian H4(V) of 2212.13782, Eq. (37), in the gauge where the Coulomb exchange is static, for V = Coulomb + one loop + two loops on the exact wave functions in V.
3. Three loops, al^3 (Zal)^2: 1/(1 + Pi) expanded, second and third order perturbation theory from muH_lamb_shift, Pi with one and two loops from their spectral functions,
   the irreducible three-loop Pi by the method of Baikov, Broadhurst, hep-ph/9504398: Pade approximants in the conformal variable with the three known moments, the threshold and the high-energy limits (the latter of hep-ph/9606230 for two electron loops). Checked class by class against Kinoshita, Nio, hep-ph/9812442, and 0905.4471.
The finite elements and the one- and two-loop potentials are those of muH_lamb_shift.py."""
import json, math, os, sys
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); t = open(ROOT + '/calc/muH_lamb_shift.py').read(); exec(t[:t.index('# ---- point-like nucleus')]); RES.clear(); aP = al/P; z2, z3, l2 = P**2/6, 1.2020569031595943, ln(2)
# ---- 1. muon self-energy
bl = json.load(open(ROOT + '/checks/bethe_uehling/routeB_results.json')); A5 = al*al**4*mr**3/(8*P*m*m)*meV; Lg = 10/9 + 4/3*ln(m/(mr*al**2))
cS, cP = w1 + lapl(d0[0], W1, 1), lapl(d0[1], W1, 0)                                                             # relative change of <lap V>, in units of the Coulomb value in 2S
so = lambda a: av(1/x**3 + a*V1[1], solve(a*V1[0], 1)[1])*24; cN = series(lambda a: so(a) - 1)[0]                 # <V'/r> in 2P, relative
se = {k: dict(contact=A5*Lg*c_, bethe=-4/3*A5*bl[k]['linear'], spin_orbit=A5*n_) for k, c_, n_ in (('2S', cS, 0), ('2P', cP, -m/(6*mr)*cN))}; SE = sum(se['2P'].values()) - sum(se['2S'].values())
OJ = dict(V61S=3.08601, V61P=-2.32702e-2, N60P=2.13804e-2, L60S=11.2836, L60P=-1.45598e-2); us = dict(V61S=4/3*cS/aP, V61P=4/3*cP/aP, N60P=cN/12/aP, L60S=bl['2S']['linear']/aP, L60P=bl['2P']['linear']/aP)   # 2409.18308, Tables I-III, Eq. (31): <s.L> N60 with <s.L> = -2
record('SE_coefficients_of_Ohayon_Jentschura', all(abs(us[k]/OJ[k] - 1) < 2e-5 for k in OJ), ours={k: float(f'{z:.6g}') for k, z in us.items()}); record('SE_total', abs(SE + .002715) < 6e-7, ours=SE, Ohayon_Jentschura=-.002715, table_of_2212_13782=-.00254)
SEall = -A5*Lg*(org(solve(V1[0], 0)[1], V1) - 1 + lapl(solve(V1[0], 0)[1], W1, org(solve(V1[0], 0)[1], V1)) - lapl(solve(V1[0], 1)[1], W1, 0)) - 4/3*A5*(bl['2P']['delta'] - bl['2S']['delta']) + A5*(-m/(6*mr))*(so(1) - 1)
print(f'1. muon self-energy with eVP: {SE:.6f} meV; one-loop potential to all orders {SEall:.6f}\n   ', se)
# ---- 2. relativistic correction, V = Coulomb + a V1 + b V2
def state(a, b, l):
    vp = a*V1[0] + b*V2[0]; T = K + (u*wx*(l*(l + 1)/2/x**2 - 1/x + vp)) @ u.T + N; s = 1/np.sqrt(np.diag(T)); Ch = np.linalg.inv(np.linalg.cholesky(T*np.outer(s, s))); y = np.linalg.eigh(Ch @ (N*np.outer(s, s)) @ Ch.T)[1]
    c_ = s*(Ch.T @ y[:, -2 + l]); g = c_ @ u; nn = math.sqrt((g*g*wx).sum()); return -.125 + (U0[l]*vp*g*wx).sum()/(U0[l]*g*wx).sum(), g/nn, (c_ @ du)/nn
def rel(a, b, l, m1=m, m2=M):
    """<H4(V)> without the spin of the proton, in units of m_r^3 (Zal)^4/m^2-type factors: returns m_r (Zal)^4 x number"""
    e, g, dg = state(a, b, l); W = a*W1 + b*W2; V = np.array([-1/x, 1/x**3]) + a*V1[:2] + b*V2[:2]; r2 = (dg - g/x)**2; av_ = lambda f: float((f*g*g*wx).sum()); o = org(g*g, V - np.array([-1/x, 1/x**3])) if l == 0 else 0
    lap = .5*(o + lapl(g*g, W, o)); A, B = -V[0], x*x*V[1]; lE = lx**2*EX*W; q1, q2 = lE.sum(1), (lE*lx).sum(1)*x                        # V = -A, r V' = B; q1 = sum lam^2 e/x, q2 = sum lam^3 e
    oo = float(((A + B)*r2*wx).sum()) + l*(l + 1)*av_(A/x**2)                                                                             # p_i [A delta_ij + n_i n_j B] p_j
    y1, y2, y = mr/m1, mr/m2, mr*mr/(m1*m2); return -(y1**3 + y2**3)/2*av_((e - V[0])**2) + (y1**2 + y2**2)/8*lap - 2*(y1**2/4 + y/2)*l*av_(V[1]) - y/2*oo - y/4*av_(q1 - q2/2)
u4 = mr*al**4*meV; R_ = lambda a, b, **k: (rel(a, b, 1, **k) - rel(a, b, 0, **k))*u4; r00 = R_(0, 0); rl = series(lambda a: R_(a, 0) - r00); r2V = series(lambda b: R_(0, b) - r00)[0]; REL = rl[1] + r2V; full2 = R_(1, 1) - r00 - rl[0]
record('Breit_Coulomb', abs(r00 - J('muH_recoil')['LambShift_meV']) < 1e-6, here=r00); record('relativistic_one_loop', abs(rl[0] - J('muH_evp_cross')['frozen_split']['relativistic_eVP_Lamb_meV']) < 2e-7, here=rl[0], covariant_calculation=J('muH_evp_cross')['frozen_split']['relativistic_eVP_Lamb_meV'])
record('relativistic_two_loops', abs(full2 - (.018933 - .018759)) < 2e-6 and abs(REL - .000173) < 2e-6, first_order_in_two_loop_potential=r2V, second_order_in_one_loop_potential=rl[1], sum=REL, to_all_orders=full2, independent_check=.000174, Korzinin_et_al=.000173)
print(f'2. relativistic correction with two loops: {REL:.6f} meV')
# ---- 3. three loops
q = np.exp(np.linspace(ln(1e-5), ln(1e5), 6001)); wq = np.gradient(np.log(q))*q; rhoq = (1 - q*q)/(1 + q*q)**4 - (1 - 3*q*q + 2*q**4)/(1 + q*q)**4; b = me/(mr*al); zz = -q*q/(4*b*b)       # q in Bohr units; Fourier transforms of |2P|^2 - |2S|^2; z = q^2/4 m_e^2 < 0
E_ = lambda d: float((-4*P*d*rhoq*wq).sum())/(2*P**2)*unit                                                         # shift for V -> V (1 + d(q))
W2i = W2 - aP**2*2*G['ReP']*G['rho']*G['wY']; Pi1, Pi2 = (-q*q*(1/(q[:, None]**2 + lx**2) @ w_) for w_ in (W1, W2i))      # spacelike: Pi < 0
record('moments_of_one_and_two_loops', abs((W1/lx**2).sum()*4*b*b/aP/(4/15) - 1) < 1e-10 and abs((W2i/lx**2).sum()*4*b*b/aP**2/(82/81) - 1) < 1e-8, two_loops=(W2i/lx**2).sum()*4*b*b/aP**2); record('momentum_space', abs(E_(-Pi1) - one) < 2e-6 and abs(E_(-Pi2 + Pi1**2) - two) < 1e-6, one_loop=E_(-Pi1), two_loops=E_(-Pi2 + Pi1**2))
lc = (1 - 8/5*l2)*z2; z5, w_ = 1.0369277551433699, (1 - np.sqrt(1 - zz))/(1 + np.sqrt(1 - zz)); mm_ = np.array([(-1)**(k - 1)*4*k for k in range(1, 6)], float)          # z = 4 w/(1 + w)^2 = 4 w - 8 w^2 + 12 w^3 ...
C1L = [lc + 22781/6912*z3 - 8687/3456, 6/7*lc + 4857587/184320*z3 - 223404289/7464960, 16/21*lc + 33067024499/206438400*z3 - 885937890461/4644864000]                 # one electron loop
C2L = [8/15*z2 + 203/864*z3 - 11407/11664, 16/35*z2 + 14203/73728*z3 - 1520789/1658880, 128/315*z2 + 12355/55296*z3 - 83936527/93312000]                                    # two electron loops
C2 = [82/81, 449/675, 249916/496125]                                                                                # two loops
def in_w(C):
    """coefficients of w, w^2, w^3 for sum C_n z^n"""
    zs = np.concatenate([[0], mm_[:3]]); p, s = np.array([1., 0, 0, 0]), np.zeros(4)
    for c_ in C: p = np.convolve(p, zs)[:4]; s = s + c_*p
    return s[1:]
def rational(tay, L, Mm, extra=()):
    """[L/M] approximant in w from Taylor coefficients at w = 0 and values at other points"""
    row, rhs = [], []
    for i, s_ in enumerate(tay): row.append([float(i == k) for k in range(L + 1)] + [-(tay[i - k] if i >= k else 0.) for k in range(1, Mm + 1)]); rhs.append(s_)
    for p_, v_ in extra: row.append([p_**k for k in range(L + 1)] + [-v_*p_**k for k in range(1, Mm + 1)]); rhs.append(v_)
    y = np.linalg.solve(np.array(row), np.array(rhs)); return lambda w: sum(y[k]*w**k for k in range(L + 1))/(1 + sum(y[L + k]*w**k for k in range(1, Mm + 1)))
# one electron loop: method of Baikov and Broadhurst, their Eqs. (P), (M); logarithms and the threshold singularity removed, limits at z -> -infinity and z -> 1 imposed
cn = lambda n: math.gamma(n + 2)/(math.gamma(n + 2.5)/math.gamma(.5)); r_ = lambda s: 1.5*(5/8 - l2)*z2 + s; Rn = [r_(41/96*z3 + 35/48*z5 + 911/384), r_(1065/256*z3 - 15/8*z5 + 307/256), r_(113905/36864*z3 + 35551/55296), r_(34003109/1179648*z3 - 7229411363/238878720), r_(33067024499/167772160*z3 - 6144308789323/26424115200)]
Mn = [r*cn(n) for n, r in enumerate(Rn, -1)]; gk = [math.gamma(k + 1)*math.gamma(1.5)/math.gamma(k + 1.5) for k in range(7)]                                                    # G(z) = 2F1(1, 1; 3/2; z)
gg = np.convolve(gk, gk)[:7]; H_ = 9/4*gg + 31/16*np.array(gk) + 229/32*np.array(gk[1:] + [0]); H_ = H_ - np.concatenate([[0], H_[:-1]])        # series of (1 - z) G (9 G/4 + 31/16 + 229/32z) without the pole
H_[0] -= 229/32*gk[0]; mom = [C1L[n - 1] + 4*C2[n - 1] + H_[n] for n in (1, 2, 3)]; record('data_of_Baikov_Broadhurst', all(abs(p_/q_ - 1) < 1e-9 for p_, q_ in zip(mom, Mn[2:])) and abs(H_[0] - 173/96) < 1e-12, from_moments=mom, from_R=Mn[2:])
tP = np.concatenate([[0], in_w(mom)]) + np.array([Mn[1], 0, 0, 0]); f_ = np.convolve([1, -1], [1, -2, 3, -4])[:4]; tP = np.convolve(tP, f_)[:4]; ends = ((-1., Mn[0]/2), (1., P**5/48))      # (1 - w)/(1 + w)^2 [Pi~(z) - Pi~(inf)]
Gz = np.arcsinh(np.sqrt(-zz))/np.sqrt(zz*zz - zz); strip = (1 - zz)*Gz*(9/4*Gz + 31/16 + 229/32/zz) - 229/32/zz - 173/96
def one_loop3(L, Mm, ex=ends, t_=tP): return rational(t_, L, Mm, ex)(w_)*(1 + w_)**2/(1 - w_) - Mn[1] - 4*Pi2/aP**2 - strip
# two electron loops: the same with the limit z -> -infinity of Chetyrkin, Kuehn, Steinhauser, hep-ph/9606230, Eq. (pim2f2), mu = m; no threshold singularity. K = (1 - z) G
bb = 11/6 - 4/3*z3; a0, a1 = -307/216 - 8/3*z2 + 545/144*z3, -10/3 - 4*z2 + 4*z3; c1_, c2_, c3_, c4_ = -2/3, 2*bb, -8/3, 4 + bb; Kk = np.array(gk) - np.concatenate([[0], gk[:-1]]); K2 = np.convolve(Kk, Kk)[:7]
S_ = c1_*K2[:6] + c2_*Kk[:6] + c3_*K2[1:] + c4_*Kk[1:]; inf, inf1 = a0 + S_[0], a1 + bb/2 + c3_ + c4_; tF = np.convolve(np.concatenate([[-inf], in_w([4*C2L[n - 1] - S_[n] for n in (1, 2, 3)])]), [1, -2, 3, -4])[:4]
Kz = (1 - zz)*Gz; stripF = c1_*Kz**2 + c2_*Kz + (c3_*Kz**2 + c4_*Kz - c3_ - c4_)/zz - S_[0]
def two_loop3(L, Mm, ex=((-1., -inf1/4),)): return (rational(tF, L, Mm, ex)(w_)*(1 + w_)**2 + inf + stripF)/4
u3 = unit*aP**3; big = q > 2e-3; safe = lambda f: np.where(big, f, 0.)                                                       # below q = 2e-3/a_B the stripped terms cancel numerically; the region contributes < 1e-9
T3 = {'one electron loop': {o: E_(-safe(one_loop3(*o)))/unit for o in ((3, 2), (2, 3))}, 'eVP in the two-loop diagrams': {o: E_(-safe(two_loop3(*o)))/unit for o in ((2, 2), (3, 1), (1, 3))}}; T3['eVP in the two-loop diagrams'][2, 1] = E_(-safe(two_loop3(2, 1, ())))/unit; T3['one electron loop'][2, 2] = E_(-safe(one_loop3(2, 2, ends[:1])))/unit
cl = {'one-loop, cubed': E_(-Pi1**3)/u3, 'one-loop x two-loop in one photon': E_(2*Pi1*Pi2)/u3, 'eVP in the two-loop diagrams': T3['eVP in the two-loop diagrams'][2, 2], 'one electron loop': T3['one electron loop'][3, 2]}
mix = lambda h=.05: (tot(h*V1[0] + h*V2[0]) - tot(h*V1[0] - h*V2[0]) - tot(-h*V1[0] + h*V2[0]) + tot(-h*V1[0] - h*V2[0]))/(4*h*h); cl['second order'] = mix()/u3; cl['third order'] = c[2]/u3
KN = {'one-loop, cubed': (.0062534, 6e-7), 'one-loop x two-loop in one photon': (.046250, 2e-6), 'eVP in the two-loop diagrams': (.013626, 2e-6), 'one electron loop': (.0174149, 3e-6), 'second order': (.009166 + .024805, 4e-6), 'third order': (.0011681, 2e-7)}
for k, (a, e) in KN.items(): record('three_loops: ' + k, abs(cl[k] - a) < 3*e + 2e-4*a, ours=cl[k], literature=a, pade={str(o): z for o, z in T3[k].items()} if k in T3 else '')
E3 = sum(cl.values())*u3; first3 = sum(z for k, z in cl.items() if 'order' not in k)*u3; dP = max(abs(z - cl[k]) for k in T3 for z in T3[k].values())*u3
print(f'3. three loops: {E3:.6f} meV, of it one photon {first3:.6f}; spread of the approximants {dP:.1e} meV'); record('three_loops', abs(E3 - .00752) < 6e-6, ours=E3, table_of_2212_13782=.00752)
json.dump(dict(all_passed=OK[0], checks=RES, muSE_eVP_meV=SE, muSE_eVP_all_orders_meV=SEall, muSE_parts=se, relativistic_two_loops_meV=REL, relativistic_two_loops_parts=dict(two_loop_potential=r2V, one_loop_squared=rl[1], all_orders=full2), three_loops_meV=E3, three_loops_classes=cl, three_loops_pade_spread_meV=dP), open(ROOT + '/results/muH_evp_higher.json', 'w'), indent=1); print('ALL PASS' if OK[0] else 'FAILURES'); sys.exit(0 if OK[0] else 1)
