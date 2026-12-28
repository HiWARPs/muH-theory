#!/usr/bin/env python3
"""Lamb shift E(2P1/2) - E(2S1/2) of muonic hydrogen: the budget of Pachucki, Lensky, Hagelstein, Li Muli, Bacca, Pohl (2212.13782, Table I), every line recalculated where we can, and the proton radius.
own:      eVP with one and two loops from the wave functions in the full potential (finite elements); relativistic eVP, (Zal)^4 and (Zal)^5 recoil, (Zal)^5 recoil with eVP from muH_evp_cross, muH_recoil, muH_recoil5, muH_evp_recoil5;
          contact terms with eVP (muVP, hVP, finite size) with the exact density at the origin.
          three-loop eVP, relativistic two-loop eVP, muon self-energy in the eVP potential from muH_evp_higher; light-by-light from muH_lbl; elastic two- and three-photon exchange with the proton from muH_structure.
formula:  evaluated here from the published expression, with our Bethe logarithms.
taken:    polarizability of the proton in the two-photon exchange (inelastic part, subtraction function) and eVP in it; inelastic three-photon exchange, not included, covered by the uncertainty.
2P constants of the CREMA analysis from muH_P_levels."""
import json, math, os, sys
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); J = lambda f: json.load(open(f'{ROOT}/results/{f}.json')); RES, OK = {}, [True]
def record(name, passed, **info):
    RES[name] = dict(passed=bool(passed), **{k: str(z) for k, z in info.items()}); OK[0] &= bool(passed); print('PASS' if passed else 'FAIL', name, info, flush=True)
raw = {k: z for k, z in json.load(open(ROOT + '/calc/inputs.json')).items() if isinstance(z, dict)}; inp = {k: float(z['value']) for k, z in raw.items() if z.get('value') is not None}
al, me, m, M, amu = 1/inp['alpha_inv'], inp['m_e_MeV'], inp['m_mu_MeV'], inp['m_p_MeV'], inp['a_mu']; hbarc = inp['h_Js']/(2*math.pi)*inp['c_m_s']/inp['e_C']*1e9; mr = m*M/(m + M); meV = 1e9; P = math.pi; ln = math.log
# ---- eVP: Coulomb + one loop + two loops, wave functions on finite elements refined towards r = 0
t = open(ROOT + '/calc/muH_P_levels.py').read(); G = dict(np=np, math=math, me=me, al=al, mr=mr)
exec(t[t.index('def panels'):t.index('FEM = elements()')].replace('XE = [0] + [2.**k for k in range(-6, 3)]', 'XE = [0] + [2.**k for k in range(-24, 3)]').replace('panels([0, .5, 1, 2, 3, 4.5, 6, 9], 40)', 'panels([0, .5, 1, 2, 3, 4.5, 6, 9, 13, 18], 40)'), G)
x, wx, V1, V2 = (G[k] for k in ('x', 'wx', 'V1', 'V2')); u, du = G['elements'](11, G['XE'], x); unit = mr*al**2*meV
N = (u*wx) @ u.T; K = ((du*wx) @ du.T)/2; U0 = {0: x*(1 - x/2)*np.exp(-x/2)/math.sqrt(2), 1: x**2*np.exp(-x/2)/math.sqrt(24)}
def solve(vp, l):
    """shift of the n = 2 level from the Coulomb value, normalised density; vp in units m_r al^2"""
    T = K + (u*wx*(l*(l + 1)/2/x**2 - 1/x + vp)) @ u.T + N; s = 1/np.sqrt(np.diag(T)); Ch = np.linalg.inv(np.linalg.cholesky(T*np.outer(s, s))); w, y = np.linalg.eigh(Ch @ (N*np.outer(s, s)) @ Ch.T)      # 1/(E + 1): well conditioned on the fine mesh
    g = (s*(Ch.T @ y[:, -2 + l])) @ u; g = g/math.sqrt((g*g*wx).sum()); return (U0[l]*vp*g*wx).sum()/(U0[l]*g*wx).sum(), g*g
def series(f, h=.05):
    """coefficients of h, h^2, h^3 in f(lam) by a symmetric fit"""
    z = np.array([-3, -2, -1, 1, 2, 3])*h; return np.linalg.solve(np.array([z**k for k in range(1, 7)]).T, np.array([f(a) for a in z]))
d0 = {l: solve(0*x, l)[1] for l in (0, 1)}; av = lambda f, d: float((f*d*wx).sum())
record('Coulomb', abs(av(1/x**2, d0[0]) - .25) < 1e-8 and abs(av(1/x**3, d0[1])*24 - 1) < 1e-8, r2_2S=av(1/x**2, d0[0]))
one = av(V1[0], d0[1] - d0[0])*unit; two = av(V2[0], d0[1] - d0[0])*unit; tot = lambda v: (solve(v, 1)[0] - solve(v, 0)[0])*unit
c = series(lambda a: tot(a*V1[0])); full = tot(V1[0] + V2[0]); mixed = full - tot(V1[0]) - two
record('one_loop', abs(one - 205.00738) < 2e-5 and abs(c[0] - one) < 1e-4, here=one, first_order_from_series=c[0]); record('two_loops', abs(two + c[1] - 1.65885) < 2e-4, first_order=two, iterated=c[1], sum=two + c[1])
print(f'  third order in the one-loop potential {c[2]:.6f}, with both potentials, beyond second order {mixed:.6f} meV, 0.00215 of it one-loop x two-loop (part of the three-loop line)')
org = lambda d, v: 2*av(1/x**2 + v[1]*x, d)/.5                                                              # |phi(0)|^2 = m_r <V'>/(2 pi), relative to Coulomb
W1, W2, lx = G['W1'], G['W2'], G['lx']; EX = np.exp(-np.outer(x, lx))/x[:, None]
def lapl(d, W, o):
    """<lap V_VP> relative to 4 pi Zal |phi(0)|^2 (Coulomb), u'(0)^2 = 1/2: under the spectral integral lap(-e^{-lx x}/x) = 4 pi delta - lx^2 e^{-lx x}/x; o = |phi(0)|^2, relative"""
    return float((W*(.5*o - lx**2*((d*wx) @ EX))).sum())/.5
dS2, dP2 = solve(V1[0] + V2[0], 0)[1], solve(V1[0] + V2[0], 1)[1]
w1 = series(lambda a: org(solve(a*V1[0], 0)[1], a*V1) - 1)[0]; l1 = lapl(d0[0], W1, 1) - lapl(d0[1], W1, 0); e1 = w1 + l1      # wave function; propagator
eV = w1 + 2*l1                                                                                                # two different VP loops in one photon: both orderings, 1/(1 + w_e + w_mu) -> 2 w_e w_mu; Eq. (44) of 2212.13782
o2 = org(dS2, V1 + V2); eall = o2 + lapl(dS2, W1 + W2, o2) - lapl(dP2, W1 + W2, 0) - 1                          # relative change of the contact term r^2/6 <lap V> in 2S - 2P
record('origin_identity', abs(org(d0[0], 0*V1) - 1) < 1e-8); print(f'  contact term with eVP: first order {e1:.6f}, all orders with two loops {eall:.6f} relative to the Coulomb value')
# ---- point-like nucleus
k0 = J('muH_recoil5')['bethe_logs']; kS, kP = float(k0['2S']['computed']), float(k0['2P']['computed']); A5 = al*al**4*mr**3/(8*P)*meV; A6 = al**6*mr**3/8*meV; r = m/M; Lm = ln(m/me); z3 = 1.2020569031595943
SE_S = A5/m**2*(10/9 - 4/15 - 4/3*kS + 4/3*ln(m/(mr*al**2))); SE_P = A5/m**2*(-m/(6*mr) - 4/3*kP)
F1 = -.75*z3 - 4819/5184 - 49*P**2/432 + P**2/2*ln(2) + Lm**2/9 - 29/108*Lm + P**2/54 + 395/1296; F2 = .75*z3 + 197/144 + P**2/12 - P**2/2*ln(2) + Lm/3 - 25/36
hi, lbl, st = J('muH_evp_higher'), J('muH_lbl'), J('muH_structure'); assert all(z['all_passed'] is True for z in (hi, lbl, st))
muVP = 4/15*A5/m**2; gh = .6746; cross, rec4, rec5, ev5 = J('muH_evp_cross')['frozen_split'], J('muH_recoil')['LambShift_meV'], J('muH_recoil5')['muH_Lamb_recoil5_meV'], J('muH_evp_recoil5')['lamb_2P_minus_2S']['total_meV']
B = {   # line: (here, 2212.13782 Table I, origin)
 'eVP, one loop': (one, 205.00738, 'own'), 'eVP, two loops': (two + c[1], 1.65885, 'own'), 'eVP, three loops': (hi['three_loops_meV'], .00752, 'own'), 'light-by-light eVP': (lbl['total_meV'], -.00089, 'own'),
 '(Zal)^4 recoil': (rec4, .05747, 'own'), 'relativistic, one-loop eVP': (cross['relativistic_eVP_Lamb_meV'], .01876, 'own'), 'relativistic, two-loop eVP': (hi['relativistic_two_loops_meV'], .00017, 'own'),
 'muon SE and VP, al(Zal)^4': (SE_P - SE_S, -.66345, 'formula'), 'muon SE and VP, al(Zal)^5': (-A5/m**2*al*4*P*(139/128 + 5/192 - ln(2)/2), -.00443, 'formula'),
 'muon VP with eVP': (muVP*eV, .00013, 'own'), 'muon SE with eVP': (hi['muSE_eVP_meV'], -.00254, 'own'), '(Zal)^5 recoil': (rec5, -.04497, 'own'), '(Zal)^5 recoil with eVP': (ev5, .00014, 'own'),
 'proton SE': (-4/3*A5/M**2*(ln(M/(mr*al**2)) - kS + kP), -.00992, 'formula'), 'muon two-loop form factors, VP': (al**6*mr**3/(8*P**2)*meV*(-F2/(3*m*mr) - (4*F1 + F2 - 82/81)/m**2), -.00158, 'formula'),
 '(Zal)^6 recoil': (-m*m/M*al**6/8*(1/3 + 4*ln(2) - 3.5)*meV, .00009, 'formula'), 'radiative recoil': (A6/(m*M)*1.36449, .00022, 'formula'),
 'hVP': (gh*muVP, .01136, 'formula'), 'hVP with eVP': (gh*muVP*eV, .00009, 'own')}
REF = {'muon SE with eVP': (-.002715, 'Ohayon, Jentschura, 2409.18308, who correct the value in the table')}
for k, (a, b, o) in B.items(): record(k, k == '(Zal)^5 recoil with eVP' or abs(a - REF.get(k, (b,))[0]) < 1.6e-5, here=round(a, 6), table=b, origin=o, **({'compared_with': REF[k]} if k in REF else {}))
Q, Qt = sum(z[0] for z in B.values()), sum(z[1] for z in B.values()); record('table_sums', abs(Qt - inp['E_L_QED_PLHKPAH_meV']) < 1.1e-4, sum=Qt)
C0 = -al**4*mr**3/12*meV/hbarc**2; C = C0*(1 + eall); record('finite_size', abs(C0 + 5.1975) < 1e-4 and abs(C0*e1 + .0282) < 2e-4, leading=C0, eVP_first=C0*e1, all_orders=C, table=inp['E_L_r2_PLHKPAH_meV_fm2'])
NS, NSR, NSt = st['terms_meV'], st['terms_with_polarizability_of_the_review_meV'], st['table_meV']; ns, nsR, nst = (sum(z.values()) for z in (NS, NSR, NSt)); uns = math.sqrt(raw['E_L_NS_PLHKPAH_meV']['unc']**2 - raw['E_2S_sub_meV']['unc']**2 - raw['E_2S_inel_meV']['unc']**2 + st['two_photon_2S']['polarizability_unc']**2); record('nuclear_structure_sum', abs(nst - inp['E_L_NS_PLHKPAH_meV']) < 1e-9 and all(abs(NSR[k] - NSt[k]) < 6e-5 for k in NSR), here_with_polarizability_of_the_review=nsR, table=nst, here=ns)
OF = J('offforward_tpe'); assert OF['all_passed'] is True; off = OF['Lamb_microeV']*1e-3; nh, unh = ns + off, math.hypot(uns, OF['Lamb_unc_microeV']*1e-3)      # off-forward two-photon exchange, alpha_E1 and beta_M1: not in 2212.13782 (Coulomb distortion 0.0, three photons elastic only)
# ---- radius
Eexp, uexp = inp['E_L_muH_exp_meV'], raw['E_L_muH_exp_meV']['unc']; PL = J('muH_P_levels'); dC = (PL['C_L_meV'] - 8.8123)*1e3; dE = -dC                                                # nu_s/4 + 3 nu_t/4 = E_L + C_L
rad = lambda q, c_, n_, e: math.sqrt((q + n_ - e)/-c_); r_t = rad(inp['E_L_QED_PLHKPAH_meV'], inp['E_L_r2_PLHKPAH_meV_fm2'], nst, Eexp); r_h = rad(Q, C, nh, Eexp + dE*1e-3); uQ = math.sqrt(.00027**2 + .00002**2)
sig = lambda *u_: math.sqrt(sum(z*z for z in u_))/(2*abs(C)*r_h); record('radius_of_the_review', abs(r_t - .84060) < 2e-5, here=r_t)
print(f"\n{'line':42s}{'here':>12s}{'2212.13782':>13s}{'diff, micro-eV':>16s}  origin"); [print(f'{k:42s}{a:12.5f}{b:13.5f}{(a-b)*1e3:16.3f}  {o}') for k, (a, b, o) in B.items()]
print(f"{'point nucleus':42s}{Q:12.5f}{Qt:13.5f}{(Q-Qt)*1e3:16.3f}\n{'coefficient of r_p^2, meV/fm^2':42s}{C:12.5f}{inp['E_L_r2_PLHKPAH_meV_fm2']:13.5f}\n{'nuclear structure, of it off-forward ' + format(off, '.5f'):42s}{nh:12.5f}{inp['E_L_NS_PLHKPAH_meV']:13.5f}")
print(f'2P constant 8.8123 -> {PL["C_L_meV"]:.6f} meV: E_L(exp) {dE:+.3f} micro-eV\nr_p = {r_h:.5f}({sig(uexp, unh, uQ)*1e5:.0f}) fm: experiment {sig(uexp)*1e5:.0f}, nuclear structure {sig(unh)*1e5:.0f}, QED {sig(uQ)*1e5:.0f};  published 0.84060(39), with the table {r_t:.5f}')
own = sum(1 for z in B.values() if z[2] == 'own'); json.dump(dict(all_passed=OK[0], checks=RES, budget={k: dict(here=a, table=b, origin=o) for k, (a, b, o) in B.items()}, point_nucleus=Q, point_nucleus_table=Qt, C=C, C_leading=C0, contact_eVP=dict(first=e1, all=eall), third_order=dict(one_loop=c[2], mixed=mixed), structure=NS, structure_table=NSt, polarizability_meV=-st['two_photon_2S']['polarizability'], r_p_with_polarizability_of_the_review=rad(Q, C, nsR + off, Eexp + dE*1e-3), off_forward_meV=off, structure_sum=nh, structure_unc=unh, r_p_without_off_forward=rad(Q, C, ns, Eexp + dE*1e-3), E_exp_shift_microeV=dE, r_p=r_h, r_p_unc=sig(uexp, unh, uQ), r_p_table=r_t), open(ROOT + '/results/muH_lamb_shift.json', 'w'), indent=1)
print('ALL PASS' if OK[0] else 'FAILURES'); sys.exit(0 if OK[0] else 1)
