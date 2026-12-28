#!/usr/bin/env python3
"""1S hyperfine splitting of hydrogen, and the prediction for muonic hydrogen (1S, 2S) constrained by it. Run H_hfs_boxes, nS_hfs and hfs_polarizability_chpt first.
Rescaling of Antognini, Hagelstein, Pascalutsa, 2205.10076, Eq. (HFSpredformula): Zemach + polarizability scale with the reduced mass; b_n, c_n are the radiative factors of the two."""
import json, math, os, sys
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); sys.path.insert(0, ROOT + '/calc')
import H_hfs_lib as L
inp, al, me, mmu, M, mup, hbarc = L.inp, L.al, L.me, L.mmu, L.M, L.mup, L.hbarc; kp = mup - 1; ln2, La = math.log(2), math.log(al); RES, OK = {}, [True]
def record(name, passed, **info):
    RES[name] = dict(passed=bool(passed), **{k: str(z) for k, z in info.items()}); OK[0] &= bool(passed); print('PASS' if passed else 'FAIL', name, info, flush=True)
muH = json.load(open(ROOT + '/results/nS_hfs.json')); one = json.load(open(ROOT + '/results/nS_hfs_onephoton.json'))['relative']; P = 1e6; CH = json.load(open(ROOT + '/results/hfs_polarizability_chpt.json'))['loops']      # polarizability: pi N loops of 2305.09633, ppm
EF = {'H': 8/3*al**4*(me*M/(me + M))**3*mup/(me*M)*inp['e_C']*1e6/inp['h_Js']/1e3, 'mu': muH['E_F_meV']}; mr = {'H': me*M/(me + M), 'mu': mmu*M/(mmu + M)}; s = mr['mu']/mr['H']
record('E_F_H', abs(EF['H'] - 1418840.091) < .02, kHz=EF['H'], Hevler_et_al=1418840.091, review='1418840.082(9)')
dexp = (inp['hfs_H_exp_kHz']/EF['H'] - 1)*P
# ---- H: terms without Zemach and polarizability, ppm
relrec = lambda m: m/M*al**2/mup*(65/18 + 13/18*kp + 31/36*kp**2 - (8 + 2*kp - kp**2/4)*ln2 - (2 + 2*kp + 7/4*kp**2)*La)*P
BY = lambda m: relrec(m) - m/M*al**2/mup*(kp/8 + 3*kp*(1 + kp)*ln2)*P
d3 = (al**3/math.pi*(-8/3*La*(La - math.log(4) + 281/480) + 17.1223387513 - 8/15*ln2 + 34/225) + al**3/math.pi*.77099)*P; d4 = -.121                    # 2602.15616, Table I
record('Bodwin_Yennie_H', abs(BY(me) - .464) < 2e-3 and abs(relrec(me) - .575) < 2e-3 and abs(d3 + 7.099) < 2e-3, BY=BY(me), new=relrec(me), d3=d3)
fsH = L.dirac_fs(me*inp['r_p_fm']/hbarc)*P; record('Dirac_finite_size_H', abs(fsH + .029) < 2e-3, ours=fsH, Hevler_et_al=-.029)
f0 = 'dipole, r_Z = 1.054'
def dens(n): return al/math.pi*one[str(n)]['c1'] + (al/math.pi)**2*one[str(n)]['c2']
densH = 2e-5
def terms(sp, name):
    """box terms of one form-factor set, ppm: Zemach (reduced mass), recoil, insertions"""
    return L.box(name, me if sp == 'H' else mmu)
def H_theory(name, rec=None):
    b = terms('H', name); r = b['rec'] if rec is None else rec
    T = {'a_e': inp['a_e']*P, 'al^2: Breit, SE': al*al*(ln2 - 1 - .75)*P, 'al^3': d3, 'al^4': d4, '(Zal)^2 recoil': relrec(me), 'muVP': b['muVP_point'] + sum(b['muVP_mr']), 'hVP': inp['hfs_H_hvp_ppm'], 'weak': inp['hfs_weak_per_mass_ratio']*P,
         '(Zal)^2 finite size': fsH, 'recoil, two photons': r*(1 + densH), 'eVP in the box: recoil': b['eVP_mr'][1], 'SE in the box: recoil': b['SE_mr'][1]}
    T['al^2: Breit, SE'] = al*al*(ln2 - 1)*P                                                                 # Breit 3/2, SE ln2 - 13/4, eVP 3/4
    bH = 1 + densH + (b['eVP_mr'][0] + b['SE_mr'][0])/b['Z']; return T, b, bH
def mu_theory(n, name, rec=None):
    """muonic hydrogen: the terms of nS_hfs without Zemach, polarizability; box terms from the form-factor set"""
    t = muH['terms_ppm'][str(n)]; b = terms('mu', name); r = b['rec'] if rec is None else rec
    keep = ('a_mu', 'eVP, one photon, to all orders', 'Breit', 'al(Zal): SE + muVP', 'al(Zal)^2, al^2(Zal)', 'eVP x (Zal)^2', 'muVP x eVP, SE x eVP', '(Zal)^2 finite size', '(Zal)^3 finite size', '(Zal)^2 recoil', 'hVP', 'weak')
    T = {k: t[k] for k in keep}; T.update({'al^4': d4, 'recoil, two photons': r*(1 + dens(n)), 'eVP in the box: recoil': b['eVP_mr'][1], 'SE in the box: recoil': b['SE_mr'][1], 'muVP in the box': sum(b['muVP_mr'])})
    return T, b, 1 + dens(n) + (b['eVP_mr'][0] + b['SE_mr'][0])/b['Z']
def predict(name, recH=None, recmu=None, dpol=0., polmu=CH['muH'], verbose=False):
    TH, bxH, bH = H_theory(name, recH); X = dexp - sum(TH.values()); out = {}
    for n in (1, 2):
        Tm, bxm, bm = mu_theory(n, name, recmu); cH, cm = 1 + densH, 1 + dens(n)
        d = sum(Tm.values()) + s*bm/bH*X - polmu*(cH*bm/bH - cm) + cm*dpol; out[n] = dict(E=EF['mu']/n**3*(1 + d/P), d=d, b=bm, ZpolE=EF['mu']/n**3*(s*bm/bH*X)/P)
    return X, bH, out
_b = L.box(f0, mmu); _t = muH['terms_ppm']['1']                                                             # the box terms of muonic hydrogen against nS_hfs
for k, z in (('eVP in the box: Zemach', _b['eVP_fns']), ('eVP in the box: recoil', _b['eVP_rec']), ('muVP in the box: Zemach + recoil', _b['muVP_fns'] + _b['muVP_rec']), ('SE in the box: Zemach', _b['SE_fns']), ('SE in the box: recoil', _b['SE_rec'])): record('muH_' + k, abs(z - _t[k]) < .02, here=z, nS_hfs=_t[k])
TH, bxH, bH = H_theory(f0, inp['hfs_H_recoil_2gamma_ppm'])
print(f"\nH 1S, ppm of E_F ({EF['H']:.3f} kHz)"); [print(f'  {k:28s}{z:12.4f}') for k, z in TH.items()]
Zem = -2*al*mr['H']*inp['r_Z_fm']/hbarc*P; pol = 1.09
print(f"  {'Zemach x b':28s}{Zem*bH:12.4f}   b = {bH:.5f}\n  {'polarizability (1.09(31))':28s}{pol:12.4f}"); tot = sum(TH.values()) + Zem*bH + pol*(1 + densH)
print(f"  {'theory':28s}{tot:12.4f}\n  {'experiment':28s}{dexp:12.4f}\n  {'experiment - theory':28s}{dexp - tot:12.4f}   (Hevler et al. 0.642)")
# 2602.15616, Table I, 0.642(330) with the same r_Z and polarizability; an error of .005 ppm in the terms of H is 0.2 micro-eV in muH 1S
record('H_theory_total', abs(dexp - tot - .642) < .005, exp_minus_theory=dexp - tot, Hevler_et_al=.642)
c = inp['hfs_H_recoil_2gamma_ppm'], inp['hfs_recoil_2gamma_ppm']; X, bH, base = predict(f0, *c); print(f'\nZ + pol in H from experiment: {X:.4f} ppm = {X*EF["H"]/P:.3f} kHz (review -54.900(71)); s b_mu/b_H X = {base[1]["ZpolE"]:.4f}, {base[2]["ZpolE"]:.5f} meV (review -1.318(2), -0.1646(2))')
print('b(muH)', {n: round(base[n]['b'], 5) for n in (1, 2)}, ' review: H', 1 + 2e-5 + .01846 - 5*al/4/math.pi, 'muH', 1.00402 + .01846 - 5*al/4/math.pi)
print(f"\n{'form factors':26s}{'1S, meV':>11s}{'2S, meV':>11s}"); allp = {}
for name in L.FFS: x, _, o = predict(name); allp[name] = (o[1]['E'], o[2]['E'], x); print(f"{name:26s}{o[1]['E']:11.4f}{o[2]['E']:11.5f}")
print(f"{'Lin et al. (recoil only)':26s}{base[1]['E']:11.4f}{base[2]['E']:11.5f}")
# ---- scaling of the elastic part under a change of the form factors: reduced mass against lepton mass
born = {k: tuple(L.box(k, m)['Z'] + L.box(k, m)['rec'] for m in (me, mmu)) for k in L.FFS}; a = np.array(list(born.values())); slope = np.polyfit(a[:, 0], a[:, 1], 1)[0]
print(f"\nelastic two-photon exchange, slope d(muH)/d(H) over the form factors: {slope:.1f};  reduced masses {s:.1f}, lepton masses {mmu/me:.1f};  spread of muH - slope*H: {np.ptp(a[:, 1] - s*a[:, 0]):.1f} and {np.ptp(a[:, 1] - mmu/me*a[:, 0]):.1f} ppm")
pols = {'Faustov et al. 2006': (2.2, 470), 'Carlson et al. 2011': (1.88, 351), 'LO BChPT 2016/2023': (.69e-12/5.86783e-6*P, 6.8e-6/.182443*P), '+ Delta 2018': (-.16, -13), 'Ruth et al. 2024': (1.09, 200.6)}
print('polarizability, muH - s H and muH - (m_mu/m_e) H, ppm:', {k: (round(z[1] - s*z[0], 1), round(z[1] - mmu/me*z[0], 1)) for k, z in pols.items()})
# ---- reproduction of the review, then the changes one at a time
rEF, rX = 1418840.082, (inp['hfs_H_exp_kHz'] - 1418840.082 - 1612.673 - .274 - .077 - 1418840.082*.99807*5.33e-6)
rb = lambda w: 1 + w + .01846 - 5*al/4/math.pi
rZ1 = EF['mu']*s*rb(.00402)/(rEF*rb(2e-5))*rX; r1 = 182.443 + 1.350 + .004 + rZ1 + EF['mu']*1.01656*846e-6; rZ2 = EF['mu']/8*s*rb(.00326)/(rEF*rb(2e-5))*rX; r2 = 22.9584 + rZ2 + EF['mu']/8*1.01580*846e-6
print(f'\nreview reproduced: Z + pol (H) = {rX:.3f} kHz, muH {rZ1:.4f}, {rZ2:.5f} meV; total {r1:.4f}, {r2:.5f} meV'); record('review_reproduced', abs(rX + 54.900) < 7.1e-3 and abs(rZ1 + 1.318) < 1e-3 and abs(r1 - 182.636) < 1e-3 and abs(r2 - 22.8134) < 2e-4, values=(rX, rZ1, r1, r2))
h1 = dict(QED=(.01457 + .21271 + .73449 + .00556 + .37465 + .00292 + .00387 + .00729 - .02484 - .00128), rec=.01752, hvp=.00356, weak=.00221, fs=0.); h2 = dict(QED=(.00258 + .02659 + .07447 + .00056 + .04828 + .00037 + .00037 + .00091 - .00311 - .00013), rec=.00185, hvp=.0006, weak=.00028, fs=-.00065)
W = {}
for n, h, r0 in ((1, h1, r1), (2, h2, r2)):
    Tm, bxm, bm = mu_theory(n, f0, c[1]); e = EF['mu']/n**3/P; q = lambda x: x/e; lam = s*rb({1: .00402, 2: .00326}[n])/rb(2e-5); t = lambda *k: sum(Tm[x] for x in k); u = lambda *k: sum(TH[x] for x in k); rf = {1: 1.01656, 2: 1.01580}[n]; dn = dens(n)
    rows = {'recoil, two photons: 846, 5.33 -> 837.6, 5.269': (rf*(837.6 - 846), .99807*(5.269 - 5.33)), 'radiative corrections of the recoil (SE added)': (t('recoil, two photons', 'eVP in the box: recoil', 'SE in the box: recoil') - rf*837.6, u('recoil, two photons', 'eVP in the box: recoil', 'SE in the box: recoil') - .99807*5.269),
            '(Zal)^2 recoil': (t('(Zal)^2 recoil') - q(h['rec']), relrec(me) - BY(me)), 'finite size beyond Zemach': (t('(Zal)^2 finite size', '(Zal)^3 finite size') - q(h['fs']), fsH), 'muVP with finite size': (t('muVP in the box'), TH['muVP'] - .274/rEF*P),
            'hVP': (t('hVP') - q(h['hvp']), TH['hVP'] - .077/rEF*P), 'QED of a point proton, weak': (t('a_mu', 'eVP, one photon, to all orders', 'Breit', 'al(Zal): SE + muVP', 'al(Zal)^2, al^2(Zal)', 'eVP x (Zal)^2', 'muVP x eVP, SE x eVP', 'al^4', 'weak') - q(h['QED'] + h['weak']), u('a_e', 'al^2: Breit, SE', 'al^3', 'al^4', 'weak') - (1612.673/rEF*P - BY(me))),
            'E_F of H': (0., (EF['H'] - rEF)/rEF*P)}
    W[n] = {k: (z[0]*e*1e3, z[1], (z[0] - lam*z[1])*e*1e3) for k, z in rows.items()}; tbl = {1: 182.443 + 1.350 + .004, 2: 22.9584}[n]; sumh = EF['mu']/n**3 + sum(h.values()); W[n]['rounding of the published table'] = ((sumh - tbl)*1e3, 0., (sumh - tbl)*1e3)
    W[n]['radiative factor of the polarizability (c instead of b)'] = (0., 0., -CH['muH']*((1 + densH)*bm/bH - 1 - dn)*e*1e3)
    rest = (base[n]['E'] - r0)*1e3 - sum(z[2] for z in W[n].values()); W[n]['radiative factors of the Zemach term (SE at finite mass)'] = (0., 0., rest)
    print(f"\n{n}S: review {r0:.4f} -> {base[n]['E']:.4f} meV;  change in muH (micro-eV), change in H (ppm), effect on the prediction (micro-eV)"); [print(f'  {k:58s}{z[0]:9.2f}{z[1]:10.4f}{z[2]:9.2f}') for k, z in W[n].items()]
est = {1: 0, 2: 0}; lamr = s*base[1]['b']/bH; chk = EF['mu']/P*(X*s)*(base[1]['b']/bH - rb(.00402)/rb(2e-5))*1e3; print('  Zemach factors directly:', round(chk, 2), 'micro-eV'); record('change_table_closes', abs(chk - W[1]['radiative factors of the Zemach term (SE at finite mass)'][2]) < .05, direct=chk, remainder=W[1]['radiative factors of the Zemach term (SE at finite mass)'][2])
# ---- uncertainties of the constrained 1S prediction, micro-eV
u1 = {'polarizability, not scaling with m_r (largest recent pair, 17 ppm)': 17, 'recoil at (Zal)^2: (m/M)^2 and finite size (2604.06930, 12 ppm each)': 12*math.sqrt(2), 'form factors in the recoil (half of the spread)': (max(z[0] for z in allp.values()) - min(z[0] for z in allp.values()))/2/EF['mu']*P, 'finite size at al^3': 2}
U = math.sqrt(sum(z*z for z in u1.values()))*EF['mu']/P*1e3; print('\nuncertainty, micro-eV:', {k: round(z*EF['mu']/P*1e3, 2) for k, z in u1.items()}, ' total', round(U, 2))
print(f"prediction: 1S {base[1]['E']:.4f}({U/1e3:.4f}) meV, 2S {base[2]['E']:.5f}({U/8e3:.5f}) meV;  2S - experiment {(base[2]['E'] - inp['hfs_2S_muH_exp_meV'])*1e3:.1f}(5.1) micro-eV;  D21 {(8*base[2]['E'] - base[1]['E'])*1e3:.1f} micro-eV")
rzH = inp['r_Z_fm']*(X - CH['H']*(1 + densH))/(Zem*bH); print(f"from H: r_Z = {rzH:.4f} fm for the chiral polarizability {CH['H']:.2f} ppm, recoil unchanged (2305.09633: 1.010(9));  polarizability(H) = {(X - Zem*bH):.3f} ppm for r_Z = 1.054, scaled to muH {s*(X - Zem*bH):.0f} ppm")
# ---- separate Zemach and polarizability from H and muH (exact scaling with m_r): error of the polarizability(muH) for 1 ppm in muH 1S
det = lambda bm, cm, bh, ch: bm*ch - bh*cm
for nm, z in (('review', (rb(.00402), 1.00402, rb(2e-5), 1 + 2e-5)), ('here', (base[1]['b'], 1 + dens(1), bH, 1 + densH))): dd = det(*z); print(f"  {nm}: b_mu c_H - b_H c_mu = {dd:.2e}; 1 ppm in muH gives {abs(z[2]/dd):.0f} ppm in the polarizability(muH), {abs(z[3]/dd)/abs(Zem*s)*100:.0f} per cent in r_Z")
cs = {n: 1 + dens(n) for n in (1, 2)}; dt = det(base[1]['b'], cs[1], bH, 1 + densH)
# ---- why one factor serves both terms: b = (1 + w)(1 + eps), w from the wave function (the same for both terms), eps from the loop (the same in both atoms)
bracket = lambda b1, bn, c1, cn: c1*bn/b1 - cn
F = dict(loop={k: {a: x[k + '_mr'][0]/x['Z'] for a, x in (('H', bxH), ('muH', _b))} for k in ('eVP', 'SE')}, bracket={n: bracket(bH, base[n]['b'], 1 + densH, 1 + dens(n)) for n in (1, 2)}, bracket_review={n: bracket(rb(2e-5), rb(w), 1 + 2e-5, 1 + w) for n, w in ((1, .00402), (2, .00326))}, ratio=base[1]['b']/bH, shift_ppm=s*X*(base[1]['b']/bH - 1), shift_review_ppm=s*rX/rEF*P*(rb(.00402)/rb(2e-5) - 1), loop_ppm=s*X*(bH - 1 - densH)/bH)
record('factorization', abs(F['loop']['eVP']['H'] - F['loop']['eVP']['muH']) < 1e-9 and all(abs(F['bracket_review'][n] + (rb(0) - 1)*(w - 2e-5)/rb(2e-5)) < 1e-12 and abs(F['bracket_review'][n] - z) < .5e-5 for n, w, z in ((1, .00402, -6e-5), (2, .00326, -5e-5))), **F)
json.dump(dict(factorization=F, c_factors=dict(H=1 + densH, muH=cs), separation=dict(determinant=dt, pol_ppm_per_ppm=abs(bH/dt), r_Z_per_cent_per_ppm=abs((1 + densH)/dt)/abs(Zem*s)*100), mu_terms_ppm={n: mu_theory(n, f0, c[1])[0] for n in (1, 2)}, uncertainty_microeV=U, r_Z_from_H_fm=rzH, all_passed=OK[0], checks=RES, E_F_H_kHz=EF['H'], H_terms_ppm=TH, H_Zemach_b=bH, H_exp_ppm=dexp, H_theory_ppm=tot, Zpol_H_ppm=X, Zpol_H_kHz=X*EF['H']/P, prediction={n: base[n] for n in base}, by_form_factors=allp, slope=slope, scale=s, polarizability=pols, review=dict(E1=r1, E2=r2), changes=W), open(ROOT + '/results/H_hfs.json', 'w'), indent=1)
print('ALL PASS' if OK[0] else 'FAILURES'); sys.exit(0 if OK[0] else 1)
