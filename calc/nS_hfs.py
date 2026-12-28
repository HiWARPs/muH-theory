#!/usr/bin/env python3
"""Hyperfine splitting of the 1S and 2S states of muonic hydrogen: assembly of nS_hfs_onephoton, nS_hfs_twophoton, nS_hfs_selfenergy, nS_hfs_finite_size, nS_hfs_D21 (run these first).
delta_n in E_hfs(nS) = E_F/n^3 (1 + delta_n), in ppm; D21 = 8 E_hfs(2S) - E_hfs(1S) = E_F (delta_2 - delta_1)."""
import json, math, os, sys
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); sys.path.insert(0, ROOT + '/calc')
import nS_hfs_selfenergy as S, nS_hfs_D21 as D
raw = {k: z for k, z in json.load(open(ROOT + '/calc/inputs.json')).items() if isinstance(z, dict)}; inp = {k: float(z['value']) for k, z in raw.items()}; unc = {k: float(z.get('unc', 0)) for k, z in raw.items()}
al, me, m, M, mup, amu = 1/inp['alpha_inv'], inp['m_e_MeV'], inp['m_mu_MeV'], inp['m_p_MeV'], inp['mu_p'], inp['a_mu']; hbarc = inp['h_Js']/(2*math.pi)*inp['c_m_s']/inp['e_C']*1e9; mr = m*M/(m + M)
one, two, se, fsz = (json.load(open(ROOT + f'/results/nS_hfs_{k}.json')) for k in ('onephoton', 'twophoton', 'selfenergy', 'finite_size')); r1 = one['relative']; r2 = two['relative']; rs = se['relative']; RES, OK = {}, [one['all_passed'], two['all_passed'], se['all_passed'], fsz['all_passed']]
def record(name, passed, **info):
    RES[name] = dict(passed=bool(passed), **{k: str(z) for k, z in info.items()}); OK.append(bool(passed)); print('PASS' if passed else 'FAIL', name, info)
EF = 8/3*al**4*mr**3*mup/(m*M)*1e9; ln2 = math.log(2); La = math.log(al); rp = inp['r_p_fm']/hbarc; rZ = inp['r_Z_fm']/hbarc; ppm = 1e-6

# ---- D21 at (Zal)^2 E_F: closed form in y = m/(m+M), eta = mu_p, against the operator calculation
def d21(y, e): return 5/8 + y*((7/4*ln2 - 73/64)/e - 3/32 - 3/2*ln2 + (7/4*ln2 - 145/64)*e) + y*y*((7/64 - ln2/4)/e - 15/8 + 2*ln2 + (337/64 - 15/4*ln2)*e)
z = max(abs(d21(1/(1 + r), 1 + k) - D.D21(1., r, 0., k) @ [1, ln2]) for r, k in ((1., 0.), (M/m, mup - 1), (3.3, -.7), (40., 6.))); record('D21_closed_form', z < 1e-10, difference=z)
y = m/(m + M); lin = 5/8 + m/M*(-19/8 + 2*ln2 + (73/32 - 7/2*ln2)*(1 - .5/mup) + (7/8*ln2 - 145/128)*2*mup); old = 5/8 + m/M*(-9/8 + (ln2/2 - 7/32)*(1 - .5/mup) + (7/8*ln2 - 145/128)*2*mup)
print('D21 (Zal)^2 coefficient: static 0.625, first order in m/M', lin, '(older', old, '), exact masses', d21(y, mup), ' point Dirac', d21(y, 1.))
# finite size: contact r_1^2 (Foldy part is in the operators) in the second order, r_M^2 in the vertex
rE2 = rp*rp; r12 = rE2 - 3*(mup - 1)/(2*M*M); rM2 = rE2*(inp['r_M_p_fm']/inp['r_p_fm'])**2; fs21 = (al*mr)**2*(4/3*(3/2 - ln2)*r12 - rM2/4)

# ---- state-independent products of one-loop insertions, point nucleus
from nS_hfs_selfenergy import nodes, tse
def wb(K, mass):                                                               # K in muon masses; -omega-bar
    q = (K*m/mass)**2; b = np.sqrt(1 + 4/q); return np.where(q < 1e-5, al/(15*math.pi)*q, al/(3*math.pi)*(1/3 + 2*(1 - 2/q)*(b*np.arcsinh(np.sqrt(q)/2) - 1)))
K, w = nodes(1e-6, 1e6, 60); se_evp1 = al/(4*math.pi)*al/(2*math.pi)*float((w*(-8)*np.where(K > 1e-3, tse(np.maximum(K, 1e-3), 0*K)[0] + 4/np.maximum(K, 1e-3)**2, 0)*2*wb(K, me)).sum())
mu_evp = 12*al/math.pi**2*4*math.pi*float((w/K**2*wb(K, me)*wb(K, m)).sum())
Lm = math.log(m/me); lee = al**3/math.pi*((-13/6 + 2/3*ln2)*Lm + 379/72 - 14/9*ln2 - math.pi**2/18 + ln2**2/3 - 72/25*(math.gamma(.75)/math.gamma(1.25))**2*math.sqrt(me/m))
record('Maron_et_al_products', abs(se_evp1/ppm + 1.70) < .02 and abs(mu_evp/ppm - 1.17) < .02 and abs(lee/ppm + .70) < .01, ours=[round(q/ppm, 3) for q in (se_evp1, mu_evp, lee)], theirs=(-1.70, 1.17, -.70))

fns = -2*al*m*rZ; rec = inp['hfs_recoil_2gamma_ppm']*ppm + 2*al*m*rZ*m/(m + M); pol = json.load(open(ROOT + '/results/hfs_polarizability_chpt.json'))['loops']['muH']*ppm; kp = mup - 1
relfns = 4/3*(m*rp*al)**2*(0.5772156649015329 - 1 + math.log(2*m*5.274565*rp*al) + .25)
relrec = m/M*al**2/mup*(65/18 + 13/18*kp + 31/36*kp**2 - (8 + 2*kp - kp**2/4)*ln2 - (2 + 2*kp + 7/4*kp**2)*La)
d3 = al**3/math.pi*(-8/3*La*(La - math.log(4) + 281/480) + 17.1223387513 - 8/15*ln2 + 34/225) + al**3/math.pi*.77099
a21 = al/math.pi*al**2*((16/3*ln2 - 7)*La - 5.22123 + 8/15*ln2 - 7/10); a21rec = -al/math.pi*al**2*2*m/M*(16/3*ln2 - 7)*La; p21 = al**3/math.pi*m/M*(4/3*ln2 - 2)*La
fs3 = {1: (fsz['ppm']['R1'] - fsz['ppm']['R1_expansion'])*ppm}; fs3[2] = fs3[1] + (fsz['ppm']['R2'] - fsz['ppm']['R1'] - fsz['ppm']['diff_expansion'])*ppm       # static Dirac beyond (Zal)^2
T = {}
for n in (1, 2):
    o = r1[str(n)]; dens = al/math.pi*o['c1'] + (al/math.pi)**2*o['c2']; s = n - 1
    T[n] = {'a_mu': amu, 'eVP, one photon, to all orders': (1 + amu)*o['all_orders'], 'Breit': [3/2, 17/8][s]*al**2, 'al(Zal): SE + muVP': al*al*(ln2 - 5/2), 'al(Zal)^2, al^2(Zal)': d3 + s*(a21 + a21rec), 'eVP x (Zal)^2': o['rel_evp'],
            'muVP x eVP, SE x eVP': mu_evp + se_evp1 + lee, 'Zemach': fns, 'recoil, two photons': rec, 'polarizability': pol, 'eVP density x two photons': dens*(fns + rec + pol),
            'eVP in the box: Zemach': r2['evp_fns'], 'eVP in the box: recoil': r2['evp_rec'], 'muVP in the box: Zemach + recoil': r2['muvp_fns'] + r2['muvp_rec'], 'SE in the box: Zemach': rs['se_fns'], 'SE in the box: recoil': rs['se_rec'],
            '(Zal)^2 finite size': relfns + s*fs21, '(Zal)^3 finite size': fs3[n], '(Zal)^2 recoil': relrec + s*((d21(y, mup) - 5/8)*al**2 + p21), 'hVP': inp['hfs_hvp_ppm']*ppm, 'weak': inp['hfs_weak_per_mass_ratio']*m/me}
print(f"\n{'contribution, ppm of E_F/n^3':36s}{'1S':>11s}{'2S':>11s}{'2S - 1S':>10s}")
for k in T[1]: print(f'{k:36s}{T[1][k]/ppm:11.2f}{T[2][k]/ppm:11.2f}{(T[2][k] - T[1][k])/ppm:10.2f}')
d = {n: sum(T[n].values()) for n in T}; H, uH = inp['hfs_H_constraint_ppm']*ppm, unc['hfs_H_constraint_ppm']*ppm; D21 = EF*(d[2] - d[1])
print('delta, ppm', {n: round(z/ppm, 2) for n, z in d.items()}, ' with H hfs', {n: round((z + H)/ppm, 2) for n, z in d.items()}); out = {}
uD = math.sqrt((.3)**2 + (.5*a21rec/ppm)**2 + (.3*(r1['2']['rel_evp'] - r1['1']['rel_evp'])/ppm*2)**2 + (.03*2*fs21/ppm)**2 + (.5*(fs3[2] - fs3[1])/ppm)**2)*ppm         # radiative recoil constant; half of its logarithm; recoil in eVP x (Zal)^2; shape of the form factors
for n in (1, 2): out[n] = dict(E_meV=EF/n**3*(1 + d[n]), E_H_meV=EF/n**3*(1 + d[n] + H), unc_H_meV=EF/n**3*uH); print(f'E_hfs({n}S) = {out[n]["E_meV"]:.4f} meV (structure input), {out[n]["E_H_meV"]:.4f}({out[n]["unc_H_meV"]:.4f}) meV (with the H hfs)')
print(f'D21 = {D21*1e3:.3f} micro-eV, uncertainty {EF*uD*1e3:.3f};  without eVP {EF*(d[2] - d[1] - T[2]["eVP, one photon, to all orders"] + T[1]["eVP, one photon, to all orders"])*1e3:.3f};  Martynenko -120')
x, ux = inp['hfs_2S_muH_exp_meV'], unc['hfs_2S_muH_exp_meV']; e1 = 8*x - D21; print(f'2S: theory (H) - experiment = {(out[2]["E_H_meV"] - x)*1e3:.1f}({ux*1e3:.1f}) micro-eV; 1S from the measured 2S: {e1:.3f}({8*ux:.3f}) meV')
pt = al**2*(65/18 - 8*ln2 - 2*La)*(mr*mr/(m*M) - m/M); print('point Dirac proton, (Zal)^2 recoil beyond first order in m/M, 1S, ppm:', round(pt/ppm, 2), '(omitted for the physical moment; estimate 12)')
an = 22.9763 - .1621*inp['r_Z_fm'] + .0080; print('2S, Antognini et al. 2013, same r_Z:', round(an, 4))
tp = lambda a, b, c: a*inp['r_Z_fm'] + EF*(b*inp['hfs_recoil_2gamma_ppm'] + c*inp['hfs_pol_2gamma_ppm'])*ppm
h1, h2 = 183.797 + tp(-1.30653, 1.01656, 1.00402), 22.9584 + tp(-.16319, 1.01580/8, 1.00326/8); print('Hagelstein, Lensky, Pascalutsa 2305.09633, same structure input: 1S', round(h1, 4), ' 2S', round(h2, 4), ' D21, micro-eV', round((8*h2 - h1)*1e3, 1))
shift = (d[1] - (0.000869*1 ))/ppm + inp['hfs_pol_2gamma_ppm'] - pol/ppm; print('1S: ours minus Maron et al. (table, 869 ppm):', round(shift, 1), 'ppm')
json.dump(dict(all_passed=all(OK), checks=RES, E_F_meV=EF, terms_ppm={n: {k: z/ppm for k, z in T[n].items()} for n in T}, delta_ppm={n: z/ppm for n, z in d.items()}, levels=out, D21_microeV=D21*1e3, D21_unc_microeV=EF*uD*1e3, compilation_2023=dict(E1=h1, E2=h2, D21_microeV=(8*h2 - h1)*1e3), point_Dirac_recoil2_ppm=pt/ppm,
               D21_coefficient=dict(exact=d21(y, mup), first_order=lin, older=old, point_Dirac=d21(y, 1.)), fs21_ppm=fs21/ppm), open(ROOT + '/results/nS_hfs.json', 'w'), indent=1)
print('ALL PASS' if all(OK) else 'FAILURES'); sys.exit(0 if all(OK) else 1)
