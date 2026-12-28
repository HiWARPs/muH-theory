#!/usr/bin/env python3
"""How the published predictions for the 1S hfs of muonic hydrogen use the measured splitting of hydrogen, tested by reproducing their numbers. Run hfs_scaling first.
Peset, Pineda 1612.05206: a contact term 4 m_r^3 al^5 c_4/(pi M^2), in units of E_F 3 al m c_4/(2 pi M mu_p), proportional to the lepton mass; c_4(muH) = c_4(H) + difference from chiral perturbation theory.
Maron et al. 2604.06930: the whole two-photon exchange is scaled with m_mu/m_e, the remainder is recoil + polarizability. Our calculation with the same multiplier and their input must give their result.
Tomalak 1709.06544, 1808.09204: the two-photon exchange without radiative corrections is scaled with the reduced masses; for unknown radiative corrections al times the two-photon exchange is allowed in H and in muH, added as independent.
Hagelstein et al. 2305.09633, Ruth et al. 2406.18738: no scaling; r_Z from H, polarizability calculated in both atoms, inserted in the formula of 2205.10076 for muH; the errors are added as independent."""
import json, math, os, sys
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); inp = json.load(open(ROOT + '/calc/inputs.json')); S = json.load(open(ROOT + '/results/hfs_scaling.json')); RES, OK = {}, [True]
v, u = (lambda k: inp[k]['value']), (lambda k: inp[k]['unc'])
def record(name, passed, **info):
    RES[name] = dict(passed=bool(passed), **{k: str(z) for k, z in info.items()}); OK[0] &= bool(passed); print('PASS' if passed else 'FAIL', name, info, flush=True)
al, me, mmu, M, mup = 1/v('alpha_inv'), v('m_e_MeV'), v('m_mu_MeV'), v('m_p_MeV'), v('mu_p'); EF = json.load(open(ROOT + '/results/nS_hfs.json'))['E_F_meV']; EFH = json.load(open(ROOT + '/results/H_hfs.json'))['E_F_H_kHz']
unit = lambda m: 3*al*m/(2*math.pi*M*mup)*1e6                                                               # c_4 = 1 in ppm of E_F
muVP = al*math.pi/2*mup*M/mmu                                                                               # muon vacuum polarization in H, part of c_4(H) but not of c_4(muH)
tpe = (v('lit_PP_c4_H') + v('lit_PP_c4_difference') - muVP)*unit(mmu)*EF*1e-6
record('Peset_Pineda_contact_term', abs(v('lit_PP_c4_H')*unit(me)*EFH*1e-6 + 46.94) < .01 and abs(tpe - v('lit_PP_TPE_1S_meV')) < 1e-3, H_kHz=v('lit_PP_c4_H')*unit(me)*EFH*1e-6, muH_meV=tpe)
PP = v('lit_PP_c4_difference')*unit(mmu), u('lit_PP_c4_difference')*unit(mmu); mar = v('lit_Maron_recoil_difference_ppm') + v('lit_Maron_pol_difference_ppm'), math.hypot(u('lit_Maron_recoil_difference_ppm'), u('lit_Maron_pol_difference_ppm'))
ours = S['E_by_multiplier']['lepton_mass']['1'] + EF*1e-6*(v('lit_Maron_pol_difference_ppm') - S['lepton_mass_scaling']['N_pol_mid'] - S['recoil']['change'] - S['N_pion'][0] - S['N_three_photon'][0])      # their polarizability, (Zal)^2 terms at first order in m/M, no pion exchange, no inelastic three-photon exchange
diff = (ours - EF*(1 + 1.002e-3))*1e3; record('Maron_reproduced', abs(diff) < 1, ours_meV=ours, difference_microeV=diff)                                             # delta_corr = 0.001 002(30), before rounding of E
EB = S['E_by_multiplier']; steps = dict(polarizability=(S['lepton_mass_scaling']['N_pol_mid'] - v('lit_Maron_pol_difference_ppm'))*EF*1e-3, mass_dependence=S['recoil']['change']*EF*1e-3, pion=S['N_pion'][0]*EF*1e-3, three_photon=S['N_three_photon'][0]*EF*1e-3, multiplier=(EB['reduced_mass']['1'] - EB['lepton_mass']['1'])*1e3)     # from their result to ours, one after the other, micro-eV
record('Maron_to_ours', abs(diff + sum(steps.values()) - (S['E1_meV'] - v('lit_hfs_1S_Maron_meV'))*1e3) < .5, **steps)                                               # 0.5: rounding of the published value
for nm, E, dE in (('HLP', v('lit_hfs_1S_HLP_meV'), u('lit_hfs_1S_HLP_meV')), ('Ruth', v('lit_hfs_1S_Ruth_meV'), u('lit_hfs_1S_Ruth_meV'))):
    e = 183.797 - 1.30653*v(f'lit_{nm}_r_Z_fm') + EF*1e-6*(1.01656*v('hfs_recoil_2gamma_ppm') + 1.00402*v(f'lit_{nm}_pol_muH_ppm'))                                 # 2305.09633, Eq. (1stheoryreview)
    d = math.sqrt(.007**2 + (1.30653*u(f'lit_{nm}_r_Z_fm'))**2 + (EF*1.00402e-6*u(f'lit_{nm}_pol_muH_ppm'))**2); rz = u(f'lit_{nm}_pol_H_ppm')*EFH*1e-6/54.430      # error of r_Z due to the polarizability in H
    corr = abs(u(f'lit_{nm}_pol_muH_ppm') - S['s']*u(f'lit_{nm}_pol_H_ppm')); record(nm + '_r_Z_from_H', abs(e - E) < 1e-3 and round(d, 3) == dE and abs(rz - u(f'lit_{nm}_r_Z_fm')) < 2e-4, E_meV=e, unc_meV=d, r_Z_unc_from_pol_fm=rz, pol_unc_if_correlated_ppm=corr)
tH = al*abs(v('lit_Tomalak_TPE_H_kHz'))/EFH*1e6*S['s']*EF*1e-3; tmu = al*abs(v('lit_Tomalak_TPE_muH_microeV')); t0 = u('lit_Tomalak_TPE_muH_microeV'); tt = math.hypot(tH, tmu, t0)      # micro-eV
record('Tomalak_uncertainty', abs(math.hypot(tH, t0) - 9.0) < .3 and abs(tt - u('lit_hfs_1S_Tomalak_meV')*1e3) < .5, allowance_H=tH, allowance_muH=tmu, rest=t0, total=tt, share_of_the_allowances=1 - (t0/tt)**2)
json.dump(dict(all_passed=OK[0], checks=RES, Tomalak_allowances_microeV=(tH, tmu), PP_remainder_ppm=PP, Maron_remainder_ppm=mar, Maron_difference_microeV=diff, Maron_to_ours_microeV=steps), open(ROOT + '/results/check_published_predictions.json', 'w'), indent=1); print('ALL PASS' if OK[0] else 'FAILURES'); sys.exit(0 if OK[0] else 1)
