#!/usr/bin/env python3
"""Two-photon exchange in the 1S hyperfine splitting of H and muonic H with several parametrizations of the proton form factors, and its radiative corrections in H.
Delta_recoil: Born two-photon exchange minus the Zemach term with the reduced mass (2208.04025, Eq. (Deltarecoilintegrand); same integrand as nS_hfs_twophoton, tested there against traces).
Form factors: dipole with r_Z = 1.054 fm; standard dipole 0.71 GeV^2; Bradford, Bodek, Budd, Arrington (hep-ex/0602017); Arrington, Melnitchouk, Tjon (0707.1861)."""
import json, math, os, sys
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); sys.path.insert(0, ROOT + '/calc')
import nS_hfs_selfenergy as S
inp = S.inp; al, me, mmu, M, mup = 1/inp['alpha_inv'], inp['m_e_MeV'], inp['m_mu_MeV'], inp['m_p_MeV'], inp['mu_p']; hbarc = S.hbarc; kap = mup - 1
RES, OK = {}, [True]
def record(name, passed, **info):
    RES[name] = dict(passed=bool(passed), **{k: str(z) for k, z in info.items()}); OK[0] &= bool(passed); print('PASS' if passed else 'FAIL', name, info, flush=True)
from H_hfs_lib import FFS, F12, rZ, recoil, Trec, Q, w, L0, wb
s = (mmu/(mmu + M))/(me/(me + M)); out = {}; print(f"{'form factors':26s}{'r_Z, fm':>9s}{'rec H':>9s}{'rec muH':>9s}{'muH - s H':>11s}   (s = ratio of reduced masses = {s:.3f}), ppm")
for k, f in FFS.items(): z = rZ(f); a, b = recoil(f, me)*1e6, recoil(f, mmu)*1e6; out[k] = (z, a, b, b - s*a); print(f'{k:26s}{z:9.4f}{a:9.4f}{b:9.2f}{b - s*a:11.2f}')
a, b = inp['hfs_H_recoil_2gamma_ppm'], inp['hfs_recoil_2gamma_ppm']; print(f"{'Antognini et al. 2022':26s}{1.054:9.4f}{a:9.4f}{b:9.2f}{b - s*a:11.2f}\n{'review (5.33, 846)':26s}{'':9s}{5.33:9.4f}{846:9.2f}{846 - s*5.33:11.2f}")
record('r_Z_dipole', abs(out['dipole, r_Z = 1.054'][0] - 1.054) < 1e-4)

# ---- radiative corrections in H (dipole)
C = al/(8*math.pi*mup/3)*16/3; f = FFS['dipole, r_Z = 1.054']; F1, F2 = F12(f, Q); GG = f[0](Q)*f[1](Q)*mup; H = {}
for nm, mp in (('eVP', me), ('muVP', mmu)):
    h = 2*wb(Q, mp); T = Trec(Q, F1, F2, me); x = me/(me + M)
    H[nm + '_fns'] = C*float((w*4*me/Q**2*(GG - mup)*h).sum()); H[nm + '_rec'] = -C*float((w/Q*(T - (0 if nm == 'eVP' else 4*mup*me/Q*x))*h).sum())
H['muVP_point'] = .75*al*al*me*M/(me + M)/mmu; r0 = S.parts(M/me, kap, math.sqrt(L0)/me, 3e7, 1e-3); r1 = S.parts(M/me, kap, math.sqrt(L0)/me, 3e6, 1e-3); H['SE_fns'], H['SE_rec'] = r0[1], r0[2]
S.SGN = -1; H['SE_rec_printed_sign'] = S.parts(M/me, kap, math.sqrt(L0)/me, 3e7, 1e-3)[2]; S.SGN = 1
for k, z in H.items(): print(f'  H {k:22s}{z*1e6:10.4f} ppm')
record('SE_upper_limit', abs(r0[2] - r1[2]) < 1e-9 and abs(r0[1] - r1[1]) < 1e-9, two=(r0, r1))
for k, t, e in (('eVP_fns', -.725, 1e-3), ('eVP_rec', -.032, 1e-3), ('muVP_point', .193, 1e-3), ('muVP_fns', -.121, 1e-3), ('muVP_rec', -.001, 1e-3), ('SE_fns', .115, 1e-3), ('SE_rec_printed_sign', .104, 2e-3)): record('Maron_et_al_H_' + k, abs(H[k]*1e6 - t) < e, ours=round(H[k]*1e6, 4), theirs=t)
json.dump(dict(all_passed=OK[0], checks=RES, form_factors={k: dict(zip(('r_Z_fm', 'recoil_H_ppm', 'recoil_muH_ppm', 'difference_ppm'), z)) for k, z in out.items()}, scale=s, H_relative=H), open(ROOT + '/results/H_hfs_boxes.json', 'w'), indent=1)
print('ALL PASS' if OK[0] else 'FAILURES'); sys.exit(0 if OK[0] else 1)
