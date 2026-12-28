#!/usr/bin/env python3
"""The part of Zemach term + recoil that does not scale from H to muonic H, as a function of the Zemach radius: hfs_scaling.py (one-dimensional integrals of arXiv:2604.06930) against the forward amplitude with explicit Dirac matrices
and a photon mass (nS_hfs_recoil_twophoton.py). Three shapes of the form factors at two radii. Run hfs_scaling first."""
import json, math, os, sys
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); sys.path.insert(0, ROOT + '/calc')
import nS_hfs_recoil as N, H_hfs_lib as L
Z = json.load(open(ROOT + '/results/hfs_scaling.json'))['single_radius']; RES, OK = {}, [True]
def record(name, passed, **info):
    RES[name] = dict(passed=bool(passed), **{k: str(z) for k, z in info.items()}); OK[0] &= bool(passed); print('PASS' if passed else 'FAIL', name, info, flush=True)
red = lambda m: m*L.M/(m + L.M); s = red(L.mmu)/red(L.me)
def part(mod, m):          # ppm of E_F; mod: lengths in units of 1/m_r of muonic H, converted to those of the atom
    k = red(m)/N.mr; q = mod if mod[0] == 3 else mod[:2] + tuple(x/k for x in mod[2:]); return N.two(m/L.M, q, (.01,))[0]*L.al*1e6
left = {(k, rz): part(q, L.mmu) - s*part(q, L.me) for (k, rz), q in N.SH.items()}; lo, hi = N.RZ2; sl = {k: (left[k, hi] - left[k, lo])/(hi - lo) for k in dict.fromkeys(k for k, _ in left)}
ref = Z['slope_ppm_per_fm']['reduced_mass']; at = [left[k, hi] for k in sl]
record('slope', all(abs(x/ref - 1) < .03 for x in sl.values()), here=sl, hfs_scaling=ref); record('value_at_the_radius_of_the_form_factors', max(abs(x - Z['value_at_r_Z_form_factors']) for x in at) < 3., here=at, from_2208_04025=Z['value_at_r_Z_form_factors'])
json.dump(dict(all_passed=OK[0], checks=RES), open(ROOT + '/results/check_zemach_radius_slope.json', 'w'), indent=1); print('ALL PASS' if OK[0] else 'FAILURES'); sys.exit(not OK[0])
