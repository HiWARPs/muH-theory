#!/usr/bin/env python3
"""Limit of a heavy nucleon of the pi N loop contribution to the hfs: the difference between muonic and ordinary hydrogen must go over to the heavy-baryon result of Peset and Pineda, 1612.05206, Eq. (pol):
c_4,pol(mu) - c_4,pol(e) = 0.17(9), quoted in the comment of the source as 0.17269, with g_A = 1.2723 and F_pi = 92.5 MeV (1406.4524, table of constants). Normalisation from their Eqs. (EFermi) and (c4peHF ff.): dE/E_F = 3 al m c_4/(2 pi M mu_p), that is c_4 = delta/3.
Nucleon masses 8, 16, 32 M: beyond 64 M the cross sections lose their digits to cancellations at large s, and the sum over energies has to extend further."""
import json, math, os, sys
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); src = open(ROOT + '/calc/hfs_polarizability_chpt.py').read().split("if __name__")[0]; old = 'gA, fpi, mpi = 1.27, 92.21, 139.57'; assert src.count(old) == 1
def diff(f, grid='nodes(1e-4, 1e5, 40)'):
    """delta(mu) - delta(e) divided by 3 f^2, for the nucleon mass scaled by f; Delta = al m/(2 pi mu_p M) delta"""
    G = {'__name__': 'module', '__file__': ROOT + '/calc/hfs_polarizability_chpt.py'}; new = src.replace(old, f'M *= {f}; gA, fpi, mpi = 1.2723, 92.5, 139.57').replace('QMAX = 1e7', f'QMAX = {1e7*f}').replace('nodes(1e-4, 1e5, 40)', grid); exec(new, G)
    d = {m: float((G['wq']*sum(G['density'](m))).sum()) for m in (G['me'], G['mmu'])}; return (d[G['mmu']] - d[G['me']])/f**2/3, G
v = {f: diff(f)[0] for f in (8, 16, 32)}; wide = diff(32, 'nodes(1e-4, 1e6, 46)')[0]; phys, G = diff(1)
a, b = 2*v[16] - v[8], 2*v[32] - v[16]; lim = b + (b - a)/3                                                # terms 1/M and 1/M^2 removed
pre = 3*G['al']*G['mmu']/(2*math.pi*G['mup']*G['M'])*1e6                                                    # c_4 to ppm of E_F in muonic H at the physical nucleon mass
print('c_4(mu) - c_4(e) at 8, 16, 32 M:', v, ' wider energy range at 32 M:', wide, ' 1/M removed:', a, b, ' limit:', lim, ' Peset and Pineda: 0.1727;  in ppm: limit', pre*lim, ' physical nucleon mass', pre*phys)
ok = abs(lim - .17269) < 2e-3 and abs(wide - v[32]) < 1e-3; print('ALL PASS' if ok else 'FAILURES')
json.dump(dict(all_passed=ok, c4_difference=v, wide=wide, limit=lim, Peset_Pineda=.17269, ppm_heavy=pre*lim, ppm=pre*phys), open(ROOT + '/results/check_hfs_heavy_baryon.json', 'w'), indent=1); sys.exit(0 if ok else 1)
