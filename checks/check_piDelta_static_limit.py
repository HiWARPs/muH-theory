#!/usr/bin/env python3
"""Static limit of the pi Delta loops of calc/muH_polarizability_chpt.py: nucleon mass X M, M_Delta = X M + Delta, X -> infinity at fixed Q, Coulomb factor physical. There the loops need no counterterm.
Reference, other formalism and other authors: C. Peset, A. Pineda, Nucl. Phys. B 887 (2014) 69 (1406.4524), Eq. (Epol): pi Delta loop 9.25 micro-eV in 2P - 2S, with their g_piNDelta = h_A/2 = 1.05, F_pi = 92.5 MeV, Delta = 293.728 MeV."""
import json, math, os, sys
from multiprocessing import get_context
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); F = ROOT + '/calc/muH_polarizability_chpt.py'; s = open(F).read().split("if __name__ == '__main__'")[0]
for a, b in (('h = 1e-3;', 'h = 1e-3*HX;'), ('C2 = np.array([.03, .12, .25, .4, .55, .7, .82])', 'C2 = np.array([.04, .2, .45, .67, .84])')): assert s.count(a) == 1, a; s = s.replace(a, b)      # step of the wave-function derivative grows with M
G = {'__name__': 'module', '__file__': F}; exec(s, G); M0, De = G['M'], 293.728; G.update(hA=2.10, fpi=92.5, mpi=139.57018); G['U'], G['WU'] = G['gl'](5, [0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, .05, .15, .4, .7, .9, .98, .998, 1]); G['V'], G['WV'] = G['gl'](5, [0, .0003, .003, .03, .2, .5, .8, .97, .997, .9997, 1])
LQ, WQ = G['gl'](4, np.log([20, 50, 120, 250, 450, 775, 1300, 2500, 6000])); Q = np.exp(LQ); G['Q'] = Q; G['QA'], G['WA'] = np.r_[G['ql'], Q], np.r_[G['wl']*G['ql'], WQ*Q]; N, K = len(G['C2']), 4; X0 = lambda q: 10 if q < 60 else 20 if q < 300 else 50 if q < 1300 else 150        # larger X at small Q: lost to rounding
def job(a):
    q, X = a; M = M0*X; G.update(HX=X, M=M, MD=M + De); L.ms = {'pi': (G['mpi']/1e3)**2, 'L': ((M + De)/1e3)**2}; L.c = -4/3*G['hA']**2/(4*(G['fpi']/1e3)**2*((M + De)/1e3)**2)/(16*math.pi**2)*4*math.pi*G['al']/1e3; return L.T(q, q*np.sqrt(G['C2']))
if __name__ == '__main__':
    L = G['Loop']('D')
    with get_context('fork').Pool(12) as p: r = np.array(p.map(job, [(q, X0(q)*2**k) for q in Q for k in range(K)], chunksize=1)).reshape(len(Q), K, -1)
    E = {}
    for n in (4, 3):                                                                                                      # terms 1, 1/X, ln X/X, 1/X^2
        T = [np.linalg.solve(np.stack([X**0, 1/X, np.log(X)/X, 1/X**2], 1)[:, :n], y[K - n:])[0].reshape(2, N) for q, y in zip(Q, r) for X in [X0(q)*2.**np.arange(K - n, K)]]
        d = G['density'](np.array(T)).sum(1); per = d[-len(Q):]/WQ; q = Q[-6:]; c = np.linalg.lstsq(np.stack([1/q, np.log(q/1e3)/q, 1/q**2], 1), per[-6:], rcond=None)[0]; E[n] = float(d.sum() + (c[0] + c[1]*(math.log(6) + 1))/6e3 + c[2]/2/6e3**2)     # rest above 6 GeV
    ok = abs(E[4]/-9.25 - 1) < .01 and abs(E[4] - E[3]) < .05; print('PASS' if ok else 'FAIL', f'static limit of the pi Delta loops: {E[4]:.3f} micro-eV (three terms in the extrapolation: {E[3]:.3f}); Peset, Pineda: -9.25')
    json.dump(dict(all_passed=ok, E_2S_microeV=E[4], three_terms=E[3], Peset_Pineda_1406_4524=-9.25), open(ROOT + '/results/check_piDelta_static_limit.json', 'w'), indent=1); print('ALL PASS' if ok else 'FAILURES'); sys.exit(0 if ok else 1)
