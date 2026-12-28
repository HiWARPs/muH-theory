"""Route B driver: Delta ln k0 (all orders and linear in eps) for muH 2S, 2P.
usage: python3 routeB_run.py [fine]"""
import sys, math, json
import mpmath as mp
import numpy as np
from routeB_collocation import inputs, uehling_U, bethe, Grid

p = inputs()
eps, bR, bM = p['eps'], p['beta_red'], p['beta_mu']

# self-check of the Uehling function against direct quadrature over z
mp.mp.dps = 30
w = lambda z: mp.sqrt(z * z - 1) / z ** 2 * (1 + 1 / (2 * z * z))
for lam in (1e-15, 1e-3, 0.7, 30.0):
    U, U1 = uehling_U(np.array([lam]))
    pts = [mp.mpf(2) ** j for j in range(0, int(mp.log(60 / lam, 2)) + 1)] + [mp.inf]  # log-spaced splits
    Ue = mp.quad(lambda z: w(z) * mp.exp(-lam * z), pts)
    U1e = mp.quad(lambda z: z * w(z) * mp.exp(-lam * z), pts)
    assert abs(U[0] / Ue - 1) < 1e-13 and abs(U1[0] / U1e - 1) < 1e-12, (lam, U, Ue, U1, U1e)

fine = len(sys.argv) > 1 and sys.argv[1] == 'fine'
g = Grid(N=26, ratio=1.6, dlin=2.5) if fine else Grid()
nq = 28 if fine else 20
print('grid', g.n, 'nq', nq, 'eps', eps, 'beta_red', bR, 'beta_mu', bM, flush=True)
res = {}
for st in ('2S', '2P'):
    runs = {'C': (0.0, bR), '+1': (eps, bR), '+h': (eps / 2, bR), '-h': (-eps / 2, bR), '-1': (-eps, bR)}
    if not fine:
        runs['+1_betamu'] = (eps, bM)
    r = {}
    for k, (e, b) in runs.items():
        o = bethe(st, e, b, g, nq=nq)
        r[k] = o['lnk0']
        print(st, k, repr(o['lnk0']), 'E', repr(o['E']), 'idchk', o['identity_check'],
              'bound', [(b_[0], b_[1]) for b_ in o['bound']], flush=True)
    f = lambda k: r[k] - r['C']
    lin = (8 * (f('+h') - f('-h')) - (f('+1') - f('-1'))) / 6  # = eps * d lnk0/d eps  (O(eps^5) error)
    quad = (f('+1') + f('-1')) / 2  # eps^2 c2 + O(eps^4)
    res[st] = dict(C=r['C'], CU=r['+1'], delta=f('+1'), linear=lin, nonlinear=f('+1') - lin, even_part=quad,
                   delta_betamu=(r['+1_betamu'] - r['C']) if '+1_betamu' in r else None)
    print(st, res[st], flush=True)
json.dump(res, open('routeB_results%s.json' % ('_fine' if fine else ''), 'w'), indent=1)
