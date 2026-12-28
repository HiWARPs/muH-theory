"""Blind test of the extrapolation to zero photon mass in nS_hfs_recoil.py. The form with lam ln^3 lam was chosen on the samples of that script, so it is tested here on new ones.
Equal masses, point particles, seeds 601-650, FITS and limit() unchanged; passes if |c - c(positronium)| < 2.5 u and u < 0.02, u = stat and extrapolation in quadrature.
The largest pull of the control variates is printed for information; it was not part of the criterion. python3 calc/nS_hfs_recoil_blind.py [sample]"""
import json, math, sys
import nS_hfs_recoil as R
R.SAMP = R.ROOT + '/results/nS_hfs_recoil_blind_samples'
R.CONF = {'equal_masses_new': (1., [R.PT], ((.25, range(601, 611)), (.0625, range(611, 621)), (.04, range(621, 651))))}
if __name__ == '__main__':
    if 'sample' in sys.argv[1:]: R.sample()
    ds, L, z, pull = R.curve('equal_masses_new', 0); v, e, f = R.limit(ds); u = math.hypot(e, f); ok = bool(abs(v - R.c_ps) < 2.5*u and u < .02); pl = float(max(abs(p).max() for p in pull))
    json.dump(dict(passed=ok, c=v, stat=e, extrapolation=f, reference=R.c_ps, largest_pull_control_variates=pl), open(R.ROOT + '/results/nS_hfs_recoil_blind.json', 'w'), indent=1)
    print(f'c = {v:.4f}({u:.4f}), reference {R.c_ps:.4f}, {abs(v - R.c_ps)/u:.2f} u; largest pull of the control variates {pl:.2f}'); print('PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
