#!/usr/bin/env python3
"""Does the choice of the ratio matter if the inputs reproduce the measured splitting of hydrogen? In hfs_scaling the form factors and the polarizability contribution are varied independently. Here, for each evaluation of the polarizability contribution,
the form factors are stretched in Q until Zemach term + recoil + polarizability gives the measured two-photon exchange in H. The two-photon exchange in muH is then the same for any ratio. Compared with the value and the uncertainty of the paper. Run hfs_scaling first."""
import contextlib, io, json, math, os, sys
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); src = open(ROOT + '/calc/hfs_scaling.py').read(); end = 'json.dump(dict(all_passed'; assert src.count(end) == 1
g = {'__file__': ROOT + '/calc/hfs_scaling.py', '__name__': 'hfs_scaling'}
with contextlib.redirect_stdout(io.StringIO()): exec(compile(src.split(end)[0], 'hfs_scaling.py', 'exec'), g)      # everything but the output file
L, s, me, mmu, red, hbarc, al, P, D2H, t2, lep = (g[k] for k in ('L', 's', 'me', 'mmu', 'red', 'hbarc', 'al', 'P', 'D2H', 't2', 'lep')); lm = mmu/me; pH = g['pH']; pmu = {k: g['Npol'][k] + s*pH[k] for k in pH}
S = json.load(open(ROOT + '/results/hfs_scaling.json')); U = S['lepton_mass_scaling']['unc_two_photon']['reduced_mass']; RES, OK = {}, [True]
def record(name, passed, **info):
    RES[name] = dict(passed=bool(passed), **{k: str(z) for k, z in info.items()}); OK[0] &= bool(passed); print('PASS' if passed else 'FAIL', name, info, flush=True)
def elastic(ff, c, m):
    f = (lambda Q: ff[0](Q/c), lambda Q: ff[1](Q/c)); return P*(L.recoil(f, m) - 2*al*red(m)*L.rZ(f)/hbarc), L.rZ(f)
out, dev = {}, 0.
for nm, ff in list(L.FFS.items()):
    row = {}
    for k in pH:
        a, b = .8, 1.25; fa = elastic(ff, a, me)[0] + pH[k] - D2H; assert fa*(elastic(ff, b, me)[0] + pH[k] - D2H) < 0
        for _ in range(40):
            c = (a + b)/2; f = elastic(ff, c, me)[0] + pH[k] - D2H; a, b = (c, b) if (f > 0) == (fa > 0) else (a, c)
        H_, (mu_, rz) = elastic(ff, c, me)[0] + pH[k], elastic(ff, c, mmu); tot = mu_ + pmu[k]; row[k] = (tot, rz)
        dev = max(dev, *(abs(x*D2H + (tot - x*H_) - tot) for x in (s, lm)))                                      # ratio x: x times the measured value + remainder of the same input
    z = [x[0] for x in row.values()]; out[nm] = dict(values=row, central=row[g['USED'][0]][0], half_range=(max(z) - min(z))/2); print(f"{nm:26s} {out[nm]['central']:.1f} +- {out[nm]['half_range']:.1f} ppm", {k: (round(a, 1), round(b, 4)) for k, (a, b) in row.items()})
mid = [x['central'] for x in out.values()]; half = [x['half_range'] for x in out.values()]
record('independent_of_the_ratio', dev < 1e-4, largest_difference_ppm=dev)
record('uncertainty_of_the_paper_covers_the_range', max(half) < U, half_range=max(half), paper=U)
record('value_of_the_paper_within_its_uncertainty', max(abs(x - t2['reduced_mass']) for x in mid) < U, central=(min(mid), max(mid)), paper=t2['reduced_mass'], shift_microeV=[(x - t2['reduced_mass'])*g['EF']*1e-3 for x in (min(mid), max(mid))])
# the two conditions above take the evaluations and the form factors one at a time. Varied together (with the Delta(1232) in both atoms) they can leave the uncertainty, which is a standard one and not a bound: recorded, quoted in the paper, no condition
joint = [z[0] - t2['reduced_mass'] for x in out.values() for z in x['values'].values()]; joint = dict(shift_ppm=(min(joint), max(joint)), shift_microeV=(min(joint)*g['EF']*1e-3, max(joint)*g['EF']*1e-3), outside_the_uncertainty=f'{sum(abs(z) > U for z in joint)} of {len(joint)}'); print('varied together:', joint)
json.dump(dict(all_passed=OK[0], checks=RES, joint=joint, two_photon_ppm=out, paper={k: t2[k] for k in t2}, unc_paper=U), open(ROOT + '/results/check_constrained_by_hydrogen.json', 'w'), indent=1); print('ALL PASS' if OK[0] else 'FAILURES'); sys.exit(not OK[0])
