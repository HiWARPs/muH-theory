"""Two-photon recoil in the hfs of H and muonic H with the proton form factors fitted in the project "zeta expansion" (v-polynomial and z expansion).
Needs the folder of that project next to Bound_states; not part of run_all. The coefficients used are copied to results/check_recoil_zeta_fits.json.
A: H_hfs_lib.recoil (2604.06930, Eq. (50)), Cauchy transforms by Gauss-Jacobi quadrature. B: 2208.04025, Eq. (Deltarecoilintegrand), hypergeometric functions, 30 digits, other grid.
Errors: covariance of the fits (local, without truncation and normalization errors)."""
import csv, json, math, os, sys
import mpmath as mp
import numpy as np
sys.dont_write_bytecode = True
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); ZP = os.path.normpath(ROOT + '/../../zeta expansion'); sys.path[:0] = [ROOT + '/calc', ZP + '/tools']
import H_hfs_lib as L
import refit_form_factors as ff, compute_atomic_moments as cam
al, me, mmu, M, hbarc = L.al, L.me, L.mmu, L.M, L.hbarc; red = lambda m: m*M/(m + M); s = red(mmu)/red(me); v = {k: z['value'] for k, z in L.inp.items() if isinstance(z, dict)} if isinstance(L.inp.get('mu_p'), dict) else L.inp
TS, TV = 9*ff.MPI**2, 4*ff.MPI**2; KS, KV = ff.KAPPA - 1.91304273, ff.KAPPA + 1.91304273; RES = {}; OK = [True]
def record(name, ok, **kw): RES[name] = dict(passed=bool(ok), **kw); OK[0] &= bool(ok); print(('PASS ' if ok else 'FAIL ') + name, kw)
def rows(p): return list(csv.DictReader(open(p)))
P1 = {'v': [('c', 2., 1.5, TV), ('d', 3., .5, TV)], 'z': [('u', 2., None, TV), ('v', 3., None, TV)]}                          # proton only: F1, F2/kappa
J1 = {k: [('F1S', 2., 4., TS), ('F1V', 2., 1.5, TV), ('F2S', 3., 4., TS), ('F2V', 3., 1.5, TV)] for k in 'vz'}
def load(folder, rep, joint=False):
    """list of channels (alpha, beta, cut, coefficients, map from the fitted parameters) and the covariance"""
    d = f'{ZP}/files/{folder}/' + (('v_polynomial' if rep == 'v' else 'z_expansion') + '/' if joint else ''); out = []; n0 = 0
    t = rows(d + ('coefficients.csv' if joint else ('jacobi' if rep == 'v' else 'z') + '_coefficients.csv'))
    for nm, a, b, cut in (J1 if joint else P1)[rep]:
        r = [q for q in t if (q['channel'] == nm if joint else q['parameter'].startswith(nm + '['))]; c = np.array([float(q['value']) for q in r]); free = [i for i, q in enumerate(r) if q['status'] == 'free']; fixed = [i for i, q in enumerate(r) if q['status'] == 'fixed']
        if rep == 'v': off, T, _ = ff.affine_coefficients(a, b, free, float(c[0]) if fixed else None, len(c) - 1)
        else: off, T, fr, _ = ff.z_affine_coefficients(int(2*a), len(c) - int(2*a), float(c[0]) if fixed else None); assert fr == free
        res = np.abs(off + T @ c[free] - c).max()/np.abs(c).max(); assert res < 1e-7, (folder, rep, nm, res); out.append(dict(name=nm, a=a, b=b, cut=cut, c=off + T @ c[free], T=T, sl=slice(n0, n0 + len(free)))); n0 += len(free)
    f = d + ('parameter_covariance.csv' if joint else ('jacobi' if rep == 'v' else 'z') + '_covariance.csv'); C = None
    if os.path.exists(f): C = np.array([[float(x) for x in q[1:]] for q in list(csv.reader(open(f)))[1:]])[:n0, :n0]
    return dict(rep=rep, joint=joint, ch=out, cov=C, n=n0)
_B = {}
def basis(rep, ch, Q):
    q2 = (Q/1e3)**2; key = rep, ch['a'], ch['b'], ch['cut'], len(ch['c']), len(Q), Q[0]
    if key not in _B: _B[key] = 1 - 0*q2, (-2/math.pi*cam.cauchy_basis(q2*ff.T0/ch['cut'], ch['a'], ch['b'], len(ch['c']) - 1, 400) if rep == 'v' else ff.z_value(q2, ch['cut'])[:, None]**np.arange(1, len(ch['c']) + 1))
    return _B[key]
def values(fit, Q, shift=None):
    h = {}
    for ch in fit['ch']:
        c = ch['c'] + (0 if shift is None else ch['T'] @ shift[ch['sl']])
        if fit['rep'] == 'z': z = ff.z_value((Q/1e3)**2, ch['cut']); p = int(2*ch['a']); h[ch['name']] = (1 + z)**p*np.polynomial.polynomial.polyval(z, ff.factored_z_quotient(c, p))      # endpoint zeros kept as factors
        else: one, B = basis('v', ch, Q); h[ch['name']] = one + B @ c
    return h
def sachs(fit, Q, shift=None):
    h = values(fit, Q, shift); a, b = [q['name'] for q in fit['ch']][:2]
    F1, F2 = ((h['F1S'] + h['F1V'])/2, (KS*h['F2S'] + KV*h['F2V'])/2) if fit['joint'] else (h[a], ff.KAPPA*h[b]); return F1 - (Q/2/ff.MP/1e3)**2*F2, F1 + F2
def pair(fit, shift=None):
    GE, GM = sachs(fit, L.Q, shift); f = (lambda Q: GE), (lambda Q: GM/ff.MU_P); a, b = L.recoil(f, me)*1e6, L.recoil(f, mmu)*1e6
    return np.array([L.rZ(f), a, b, b - s*a])
def radii(fit): Q = np.array([1., 2.]); GE, GM = sachs(fit, Q); r = lambda G: (lambda x: math.copysign(abs(x)**.5, x))(-6*hbarc**2*(4*(G[0] - 1)/Q[0]**2 - (G[1] - 1)/Q[1]**2)/3); return r(GE), r(GM/ff.MU_P)       # slope from two points, O(Q^2) removed
def errors(fit):
    if fit['cov'] is None: return None
    sd = np.sqrt(np.diag(fit['cov'])); g = []
    for i in range(fit['n']): e = np.zeros(fit['n']); e[i] = .5*sd[i]; g.append((pair(fit, e) - pair(fit, -e))/sd[i])
    g = np.array(g); return np.sqrt(np.einsum('ia,ij,ja->a', g, fit['cov'], g))
# ---- B
mp.mp.dps = 30; xg, wg = np.polynomial.legendre.leggauss(12); ed = np.linspace(math.log(1e-6), math.log(1e7), 37); uB = np.concatenate([(a + b)/2 + (b - a)/2*xg for a, b in zip(ed, ed[1:])]); wB = np.concatenate([(b - a)/2*wg for a, b in zip(ed, ed[1:])]); _H = {}
def hB(rep, ch, i):
    q2 = mp.e**(2*mp.mpf(float(uB[i])))/10**6; cut = mp.mpf(ch['cut'])
    if rep == 'z': r = mp.sqrt(cut + q2); z = (mp.sqrt(cut) - r)/(mp.sqrt(cut) + r); return 1 + mp.fsum(mp.mpf(float(c))*z**(k + 1) for k, c in enumerate(ch['c']))
    key = ch['a'], ch['b'], ch['cut'], i; n = len(ch['c'])
    if len(_H.get(key, ())) < n:
        a, b, rho = mp.mpf(ch['a']), mp.mpf(ch['b']), 1 + 2*cut/q2
        _H[key] = [mp.power(2, k + a + b)*mp.gamma(k + a + 1)*mp.gamma(k + b + 1)/mp.gamma(2*k + a + b + 2)*mp.hyp2f1(k + 1, k + b + 1, 2*k + a + b + 2, 2/(1 + rho))/(1 + rho)**(k + 1) for k in range(n)]
    return 1 - 2/mp.pi*mp.fsum(mp.mpf(float(c))*q for c, q in zip(ch['c'], _H[key]))
def recoilB(fit):
    tot = [mp.mpf(0), mp.mpf(0)]; k = mp.mpf(ff.KAPPA); MM = mp.mpf(M)
    for i in range(len(uB)):
        h = {c['name']: hB(fit['rep'], c, i) for c in fit['ch']}; n = [c['name'] for c in fit['ch']]; F1, F2 = ((h['F1S'] + h['F1V'])/2, (KS*h['F2S'] + KV*h['F2V'])/2) if fit['joint'] else (h[n[0]], k*h[n[1]])
        Q = mp.e**mp.mpf(float(uB[i])); GM, GE = F1 + F2, F1 - Q*Q/(4*MM*MM)*F2; V = mp.sqrt(1 + 4*MM*MM/Q**2)
        for j, m in enumerate((me, mmu)): m = mp.mpf(m); vl = mp.sqrt(1 + 4*m*m/Q**2); tot[j] += float(wB[i])*(GM/Q**2*8*m*MM/(vl + V)*(2*F1 + (F1 + 3*F2)/((vl + 1)*(V + 1))) - 8*m*MM/(m + MM)*GM*GE/Q - m*F2**2/MM*(5 + 4*vl)/(1 + vl)**2)
    return [float(t*al/mp.pi/(1 + k)*10**6) for t in tot]
if __name__ == '__main__':
    J16 = 'fit_isospin_neutron_npar16_physical_cuts_audit'
    main = {'proton, r_E free, v': ('fit_comparison', 'v'), 'proton, r_E free, z': ('fit_comparison', 'z'), 'proton, r_E fixed, v': ('fit_comparison_fixed_radius', 'v'), 'proton, r_E fixed, z': ('fit_comparison_fixed_radius', 'z'), 'proton + neutron, v': (J16, 'v', True), 'proton + neutron, z': (J16, 'z', True)}
    main.update({f'{k}, norms free': (d, *a[1:]) for (k, a), d in zip(list(main.items()), ['fit_comparison_freenorm']*2 + ['fit_comparison_fixed_radius_freenorm']*2 + ['fit_isospin_neutron_npar16_freenorm']*2)})      # refits, tools/refit_free_normalizations.py there
    var = {}
    for r in 'vz':
        for n in (8, 10, 11, 12):
            for t, d in (('r_E free', 'fit_comparison_modelorder_N%02d'), ('r_E fixed', 'fit_comparison_fixed_radius_modelorder_N%02d')): var[f'proton, {t}, {r}, N={n}'] = (d % n, r)
        for t, d in (('16, envelope', 'npar16_envelope'), ('18', 'npar18_canonical'), ('18, envelope', 'npar18_canonical_envelope'), ('20', 'npar20'), ('24', 'npar24'), ('28, envelope', 'npar28_envelope')): var[f'proton + neutron, {r}, N={t}'] = ('fit_isospin_neutron_' + d, r, True)
    H = json.load(open(ROOT + '/results/H_hfs.json')); pub = v['hfs_H_recoil_2gamma_ppm'], v['hfs_recoil_2gamma_ppm']; N0 = pub[1] - s*pub[0]; AM = json.load(open(ZP + '/files/atomic_moments_summary.json')); out = {}
    print(f"s = {s:.3f};  Antognini, Lin, Meissner: H {pub[0]}, muH {pub[1]}, difference {N0:.1f} ppm\n{'':42s}{'r_E':>7s}{'r_M':>7s}{'r_Z':>15s}{'H':>17s}{'muH':>15s}{'muH - s H':>16s}   chi2")
    for k, a in {**main, **var}.items():
        try: fit = load(*a)
        except FileNotFoundError: print('  no files:', k); continue
        z = pair(fit); e = errors(fit) if k in main else None; rE, rM = radii(fit); q = f"{ZP}/files/{a[0]}/" + (('v_polynomial/' if a[1] == 'v' else 'z_expansion/') if len(a) > 2 else '') + 'fit_summary.json'; q = json.load(open(q)); chi = q['chi2'] if len(a) > 2 else q['Jacobi' if a[1] == 'v' else 'z_expansion']['chi2']
        out[k] = dict(r_E_fm=rE, r_M_fm=rM, r_Z_fm=z[0], recoil_H_ppm=z[1], recoil_muH_ppm=z[2], difference_ppm=z[3], chi2=chi, errors=None if e is None else dict(r_Z_fm=e[0], recoil_H_ppm=e[1], recoil_muH_ppm=e[2], difference_ppm=e[3]), coefficients={c['name']: list(c['c']) for c in fit['ch']}, source=a[0], shift_1S_microeV=(z[3] - N0)*H['E_F_meV']*1e-3 if 'E_F_meV' in H else (z[3] - N0)*.182443)
        E = lambda i, d: f'({e[i]:.{d}f})' if e is not None else ''; print(f'{k:42s}{rE:7.3f}{rM:7.3f}{z[0]:8.4f}{E(0, 4):7s}{z[1]:9.4f}{E(1, 4):8s}{z[2]:9.2f}{E(2, 2):6s}{z[3]:9.1f}{E(3, 1):7s}{chi:8.0f}', flush=True)
    print('\nrefits at other truncations, norms free (number of parameters per form factor); * inside the one-standard-error set of the validation'); ORD = {}
    ST = json.load(open(ZP + '/files/fit_freenorm_study/summary.json')); INSIDE = {k: q['within'] for k, q in ST['selection'].items()}
    for q in ST['orders']:
        spec = (J1 if q['kind'] == 'joint' else P1)[q['representation']]; fit = dict(rep=q['representation'], joint=q['kind'] == 'joint', ch=[dict(name=n, a=a, b=b, cut=cut, c=np.array(c)) for (n, a, b, cut), c in zip(spec, q['coefficients'])]); z = pair(fit); rE, rM = radii(fit); star = q['orders'] in INSIDE[q['kind']]
        ORD[f"{q['kind']} {q['representation']} {q['orders']}"] = dict(r_E_fm=rE, r_M_fm=rM, r_Z_fm=z[0], recoil_H_ppm=z[1], recoil_muH_ppm=z[2], difference_ppm=z[3], chi2=q['report']['chi2'], loss=float(np.mean(q['fold_loss'])), inside=star); print(f"{q['kind']:6s}{q['representation']} {str(q['orders']):14s}{'*' if star else ' '}{rE:7.3f}{rM:7.3f}{z[0]:8.4f}{z[1]:9.4f}{z[2]:9.2f}{z[3]:9.1f}{q['report']['chi2']:8.0f}{np.mean(q['fold_loss']):8.3f}")
    for k, (a, b) in {'proton, r_E free, v': ('free', 'v_polynomial'), 'proton, r_E free, z': ('free', 'z_expansion'), 'proton, r_E fixed, v': ('fixed', 'v_polynomial'), 'proton, r_E fixed, z': ('fixed', 'z_expansion')}.items(): record('moments of the zeta project: ' + k, abs(out[k]['r_Z_fm'] - AM[a][b]['rZ_fm']) < 5e-5 and abs(out[k]['r_E_fm'] - AM[a][b]['rE_fm']) < 2e-4 and abs(out[k]['errors']['r_Z_fm']/AM[a][b]['rZ_stat_sigma_fm'] - 1) < .02, r_Z=(out[k]['r_Z_fm'], AM[a][b]['rZ_fm']), r_E=(out[k]['r_E_fm'], AM[a][b]['rE_fm']), error_r_Z=(out[k]['errors']['r_Z_fm'], AM[a][b]['rZ_stat_sigma_fm']))
    for k, a in main.items():
        b = recoilB(load(*a)); record('second formula and evaluation: ' + k, abs(b[0]/out[k]['recoil_H_ppm'] - 1) < 2e-5 and abs(b[1]/out[k]['recoil_muH_ppm'] - 1) < 2e-5, B=b, A=(out[k]['recoil_H_ppm'], out[k]['recoil_muH_ppm']))
    json.dump(dict(all_passed=OK[0], checks=RES, s=s, published=dict(H=pub[0], muH=pub[1], difference=N0), fits=out, refits_other_orders=ORD), open(ROOT + '/results/check_recoil_zeta_fits.json', 'w'), indent=1, default=float); print('ALL PASS' if OK[0] else 'FAILED')
