#!/usr/bin/env python3
"""Inelastic three-photon exchange in the hfs of muonic hydrogen, order (Zal)^2 E_F, from the pi N loops of baryon chiral perturbation theory (amplitudes: vvcs_chpt.py). Static proton, relativistic muon at threshold, w = Euclidean photon energy.
(1) spin-independent amplitude and the elastic magnetic photon, outside the pair of polarizability photons or between them; (2) spin-dependent amplitude and the Coulomb photon, outside or between; (3) all three photons on the pion loop, static nucleon. Coulomb gauge: outside and between depend on the gauge, their sum does not.
Each once with point-like pions and once with the monopole pion form factor on every photon of the loop.  Hydrogen: proportional to m^2 up to logarithms; with m = m_e the parts outside give 0.02 ppm after scaling to muH, neglected."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'; os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
import itertools, json, math, multiprocessing as mp, sys
import numpy as np
import vvcs_chpt as V
from vvcs_chpt import P, ROOT, al, e2, gl, inp
m, M, hbarc = inp['m_mu_MeV'], inp['m_p_MeV'], 197.3269804; mr = m*M/(m + M); CF = 2*P*al*inp['mu_p']/(3*m*M); f2 = (al*mr)**3/(8*P)*1e12          # hfs potential CF sigma_mu.sigma_p delta(r); |phi_2S(0)|^2 in micro-eV MeV^2
LE, Lpi = inp['dipole_Lambda2_GeV2']*1e6, inp['pion_FF_Lambda2_GeV2']*1e6; GE = lambda q2: 1/(1 + q2/LE)**2; FF = {'point': lambda Q2: 1. + 0*Q2, 'pion form factor': lambda Q2: 1/(1 + Q2/Lpi)}
RES, OK = {}, [True]
def record(name, passed, **info): RES[name] = dict(passed=bool(passed), **{k: str(z) for k, z in info.items()}); OK[0] &= bool(passed); print('PASS' if passed else 'FAIL', name, info, flush=True)
sg, Z, I4 = V.s_, np.zeros((2, 2)), np.eye(4); alp = np.array([np.block([[Z, x], [x, Z]]) for x in sg]); beta = np.diag([1, 1, -1, -1]).astype(complex); up = np.diag([1, 1, 0, 0]).astype(complex); S4 = np.array([np.block([[x, Z], [Z, Z]]) for x in sg])
eps = np.zeros((3, 3, 3))
for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)): eps[i, j, k], eps[i, k, j] = 1, -1
def half(n, sc): t, w = gl(n); return sc*t/(1 - t), w*sc/(1 - t)**2
def legendre(n): return np.polynomial.legendre.leggauss(n)
def wgrid(p, n, hi=1e5): x, wx = gl(n); lo = np.log(1e-4*p*p/(2*m)/(1 + p*p/(2*m*m))); L = np.log(hi) - lo; w = np.exp(lo[:, None] + L[:, None]*x); return w, w*L[:, None]*wx       # resolves the muon pole at w ~ p^2/2m
dot = lambda k: np.einsum('...a,aij->...ij', k, alp); sq3 = lambda k: (k**2).sum(-1)
def G(E, p): return (E[:, None, None]*I4 + dot(p) + m*beta)/(E**2 - sq3(p) - m*m)[:, None, None]                                         # 1/(E - H)
def fields(k, om):                                                                                                                         # A^mu of the muon current, Coulomb gauge
    k2 = sq3(k); T = (alp - k[:, :, None, None]*dot(k)[:, None]/k2[:, None, None, None])/(k2 - om**2)[:, None, None, None]; return np.concatenate([(I4/k2[:, None, None])[:, None], T], 1)
LOW = 12.        # MeV; below it the cancellations in T_NB cost precision. V(q) - V(0) at q < 20 MeV needs 30
def amp(a):
    """T_NB of unit nucleon spin matrices (1, sigma_k); below LOW from the leading power of the momenta, 2 or 3"""
    k1, k2, w = a; la = np.maximum(1, LOW/np.maximum(np.sqrt(np.maximum(sq3(k1), sq3(k2))), abs(w))); T = V.T_NB(k1*la[:, None], k2*la[:, None], w*la, nx=(12, 24), spin=True); T[:, 0] /= la[:, None, None]**2; T[:, 1:] /= la[:, None, None, None]**3; return T
def pmap(k1, k2, w, n=60): return np.concatenate(POOL.map(amp, [(k1[i:i + n], k2[i:i + n], w[i:i + n]) for i in range(0, len(w), n)], chunksize=1))
def pair(q, n, T=None):
    """muon 0 -> p -> q with two photons on the loop: V(q), spin-independent, MeV^-2; hfs part relative to CF, with the lower components excited by the Coulomb photon; the same lower components in the spin-independent part"""
    p, wp = half(n[0], 150.); c, wc = legendre(n[2]); w, ww = wgrid(p, n[1]); s3 = (n[0], n[1], n[2]); W = (wp[:, None, None]*ww[:, :, None]*wc*(p*p)[:, None, None]*4*P/(2*P)**4).ravel(); w = np.broadcast_to(w[:, :, None], s3).ravel(); p = np.broadcast_to(p[:, None, None], s3).ravel(); c = np.broadcast_to(c, s3).ravel()
    pv = np.stack([p*np.sqrt(1 - c*c), 0*p, p*c], -1); Q = np.array([0, 0, q]); k1, k2 = -pv, pv - Q; T = pmap(k1, k2, w) if T is None else T(k1, k2, w)
    X = np.einsum('nvab,nbc,nucd,nkuv->nkad', fields(k2, -1j*w), G(m - 1j*w, pv), fields(k1, 1j*w), T, optimize=True); u = np.einsum('naa->n', X[:, 0, :2, :2]).real/2; low = np.einsum('ab,nba->n', dot(Q)[:2]/(2*m), X[:, 0, :, :2]).real/2; Y = X[:, 1:] + np.einsum('ab,nkbc->nkac', dot(Q)/(2*m), X[:, 1:]); v = np.einsum('kda,ab,nkbd->n', S4, up, Y).real/6/CF
    return {k: e2*e2*np.array([(W*F(w*w + sq3(k1))*F(w*w + sq3(k2))*z).sum() for z in (u, v, low)]) for k, F in FF.items()}
def between(n, sc=200.):
    """third photon between the two others: magnetic with the spin-independent amplitude, Coulomb with the spin-dependent one, relative to E_F"""
    x, wx = half(n[0], sc); c, wc = legendre(n[2]); i, j = np.tril_indices(n[0]); w, ww = wgrid(np.minimum(x[i], x[j]), n[1]); s3 = (len(i), n[1], n[2]); W0 = wx[i]*wx[j]*(x[i]*x[j])**2*np.where(i == j, 1, 2)*16*P*P/(2*P)**7; b = lambda z: np.broadcast_to(z, s3).ravel()
    W = b(W0[:, None, None]*ww[:, :, None]*wc); w, pi, pj, c = b(w[:, :, None]), b(x[i][:, None, None]), b(x[j][:, None, None]), b(c); p = np.stack([0*c, 0*c, pi], -1); p2 = np.stack([pj*np.sqrt(1 - c*c), 0*c, pj*c], -1); q = p2 - p; q2 = sq3(q); T = pmap(-p, p2, w)
    A = -1j*np.einsum('abc,nb->nca', eps, q)*(GE(q2)/q2)[:, None, None]; f, fi, gf, gi = fields(p2, -1j*w), fields(-p, 1j*w), G(m - 1j*w, p2), G(m - 1j*w, p)
    X = np.einsum('nvab,nbc,nkz,zcd,nde,nuef,nuv,kfg,ga->n', f, gf, A, alp, gi, fi, T[:, 0], S4, up, optimize=True).real/6*(-3*m); Y = np.einsum('nvab,nbc,ncd,nude,nkuv,kef,fa->n', f, gf, gi, fi, T[:, 1:], S4, up, optimize=True).real/6*(-4*P*al*GE(q2)/q2)/CF
    return {k: e2*e2*np.array([(W*F(w*w + pi*pi)*F(w*w + pj*pj)*z).sum() for z in (X, Y)]) for k, F in FF.items()}
# ---- all three photons on the charged pion: <0|P_i G_A P_j|0> of third order, contracted with i eps_ijk sigma_k; an odd number of photons and an antisymmetric tensor leave the zero-energy pion, a 3-dim. loop
E3 = np.eye(4)[1:]; gp = np.diag([-1., 1, 1, 1]).astype(complex)
def chain(ks, os_, l, mass, e0=0):                                                                                                        # e0: energy of the emitted pion
    n, N = len(ks), len(l); on = lambda S: tuple(4 if b in S else 1 for b in range(n)); mom = lambda S: l + sum((ks[a] for a in S), 0*l); en = lambda S: sum((os_[a] for a in S), 0j*l[:, 0] + e0); full = tuple(range(n)); Psi = {}; less = lambda S, *x: tuple(b for b in S if b not in x)
    for r in range(n + 1):
        for S in itertools.combinations(full, r):
            X = l.astype(complex).reshape((N, 3) + (1,)*n) if r == 0 else -E3.reshape((1, 3) + on(S)) if r == 1 else 0
            for a in S: R = less(S, a); X = X + np.concatenate([-(en(S) + en(R))[:, None], mom(S) + mom(R)], -1).reshape((N, 1) + on((a,)))*Psi[R]
            for ab in itertools.combinations(S, 2): X = X - 2*gp.reshape((1, 1) + on(ab))*Psi[less(S, *ab)]
            Psi[S] = X/(mass**2 + sq3(mom(S)) - en(S)**2).reshape((N,) + (1,)*(n + 1))
    return mom(full).reshape((N, 3, 1) + (1,)*n)*Psi[full][:, None] - sum(E3.reshape((1, 3, 1) + on((a,)))*Psi[less(full, a)][:, None] for a in full)
def gauge(ks, os_, l, heavy=2000., e0=0):                                                                                                         # A0(r) - A0(0): no coupling to the nucleon; one Pauli-Villars pion
    n, tot = len(ks), 0
    for r in range(n + 1):
        for Zs in itertools.combinations(range(n), r): kk = [0*k if a in Zs else k for a, k in enumerate(ks)]; tot = tot + (-1)**r*(chain(kk, os_, l, V.mpi, e0) - chain(kk, os_, l, heavy, e0))*math.prod([np.eye(4)[0].reshape((1, 1, 1) + tuple(4 if b == a else 1 for b in range(n))) for a in Zs], start=1.)
    return tot
def batch(a):
    i0, n, sh = a; u = np.mod(np.arange(i0, i0 + n)[:, None]*np.sqrt(np.array([2, 3, 5, 7, 11, 13, 17, 19.])) + sh, 1); u = 1 - abs(2*u - 1)*(1 - 1e-9) - 5e-10; f = lambda t, s=300.: (s*t/(1 - t), s/(1 - t)**2); (p, jp), (p2, j2), (l, jl) = f(u[:, 0]), f(u[:, 1]), f(u[:, 3]); c, cl, ph = 2*u[:, 2] - 1, 2*u[:, 4] - 1, 2*P*u[:, 5]
    def om(p, t): lo = np.log(1e-3*p*p/(2*m)/(1 + p/m)); L = 2*(np.log(3e4) - lo); w = np.exp(lo + L/2*np.where(t < .5, 2*t, 2*t - 1)); return np.where(t < .5, w, -w), w*L
    (w1, j3), (w2, j4) = om(p, u[:, 6]), om(p2, u[:, 7]); o = 0*p; pv = np.stack([o, o, p], -1); pv2 = np.stack([p2*np.sqrt(1 - c*c), o, p2*c], -1); lv = l[:, None]*np.stack([np.sqrt(1 - cl**2)*np.cos(ph), np.sqrt(1 - cl**2)*np.sin(ph), cl], -1)
    ks, os_ = [-pv, pv - pv2, pv2], [1j*w1, 1j*(w2 - w1), -1j*w2]; W = jp*j2*jl*(p*p2*l)**2*64*P**3/(2*P)**11*j3*j4; T = 1j*np.einsum('ijk,nijabc->nkabc', eps, gauge(ks, os_, lv)); a1, a2, a3 = [fields(k, x) for k, x in zip(ks, os_)]
    L = np.einsum('ncxy,nyz,nbzu,nuv,navr,krx->nkabc', a3[:, :, :2], G(m - 1j*w2, pv2), a2, G(m - 1j*w1, pv), a1[..., :2], sg, optimize=True)/6; z = np.einsum('nkabc,nkabc->n', T, L).real*W*V.CHI*e2**3/CF
    return [(z*math.prod(F(sq3(k) - (x**2).real) for k, x in zip(ks, os_))).sum()/n for F in FF.values()]
if __name__ == '__main__':
    POOL = mp.get_context('fork').Pool(8); r = np.random.default_rng(3); num = lambda z: float(f'{z:.5g}')
    # ---- checks of the amplitude
    for Q in (100., 300., 1000.):
        k = np.array([[0, 0, Q]]); T = V.T_NB(k, -k, np.zeros(1), nx=(16, 40))[0].real*e2; t1, t2 = V.T12(Q); record(f'forward_nu0_1312_1219_Q{Q:.0f}', abs(T[1, 1]/t1 - 1) < 1e-3 and abs(T[0, 0]/(t2 - t1) - 1) < 1e-3, T1=T[1, 1]/t1, T2_minus_T1=T[0, 0]/(t2 - t1))
    Q = 300.; w = Q*np.array([.3, .6, .9]); k = np.stack([0*w, 0*w, np.sqrt(Q*Q - w*w)], -1); C = V.T_NB(k, -k, w, nx=(16, 40))*e2; s_ = 1 - (w/Q)**2; T1 = C[:, 1, 1].real; T2 = (C[:, 0, 0].real/s_ + T1)/s_; D = np.array(V.T_disp(Q, w)); record('dispersion_relations_in_nu', abs(T1/D[:, 0] - 1).max() < 1e-3 and abs(T2/D[:, 1] - 1).max() < 1e-3, T1=T1/D[:, 0], T2=T2/D[:, 1])
    k1, k2 = r.normal(size=(2, 4, 3))*150; w = abs(r.normal(size=4))*150; T, q1, q2 = V.T_NB(k1, k2, w, nx=(16, 40), raw=True); gi = [abs(np.einsum('nu,nsuv->nsv', q1@V.g4, T)).max()/abs(T).max()/200, abs(np.einsum('nv,nsuv->nsu', q2@V.g4, T)).max()/abs(T).max()/200]; record('gauge_invariance_off_forward', max(gi) < 1e-3, residual=gi)
    V.MAP = 1; H = V.K_HB(k1, k2, w)*V.CHI; dev = [abs(V.T_NB(k1, k2, w, M=f*M, nx=(40, 60), parts=('npi',)) - H).max()/abs(H).max() for f in (3, 10, 30)]; V.MAP = 0; record('static_limit_off_forward', dev[0] > dev[1] > dev[2] and dev[2] < .15, deviation_for_M_times_3_10_30=dev)
    e = 1e-3*np.array([[1., 0, 0]]); a0 = V.CHI*e2*V.K_HB(e, -e, np.zeros(1))[0, 0, 0].real*1e6/(4*P); record('alpha_E1_static_nucleon', abs(a0/(5*al*V.gA**2/(96*P*V.fpi**2*V.mpi)) - 1) < 1e-3, alpha_1e_4fm3=a0*hbarc**3*1e4)
    # ---- (1), (2)
    n = (14, 16, 10); fw = pair(0., (18, 20, 12)); q, wq = half(10, 250.); a = [pair(x, n) for x in np.concatenate([[0.], q])]; b = between((12, 18, 10)); out = {}
    for k in FF:
        U, Y = np.array([x[k][:2] for x in a]).T; out[k] = dict(magnetic_outside=-(2*m/P**2)*(wq*U[1:]*GE(q*q)).sum()*1e6, magnetic_between=b[k][0]*1e6, Coulomb_outside=8*al*m/P*(wq*(Y[1:]*GE(q*q) - Y[0])/q**2).sum()*1e6, Coulomb_between=b[k][1]*1e6, forward_2S_microeV=fw[k][0]*f2, forward_hfs_ppm=fw[k][1]*1e6)
    pt = out['point']; record('forward_hfs_against_2305_09633', abs(pt['forward_hfs_ppm']/37.392 - 1) < .02, here=pt['forward_hfs_ppm'], calc_hfs_polarizability_chpt=json.load(open(ROOT + '/results/hfs_polarizability_chpt.json'))['loops']['muH'])
    x, wx = gl(24); dE = 0
    for Qg, Wq in zip(*half(24, 200.)):
        Qe = max(Qg, 20.); th = x*P/2; D = np.array(V.T_disp(Qe, Qe*np.cos(th)))*(Qg/Qe)**2; w = Qg*np.cos(th); dE += (al/(4*P**3*m)*4*P*Wq*Qg*wx*P/2*(Qg*np.sin(th))**2*((Qg**2 + 2*w*w)*D[:, 0] - (Qg**2 - w*w)*D[:, 1])/(Qg**4*(Qg**4/4/m/m + w*w))).sum()*f2
    record('forward_2S_shift_loops_against_cross_sections', abs(pt['forward_2S_microeV']/dE - 1) < 5e-3, loops=pt['forward_2S_microeV'], cross_sections=dE, printed_in_1312_1219=-8.16)
    k1_, k2_ = 10*np.array([[1., 1, 1]])/2**.5, np.array([[0, 0, 10.]]); gM = (V.T_NB(k1_, k2_, np.zeros(1), nx=(16, 40), spin=True)[0, 2, 0, 2]*e2/(4*P*.5j*1e3)).real          # dE = 4 pi gamma_M1E2 sigma_i E_ij H_j with sigma = y, H = -i k2 a along x, E_ij = k1_i k1_j a0
    record('gamma_M1E2_of_the_loops', abs(gM*hbarc**4*1e4 - .9) < .05, here=gM*hbarc**4*1e4, table_of_1510_02794_piN_loops=.9)
    qs = np.array([0., 12., 20., 30., 42., 56.]); y = np.array([pair(x, (16, 18, 8))['point'][1] for x in qs]); c3 = np.linalg.lstsq(np.stack([qs**i for i in (0, 2, 3, 4)], 1), y, rcond=None)[0][2]; ex = -al*gM/m*P*P/12/CF; record('q3_term_is_gamma_M1E2', abs(c3/ex - 1) < .3, ratio=c3/ex)          # tail -4 al gamma_M1E2/(m r^6) of E(F=1) - E(F=0), gamma_M1E2 of the same loops
    # ---- (3), and its two-photon analogue against the closed form
    lx, lw = half(40, 250.); c, wc = legendre(16); ph = (np.arange(16) + .5)*P/8; A, B, C = [z.ravel() for z in np.meshgrid(lx, c, ph, indexing='ij')]; W = np.einsum('i,j,k->ijk', lw*lx**2, wc, 0*ph + P/8).ravel()/(2*P)**3; o = np.ones((len(A), 1)); l = A[:, None]*np.stack([np.sqrt(1 - B*B)*np.cos(C), np.sqrt(1 - B*B)*np.sin(C), B], -1) - (k1[:1] + k2[:1])/2
    T = np.einsum('n,niiab->ab', W, gauge([k1[:1]*o, k2[:1]*o], [70j*o[:, 0], -70j*o[:, 0]], l)); R = (V.K_HB(k1[:1], k2[:1], np.array([70.])) - V.K_HB(k1[:1], k2[:1], np.array([70.]), 2000.))[0]; record('pion_loop_direct_against_Feynman_parameters', abs(T - R).max()/abs(R).max() < 1e-3, deviation=abs(T - R).max()/abs(R).max())
    n, nb = 4000, 12; z = np.array([np.mean(POOL.map(batch, [(i*n, n, sh) for i in range(nb)]), 0) for sh in r.random((6, 8))])*1e6
    for i, k in enumerate(FF): out[k].update(on_the_pion=z[:, i].mean(), on_the_pion_err=z[:, i].std()/5**.5); out[k]['sum'] = sum(out[k][x] for x in ('magnetic_outside', 'magnetic_between', 'Coulomb_outside', 'Coulomb_between', 'on_the_pion')); print(k, {x: round(float(y), 3) for x, y in out[k].items()})
    # ---- estimate: pion form factor, and Delta in the spin-independent amplitude in proportion to its forward 2S shift (muH_polarizability_chpt.py); uncertainty: half the effect of the form factor, the whole Delta part, the part of the polarizability contribution not in the loops times the wave-function correction of the Coulomb photon
    ff, CH = out['pion form factor'], json.load(open(ROOT + '/results/muH_polarizability_chpt.json')); assert CH['all_passed'] is True; PF = CH['prescriptions']['pion form factor squared']; piN = PF['parts']['pi N loops']; record('forward_2S_shift_with_form_factor', abs(ff['forward_2S_microeV']/piN - 1) < .01, here=ff['forward_2S_microeV'], muH_polarizability_chpt=piN)
    dD = (ff['magnetic_outside'] + ff['magnetic_between'])*(PF['total']/piN - 1); mean = ff['sum'] + dD; un = dict(form_factor=abs(out['point']['sum'] - ff['sum'])/2, Delta=dD, polarizability=abs(8*al*m/P*(wq*(GE(q*q) - 1)/q**2).sum())*(inp['hfs_pol_2gamma_ppm'] - pt['forward_hfs_ppm'])); unc = math.sqrt(sum(x*x for x in un.values())); EF = 8/3*al**4*mr**3*inp['mu_p']/(m*M)*1e12
    print(f'three-photon term: {mean:.1f} +- {unc:.1f} ppm = {mean*EF*1e-6:.2f} +- {unc*EF*1e-6:.2f} micro-eV in 1S', {k: round(float(x), 2) for k, x in un.items()})
    json.dump(dict(all_passed=OK[0], checks=RES, terms_ppm=out, ppm=mean, unc_ppm=unc, unc_parts_ppm=un, E1_microeV=mean*EF*1e-6, unc_microeV=unc*EF*1e-6, E2_microeV=mean*EF*1e-6/8, forward_2S_from_cross_sections_microeV=dE), open(ROOT + '/results/three_photon.json', 'w'), indent=1, default=float)
    print('ALL PASS' if OK[0] else 'FAILURES'); sys.exit(0 if OK[0] else 1)
