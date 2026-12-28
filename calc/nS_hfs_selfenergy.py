#!/usr/bin/env python3
"""Muon self-energy in the two-photon exchange with proton form factors, relative to E_F: nonrecoil point, finite size, recoil.
The one-loop lepton tensor t_1se, t_2se is taken from Maron, Pantak, Pachucki (2604.06930), Eqs. (73), (74), and tested here: tree limit of the setup, low-momentum limit a_mu,
al(Zal)(ln 2 - 13/4), and the radiative recoil correction of the electron line in muonium (Eides, Grotch, Shelyuto). Units of the lepton mass."""
import json, math, os, sys, time
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
inp = {k: float(z['value']) for k, z in json.load(open(ROOT + '/calc/inputs.json')).items() if isinstance(z, dict)}
al, m, Mp, mup = 1/inp['alpha_inv'], inp['m_mu_MeV'], inp['m_p_MeV'], inp['mu_p']; hbarc = inp['h_Js']/(2*math.pi)*inp['c_m_s']/inp['e_C']*1e9
RES, OK = {}, [True]; SGN = 1
def record(name, passed, **info):
    RES[name] = dict(passed=bool(passed), **{k: str(z) for k, z in info.items()}); OK[0] &= bool(passed); print('PASS' if passed else 'FAIL', name, info, flush=True)
# J: tanh-sinh nodes on (0, 1), as (u, 1-u, weight)
i_ = np.arange(-45, 46)/12.; s_ = np.pi/2*np.sinh(i_); U, V, WU = 1/(1 + np.exp(-2*s_)), 1/(1 + np.exp(2*s_)), np.pi/2*np.cosh(i_)/(2*np.cosh(s_)**2)/12
def J(q2, a):
    """a = 1 - p^2; num - den = 1 - u(1-u) q^2 - u a; series form where they are close"""
    q2, a = np.asarray(q2, complex)[..., None], np.asarray(a, complex)[..., None]; n = 1 - U*V*q2; d = U*a; z = n - d; r = z/d
    near = abs(r) < 1e-3; f = np.where(near, (1 - r/2 + r*r/3 - r**3/4)/d, np.log(n/d)/np.where(near, 1, z)); return (f*WU).sum(-1)
def tse(K, k0):
    """(t_1se, t_2se) in units al/2 pi for k^2 = -K^2, omega = i k0; the sum over +-omega is twice the real part"""
    K, k0 = np.broadcast_arrays(np.asarray(K, float), np.asarray(k0, float)); k2 = -K*K; w = 1j*k0; asn = np.sqrt(1 + 4/K**2)*np.arcsinh(K/2); D = k2 + 2*w; L = np.log(-D); j = J(k2, -D); e = k2 - w*w; o = 1 + D
    t1 = (-4/D - j*(.5 + w + 8*(1 + w)/D + w*(1 + 2*w)*(2 + w)/(2*e)) - (1 + 8/D + (1 + w)/(2*o*e) + (-1 + 3*w + 2*w*w)/(2*e))*L
          + (2 + 18/D + 16/((k2 - 4)*D) + 2*w*w/e)*asn)
    if not k0.any(): return 2*t1.real, None
    t2 = (-(1 + w)/(w*o) + j*(k2/w + (8 + 15*w + 6*w*w)/(2*w) + 3*w*(2 + 5*w + 2*w*w)/(2*e))
          + ((4 + 3*w)/w - (1 + w)/(w*o**2) - (1 + w)*(2 + w + 2*w*w)/(2*w*o*e) + (2 - w + 9*w*w + 6*w**3)/(2*w*e))*L + (-6 + 2/D - 6*w*w/e)*asn)
    return 2*t1.real, 2*t2.real
def heavy(K, k0, M, F1, F2):
    """T_1, T_2 of the proton with on-shell vertices; the sign of F2^2 k^4 in T_1 is that of the traces (nS_hfs_twophoton.line), opposite to the printed Eq. (42) of 2604.06930"""
    k2, w2 = -K*K, -k0*k0; d = (k2*k2 - 4*M*M*w2)
    return (4*F1*M*M*(F1*k2 + F2*(k2 + w2)) + SGN*F2**2*k2*k2)/(d*M*M), 4*(k2 - w2)*F2*(F1 + F2)/d
gx, gw = np.polynomial.legendre.leggauss(160); gx, gw = gx[gx > 0], 2*gw[gx > 0]
def ang(K, M, F1, F2, lep):
    """average over the sphere of 2 t1 T1/K^2 + k0^2 (t1+t2)(T1+T2)/K^4; vector in K"""
    K, F1, F2 = (np.atleast_1d(np.asarray(z, float))[:, None] for z in (K, F1, F2)); a = np.arcsinh(20*np.maximum(1, M/K)); chi = np.pi/2*np.sinh(a*gx)/np.sinh(a)
    k0 = K*np.sin(chi); wt = gw*np.pi/2*a*np.cosh(a*gx)/np.sinh(a)*np.cos(chi)**2; t1, t2 = lep(K, k0); T1, T2 = heavy(K, k0, M, F1, F2)
    return (wt*(2*t1*T1/K**2 + k0**2*(t1 + t2)*(T1 + T2)/K**4)).sum(1)*2/np.pi
# E = phi^2 (4 pi Zal)^2 (I.s/3) int d^4k/(2 pi)^4 A[...]; E_F = (8 pi/3) Zal (1+kappa)/(m M) phi^2 I.s  ->  relative = Zal M/(4 pi (1+kappa)) int K^3 dK A[...]
def nodes(lo, hi, nseg, n=12):
    t, w = np.polynomial.legendre.leggauss(n); e = np.linspace(math.log(lo), math.log(hi), nseg + 1); a, b = e[:-1, None], e[1:, None]
    K = np.exp((a + b)/2 + (b - a)/2*t).ravel(); return K, ((b - a)/2*w).ravel()*K
tree = lambda K, k0: (4*(-K*K)/(K**4 + 4*k0**2), 0*K)
def parts(M, kap, Lam=None, hi=1e5, lo=1e-3):
    """nonrecoil point, finite size, recoil; dipole form factors with Lam (lepton mass units)"""
    assert Lam or kap == 0
    pre = al/(4*math.pi*(1 + kap))*al/(2*math.pi); K, w = nodes(lo, hi, 40); d = (1 + K*K/Lam**2)**-2 if Lam else 1 + 0*K; t = K*K/(4*M*M)
    if Lam: F1, F2 = (d + t*(1 + kap)*d)/(1 + t), kap*d/(1 + t); GG = (1 + kap)*d*d
    else: F1, F2, GG = d, kap*d, 1 + 0*K
    t0 = tse(K, 0*K)[0]; pt = w*(-8*(1 + kap))*(t0 + 4/K**2); fs = w*(-8)*(GG - (1 + kap))*t0             # 4 a_mu/K^2, a_mu = 1 in units al/2 pi
    rc = w*K**3*(M*ang(K, M, F1, F2, tse) + 8*t0*GG/K**3 + 32*(1 + kap)/(K**5*(M + 1)))
    # interval (0, lo): integrand a + b ln K + c K + d K ln K, fitted on (lo, 20 lo)
    i = K < 20*lo; l = np.log(K[i]); B = np.array([1 + 0*l, l, K[i], K[i]*l]).T; ll = math.log(lo); I = np.array([lo, lo*(ll - 1), lo**2/2, lo**2/2*(ll - .5)])
    return [float(pre*(z.sum() + I @ np.linalg.lstsq(B, z[i]/w[i], rcond=None)[0])) for z in (pt, fs, rc)]


if __name__ == '__main__':
    t0 = time.time(); M = Mp/m
    K, F1, F2 = .7, .8, 1.1; a = ang(K, M, F1, F2, tree)[0]; GE, GM = F1 - K*K/(4*M*M)*F2, F1 + F2; A = lambda z: 1/(1 + math.sqrt(1 + 4*z*z/K**2))
    Tr = 4/K*GE*GM + 1/M*(K*K/8 - 2*A(1)*(K*K/8 - 1))*F2**2 + M/(M*M - 1)*(A(M)*((1 - 8*M*M/K**2)*F1 + 3*F2) - A(1)*((1 - 8/K**2)*F1 + 3*F2))*GM
    z = K**3*a*2/3/(16/(3*M)/K*(4/K*GE*GM - Tr)); record('tree_level_equals_box', abs(z - 1) < 1e-8, ratio=z)
    z = tse(1e-2, 0.)[0]*1e-4/(-4); record('low_momentum_a_mu', abs(z - 1) < 5e-2, ratio=z)
    r = {'muH': parts(M, mup - 1, 35/(8*1.054/hbarc)/m), 'muH_lo': parts(M, mup - 1, 35/(8*1.054/hbarc)/m, 1e5, 3e-3), **{f'Mu_{k}': parts(float(k), 0, None, 1e3*k) for k in (100, 1000, 10000)}}
    for k, z in r.items(): print(k, [f'{y*1e6:.4f}' for y in z], 'ppm')
    record('lower_limit_stable', max(abs(a - b) for a, b in zip(r['muH'], r['muH_lo'])) < 5e-8)
    ex = al*al*(math.log(2) - 13/4); record('nonrecoil_point_ln2_13_4', abs(r['Mu_1000'][0]/ex - 1) < 1e-3, ppm=r['Mu_1000'][0]*1e6, exact=ex*1e6)
    for k, MM in (('Mu_100', 100), ('Mu_1000', 1000), ('Mu_10000', 10000)): print(k, 'recoil, units (al/pi)^2 m/M E_F:', r[k][2]*MM/(al*al/math.pi**2))
    c = lambda MM: 15/4*math.log(MM) + 6*1.2020569031595942 + 3*math.pi**2*math.log(2) + math.pi**2/2 + 17/8; z = [r[f'Mu_{k}'][2]*k/(al*al/math.pi**2) - c(k) for k in (100, 1000, 10000)]
    record('muonium_electron_line_radiative_recoil', abs(z[1]) < .3 and abs(z[2]) < .1, difference_from_Eides_et_al=z)
    SGN = -1; print('with the printed sign of Eq. (42):', [f'{y*1e6:.3f}' for y in parts(M, mup - 1, 35/(8*1.054/hbarc)/m)], 'published 16.18, 16.48'); SGN = 1
    json.dump(dict(all_passed=OK[0], checks=RES, relative=dict(zip(('se_point', 'se_fns', 'se_rec'), r['muH']))), open(ROOT + '/results/nS_hfs_selfenergy.json', 'w'), indent=1)
    print('ALL PASS' if OK[0] else 'FAILURES', round(time.time() - t0, 1), 's'); sys.exit(0 if OK[0] else 1)
