#!/usr/bin/env python3
"""Polarizability contribution to the hfs of H and muonic H in baryon chiral perturbation theory (pi N loops and Delta exchange), resolved in Q, and the part of it that the H splitting does not constrain.
pi N electroproduction cross sections sigma_TT, sigma_LT: Alarcon, Hagelstein, Lensky, Pascalutsa, 2006.08626, App. B (pi+ n and pi0 p). Hyperfine integral: Hagelstein, Lensky, Pascalutsa, 2305.09633, Eq. (POLAlternative).
The Pauli form factor drops out of Eq. (POLAlternative2): the sum is an integral over the non-Born amplitudes alone, used here for the Delta (amplitudes of 2006.08626, App. B, with the dipole in g_M).
Checks: cross sections against explicit Dirac traces; slope of I_1 (2006.08626, ancillary notebook); Delta_pol, Delta_LT, Delta_TT of 2305.09633; both forms of the integral."""
import json, math, os, sys
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); inp = json.load(open(ROOT + '/calc/inputs.json')); inp = {k: (v['value'] if isinstance(v, dict) else v) for k, v in inp.items()}
al, me, mmu, M, mup, hbarc = 1/inp['alpha_inv'], inp['m_e_MeV'], inp['m_mu_MeV'], inp['m_p_MeV'], inp['mu_p'], 197.3269804
gA, fpi, mpi = 1.27, 92.21, 139.57                                                                         # 2006.08626, Table I
RES, OK = {}, [True]
def record(name, passed, **info):
    RES[name] = dict(passed=bool(passed), **{k: str(z) for k, z in info.items()}); OK[0] &= bool(passed); print('PASS' if passed else 'FAIL', name, info, flush=True)
def sigma(nu, Q2):
    """(sigma_TT, sigma_LT), summed over pi+ n and pi0 p, MeV^-2"""
    N2, m2 = M*M, mpi*mpi; s = N2 + 2*M*nu - Q2; Q = np.sqrt(Q2); e2 = 4*math.pi*al; ap = (s + N2 - m2)/(2*s); bg, bp = (s - N2 - Q2)/(2*s), (s - N2 + m2)/(2*s)
    lg, lp = np.sqrt((s - N2 - Q2)**2 + 4*s*Q2)/(2*s), np.sqrt(np.maximum((s - N2 + m2)**2 - 4*s*m2, 0))/(2*s); bb = bg*bp
    D = N2 + s*(2*bb - 1); a, q, u = 1 - N2/s, Q2/s, m2/s
    P1 = Q2**2*(N2 - m2)/s + 4*m2*s*lg**2 - 2*Q2*bp*m2; P2 = s*s*(a*a*N2/s + u*q*(q + 4 - 3*a - u))                 # (Q^2 + 2 s bb)^2 - 4 s^2 lg^2 lp^2 and D^2 - 4 s^2 lg^2 lp^2, without cancellations at large s
    ath = lambda x, d, P: np.sign(d)*np.log((abs(d) + x)/np.sqrt(P)); at1 = ath(2*s*lg*lp, Q2 + 2*s*bb, P1); at2 = ath(2*s*lp*lg, D, P2)
    TT1 = -e2*gA**2*N2/(64*math.pi*fpi**2*s**3*(s - N2)**2*lg**4)*(4*s*lp*lg*((N2 - s)*(N2 - Q2 - s)*(Q2 + 2*s*bb) + 2*s*(m2*Q2 - (N2 - s)*(N2 + s*(-1 + 2*bb)))*lg**2)
          - 2*(N2 - s)*(N2 - Q2 - s)*(Q2 + 2*s*bb - 2*s*lp*lg)*(Q2 + 2*s*(bb + lp*lg))*at1)
    TT2 = e2*gA**2*N2*lp/(64*math.pi*fpi**2*s*(s - N2)**2*lg)*(-4*m2*Q2 + 2*(N2 - s)*(2*(s - N2) + 4*s*bb + (s - N2 + Q2)*(3*(N2 - s) + 2*s*bb)/(s*lg**2) + 2*m2*Q2*(s - N2)/P2)
          + (N2 - s)/(s**2*lp*lg**3)*(Q2*s*(4*lg**2*m2 + s*(-4*bb**2 + 8*bb + 4*lp**2*lg**2 - 3)) + 3*N2**3 + N2**2*(s*(8*bb + 2*lg**2 - 9) - 3*Q2) + s**3*(-4*bb**2 + 8*bb + 2*(1 + 2*lp**2)*lg**2 - 3)
          + N2*s*(Q2*(6 - 8*bb) + s*(4*bb**2 - 16*bb - 4*(1 + lp**2)*lg**2 + 9)))*at2)
    LT1 = e2*gA**2*M**3*lp/(32*math.pi*fpi**2*Q*s**3*(s - N2)**2*lg**4)*(2*s*lg*((N2 - s)*(Q2 + 2*s*bg**2)*(Q2 + 2*s*bb) - 4*s*((N2 - s)*(Q2 - 2*s*(ap - 1)*bg) + Q2*s*bb)*lg**2 + 8*s**3*(ap - 1)*lg**4)
          + (s - N2)/lp*((Q2 + 2*s*bg**2)*(Q2 + 2*s*bb)**2 + 4*s**2*(2*(ap - 1)*bg*(Q2 + 2*s*bb) - Q2*lp**2)*lg**2 + 8*s**3*(ap - 1)**2*lg**4)*at1)
    A = Q2 + 2*s*bg**2
    br = (-3*N2**4*A + 2*N2**2*s**2*(-A*(2*bb - 3)*(5*bb - 3) + (Q2*(2*bb + 6*lp**2 - 3) + 2*s*bg*(12*ap + 2*bb - 12*ap*bb + 4*bg*lp**2 - 3))*lg**2 - 4*s*(ap**2 - 1)*LG4(lp, lg))
          + 2*N2*s**3*(-A*(2*bb - 1)*(6 + bb*(-9 + 2*bb)) + (Q2*(3 - 12*lp**2 + 4*bb*(-1 + 2*bb + lp**2)) - 2*s*bg*(-3 + 4*ap*(3 + 2*bb*(bb - 3)) + 4*bg*(bp + (2 - bb)*lp**2)))*lg**2 + 8*s*((ap - 1)*(1 + ap - 2*bb) + 2*ap*bg*lp**2)*lg**4)
          + s**4*(A*(1 - 2*bb)**2*(2*bb - 3) + 2*(Q2*(-1 + 6*lp**2 + 2*bb*((1 - 2*bb)**2 - 2*lp**2)) + 2*s*bg*(-1 + 2*bb + 4*(-1 + bb)*(-ap + 2*ap*bb - bg*lp**2)))*lg**2 - 8*(s*(ap - 1)*(ap + (1 - 2*bb)**2) + 2*bg*(2*s*ap + Q2*bp)*lp**2)*lg**4 + 32*s*(ap - 1)*lp**2*lg**6)
          + 2*N2**3*s*(Q2*(6 - 7*bb + lg**2) + 2*s*bg*(bg*(6 - 7*bb) + (1 - 4*ap)*lg**2)))
    LT2 = e2*gA**2*M**3*lp/(16*math.pi*fpi**2*Q*s*(s - N2)**2*lg)*(br/(-2*s*lg**2*P2)
          + (s - N2)/(4*s**2*lp*lg**3)*(A*(3*N2 + s*(2*bb - 3))*D + 2*s*(-N2*(Q2 + 2*s*bg - 8*s*ap*bg) + s*(2*s*bg*(1 - 4*ap + 4*ap*bb) + Q2*(1 - 2*lp**2)))*lg**2 + 8*s**3*(ap**2 - 1)*lg**4)*at2)
    return TT1 + TT2, LT1 + LT2
PRINTED = False
def LG4(lp, lg): return lp**4 if PRINTED else lg**4                                                        # 2006.08626 prints lambda_pi^4 in the M^4 s^2 term of sigma_LT(pi0 p); the trace below requires lambda_gamma^4
I2, Z2 = np.eye(2), np.zeros((2, 2)); sig = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1. + 0j, -1])]
g = [np.block([[I2, Z2], [Z2, -I2]]).astype(complex)] + [np.block([[Z2, a], [-a, Z2]]) for a in sig]; g5 = 1j*g[0]@g[1]@g[2]@g[3]; met = [1, -1, -1, -1]
sl = lambda v: sum(met[i]*v[i]*g[i] for i in range(4)); dot = lambda a, b: sum(met[i]*a[i]*b[i] for i in range(4)); bar = lambda G: g[0]@G.conj().T@g[0]
def trace(nu, Q2, n=48):
    """(sigma_TT, sigma_LT) from the tree amplitudes A_1, A_2 of App. B with explicit Dirac matrices and numerical angular integration"""
    s = M*M + 2*M*nu - Q2; rs = math.sqrt(s); Q = math.sqrt(Q2); pi = math.sqrt((s - M*M - Q2)**2 + 4*s*Q2)/(2*rs); pf = math.sqrt((s - M*M + mpi**2)**2 - 4*s*mpi**2)/(2*rs); q0, w0 = (s - M*M - Q2)/(2*rs), (s - M*M + mpi**2)/(2*rs)
    qA, PA = np.array([q0, 0, 0, pi]), np.array([rs - q0, 0, 0, -pi]); eL = np.array([pi, 0, 0, q0], complex)/Q; ep, em = -np.array([0, 1, 1j, 0])/math.sqrt(2), np.array([0, 1, -1j, 0])/math.sqrt(2)
    GLT = (g[1] + 1j*g[2])@g5/(2*math.sqrt(2)); spin = np.array([-pi, 0, 0, rs - q0])/M; tot = np.zeros(2, complex)       # rest-frame spin along +z, boosted
    for ch in (0, 1):
        K = gA*M/fpi*math.sqrt(4*math.pi*al)*(math.sqrt(2) if ch else 1)
        for x, W in zip(*np.polynomial.legendre.leggauss(n)):
            for ph in 2*np.pi*(np.arange(4) + .3)/4:
                sn = math.sqrt(1 - x*x); k = np.array([w0, pf*sn*math.cos(ph), pf*sn*math.sin(ph), pf*x]); PB = PA + qA - k; t, u = dot(k - qA, k - qA), dot(PB - qA, PB - qA)
                def Am(e): return K*(2*dot(PA, e)/(s - M*M) + (2*dot(PB, e)/(u - M*M) if ch == 0 else 2*dot(PA - PB, e)/(t - mpi**2)))*g5 + K*(1/(s - M*M) + (1/(u - M*M) if ch == 0 else 0))*(sl(qA)@sl(e) - sl(e)@sl(qA))/2@g5
                pB, pA = sl(PB) + M*np.eye(4), sl(PA) + M*np.eye(4)
                tt = [np.trace(pB@Am(e)@pA@(np.eye(4) + z*g5@sl(spin))/2@bar(Am(e))) for e, z in ((ep, -1), (ep, 1))]                 # photon helicity +1, nucleon spin along -z (total 1/2) or +z (total 3/2)
                tot += W/4*np.array([(tt[0] - tt[1])/2, np.trace(pB@Am(eL)@pA@GLT@bar(Am(ep)))])
    return (tot*pf/pi/(32*math.pi*s)).real
def nodes(a, b, n, p=12):
    x, w = np.polynomial.legendre.leggauss(p); e = np.linspace(math.log(a), math.log(b), n + 1); h = np.diff(e)/2; z = np.exp(((e[1:] + e[:-1])/2)[:, None] + h[:, None]*x); return z.ravel(), (h[:, None]*w*z).ravel()
QMAX = 1e7; y, wy = nodes(1e-4, 1e5, 40); Qg, wq = nodes(.05, QMAX, 42)          # the loops fall off as 1/Q^2 only: a cut at 30 GeV loses 8% in H, 5% in muonic H, 1% in the difference
Q_, y_ = Qg[:, None], y[None, :]; nu0 = mpi + (mpi**2 + Q_**2)/(2*M); nu = nu0*(1 + y_**2); wn = wy[None, :]*2*y_*nu0; sTT, sLT = sigma(nu, Q_**2); xB, tau = Q_**2/(2*M*nu), Q_**2/(4*M*M)
KK = np.sqrt(nu**2 + Q_**2)
def g12(LT=1, TT=1): return M*nu**2/(4*math.pi**2*al*KK)*(Q_/nu*sLT*LT + sTT*TT), M*nu**2/(4*math.pi**2*al*KK)*(nu/Q_*sLT*LT - sTT*TT)     # unitarity, 2006.08626, Eq. (VVCSunitarity)
def I1(LT=1, TT=1): return 2*M*M/Q_**2*(xB/nu*wn*g12(LT, TT)[0]).sum(1, keepdims=True)
def density(m, LT=1, TT=1):
    """pi N loops: d(delta_1)/dQ, d(delta_2)/dQ, 2305.09633, Eq. (POL) without the Pauli form factor (of higher order); LT, TT switch the two cross sections"""
    vl, vx = np.sqrt(1 + 4*m*m/Q_**2), np.sqrt(1 + xB**2/tau); dx = xB/nu*wn; g1, g2 = g12(LT, TT)
    return (2/Q_*((5 + 4*vl)/(vl + 1)**2*4*I1(LT, TT) - 32*M**4/Q_**4*(dx*xB**2*g1/((vl + vx)*(1 + vx)*(1 + vl))*(4 + 1/(1 + vx) + 1/(vl + 1))).sum(1, keepdims=True)))[:, 0], 96*M*M/Qg**3*(dx*g2*(1/(vl + vx) - 1/(vl + 1))).sum(1)
th, wt = np.polynomial.legendre.leggauss(80); th, wt = (th + 1)*math.pi/2, wt*math.pi/2; cc, ss = np.cos(th)**2, np.sin(th)**2
def density_amp(m, S1, nS2):
    """d(delta)/dQ from the non-Born amplitudes S_1, nu S_2 at nu^2 = -Q^2 cos^2, sum of LT and TT"""
    return 4*M/al*4*math.pi/(2*math.pi)**3*Qg*(wt*ss/(Q_**2 + 4*m*m*cc)*((2 + cc)*S1 + 3*nS2/M)).sum(1)
def piN():
    """S_1, nu S_2 of the pi N loops from the dispersion relations, Eq. (genDRs)"""
    f = lambda c: wn*c/KK; a, b = nu**2*(Q_/nu*sLT + sTT), nu**2*(nu/Q_*sLT - sTT); n2 = -(Qg[:, None]**2*cc[None, :])[:, None, :]; D = 1/(nu[:, :, None]**2 - n2)
    return 2*M/math.pi*(f(a)[:, :, None]*D).sum(1), 2*M*M/math.pi*(f(b/nu**2)[:, :, None]*D*n2).sum(1)      # nu S_2 subtracted at nu = 0: Burkhardt-Cottingham sum rule
gM0, gE0, gC0, MD, L2 = 2.97, -1., -2.6, 1232., .71e6                                                       # 2006.08626, Table I and text (dipole in g_M)
def Delta(dip=True, nonpole=-1):
    """Delta exchange: pole part by the dispersion relation, non-pole part, 2006.08626, App. B; dipole in all three couplings (there in g_M only). nonpole: sign of the bracket in the non-pole nu S_2, printed as +1; the Burkhardt-Cottingham sum rule requires -1"""
    Q2 = Q_**2; F = 1/(1 + Q2/L2)**2 if dip else 1 + 0*Q2; gM, gE, gC = gM0*F, gE0*F, gC0*F; Mp, d = MD + M, MD - M; n = (MD**2 - M*M + Q2)/(2*M); q = np.sqrt(n*n + Q2); s = MD**2; k = math.pi**2*al/(M*M*Mp**2*q)
    TT = k*(-gM**2*M*(Mp + n)*q**2 + gE**2*(d - n)*(Q2 - M*n)**2/M + gC**2*Q2**2*s*(d - n)/(M*MD**2) - 4*gM*gE*(Q2 - M*n)*q**2 - 4*gM*gC*Q2*q**2 + 2*gE*gC*Q2*(-M*MD*q**2 + s*(Q2 + d*n))/(M*MD))
    LT = Q_*k*(gE**2*(M*n - Q2)*(MD*(M + n) - s)/M + gC**2*Q2*(M*MD*q**2 - s*(Q2 + d*n))/(M*MD**2) + gM*gE*MD*q**2 - gM*gC*(Q2 - M*n)*q**2/MD + gE*gC*(n - d)*(M*M*q**2 - 2*Q2*s)/(M*MD))
    n2 = -Q2*cc[None, :]; pole = n*n/q/(n*n - n2); S1 = 2*M/math.pi*pole*(Q_/n*LT + TT); pS2 = 2*M*M/math.pi/q*(n/Q_*LT - TT)                      # nu S_2 (pole) = pS2 n^2/(n^2 - nu^2)
    wm, wp, Qp2 = (MD**2 - M*M - Q2)/(2*MD), (MD**2 - M*M + Q2)/(2*MD), Mp**2 + Q2
    S1 = S1 + math.pi*al/(M*Mp**2)*(gM**2*Qp2 + gE**2*(d*d - 3*Q2) + 4*gC**2*Q2**2/MD**2 - 8*gM*gE*MD*wm - 2*gM*gC*Q2*(M - 4*MD)/MD + 2*gE*gC*Q2*(3*M - 2*MD)/MD)
    S2n = -2*math.pi*al*M/(MD*Mp**2)*(gM + gE)*gC
    br = 2*math.pi*al/(M*Mp**2)*(gE**2*MD*d*wm + gM**2*M*Qp2/2 + gC**2*Q2*(Q2 - d*d)/(2*MD) + gE*gM*MD*(MD*wp - 4*M*wm) - gE*gC*d*(2*Q2 + M*wp) + gM*gC*Q2*(4*M - wp))
    BC = (pS2 + nonpole*br + S2n*n*n)/pS2; S1_0 = None
    return S1, pS2*n2/(n*n - n2) + S2n*n2, BC
if __name__ == '__main__':
    pts = ((200., 1e3), (400., 1e5), (1000., 4e5)); T = [trace(*p) for p in pts]; F = [np.array(sigma(np.array(a), np.array(b))) for a, b in pts]
    record('cross_sections_against_traces', all(abs(a/b - 1).max() < 1e-6 for a, b in zip(T, F)), ratio=[list(a/b) for a, b in zip(T, F)])
    PRINTED = True; bad = [sigma(np.array(a), np.array(b))[1]/t[1] for (a, b), t in zip(pts, T)]; PRINTED = False; print('  sigma_LT with the printed lambda_pi^4 / trace:', bad)
    i1 = I1()[:, 0]; j = [int(abs(Qg - a).argmin()) for a in (25., 40.)]; r = [i1[i]/Qg[i]**2*1e6 for i in j]; sl0 = r[0] + (r[0] - r[1])*Qg[j[0]]**2/(Qg[j[1]]**2 - Qg[j[0]]**2); record('I1_slope', abs(sl0 - .3414) < 4e-3, here=sl0, paper=.3414)
    s = (mmu/(mmu + M))/(me/(me + M)); pre = {m: al*m/(2*math.pi*mup*M)*1e6 for m in (me, mmu)}
    LO = {m: [[pre[m]*float((wq*z).sum()) for z in density(m, *c)] for c in ((1, 0), (0, 1))] for m in (me, mmu)}; S = piN(); LOa = {m: pre[m]*float((wq*density_amp(m, *S)).sum()) for m in (me, mmu)}; sm = {m: sum(map(sum, LO[m])) for m in LO}
    print('pi N loops, ppm: [Delta_1, Delta_2] of LT, of TT; sum; from the amplitudes'); [print(f'  m = {m:8.3f}', LO[m], sm[m], LOa[m]) for m in LO]
    EH, Emu = 5.86783e-6, 182.443                                                                          # E_F, eV and meV
    record('Hagelstein_et_al_2023', all(abs(a - b) < 3 for a, b in zip((*LO[mmu][0], *LO[mmu][1]), (227, -62, -198, 71))) and abs(sm[me]*EH*1e6 - .69) < .1 and abs(sm[mmu]*Emu/1e3 - 6.8) < .5 and abs(sum(LO[me][0])*EH*1e6 - 5.1) < .1 and abs(sum(LO[me][1])*EH*1e6 + 4.4) < .1, muH_ppm=LO[mmu], H_peV=[sum(z)*EH*1e6 for z in LO[me]], H=sm[me]*EH*1e6, muH_microeV=sm[mmu]*Emu/1e3)
    record('two_forms_of_the_integral', all(abs(LOa[m] - sm[m]) < 5e-3*abs(LO[m][0][0]) for m in LO), amplitudes=LOa, structure_functions=sm)
    bc = Delta()[2], Delta(True, 1)[2]; record('Burkhardt_Cottingham_Delta', abs(bc[0][Qg < 2e3]).max() < 1e-9, corrected=abs(bc[0][Qg < 2e3]).max(), printed_sign=(float(bc[1][0, 0]), float(bc[1][100, 0])))
    loops = {m: sum(density(m)) for m in (me, mmu)}; De = {m: density_amp(m, *Delta()[:2]) for m in (me, mmu)}
    D = {m: pre[m]*float((wq*z).sum()) for m, z in De.items()}; print('Delta exchange, ppm:', D, ' without the dipole, below 1 GeV:', {m: pre[m]*float((wq*density_amp(m, *Delta(False)[:2]))[Qg < 1e3].sum()) for m in (me, mmu)})
    tot = {m: loops[m] + De[m] for m in (me, mmu)}; N = lambda a, lam: pre[mmu]*a[mmu] - lam*pre[me]*a[me]
    print('sum, ppm:', {m: pre[m]*float((wq*z).sum()) for m, z in tot.items()}, ' published (2018): -0.16, -13'); reg = [0, 50, 100, 200, 300, 500, 1000, 3000, 3e4, 1.01*QMAX]; tab = {}
    def cut(q, d, lam=s):
        """non-scaling part from photon virtualities below q; linear interpolation of the running sum in ln q"""
        z = np.concatenate(([0.], np.cumsum(N(d, lam)*wq))); e = np.exp(np.linspace(math.log(.05), math.log(QMAX), 43)); i = np.arange(43); return float(np.interp(math.log(q), np.log(e), z[12*i]))
    print(f"\n{'Q, MeV':>14s}{'muH':>9s}{'s H':>9s}{'muH - s H':>11s}   (loops {'':3s} Delta)")
    for a, b in zip(reg[:-1], reg[1:]):
        k = (Qg >= a)*(Qg < b)*wq; v = [pre[mmu]*float((k*tot[mmu]).sum()), s*pre[me]*float((k*tot[me]).sum()), float((k*N(loops, s)).sum()), float((k*N(De, s)).sum())]; tab[f'{a:.0f}-{b:.0f}'] = v; print(f'{a:7.0f}{b:7.0f}{v[0]:9.2f}{v[1]:9.2f}{v[0]-v[1]:11.2f}   {v[2]:7.2f}{v[3]:9.2f}')
    print('sum', sum(v[0] - v[1] for v in tab.values()), ' without the dipole, below 1 GeV:', float(((Qg < 1e3)*wq*N({m: density_amp(m, *Delta(False)[:2]) for m in (me, mmu)}, s)).sum()))
    # eVP in both photons of the loops, first order: not part of c_nS in the paper; its non-scaling part is quoted there as neglected
    x_, wx = np.polynomial.legendre.leggauss(60); x_, wx = (x_ + 1)/2, wx/2; Pi = 2*al/math.pi*(wx*x_*(1 - x_)*np.log1p(x_*(1 - x_)*(Q_/me)**2)).sum(1); evp = {m: pre[m]*float((wq*2*Pi*loops[m]).sum()) for m in (me, mmu)}
    record('loops_with_eVP', abs((sm[me] + evp[me])*EH*1e6 - .72) < .005 and abs((sm[mmu] + evp[mmu])*Emu/1e3 - 7.0) < .05, H_peV=(sm[me] + evp[me])*EH*1e6, muH_microeV=(sm[mmu] + evp[mmu])*Emu/1e3, HLP_2023='0.72, 7.0'); evp = dict(H=evp[me], muH=evp[mmu], reduced_mass=evp[mmu] - s*evp[me])
    # 30% error of sigma_LT and sigma_TT: the same number at all Q, and any function of Q (the same in the two atoms) between -30% and 30%
    err30 = {k: {nm: tuple(.3*f(wq*N({m: sum(density(m, *c)) for m in (me, mmu)}, lam)) for f in (lambda z: float(z.sum()), lambda z: float(abs(z).sum()))) for nm, c in (('LT', (1, 0)), ('TT', (0, 1)))} for k, lam in (('reduced_mass', s), ('lepton_mass', mmu/me))}
    print('eVP in the loops, ppm:', evp, '\n30% error, constant and largest for any dependence on Q:', err30)
    json.dump(dict(all_passed=OK[0], checks=RES, loops_eVP=evp, error_30=err30, printed_over_trace=[float(z) for z in bad], loops={'H': sm[me], 'muH': sm[mmu]}, loops_LT_TT={k: [sum(LO[m][i]) for m in (mmu, me)] for i, k in enumerate(('LT', 'TT'))}, Delta={'H': D[me], 'muH': D[mmu]}, below_Q1=dict(Q1_MeV=1e3*math.sqrt(.0452), loops=cut(212.6, loops), Delta=cut(212.6, De), muH=cut(212.6, tot, 0.)), cumulative=[(q, cut(q, tot)) for q in (10*10**(i*3.5/70) for i in range(71))], loops_below_1_GeV={'H': pre[me]*float((loops[me]*wq)[Qg < 1e3].sum()), 'muH': pre[mmu]*float((loops[mmu]*wq)[Qg < 1e3].sum()), 'N': float(((Qg < 1e3)*wq*N(loops, s)).sum())}, scale=s, regions=tab, nonscaling=dict(loops=sum(v[2] for v in tab.values()), Delta=sum(v[3] for v in tab.values()))), open(ROOT + '/results/hfs_polarizability_chpt.json', 'w'), indent=1); print('ALL PASS' if OK[0] else 'FAILURES'); sys.exit(0 if OK[0] else 1)
