"""Leading recoil, order (Z alpha)^4, of the muonic-hydrogen Lamb shift E(2P_1/2) - E(2S_1/2) in the frozen split.

Notation (Antognini-Hagelstein-Pascalutsa review): m = muon mass, M = proton mass, m_r = mM/(m+M), M_t = m + M, Z alpha.
Bjorken-Drell, natural units. Rest frame of P is used for the reduction; u = P/W -> (1,0,0,0), k_perp -> (0, k).

Ingredients (paper/main.tex, Secs. II, IV):
  G_ET(P;k) = Int dk0/2pi S1 x S2 = -i [L+(k) x L+(-k)/(W - E1 - E2) - L-(k) x L-(-k)/(W + E1 + E2)] (g0 x g0),
              L+-(k) = (E +- H(k))/(2E), H(k) = alpha.k + beta m                       [Eq. (GET), checked here at k != 0]
  G_C     = -i [2 mC(W) Pi_+ + ...]/(phat^2 - k^2),  2 mC = (W+M_t)(W^2-D^2)/(4W^2)        [Eqs. (GC), (Ncal), (mC)]
  K_C     = V(q) uslash x uslash,  V(q) = -4 pi Z alpha / q^2 (rest frame)              [Eq. (KC)]
  K_R     = V(q) T^{mu nu} gamma_mu x gamma_nu,  T = g - u u - q_perp q_perp/q_perp^2, at u.q = 0
            (transverse photon, Coulomb gauge w.r.t. u; K_C + K_R = V [gamma^mu x gamma_mu - qslash x qslash/q_perp^2])
In the normalization of Eq. (3D) (-i K -> V) the zeroth order is L(W) phi = 0 with
  L(W) = g_C^{-1} - V,  g_C^{-1} = (phat^2 - k^2)/(2 mC) = W - M_t - k^2/(2 mC(W))      [exact: phat^2/(2 mC) = W - M_t]
and the ET equation in the ++ sector is (W - E1 - E2) phi = U^dag (K_C + K_R) U phi, U(k) = u1(k) x u2(-k).
The perturbation kernel K_R + K G_R K + K G_R K G_R K + ..., G_R = G_ET - G_C, summed to O(v^2/c^2), is
  dU = [g_C^{-1} - g_ET^{-1}] + [U^dag K_C U - V] + U^dag K_R U,
and the first-order shift is Delta W = <phi|dU(W0)|phi>/<phi|dL/dW|phi> = <dU> [1 + O((Z alpha)^2)].
Origins in the frozen basis (Pi_+ = upper components of both particles at k = 0; U = U_up + U_low):
  U_up^dag U_up - 1      : Pi_+ block of G_R (spinor normalization), first order in G_R, K_C G_R K_C;
  U_low^dag U_low        : off-diagonal blocks of G_R (Pi_+ <-> one particle flipped), K_C G_R K_C G_R K_C;
  U_up^dag alpha U_up = 0: <Pi_+|K_R|Pi_+> = 0 identically (T.u = 0); K_R acts only through the off-diagonal blocks of
                           G_R: K_R G_R K_C, K_C G_R K_R, K_C G_R K_R G_R K_C;
  W - E1 - E2 vs g_C     : Pi_+ block of G_R (energy denominators), K_C G_R K_C.
The -- sector of G_ET and the Pi_- part of G_C enter K_C-sandwiches only at O((Z alpha)^6) and higher (K_C does not
connect Pi_+ to Pi_-; L-(k) x L-(-k) has an O(k^4) Pi_+ block). Second order in K_R is not considered here.

Writes results/muH_recoil.json; exits non-zero if any check fails.
"""
import json, os
import numpy as np
import sympy as sp
from sympy.physics.hydrogen import R_nl

HERE = os.path.dirname(os.path.abspath(__file__))
out, ok = {}, True


def chk(name, cond):
    global ok
    ok &= bool(cond); out.setdefault('checks', {})[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, flush=True)


def zero(Mx):                                          # rational functions: cancel; square roots: simplify
    return all(sp.cancel(sp.together(x)) == 0 or sp.simplify(x) == 0 for x in Mx)


# ---------------- inputs (single source) ----------------
inp = json.load(open(os.path.join(HERE, 'inputs.json')))
alpha_num = 1 / inp['alpha_inv']['value']
m_mu, m_p, Z_num = inp['m_mu_MeV']['value'], inp['m_p_MeV']['value'], inp['Z_muH']['value']

# ---------------- (1) Dirac algebra, Bjorken-Drell; positive-energy spinors; G_ET at k != 0 ----------------
I2, Z2 = sp.eye(2), sp.zeros(2)
sig = [sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]])]
g = [sp.diag(1, 1, -1, -1)] + [sp.Matrix(sp.BlockMatrix([[Z2, s_], [-s_, Z2]])) for s_ in sig]
beta = g[0]
alph = [g[0] * g[i] for i in (1, 2, 3)]
E4 = sp.eye(4)
sdot = lambda v: sum((v[i] * sig[i] for i in range(3)), sp.zeros(2))

m, M = sp.symbols('m M', positive=True)
mm, p0 = sp.symbols('mm p0', positive=True)
k1, k2, k3, kp1, kp2, kp3 = sp.symbols('k1 k2 k3 kp1 kp2 kp3', real=True)
kv, kpv = (k1, k2, k3), (kp1, kp2, kp3)
Ek = sp.sqrt(mm**2 + k1**2 + k2**2 + k3**2)
Hk = sum((alph[i] * kv[i] for i in range(3)), sp.zeros(4)) + mm * beta
Uex = sp.sqrt((Ek + mm) / (2 * Ek)) * sp.Matrix.vstack(I2, sdot(kv) / (Ek + mm))          # 4 x 2, u^dag u = 1
chk('(1a) exact spinor: U^dag U = 1, H U = E U, U U^dag = Lambda_+(k) = (E + H)/2E',
    zero(Uex.H * Uex - I2) and zero(Hk * Uex - Ek * Uex) and zero(Uex * Uex.H - (Ek * E4 + Hk) / (2 * Ek)))
slp = p0 * g[0] - sum((g[i + 1] * kv[i] for i in range(3)), sp.zeros(4))
Lp_, Lm_ = (Ek * E4 + Hk) / (2 * Ek), (Ek * E4 - Hk) / (2 * Ek)
chk('(1b) S(p) gamma0 = Lambda_+(p)/(p0 - E) + Lambda_-(p)/(p0 + E)  (so G_ET has only ++ and -- terms)',
    zero((slp + mm * E4) * g[0] / (p0**2 - Ek**2) - Lp_ / (p0 - Ek) - Lm_ / (p0 + Ek)))

# (1c) numerical relative-energy integral at k != 0 (Wick rotation; below threshold the poles lie in quadrants 2, 4)
gn = [np.array(x.tolist(), dtype=complex) for x in g]
an = [gn[0] @ gn[i] for i in (1, 2, 3)]


def Sn(p, mass):
    ps = p[0] * gn[0] - p[1] * gn[1] - p[2] * gn[2] - p[3] * gn[3]
    return (ps + mass * np.eye(4)) / (p[0]**2 - p[1]**2 - p[2]**2 - p[3]**2 - mass**2)


def Lamn(k, mass, sgn):
    E = np.sqrt(mass**2 + k @ k)
    return (E * np.eye(4) + sgn * (sum(an[i] * k[i] for i in range(3)) + mass * gn[0])) / (2 * E), E


def GET_num(m1, m2, W, k, nodes, scale):
    x = (W**2 + m1**2 - m2**2) / (2 * W**2)
    t, w = np.polynomial.legendre.leggauss(nodes)
    th = t * np.pi / 2; k4 = scale * np.tan(th); jac = scale * np.pi / 2 / np.cos(th)**2
    acc = np.zeros((16, 16), complex)
    for k4i, wi in zip(k4, w * jac):
        k0 = 1j * k4i
        acc += wi * np.kron(Sn((x * W + k0, *k), m1), Sn(((1 - x) * W - k0, *(-k)), m2))
    return 1j / (2 * np.pi) * acc


devG = 0
for (m1n, m2n, Wn, kn) in ((1., 9., 9.9, np.array([0.3, -0.2, 0.25])), (1., 1., 1.9, np.array([0.1, 0.4, -0.3])),
                           (0.3, 2., 2.25, np.array([0.05, 0.02, 0.1]))):
    L1p, E1n = Lamn(kn, m1n, 1); L1m, _ = Lamn(kn, m1n, -1); L2p, E2n = Lamn(-kn, m2n, 1); L2m, _ = Lamn(-kn, m2n, -1)
    target = -1j * (np.kron(L1p, L2p) / (Wn - E1n - E2n) - np.kron(L1m, L2m) / (Wn + E1n + E2n)) @ np.kron(gn[0], gn[0])
    # quadrature scale = distance of the ++ poles from threshold (first run used m1: 2e-7 at W = 9.9, under-resolved)
    devG = max(devG, np.abs(GET_num(m1n, m2n, Wn, kn, 1200, E1n + E2n - Wn) - target).max() / np.abs(target).max())
chk('(1c) G_ET(P;k), k != 0: numerical k0 integral = -i[L+ x L+/(W-E1-E2) - L- x L-/(W+E1+E2)](g0 x g0) (3 cases, < 1e-10)',
    devG < 1e-10)
out['GET_numerical_rel_dev'] = float(devG)

# ---------------- (2) Pauli reduction of K_C and K_R between the spinors of G_ET, to O(v^2) ----------------
eps = sp.Symbol('epsilon', positive=True)                  # k -> eps k: eps counts powers of v


def trunc(Mx, n):
    return Mx.applyfunc(lambda e: sum(sp.expand(e).coeff(eps, i) * eps**i for i in range(n + 1)))


def U_parts(k, mass):
    """upper (Pi_+) and lower (flipped) parts of u(eps k), each to O(eps^2)."""
    ksq = sum(c**2 for c in k)
    E = sp.sqrt(mass**2 + eps**2 * ksq)
    N = sp.series(sp.sqrt((E + mass) / (2 * E)), eps, 0, 4).removeO()
    F = sp.series(eps / (E + mass), eps, 0, 4).removeO()
    return trunc(N * sp.Matrix.vstack(I2, Z2), 2), trunc(N * F * sp.Matrix.vstack(Z2, sdot(k)), 2)


neg = lambda v: tuple(-c for c in v)
u1, l1 = U_parts(kv, m); u1p, l1p = U_parts(kpv, m)                     # particle 1 (muon): k -> k'
u2, l2 = U_parts(neg(kv), M); u2p, l2p = U_parts(neg(kpv), M)           # particle 2 (proton): -k -> -k'
chk('(2a) <Pi_+|alpha|Pi_+> = 0: U_up^dag alpha^i U_up = 0, i.e. <Pi_+|K_R|Pi_+> = 0 (covariantly T^{mu nu} u_mu u_nu = 0)',
    all(zero(u1.H * a * u1p) and zero(u2.H * a * u2p) for a in alph))
Auu1, All1 = trunc(u1.H * u1p, 2), trunc(l1.H * l1p, 2)
Auu2, All2 = trunc(u2.H * u2p, 2), trunc(l2.H * l2p, 2)
Bul1 = [trunc(u1.H * a * l1p, 1) for a in alph]; Blu1 = [trunc(l1.H * a * u1p, 1) for a in alph]
Bul2 = [trunc(u2.H * a * l2p, 1) for a in alph]; Blu2 = [trunc(l2.H * a * u2p, 1) for a in alph]

kron = sp.kronecker_product
E44 = sp.eye(4)
S1 = [kron(s_, I2) for s_ in sig]; S2 = [kron(I2, s_) for s_ in sig]
q = tuple(kv[i] - kpv[i] for i in range(3)); kk = tuple(kv[i] + kpv[i] for i in range(3))
q2 = sum(c**2 for c in q)
dotv = lambda a, b: sum(a[i] * b[i] for i in range(3))
cross = lambda a, b: (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
kxkp = cross(kv, kpv)
T = [[sp.KroneckerDelta(i, j) - q[i] * q[j] / q2 for j in range(3)] for i in range(3)]


def spinvec(S, v):                                    # S . v for a vector of spin matrices
    return sum((S[i] * v[i] for i in range(3)), sp.zeros(4))


def sxq(S):                                           # (sigma x q)^i as matrices
    return [S[(i + 1) % 3] * q[(i + 2) % 3] - S[(i + 2) % 3] * q[(i + 1) % 3] for i in range(3)]


e2 = eps**2
# Coulomb-like kernel K_C between the spinors (divided by V): the two origins separately
C_norm = trunc(kron(Auu1, Auu2), 2) - E44
C_off = trunc(kron(All1, Auu2) + kron(Auu1, All2), 2)
exp_norm = -e2 * (dotv(kv, kv) + dotv(kpv, kpv)) * (1 / (8 * m**2) + 1 / (8 * M**2)) * E44
exp_off = e2 * (dotv(kv, kpv) * (1 / (4 * m**2) + 1 / (4 * M**2)) * E44
                + sp.I * spinvec(S1, kxkp) / (4 * m**2) + sp.I * spinvec(S2, kxkp) / (4 * M**2))
chk('(2b) K_C, Pi_+ block of G_R (normalization): -(k^2+k\'^2)(1/8m^2 + 1/8M^2)', zero(C_norm - exp_norm))
chk('(2b) K_C, off-diagonal G_R (K_C G_R K_C G_R K_C): (k.k\' + i s1.(k x k\'))/4m^2 + (k.k\' + i s2.(k x k\'))/4M^2',
    zero(C_off - exp_off))
chk('(2b) sum = 1 - q^2/8 (1/m^2 + 1/M^2) + i s1.(k x k\')/4m^2 + i s2.(k x k\')/4M^2  (Darwin x2, self spin-orbit x2)',
    zero(E44 + C_norm + C_off - (E44 * (1 - e2 * q2 * (1 / (8 * m**2) + 1 / (8 * M**2)))
                                  + e2 * sp.I * (spinvec(S1, kxkp) / (4 * m**2) + spinvec(S2, kxkp) / (4 * M**2)))))
# transverse kernel K_R between the spinors (divided by V): -T_ij B1^i x B2^j, by frozen-basis origin
cls = {'K_R G_R K_C (G_R Pi_- <- Pi_+ block, right)': (Bul1, Bul2), 'K_C G_R K_R (left)': (Blu1, Blu2),
       'K_C G_R K_R G_R K_C (one flip on each side)': None}
TR = {}
for name, pair in cls.items():
    if pair is not None:
        TR[name] = trunc(-sum((T[i][j] * kron(pair[0][i], pair[1][j]) for i in range(3) for j in range(3)), sp.zeros(4)), 2)
    else:
        TR[name] = trunc(-sum((T[i][j] * (kron(Bul1[i], Blu2[j]) + kron(Blu1[i], Bul2[j]))
                               for i in range(3) for j in range(3)), sp.zeros(4)), 2)
TRsum = sum(TR.values(), sp.zeros(4))
v1 = [kk[i] * E44 + sp.I * sxq(S1)[i] for i in range(3)]; v2 = [kk[i] * E44 + sp.I * sxq(S2)[i] for i in range(3)]
exp_T = e2 / (4 * m * M) * sum((T[i][j] * v1[i] * v2[j] for i in range(3) for j in range(3)), sp.zeros(4))
chk('(2c) K_R between the spinors: (1/4mM) T_ij [(k+k\') + i s1 x q]^i [(k+k\') + i s2 x q]^j  (Breit)',
    zero((TRsum - exp_T) * q2))
# its pieces: orbit-orbit, cross spin-orbit, spin-spin
oo = e2 / (4 * m * M) * sum((T[i][j] * kk[i] * kk[j] for i in range(3) for j in range(3))) * E44
so_x = e2 * sp.I * (spinvec(S1, kxkp) + spinvec(S2, kxkp)) / (2 * m * M)
ss = e2 / (4 * m * M) * (-1) * sum((sxq(S1)[i] * sxq(S2)[i] for i in range(3)), sp.zeros(4))
chk('(2c) = orbit-orbit (k+k\').T.(k+k\')/4mM + cross spin-orbit i(s1+s2).(k x k\')/2mM + spin-spin -(s1 x q).(s2 x q)/4mM',
    zero((exp_T - oo - so_x - ss) * q2))
# where the convection currents come from: the spin-independent
# (orbit-orbit) part is half from the Pi_+ <-> Pi_- blocks (both lines flipped on one side) and half from one flip on each side
dbl = TR['K_R G_R K_C (G_R Pi_- <- Pi_+ block, right)'] + TR['K_C G_R K_R (left)']
one = TR['K_C G_R K_R G_R K_C (one flip on each side)']
chk('(2c) orbit-orbit: half from the Pi_+ <-> Pi_- (double-flip) blocks, half from one flip on each side',
    zero([(dbl.trace() / 4 - oo.trace() / 8) * q2]) and zero([(one.trace() / 4 - oo.trace() / 8) * q2]))
chk('(2c) transversality: (k+k\').T.(k+k\') = 4 k.T.k\' (so the orbit-orbit kernel is p_i f_ij(r) p_j)',
    sp.simplify(sum(T[i][j] * (kk[i] * kk[j] - 4 * kv[i] * kpv[j]) for i in range(3) for j in range(3))) == 0)


def ptr2(X):                                           # (1/2) Tr over the proton spin
    return sp.Matrix(2, 2, lambda a, c: (X[2 * a, 2 * c] + X[2 * a + 1, 2 * c + 1]) / 2)


sig_ss = ptr2(ss)
chk('(2d) proton-spin average: spin-spin and proton spin-orbit drop out (traceless in proton spin)',
    zero(sig_ss) and zero(ptr2(spinvec(S2, kxkp))))
Kbar = ptr2(E44 + C_norm + C_off + TRsum)              # proton-spin averaged kernel / V, 2 x 2 in muon spin
Kexp = (1 - e2 * q2 * (1 / (8 * m**2) + 1 / (8 * M**2))) * I2 + e2 * sp.I * sdot(kxkp) * (1 / (4 * m**2) + 1 / (2 * m * M)) \
    + ptr2(oo)
chk('(2d) proton-spin averaged kernel / V = 1 - q^2(1/8m^2+1/8M^2) + i s.(k x k\')(1/4m^2+1/2mM) + (k+k\').T.(k+k\')/4mM',
    zero((Kbar - Kexp) * q2))

# ---------------- (3) Pi_+ block of G_R: energy denominators ----------------
W = sp.Symbol('W', positive=True)
Mt, D2 = m + M, (m - M)**2
mr = m * M / (m + M)
phat2 = (W**2 - Mt**2) * (W**2 - D2) / (4 * W**2)
mC = (W + Mt) * (W**2 - D2) / (8 * W**2)
chk('(3a) frozen: phat^2/(2 mC) = W - M_t exactly, so g_C^{-1} = W - M_t - k^2/(2 mC(W))',
    sp.simplify(phat2 / (2 * mC) - (W - Mt)) == 0)
ks = sp.Symbol('ks', positive=True)                    # |k|
E1E2 = sp.sqrt(m**2 + eps**2 * ks**2) + sp.sqrt(M**2 + eps**2 * ks**2)
kin = sp.expand(sp.series(E1E2, eps, 0, 6).removeO())
chk('(3b) g_C^{-1} - g_ET^{-1} = E1 + E2 - M_t - k^2/2mC = k^2 (1/2m_r - 1/2mC(W)) - k^4 (1/m^3 + 1/M^3)/8 + O(k^6)',
    sp.simplify(kin - Mt - e2 * ks**2 / (2 * mr) + eps**4 * ks**4 * (1 / m**3 + 1 / M**3) / 8) == 0)

# ---------------- (4) Fourier dictionary (momentum kernel -> operator in r), V(r) = -Z alpha/r ----------------
xs = sp.symbols('x1 x2 x3', real=True); rr = sp.sqrt(sum(c**2 for c in xs))
d2r = [[sp.diff(rr, xs[i], xs[j]) for j in range(3)] for i in range(3)]
chk('(4a) d_i d_j r = (delta_ij - rhat_i rhat_j)/r and Laplacian r = 2/r, so FT[4pi q_i q_j/q^4] = (delta - rhat rhat)/2r',
    all(sp.simplify(d2r[i][j] - (sp.KroneckerDelta(i, j) - xs[i] * xs[j] / rr**2) / rr) == 0 for i in range(3) for j in range(3))
    and sp.simplify(sum(d2r[i][i] for i in range(3)) - 2 / rr) == 0)
# hence 4 pi T_ij/q^2 -> (delta_ij + rhat_i rhat_j)/2r ; V(q) (-q^2) -> Laplacian V = 4 pi Z alpha delta^3(r) ;
# <k|grad_j V|k'> = i q_j V(q), so i V(q) s.(k x k') -> s.(grad V x p) = (Z alpha/r^3) s.L
OPS = {
    'p4': dict(op='-(1/8)(1/m^3 + 1/M^3) p^4', origin='G_R, Pi_+ block (energy denominator W - E1 - E2 vs frozen 1/g_C)'),
    'p2_frozen': dict(op='[1/(2 m_r) - 1/(2 mC(W))] p^2  (l-independent, cancels the (Z alpha)^4 term of the zeroth order)',
                      origin='G_R, Pi_+ block (energy dependence of mC)'),
    'darwin_mu': dict(op='(pi Z alpha/2m^2) delta^3(r)',
                      origin='G_R: Pi_+ block (normalization, -(k^2+k\'^2)/8m^2) + off-diagonal blocks (k.k\'/4m^2)'),
    'darwin_p': dict(op='(pi Z alpha/2M^2) delta^3(r)  [proton Darwin-Foldy term]',
                     origin='G_R: Pi_+ block (normalization) + off-diagonal blocks of the proton line'),
    'so_self_mu': dict(op='(Z alpha/4m^2) s_mu.L/r^3', origin='G_R, off-diagonal blocks (K_C G_R K_C G_R K_C)'),
    'so_self_p': dict(op='(Z alpha/4M^2) s_p.L/r^3', origin='G_R, off-diagonal blocks; traceless in proton spin'),
    'so_cross': dict(op='(Z alpha/2mM) (s_mu + s_p).L/r^3', origin='K_R with the off-diagonal blocks of G_R'),
    'orbit_orbit': dict(op='-(Z alpha/2mM) p_i (delta_ij + rhat_i rhat_j)/r p_j',
                        origin='K_R with the off-diagonal blocks of G_R (K_R G_R K_C + h.c. + K_C G_R K_R G_R K_C)'),
    'spin_spin': dict(op='(Z alpha/4mM)[(8pi/3) s_mu.s_p delta^3(r) + (3 s_mu.rhat s_p.rhat - s_mu.s_p)/r^3]',
                      origin='K_R with the off-diagonal blocks of G_R; traceless in proton spin'),
}

# ---------------- (5) expectation values, Coulomb wave functions of reduced mass m_r ----------------
r = sp.Symbol('r', positive=True)


def ev(n, l):
    """<p^2>, <p^4>, <delta^3(r)>, <1/r^3>, <p_i(delta_ij + rhat rhat)/r p_j>, units of (Z alpha m_r)^k."""
    R = R_nl(n, l, r, 1); R1 = sp.diff(R, r); R2 = sp.diff(R, r, 2)
    I = lambda f: sp.simplify(sp.integrate(sp.expand(f), (r, 0, sp.oo)))
    P2 = I((R1**2 + l * (l + 1) * R**2 / r**2) * r**2)
    P4 = I((R2 + 2 * R1 / r - l * (l + 1) * R / r**2)**2 * r**2)
    dl = sp.limit(R, r, 0)**2 / (4 * sp.pi) if l == 0 else sp.Integer(0)
    r3 = I(R**2 / r) if l > 0 else sp.oo
    OO = I((2 * R1**2 + l * (l + 1) * R**2 / r**2) * r)
    return dict(p2=P2, p4=P4, delta=dl, r3=r3, oo=OO)


EV = {(n, l): ev(n, l) for n in (1, 2, 3) for l in range(n)}
chk('(5a) <p^2> = 1/n^2, <p^4> = 8/(n^3(2l+1)) - 3/n^4, <1/r^3> = 1/(n^3 l(l+1/2)(l+1)), <delta> = 1/(pi n^3) d_l0 '
    '(textbook closed forms, n <= 3)',
    all(sp.simplify(e['p2'] - sp.Rational(1, n**2)) == 0
        and sp.simplify(e['p4'] - (sp.Rational(8, n**3 * (2 * l + 1)) - sp.Rational(3, n**4))) == 0
        and (l == 0 or sp.simplify(e['r3'] - 1 / (n**3 * l * (l + sp.Rational(1, 2)) * (l + 1))) == 0)
        and sp.simplify(e['delta'] - (1 / (sp.pi * n**3) if l == 0 else 0)) == 0 for (n, l), e in EV.items()))

# ---------------- (6) assembly: complete (Z alpha)^4 coefficient E4(n,l,j) ----------------
Za, x = sp.symbols('Zalpha x', positive=True)
# zeroth order: W - M_t = phat^2/2mC = -x mC(W)/2, x = (Z alpha/n)^2
e1s, e2s = sp.symbols('e1s e2s')
Wx = Mt + e1s * x + e2s * x**2
eqW = sp.expand(sp.series(Wx - Mt + x * mC.subs(W, Wx) / 2, x, 0, 3).removeO())
solW = sp.solve([eqW.coeff(x, 1), eqW.coeff(x, 2)], [e1s, e2s], dict=True)[0]
E2f, E4f = sp.factor(solW[e1s]), sp.factor(solW[e2s])
stored = json.load(open(os.path.join(HERE, '..', 'results', 'zeroth_order_spinor.json')))
loc = {'m1': m, 'm2': M}                                # stored strings use m1, m2 (symmetric in the two masses)
chk('(6a) zeroth order E2, E4 agree with results/zeroth_order_spinor.json (Eq. (Ehalf))',
    stored['passed'] and sp.simplify(E2f - sp.sympify(stored['E2'], locals=loc)) == 0
    and sp.simplify(E4f - sp.sympify(stored['E4'], locals=loc)) == 0)
# first order, l-independent: <k^2> [1/2m_r - 1/2mC(W0)], <k^2> = x mC(W0)^2
W0 = Mt + E2f * x + E4f * x**2
kinf = sp.series(x * mC.subs(W, W0)**2 * (1 / (2 * mr) - 1 / (2 * mC.subs(W, W0))), x, 0, 3).removeO()
kin4 = sp.factor(sp.simplify(sp.expand(kinf).coeff(x, 2)))
chk('(6b) l-independent first-order term <p^2>(1/2m_r - 1/2mC) cancels the zeroth-order (Z alpha)^4 term exactly',
    sp.simplify(kin4 + E4f) == 0)
out['zeroth_order_E4'] = str(E4f); out['first_order_p2_frozen_E4'] = str(kin4)


def contribs(n, l, j, DF=True, oo_sign=1):
    """(Z alpha)^4 coefficients of each operator at the hyperfine centroid (proton spin averaged)."""
    e = EV[(n, l)]
    sL = j * (j + 1) - l * (l + 1) - sp.Rational(3, 4)                         # <sigma_mu . L>
    c = dict(zeroth=E4f / n**4, p2_frozen=kin4 / n**4,
             p4=-(1 / m**3 + 1 / M**3) * mr**4 * e['p4'] / 8,
             darwin_mu=sp.pi / (2 * m**2) * mr**3 * e['delta'],
             darwin_p=(sp.pi / (2 * M**2) * mr**3 * e['delta']) if DF else sp.Integer(0),
             so_self_mu=(mr**3 * sL * e['r3'] / (4 * m**2)) if l > 0 else sp.Integer(0),
             so_cross=(mr**3 * sL * e['r3'] / (2 * m * M)) if l > 0 else sp.Integer(0),
             orbit_orbit=-oo_sign * mr**3 * e['oo'] / (2 * m * M))
    return c


def BG(n, l, j, delta_factor=True):
    """Barker-Glover, Eides-Grotch-Shelyuto, arXiv:hep-ph/0002158, Eq. (37) (label barkglov, the 37th numbered equation
    of the arXiv source): coefficient of (Z alpha)^4."""
    last = mr**3 / (2 * n**3 * M**2) * (1 / (j + sp.Rational(1, 2)) - 1 / (l + sp.Rational(1, 2)))
    return -mr / (2 * n**3) * (1 / (j + sp.Rational(1, 2)) - sp.Rational(3, 4 * n) + mr / (4 * n * (m + M))) \
        + (last * (0 if l == 0 else 1) if delta_factor else last)


half = sp.Rational(1, 2)
states = [(n, l, j) for n in (1, 2, 3) for l in range(n) for j in ((l + half, l - half) if l > 0 else (half,))]
E4tot = {s_: sum(contribs(*s_).values()) for s_ in states}
chk('(6c) complete (Z alpha)^4 spectrum, all states n <= 3: E4 = Barker-Glover Eq. (37) of Eides et al. exactly '
    '(proton Darwin-Foldy term kept)', all(sp.simplify(E4tot[s_] - BG(*s_)) == 0 for s_ in states))
chk('(6c) l- and j-structure alone (l-independent pieces dropped): E4(n,l,j) - E4(n,0,1/2) = BG difference, n <= 3',
    all(sp.simplify((E4tot[s_] - E4tot[(s_[0], 0, half)]) - (BG(*s_) - BG(s_[0], 0, half))) == 0 for s_ in states))
E4noDF = {s_: sum(contribs(*s_, DF=False).values()) for s_ in states}
chk('(6d) convention: without the proton Darwin-Foldy term one gets BG with the (1 - delta_l0) factor removed',
    all(sp.simplify(E4noDF[s_] - BG(*s_, delta_factor=False)) == 0 for s_ in states))
chk('(6d) control: dropping DF does NOT give Eq. (37) for S states (the check discriminates)',
    all(sp.simplify(E4noDF[s_] - BG(*s_)) != 0 for s_ in states if s_[1] == 0))
chk('(6d) control: flipping the sign of the orbit-orbit term breaks the agreement',
    any(sp.simplify(sum(contribs(*s_, oo_sign=-1).values()) - BG(*s_)) != 0 for s_ in states))

# Lamb shift E(2P_1/2) - E(2S_1/2) at the hyperfine centroid
c2S, c2P = contribs(2, 0, half), contribs(2, 1, half)
dL_parts = {kname: sp.factor(sp.simplify(c2P[kname] - c2S[kname])) for kname in c2S}
dL = sp.factor(sp.simplify(sum(dL_parts.values())))
chk('(6e) Lamb shift: E(2P1/2) - E(2S1/2) = (Z alpha)^4 m_r^3/(48 M^2)', sp.simplify(dL - mr**3 / (48 * M**2)) == 0)
dL_DF = sp.factor(dL_parts['darwin_p'])
chk('(6e) proton Darwin-Foldy part of it: -(Z alpha)^4 m_r^3/(16 M^2); without it: (Z alpha)^4 m_r^3/(12 M^2)',
    sp.simplify(dL_DF + mr**3 / (16 * M**2)) == 0 and sp.simplify(dL - dL_DF - mr**3 / (12 * M**2)) == 0)
lam = sp.Symbol('lambda', positive=True)
chk('(6f) M -> oo: Lamb shift -> 0 (Dirac degeneracy of 2S1/2, 2P1/2 restored)', sp.limit(dL.subs(M, 1 / lam), lam, 0) == 0)
chk('(6f) M -> oo: E4(n,l,j) -> Dirac -(m/2n^3)(1/(j+1/2) - 3/4n), all states n <= 3',
    all(sp.simplify(sp.limit(E4tot[s_].subs(M, 1 / lam), lam, 0)
                    + m / (2 * s_[0]**3) * (1 / (s_[2] + half) - sp.Rational(3, 4 * s_[0]))) == 0 for s_ in states))

# ---------------- (6g) all n, l, j: closed-form expectation values ----------------
# Units of (Z alpha m_r)^k, E = -1/(2n^2). Textbook: <1/r> = 1/n^2 (virial theorem), <1/r^2> = 1/(n^3 (l+1/2))
# (Hellmann-Feynman in l), <1/r^3> = <1/r^2>/(l(l+1)) (Kramers), R(0)^2 = 2 <1/r^2> at l = 0.
# Orbit-orbit: <p_i (delta_ij + rhat_i rhat_j)/r p_j> = 2 J + l(l+1) <1/r^3>, J = Int R'^2 r dr. Integrating by parts
# and using the radial equation r R'' = -2R' + l(l+1) R/r - 2(E r + 1) R:
#   J = -R(0)^2/2 - l(l+1) <1/r^3> + 2E <1/r> + 2 <1/r^2> = 1/(n^3 (l+1/2)) - 1/n^4   for every l,
# hence OO = (3 - delta_l0)/(n^3 (l+1/2)) - 2/n^4. The closed forms are tested against the radial integrals for n <= 5.
EV5 = dict(EV)
EV5.update({(n_, l_): ev(n_, l_) for n_ in (4, 5) for l_ in range(n_)})


def Jrad(n_, l_):
    R = R_nl(n_, l_, r, 1)
    return sp.simplify(sp.integrate(sp.expand(sp.diff(R, r)**2 * r), (r, 0, sp.oo)))


def closed(n_, l_):
    hl = l_ + sp.Rational(1, 2)
    z = (l_ == 0)
    return dict(p2=1 / sp.Integer(n_)**2, p4=sp.Integer(8) / (n_**3 * (2 * l_ + 1)) - sp.Integer(3) / n_**4,
                delta=(1 / (sp.pi * n_**3) if z else sp.Integer(0)),
                r3=(sp.oo if z else 1 / (n_**3 * l_ * hl * (l_ + 1))),
                oo=(3 - (1 if z else 0)) / (n_**3 * hl) - sp.Integer(2) / n_**4)


chk('(6g) Int R\'^2 r dr = 1/(n^3 (l+1/2)) - 1/n^4, all states n <= 5 (radial equation + Kramers)',
    all(sp.simplify(Jrad(n_, l_) - (1 / (n_**3 * (l_ + sp.Rational(1, 2))) - sp.Rational(1, n_**4))) == 0 for (n_, l_) in EV5))
chk('(6g) closed forms of <p^2>, <p^4>, <delta^3>, <1/r^3>, <p(1 + rhat rhat)p/r> = radial integrals, all states n <= 5',
    all(sp.simplify(EV5[st][key] - closed(*st)[key]) == 0 for st in EV5 for key in ('p2', 'p4', 'delta', 'oo'))
    and all(sp.simplify(EV5[st]['r3'] - closed(*st)['r3']) == 0 for st in EV5 if st[1] > 0))
nS, lS = sp.symbols('n l', positive=True)


def E4_general(case, oo_scale=1):
    """complete (Z alpha)^4 coefficient with the closed forms, symbolic in n (and l); case: 'S', 'j=l+1/2', 'j=l-1/2'."""
    hlS = lS + half
    if case == 'S':
        p4_, dl_, r3_, oo_, sL_, l_, j_ = 8 / nS**3 - 3 / nS**4, 1 / (sp.pi * nS**3), 0, 4 / nS**3 - 2 / nS**4, 0, 0, half
    else:
        sL_ = lS if case == 'j=l+1/2' else -(lS + 1)
        p4_, dl_, r3_, oo_ = 8 / (nS**3 * (2 * lS + 1)) - 3 / nS**4, 0, 1 / (nS**3 * lS * hlS * (lS + 1)), 3 / (nS**3 * hlS) - 2 / nS**4
        l_, j_ = lS, lS + (half if case == 'j=l+1/2' else -half)
    tot = (E4f + kin4) / nS**4 - (1 / m**3 + 1 / M**3) * mr**4 * p4_ / 8 + sp.pi * mr**3 * dl_ * (1 / (2 * m**2) + 1 / (2 * M**2)) \
        + mr**3 * sL_ * r3_ * (1 / (4 * m**2) + 1 / (2 * m * M)) - oo_scale * mr**3 * oo_ / (2 * m * M)
    last = mr**3 / (2 * nS**3 * M**2) * (1 / (j_ + half) - 1 / (l_ + half)) if case != 'S' else 0
    bg = -mr / (2 * nS**3) * (1 / (j_ + half) - sp.Rational(3, 4) / nS + mr / (4 * nS * (m + M))) + last
    return sp.simplify(tot - bg)


chk('(6g) complete (Z alpha)^4 spectrum = Barker-Glover for ALL n, l, j (symbolic in n, l, m, M; S states, j = l + 1/2, j = l - 1/2)',
    all(E4_general(case) == 0 for case in ('S', 'j=l+1/2', 'j=l-1/2')))
chk('(6g) control: with the orbit-orbit term halved the all-n identity fails in every case',
    all(E4_general(case, oo_scale=half) != 0 for case in ('S', 'j=l+1/2', 'j=l-1/2')))
chk('(6g) the symbolic formula reproduces the state-by-state totals for n <= 3',
    all(sp.simplify(sum(contribs(*s_).values()) - BG(*s_)) == 0 for s_ in states))

# ---------------- (7) numbers for muonic hydrogen ----------------
num = {m: m_mu, M: m_p}
to_meV = 1e9                                            # MeV -> meV
pref = (Z_num * alpha_num)**4
dL_meV = float(dL.subs(num)) * pref * to_meV
dL_DF_meV = float(dL_DF.subs(num)) * pref * to_meV
dL_noDF_meV = dL_meV - dL_DF_meV
bench = dict(Antognini2013_Table1_item17=dict(Pachucki=0.0575, Nature2010=0.05750, Borie_v6=0.0575,
                                              Indelicato_Eq88=0.05747, our_choice=0.05747),
             Eides2001_TableXI_BarkerGlover=0.0575)
chk('(7) muH: (Z alpha)^4 m_r^3/(48 M^2) = %.6f meV agrees with Antognini et al. Table 1 #17 (0.05747) and Eides Table XI '
    '(0.0575) to the quoted digits' % dL_meV, abs(dL_meV - 0.05747) <= 0.5e-5 and abs(dL_meV - 0.0575) <= 0.5e-4)
print('  Lamb shift recoil (Z alpha)^4 m_r^3/(48 M^2) = %.6f meV; DF part %.6f meV; without DF %.6f meV'
      % (dL_meV, dL_DF_meV, dL_noDF_meV))

# ---------------- output ----------------
mrs = sp.Symbol('m_r', positive=True)
nice = lambda e: str(sp.factor(sp.simplify(e)))
out.update(
    script='calc/muH_recoil.py', passed=bool(ok),
    conventions='m = muon, M = proton, m_r = mM/(m+M), M_t = m+M, Z alpha; Bjorken-Drell; rest frame of P; '
                'V(q) = -4 pi Z alpha/q^2; energies at the hyperfine centroid (proton spin averaged)',
    K_R='V(q_perp) T^{mu nu} gamma_mu x gamma_nu, T = g - u u - q_perp q_perp/q_perp^2, at u.q = 0; '
        'rest frame: -V(q)(delta_ij - qhat_i qhat_j) alpha^i x alpha^j between the spinors',
    G_ET='-i [L+(k) x L+(-k)/(W - E1 - E2) - L-(k) x L-(-k)/(W + E1 + E2)] (g0 x g0), L+-(k) = (E +- alpha.k +- beta m)/2E',
    perturbation='dU = [g_C^{-1} - g_ET^{-1}] + [U^dag K_C U - V] + U^dag K_R U, U = u_mu(k) x u_p(-k); '
                 'Delta W = <dU> (1 + O((Z alpha)^2))',
    operators=OPS,
    momentum_kernel_proton_spin_averaged='V(q){1 - q^2 (1/8m^2 + 1/8M^2) + i s.(k x k\')(1/4m^2 + 1/2mM) '
                                         '+ (k+k\').(1 - qhat qhat).(k+k\')/4mM}',
    expectation_values_units_ZalphaMr={f'{n}{"SPD"[l]}': {kk_: str(vv) for kk_, vv in e.items()} for (n, l), e in EV.items()},
    E4_contributions_2S1half={kk_: nice(vv) for kk_, vv in c2S.items()},
    E4_contributions_2P1half={kk_: nice(vv) for kk_, vv in c2P.items()},
    LambShift_contributions={kk_: str(vv) for kk_, vv in dL_parts.items()},
    E4_total_formula='(Z alpha)^4 coefficient = -(m_r/2n^3)[1/(j+1/2) - 3/4n + m_r/(4n(m+M))] '
                     '+ (m_r^3/2n^3 M^2)[1/(j+1/2) - 1/(l+1/2)](1 - delta_l0)  [= Barker-Glover, Eides et al. Eq. (37)]',
    E4_all_n='Barker-Glover reproduced symbolically in n, l (S states, j = l +- 1/2), m, M with the closed forms '
             '<p^4> = 8/(n^3(2l+1)) - 3/n^4, <delta^3> = delta_l0/(pi n^3), <1/r^3> = 1/(n^3 l(l+1/2)(l+1)), '
             '<p_i(delta_ij + rhat_i rhat_j)/r p_j> = (3 - delta_l0)/(n^3(l+1/2)) - 2/n^4 (tested against radial integrals, n <= 5)',
    LambShift_formula='E(2P1/2) - E(2S1/2) = (Z alpha)^4 m_r^3/(48 M^2)',
    LambShift_meV=dL_meV,
    DarwinFoldy=dict(operator='(pi Z alpha/2M^2) delta^3(r): proton Darwin term from G_R (proton spinor structure in G_ET)',
                     level_shift='(Z alpha)^4 m_r^3/(2 n^3 M^2) delta_l0',
                     LambShift_part_formula='-(Z alpha)^4 m_r^3/(16 M^2)', LambShift_part_meV=dL_DF_meV,
                     convention_used='kept in the recoil term: it is the delta_l0 piece of Barker-Glover Eq. (37); '
                                     'radius = Sachs r_E (Eides et al. Eqs. (163)-(166), Antognini et al. r_E from G_E)',
                     alternative='DF moved into the radius (r^2 -> r_E^2 + 3/4M^2, Friar-Martorell-Sprung): recoil '
                                 'remainder = (Z alpha)^4 m_r^3/(12 M^2)',
                     alternative_meV=dL_noDF_meV),
    benchmarks=bench,
    inputs=dict(alpha_inv=inp['alpha_inv']['value'], m_mu_MeV=m_mu, m_p_MeV=m_p, Z=Z_num, source='calc/inputs.json'),
)
os.makedirs(os.path.join(HERE, '..', 'results'), exist_ok=True)
json.dump(out, open(os.path.join(HERE, '..', 'results', 'muH_recoil.json'), 'w'), indent=1, default=str)
print('PASS' if ok else 'FAIL')
raise SystemExit(0 if ok else 1)
