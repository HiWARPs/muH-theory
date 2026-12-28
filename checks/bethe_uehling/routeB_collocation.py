"""Route B: Bethe logarithm of muonic hydrogen with the Uehling potential in H0.

Method: radial resolvent (H0 - E0 + k)^{-1} computed at each photon energy k by multi-domain
Chebyshev collocation (direct linear solve), then the k integral
  S = sum_m |<m|p|phi>|^2 x_m ln|2 x_m| ,  x_m = E_m - E0
    = int_0^1 dk [k J(k) - <p^2>] + int_1^oo dk G(k)/k + A ln 2,
  J(k) = <p phi|(H0-E0+k)^{-1}|p phi>,  G(k) = <grad V phi|(H0-E0+k)^{-1}|grad V phi>,
  A = <p (H0-E0) p> = (1/2)<lap V> = -int R R' V' r^2 dr,
which uses  k J - <p^2> + A/k = G/k  (exact, since (H0-E0) grad phi = -grad V phi), so the
large-k region needs no numerical subtraction.  Channel states with x_m < 0 or x_m ~ 0
(1S, 2S below/at 2P; 2P at 2S) are projected out of the sources and added back exactly as
|p_b|^2 x_b ln|2 x_b|.   ln k0 = (n^3/2) S.
Units: reduced-mass atomic units, V = -1/r + eps u(r), u = -(2/3) int dz w(z) e^{-2 beta z r}/r.
"""
import json, math, sys
import numpy as np

INP = __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '../../calc/inputs.json')


def inputs():
    d = json.load(open(INP))
    a = 1 / d['alpha_inv']['value']
    me, mm, mp = d['m_e_MeV']['value'], d['m_mu_MeV']['value'], d['m_p_MeV']['value']
    mu = mm * mp / (mm + mp)
    Z = d['Z_muH']['value']
    return dict(alpha=a, eps=a / math.pi, beta_red=me / (Z * a * mu), beta_mu=me / (Z * a * mm))


# ---------------- Uehling potential:  u(r) = -(2/3) U(2 beta r)/r ----------------
# U(lam) = int_1^oo dz w(z) e^{-lam z} = int_0^oo dth tanh^2(th)(1+sech^2(th)/2) e^{-lam cosh th}
# (z = cosh th; integrand even and analytic in |Im th|<pi/2 -> trapezoid is spectrally accurate)
def uehling_U(lam, h=0.025):
    lam = np.atleast_1d(lam)
    thmax = np.log(200.0 / lam.min()) + 2.0
    th = np.arange(0.0, thmax + h, h)
    wts = np.full(th.size, h); wts[0] = h / 2
    f = np.tanh(th) ** 2 * (1 + 0.5 / np.cosh(th) ** 2)
    ch = np.cosh(th)
    U = np.empty(lam.size); U1 = np.empty(lam.size)
    for i0 in range(0, lam.size, 500):
        E = np.exp(-np.outer(lam[i0:i0 + 500], ch))
        U[i0:i0 + 500] = E @ (wts * f)
        U1[i0:i0 + 500] = E @ (wts * f * ch)  # = -dU/dlam
    return U, U1


def potential(r, eps, beta):
    V = -1 / r
    dV = 1 / r ** 2
    if eps != 0.0:
        U, U1 = uehling_U(2 * beta * r)
        V = V + eps * (-(2 / 3) * U / r)
        dV = dV + eps * ((2 / 3) * U / r ** 2 + (2 / 3) * 2 * beta * U1 / r)
    return V, dV


# ---------------- multi-domain Chebyshev grid ----------------
def cheb(N):
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.ones(N + 1); c[0] = c[-1] = 2; c *= (-1) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1 / c) / (dX + np.eye(N + 1))
    D -= np.diag(D.sum(axis=1))
    return x, D


def cc_weights(N):
    # Clenshaw-Curtis weights on [-1,1] for the Chebyshev-Lobatto nodes
    theta = np.pi * np.arange(N + 1) / N
    w = np.zeros(N + 1); v = np.ones(N - 1)
    if N % 2 == 0:
        w[0] = w[N] = 1 / (N ** 2 - 1)
        for k in range(1, N // 2):
            v -= 2 * np.cos(2 * k * theta[1:-1]) / (4 * k ** 2 - 1)
        v -= np.cos(N * theta[1:-1]) / (N ** 2 - 1)
    else:
        w[0] = w[N] = 1 / N ** 2
        for k in range(1, (N - 1) // 2 + 1):
            v -= 2 * np.cos(2 * k * theta[1:-1]) / (4 * k ** 2 - 1)
    w[1:-1] = 2 * v / N
    return w


class Grid:
    def __init__(self, N=20, r0=1e-22, ratio=1.8, rgeo=2.0, dlin=3.0, rmax=92.0):
        br = [r0]
        while br[-1] * ratio < rgeo:
            br.append(br[-1] * ratio)
        br.append(rgeo)
        while br[-1] < rmax - 1e-9:
            br.append(min(br[-1] + dlin, rmax))
        self.br = np.array(br)
        self.nd = len(br) - 1
        self.N = N
        x, D = cheb(N)
        x = x[::-1]; D = D[::-1, ::-1]  # increasing nodes
        w = cc_weights(N)[::-1]
        rs, Ds, ws, hs = [], [], [], []
        for d in range(self.nd):
            a, b = br[d], br[d + 1]
            rs.append(a + (b - a) * (x + 1) / 2)
            Ds.append(D * 2 / (b - a))
            ws.append(w * (b - a) / 2)
            hs.append(np.full(N + 1, b - a))
        self.r = np.concatenate(rs)
        self.w = np.concatenate(ws)
        self.h = np.concatenate(hs)  # domain width at each node (row scaling)
        n = self.r.size
        self.n = n
        Dg = np.zeros((n, n))
        for d in range(self.nd):
            s = d * (N + 1)
            Dg[s:s + N + 1, s:s + N + 1] = Ds[d]
        self.D = Dg
        self.D2 = Dg @ Dg  # block diagonal -> D^2 per domain
        interior = np.zeros(n, bool)
        for d in range(self.nd):
            s = d * (N + 1)
            interior[s + 1:s + N] = True
        self.interior = interior

    def integ(self, f):
        return float(np.dot(self.w, f))


def _interfaces(g, A, first_row):
    N = g.N
    for d in range(g.nd):
        s = d * (N + 1)
        if d == 0:
            A[s] = first_row
        else:  # value continuity
            A[s, s] = 1.0; A[s, s - 1] = -1.0
        e = s + N
        if d == g.nd - 1:
            A[e, e] = 1.0  # vanishes at rmax
        else:  # derivative continuity, scaled by domain width
            A[e] = (g.D[e] - g.D[e + 1]) * g.h[e]
    return A


class ChannelY:
    """Resolvent in reduced form y = r R:  [-(1/2) d^2 + l(l+1)/2r^2 + V - E + k] y = s.
    ODE rows scaled by (domain width)^2."""

    def __init__(self, g, l, V):
        self.g, self.l = g, l
        sc = g.h ** 2
        H = (-0.5 * g.D2 + np.diag(l * (l + 1) / (2 * g.r ** 2) + V)) * sc[:, None]
        A = np.zeros((g.n, g.n))
        A[g.interior] = H[g.interior]
        fr = np.zeros(g.n); fr[0] = 1.0  # y(r0) = 0 (error ~ r0, irrelevant)
        self.A = _interfaces(g, A, fr)
        self.sc = np.where(g.interior, sc, 0.0)

    def solve(self, shift, rhs):
        M = self.A - np.diag(shift * self.sc)
        return np.linalg.solve(M, rhs * self.sc[:, None])


class ChannelF:
    """Bound states in regular form f = y / r^(l+1):
       -(1/2) f'' - (l+1) f'/r + V f = E f ; rows scaled by r*h.
       BC f'(r0) = 0: admixes the irregular solution only at relative order r0^2 (r0 = 1e-22)."""

    def __init__(self, g, l, V):
        self.g, self.l = g, l
        r = g.r
        sc = r * g.h
        L = (-0.5 * g.D2 - np.diag((l + 1) / r) @ g.D + np.diag(V)) * sc[:, None]
        A = np.zeros((g.n, g.n))
        A[g.interior] = L[g.interior]
        self.A = _interfaces(g, A, g.D[0] * g.h[0])
        self.Bd = sc.copy(); self.Bd[~g.interior] = 0.0

    def eigen(self, E0, f0, it=60):
        g, l = self.g, self.l
        wt = g.w * g.r ** (2 * l + 2)
        f = f0 / math.sqrt(np.dot(wt, f0 ** 2))
        E = E0
        for i in range(it):
            z = np.linalg.solve(self.A - np.diag(E * self.Bd), self.Bd * f)
            Enew = E + np.dot(wt, f * z) / np.dot(wt, z * z)
            f = z / math.sqrt(np.dot(wt, z * z))
            done = abs(Enew - E) < 2e-16 * abs(E) and i > 3
            E = Enew
            if done:
                break
        f = f * np.sign(f[0])
        R = g.r ** l * f
        Rp = g.D @ f * g.r ** l + (l * g.r ** (l - 1) * f if l > 0 else 0.0)
        return E, R, Rp


def composite(edges, n):
    x, w = np.polynomial.legendre.leggauss(n)
    xs, ws = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        xs.append(a + (b - a) * (x + 1) / 2); ws.append(w * (b - a) / 2)
    return np.concatenate(xs), np.concatenate(ws)


def states(eps, beta, g):
    r = g.r
    V, dV = potential(r, eps, beta)
    c0, c1 = ChannelF(g, 0, V), ChannelF(g, 1, V)
    st = {}
    st['1S'] = c0.eigen(-0.5, 2 * np.exp(-r))
    st['2S'] = c0.eigen(-0.125, (1 - r / 2) * np.exp(-r / 2) / math.sqrt(2))
    st['2P'] = c1.eigen(-0.125, np.exp(-r / 2) / math.sqrt(24))
    return V, dV, st


def bethe(state, eps, beta, g, nq=20, ymax=75.0, verbose=False):
    """state in {'2S','2P'}; returns dict with ln k0 and pieces."""
    r = g.r
    V, dV, st = states(eps, beta, g)
    n = 2
    E, R, Rp = st[state]
    yb = {k: r * v[1] for k, v in st.items()}
    if state == '2S':
        chans = [(1, 1.0, r * Rp, ['2P'])]
    else:
        chans = [(0, 1 / 3, r * (Rp + 2 * R / r), ['1S', '2S']),
                 (2, 2 / 3, r * (Rp - R / r), [])]
    gsrc = r * dV * R
    A = -g.integ(R * Rp * dV * r ** 2)
    out = dict(E=E, A=A, E1S=st['1S'][0], E2S=st['2S'][0], E2P=st['2P'][0], bound=[])
    P2 = 0.0; P2reg = 0.0; Areg = A; bterm = 0.0
    srcs = []
    for (lp, wt, s, bs) in chans:
        P2 += wt * g.integ(s * s)
        s_reg, g_reg = s.copy(), gsrc.copy()
        for b in bs:
            cb = g.integ(yb[b] * s); db = g.integ(yb[b] * gsrc)
            xb = st[b][0] - E
            s_reg -= cb * yb[b]; g_reg -= db * yb[b]
            Areg -= wt * xb * cb * cb
            if cb != 0.0 and xb != 0.0:
                bterm += wt * cb * cb * xb * math.log(abs(2 * xb))
            out['bound'].append((b, xb, wt * cb * cb, -db / cb if cb != 0 else None))
        P2reg += wt * g.integ(s_reg * s_reg)
        srcs.append((ChannelY(g, lp, V), wt, s_reg, g_reg))
    out['P2'] = P2

    def JG(k):
        J = 0.0; G = 0.0
        for (chn, wt, s_reg, g_reg) in srcs:
            Z = chn.solve(E - k, np.stack([s_reg, g_reg], axis=1))
            J += wt * g.integ(s_reg * Z[:, 0]); G += wt * g.integ(g_reg * Z[:, 1])
        return J, G

    chk = []
    for k in (1.0, 30.0):  # identity  k J - P2 + A/k = G/k
        J, G = JG(k)
        chk.append((k * J - P2reg + Areg / k) / (G / k) - 1)
    out['identity_check'] = chk
    k1, w1 = composite([0.0, 0.02, 0.1, 0.3, 1.0], nq)
    I1 = sum(wi * (ki * JG(ki)[0] - P2reg) for ki, wi in zip(k1, w1))
    yq, wq = composite([0.0, 2.0, 6.0, 12.0, 20.0, 30.0, 42.0, 56.0, ymax], nq)
    Gy = np.array([JG(math.exp(yi))[1] for yi in yq])
    I2 = float(np.dot(wq, Gy))
    S = I1 + I2 + Areg * math.log(2) + bterm
    out.update(I1=I1, I2=I2, Areg=Areg, P2reg=P2reg, boundterm=bterm, S=S, lnk0=n ** 3 / 2 * S,
               G_at_ymax=Gy[-1])
    return out


KEYS = ('lnk0', 'E', 'P2', 'A', 'I1', 'I2', 'Areg', 'P2reg', 'boundterm', 'identity_check', 'G_at_ymax')

if __name__ == '__main__':
    p = inputs()
    g = Grid()
    print('grid points', g.n, 'domains', g.nd)
    for st in ('2S', '2P'):
        o = bethe(st, 0.0, p['beta_red'], g)
        print(st, 'Coulomb', {k: o[k] for k in KEYS}, o['bound'], flush=True)
