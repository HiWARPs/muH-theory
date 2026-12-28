#!/usr/bin/env python3
"""Does the theory budget move the measured 2S hyperfine splitting of muonic hydrogen? CREMA: h nu_s - h nu_t = E_hfs(2S) + C_HFS with C_HFS = -E_hfs(2P3/2) + delta = -3.2480(2) meV (1208.2637, Eq. (linear-combination)).
The Lamb shift, r_p and all S-level corrections drop out; only C_HFS enters. It is taken from muH_P_levels; the off-forward two-photon exchange in the 2P levels is calculated here:
pi0 exchange V = K s1.grad s2.grad G(r) (s: Pauli matrices), normalised to the 1S value of offforward_tpe; tested against the 2P values of Huong, Kou, Moussallam, 1511.06255, Table (Eshifts)."""
import contextlib, io, json, math, os, sys
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); f = ROOT + '/calc/offforward_tpe.py'; O = dict(__file__=f)
with contextlib.redirect_stdout(io.StringIO()): exec(open(f).read().split('# ---- 3. rest of the hfs')[0], O)
RES, OK = {}, [True]
def record(name, passed, **info):
    RES[name] = dict(passed=bool(passed), **{k: str(z) for k, z in info.items()}); OK[0] &= bool(passed); print('PASS' if passed else 'FAIL', name, info, flush=True)
P, g, mpi, m, A, ueV, integral = math.pi, O['al']*O['mr'], O['mpi'], O['m'], O['A'], O['ueV'], O['integral']
j0 = lambda q: g**5/(24*q)*(6/(g - 1j*q)**4).imag                                                              # <j0(qr)>, <j2(qr)> in 2P; j2 by its series at small q
j2 = lambda q: np.where(q < .03*g, 2*(q/g)**2*(1 - 4*(q/g)**2), g**5/24*(3/q**3*(1/(g - 1j*q)**2).imag - 6/q*(1/(g - 1j*q)**4).imag - 6/q**2*(1/(g - 1j*q)**3).real))
rho = {1: lambda q: 1/(1 + (q/(2*g))**2)**2, 2: lambda q: (1 - 3*(q/g)**2 + 2*(q/g)**4)/(1 + (q/g)**2)**4}     # densities of 1S, 2S
I = lambda w, G: integral(lambda q: q**5*w(q)*G(q), np.concatenate([g*10.**np.arange(-6, 3, .5), mpi*10.**np.arange(-3, 9, .5)]))/(2*P**2)        # int d^3q/(2pi)^3 q^2 G w
def levels(G, E1):
    """hfs of 2S and the 2P levels, micro-eV; K from E1 = 1S hfs"""
    K = E1/(-4/3*I(rho[1], G)); Y, T = -K/3*I(j0, G), K/3*I(j2, G); return dict(hfs_2S=-4/3*K*I(rho[2], G), P32_F1=-5/3*(Y - .4*T), P32_F2=Y - .4*T, P12_F0=Y - 4*T, P12_F1=-(Y - 4*T)/3)
Yuk = lambda q: 1/(q*q + mpi**2); a = g/mpi; c = mpi**2/(4*P)*mpi/(4*(1 + a)**4)                                 # Y_S, Y_P, T_P of 1511.06255 for a constant vertex
r = dict(Y_S=I(rho[2], Yuk)/(c*a**4*(8 + 11*a + 8*a*a + 2*a**3)), Y_P=-I(j0, Yuk)/(c*a**5), T_P=I(j2, Yuk)/(c*a**5*(5 + 4*a + a*a)/2))
record('matrix_elements_of_1511_06255', all(abs(z - 1) < 1e-4 for z in r.values()), ratios=r)
t = levels(Yuk, -.195*8); tab = dict(P32_F1=2.1e-7, P32_F2=-1.3e-7, P12_F0=-2.8e-4, P12_F1=.9e-4)               # its table: 2S hfs -0.049 - 0.146
record('table_of_1511_06255', all(abs(t[k] - v) < .06*abs(v) for k, v in tab.items()), here=t, table=tab)
pi = levels(lambda q: np.array([A(-z*z, m) for z in q])/(q*q + mpi**2)/(1 + (q/1300)**2), O['E1']); dpi = pi['P32_F1'] - pi['P32_F2']
C_old, uC, C = -3.2480, .0002, json.load(open(ROOT + '/results/muH_P_levels.json'))['C_HFS_meV']; x, ux = O['raw']['hfs_2S_muH_exp_meV']['value'], O['raw']['hfs_2S_muH_exp_meV']['unc']
shift = (C_old - C)*1e3 - dpi; th = json.load(open(ROOT + '/results/hfs_scaling.json')); d = (th['E2_meV'] - x - shift*1e-3)*1e3
record('off_forward_exchange_negligible_in_the_extraction', abs(dpi) < 1e-3*ux*1e3, C_HFS_change_microeV=dpi); record('new_2P_levels_within_the_error_of_C_HFS', abs(C - C_old) < uC, here=C, CREMA=C_old)
print(f'pi0 exchange, micro-eV: 2S {pi["hfs_2S"]:.3f}; 2P3/2 F=1 {pi["P32_F1"]:.1e}, F=2 {pi["P32_F2"]:.1e}; 2P1/2 F=0 {pi["P12_F0"]:.1e}, F=1 {pi["P12_F1"]:.1e}')
print(f'measured 2S hfs: {x} -> {x + shift*1e-3:.5f}({ux*1e4:.0f}) meV, change {shift:+.3f} micro-eV; prediction minus experiment {d:.1f}({math.hypot(ux*1e3, th["E2_unc_microeV"]):.1f}) micro-eV')
# ---- the other direction: the 2S splitting from a 1S splitting measured to 1 ppm at the predicted value, and what the two CREMA lines then give; micro-eV
val = lambda k: (float(O['raw'][k]['value'])*1e3, float(O['raw'][k]['unc'])*1e3); (EL, uL), (H2, uH), nS = val('E_L_muH_exp_meV'), val('hfs_2S_muH_exp_meV'), json.load(open(ROOT + '/results/nS_hfs.json'))
E1, D21, uD, CL = th['E1_meV']*1e3, nS['D21_microeV'], nS['D21_unc_microeV'], json.load(open(ROOT + '/results/muH_P_levels.json'))['C_L_meV']*1e3; E2n, u2n = (E1 + D21)/8, math.hypot(1e-6*E1, uD)/8
vt = (16*uL**2 - uH**2)/8; vs = uH**2 - vt; w = vt/(vs + vt); dH = E2n - H2                                   # variances of nu_s and nu_t from those of E_L = nu_s/4 + 3 nu_t/4 - C_L and of the hfs, uncorrelated; w: best weight of nu_s in E_L if the hfs is known
hGHz = float(O['raw']['h_Js']['value'])/float(O['raw']['e_C']['value'])*1e15; nus, unus = (float(O['raw']['nu_s_muH_exp_GHz'][k]) for k in ('value', 'unc'))
record('E_L_and_hfs_give_back_nu_s', abs((EL + CL + .75*(H2 + C_old*1e3))/hGHz - nus) < .03 and abs(math.sqrt(vs)/hGHz - unus) < .03, nu_s_GHz=(EL + CL + .75*(H2 + C_old*1e3))/hGHz, unc=math.sqrt(vs)/hGHz, CREMA=(nus, unus))
inv = dict(hfs_2S=E2n, unc=u2n, unc_from_1S=1e-6*E1/8, unc_from_D21=uD/8, exp_unc_over_unc=uH/u2n, best_weight_nu_s=w, E_L_shift=dH*(.25 - w), E_L_unc=math.sqrt(vs*vt/(vs + vt)), E_L_unc_exp=uL, P32_distance=th['E2_meV']*1e3 - (H2 + C_old*1e3), P32_unc=math.hypot(uH, th['E2_unc_microeV']), P32_theory=-C_old*1e3, P32_theory_unc=uC*1e3)
record('Lamb_shift_unchanged', abs(inv['E_L_shift']) < .1*uL and inv['E_L_unc'] > .98*uL); print('1S at 1 ppm, micro-eV:', {k: round(z, 4) for k, z in inv.items()})
json.dump(dict(all_passed=OK[0], checks=RES, from_1S_microeV=inv, pion_microeV=pi, C_HFS_change_pion_microeV=dpi, shift_microeV=shift, hfs_2S_exp_meV=x + shift*1e-3, unc_meV=ux, theory_minus_exp_microeV=d), open(ROOT + '/results/check_2S_hfs_extraction.json', 'w'), indent=1); print('ALL PASS' if OK[0] else 'FAILURES'); sys.exit(0 if OK[0] else 1)
