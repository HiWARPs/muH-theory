"""item (a),(c): physical masses and moments, in micro-eV, plus decomposition of (c)."""
import json, numpy as np
from alpha6 import *
c=json.load(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '../../calc/inputs.json')))
v=lambda k:c[k]['value']
al=1/v('alpha_inv'); m,M=v('m_mu_MeV'),v('m_p_MeV'); mr=m*M/(m+M); kp=v('mu_p')-1; amu=v('a_mu')
def show(t,H,f):
    x=levels(H); print(f"{t:34s} {x['FS']*f:12.5f} {x['h1']*f:12.5f} {x['h3']*f:12.5f}")
if __name__=="__main__":
    a,b=m/mr,M/mr
    f4=al**4*mr*1e12; f6=al**6*mr*1e12
    show('(a) Breit-Pauli',H4(a,b,amu,kp),f4); show('(a) a_mu part',H4(a,b,amu,kp)-H4(a,b,0,kp),f4)
    for lab,k1 in(('k1=0',0.),('k1=a_mu',amu)):
        tot,out=H6(a,b,k1,kp,True); s2=second(a,b,k1,kp)
        show('(c) total '+lab,tot+s2,f6)
    tot,out=H6(a,b,0.,kp,True); s2=second(a,b,0.,kp)
    for k_,h in out.items(): show('   '+k_,h,f6)
    show('   second order',s2,f6)
    show('(c) spinless-moment proton g2=0,c2=0',H6(a,b,0.,-1.)+second(a,b,0.,-1.)-(H6(a,b,0.,-1.)+second(a,b,0.,-1.))*0,f6)
    print('literature 5m/256-m^2/64M:',al**6*(5*m/256-m*m/64/M)*1e12)
    print('exact mr version 5/256.. see FS linear in 1/M test')
    # polynomial in proton moment mu_p (quadratic exactly): E6 = A + B mu + C mu^2, kappa2=mu-1
    E=lambda mu:H6(a,b,0.,mu-1)+second(a,b,0.,mu-1)
    e0,e1,em=E(0.),E(1.),E(-1.); C=(e1+em)/2-e0; B=(e1-em)/2; mp=kp+1
    show('  mu^0',e0,f6); show('  mu^1',B*mp,f6); show('  mu^2',C*mp*mp,f6)
    assert abs(e0+B*mp+C*mp**2-E(mp)).max()<1e-9
    # swap symmetry of the full 12x12
    SW=np.kron(np.eye(3),np.array([[1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1]]))
    print('swap symmetry:',abs(SW@E6(1.,3.,.3,.7)@SW-E6(3.,1.,.7,.3)).max())
