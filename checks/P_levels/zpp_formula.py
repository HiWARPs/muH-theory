"""Published formula: J. Zatorski, V. Patkos, K. Pachucki, 'Quantum electrodynamics of two-body systems with arbitrary masses
up to alpha^6 order', arXiv:2207.14155, Eq. (spinspin) and the coefficients B,C,D,F, transcribed; compared with alpha6.py."""
import numpy as np
from alpha6 import *
from c_physical import m,M,kp,amu,al,mr,show
a,b=m/mr,M/mr
def zpp(m1,m2,k1,k2,n=NN_,l=LL_):
    G1,G2=2*(1+k1),2*(1+k2); ll=l*(l+1); d3=(2*l-1)*(2*l+3); t=2*l+1
    l0=d3/t; l1=3/(2*ll)+4/t**2; l2=-3/(4*l*l)+13/(4*ll)-3/(4*(l+1)**2)+8/t**2
    l4=-3/(4*ll)-3/d3-3/(2*t*t); l5=3/(2*l*l)-1/(2*ll)+3/(2*(l+1)**2)
    l6=3/(4*l*l)-9/(4*ll)+3/(4*(l+1)**2)+4/d3-6/t**2; l7=-4/d3+2/(3*t*t)
    l8=-3/l**2+7/ll-3/(l+1)**2-72/d3+20/t**2; l9=-1/l**2+3/ll-1/(l+1)**2-12/d3+8/t**2
    l10=-3/l**2+13/ll-3/(l+1)**2+36/d3+32/t**2
    l11=15/l**2-29/ll+15/(l+1)**2-12/(2*l-1)**2+116/d3-96/t**2-12/(2*l+3)**2
    mu=m1*m2/(m1+m2)
    def B(m1,m2,g1,g2):
        x,y,w,q=mu**2/m1**2,mu**2/(m1*m2),mu**3/m1**3,mu**4/(m1*m2)**2
        B5=x/8*(24*(g1-1)-6*g1**2-3*g1*g2*(1-g2)+16*ll*(2-g1))+y/8*g1*(48+3*g2*(1-g2)-64*ll)\
           -3*w/8*(12*(1-g1)-g1*g2*(1-g2)-16*ll*(1-g1))+q*(-4.5-3/8*g1*g2+3/32*g1**2*g2**2+6*ll)
        B4=3/(8*ll)*(x*l0*(2*(g1**2-1)+g1*g2*(1-g2)+8*ll*(g1-1))+y*g1*l0*(g2*(g2-1)+8*ll)+w*l0*(4*(1-g1)-g1*g2*(1-g2))
           +q*(9*g1**2*g2**2+(g1*g2+2)*(32*ll-24))/(8*t))
        B3=x/2*(-6+(2*g1*(g1-1)+g1*g2*(1-g2))*l2+(1-g1)*l5)+y/2*g1*(12-(2+g2*(1-g2))*l2-l5)\
           +w/2*(12*(g1-1)+(4*(1-g1)-g1*g2*(1-g2))*l2)+q/2*(-6+(2+g1*g2)*l2+3/8*g1**2*g2**2*l6)
        return B5/n**5+B4/n**4+B3/n**3
    def D(m1,m2,g1,g2):
        y,z,q=mu**2/(m1*m2),mu**3/(m1**2*m2),mu**4/(m1*m2)**2
        D4=-z*(g1-2)*l0-y/2*l0*(2*(1-g1)+g1*g2)-q*(3*(g1**2*g2**2-16)+64*ll)/(32*t)
        D3=z*2*(g1-2)*(l1-3)/3+y/12*(24*(g1-1)-15*g1*g2+4*(2*(1-g1)+g1*g2)*l1)+q/2*((g1**2*g2**2-16)*l4/12-6+l7)
        return D4/n**4+D3/n**3
    D5=mu**2/(m1*m2)*ll*G1*G2/6+mu**4/(m1*m2)**2*4*ll/3
    def Fc(m1,m2,g1,g2):
        y,z,q=mu**2/(m1*m2),mu**3/(m1**2*m2),mu**4/(m1*m2)**2
        F5=(z*9/4*(g1-2)*(4-6*g2+3*g1*g2+16*ll)+y/2*(18*(1-g1)-45/4*g1*g2+ll*(47*g1*g2+72*(1-g1)))
            +q*(l0*(5-3*g1*g2)*t+6+4.5*g1*g2-9/8*g1**2*g2**2))/d3
        F4=-z*3*(g1-2)/(4*ll*t)*(24-18*g2+9*g1*g2+16*ll)+y*3/(8*ll*t)*(48*(g2-1)-15*g1*g2+ll*(32*(g2-1)-28*g1*g2))\
           +1.5*q*((48-72*g1*g2+15*g1**2*g2**2+ll*(12*g1**2*g2**2-64))/(16*ll*t)-3*g1**2*g2**2/(4*l0))
        F3=z/4*(g1-2)*(8*l8+9*(g1-2)*g2*l9)+y/8*(300*g1*g2/(l0*t)-g1*(7*g2-4)*l10-8*(g1-2)*l8+36*(g1-1)*g2*l9)\
           +q/2*(-l10-12/(l0*t)+4.5*g1*g2*(l9+4/(l0*t))+g1**2*g2**2*l11/16)
        return F5/n**5+F4/n**4+F3/n**3
    LL=[[ (Lm[i]@Lm[j]+Lm[j]@Lm[i])/2-(ll/3*np.eye(2*l+1) if i==j else 0) for j in D3] for i in D3]
    OF=sum(np.kron(LL[i][j],S1[i]@S2[j]/4) for i,j in product(D3,D3))
    c=1/(ll*(2*l-1)*t*(2*l+3))*mu
    return c*(B(m1,m2,G1,G2)*O1+B(m2,m1,G2,G1)*O2+(D5/n**5+D(m1,m2,G1,G2)+D(m2,m1,G2,G1))*Oss
              +(Fc(m1,m2,G1,G2)+Fc(m2,m1,G2,G1))*OF)
def coef(H):
    if LL_==2: OT=sum(np.kron((Lm[i]@Lm[j]+Lm[j]@Lm[i])/2-(2*np.eye(5) if i==j else 0),S1[i]@S2[j]/4) for i,j in product(D3,D3))
    T=S12/4 if LL_==1 else OT
    return [ (np.trace(O@H)/np.trace(O@O)).real for O in (O1,O2,Oss,T)]
if __name__=="__main__":
    f6=al**6*mr*1e12
    for lab,k1 in(('k1=0',0.),('k1=a_mu',amu)):
        show('ZPP printed formula '+lab,zpp(a,b,k1,kp),f6); show('alpha6.py           '+lab,E6(a,b,k1,kp),f6)
    for args in [(1.,1e8,0,0),(1.,1.,0,0),(1.,3.,0,0),(1.,1e4,0,1.),(1.,3.,0,1.),(1.,3.,0,-1),(1.,3.,1.,0),(1.,3.,.5,.7)]:
        print(args,'\n  ZPP  LS1,LS2,ss,T:',np.round(coef(zpp(*args)),9),'\n  mine LS1,LS2,ss,T:',np.round(coef(E6(*args)),9))
