// Elastic three-photon exchange at threshold, spin-spin part, photon mass lam, relative to the Fermi contact term, units (Zal)^2, m_r = 1.
// Photon masses lam[] times the factor f. r = m/M. Rank-1 lattice (generator GEN) with random shifts.
// usage: nS_hfs_recoil_hard r seed npts nshift f gen  < models (type kappa a b, for type 3 also 16 coefficients)
// Output per shift, one line each, columns = photon masses: the nm models; the first control variate (leading nonrelativistic ladder + crossed, integral a2/lam^2);
// the second control variate for each model (soft Coulomb loop x [two-photon exchange - its leading part], integral 4 D2(lam)/lam).
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <complex.h>
#include <string.h>
#include <stdint.h>
typedef double complex C;
static C G[4][4][4]; static double g[4]={1,-1,-1,-1};
static void mul44(C a[4][4],C b[4][4],C o[4][4]){for(int i=0;i<4;i++)for(int j=0;j<4;j++){C s=0;for(int k=0;k<4;k++)s+=a[i][k]*b[k][j];o[i][j]=s;}}
static void init(){memset(G,0,sizeof G);for(int i=0;i<4;i++)G[0][i][i]=i<2?1:-1;
 C s[3][2][2]={{{0,1},{1,0}},{{0,-I},{I,0}},{{1,0},{0,-1}}};
 for(int k=0;k<3;k++)for(int i=0;i<2;i++)for(int j=0;j<2;j++){G[k+1][i][j+2]=s[k][i][j];G[k+1][i+2][j]=-s[k][i][j];}}
static void slash(C k[4],C o[4][4]){for(int i=0;i<4;i++)for(int j=0;j<4;j++){C s=0;for(int m=0;m<4;m++)s+=g[m]*k[m]*G[m][i][j];o[i][j]=s;}}
typedef struct{C R[2][4][4][2];C L[2][4][2][4];C V[2][4][4][4];}Leg;     // coupling s (0 Dirac, 1 Pauli), index mu
static void leg(C k[4],double m,int ns,Leg*q){       // photon with incoming momentum k on a line of mass m at rest
 C ks[4][4];slash(k,ks);C k2=k[0]*k[0]-k[1]*k[1]-k[2]*k[2]-k[3]*k[3];
 C dp=1/(k2+2*m*k[0]),dm=1/(k2-2*m*k[0]);C Sp[4][4],Sm[4][4];
 for(int i=0;i<4;i++)for(int j=0;j<4;j++){C a=m*G[0][i][j]+(i==j?m:0);Sp[i][j]=(a+ks[i][j])*dp;Sm[i][j]=(a-ks[i][j])*dm;}
 for(int mu=0;mu<4;mu++)for(int s=0;s<ns;s++){
  if(s==0)memcpy(q->V[0][mu],G[mu],sizeof G[mu]);
  else{C a[4][4],b[4][4];mul44(G[mu],ks,a);mul44(ks,G[mu],b);for(int i=0;i<4;i++)for(int j=0;j<4;j++)q->V[1][mu][i][j]=-(a[i][j]-b[i][j])/(4*m);}
  for(int i=0;i<4;i++)for(int j=0;j<2;j++){C x=0,y=0;for(int l=0;l<4;l++){x+=Sp[i][l]*q->V[s][mu][l][j];y+=q->V[s][mu][j][l]*Sm[l][i];}q->R[s][mu][i][j]=x;q->L[s][mu][j][i]=y;}
 }}
static const int PM[6][3]={{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
static void spin(C a[2][2],C o[3]){o[0]=(a[0][1]+a[1][0])/2;o[1]=I*(a[0][1]-a[1][0])/2;o[2]=(a[0][0]-a[1][1])/2;}
// structures t[s1][s2][s3]
static void amp(C k[3][4],double m,double M,double t[8]){
 Leg l[3],p[3];C T[64][3];memset(T,0,sizeof T);
 for(int i=0;i<3;i++){leg(k[i],m,1,&l[i]);C q[4];for(int j=0;j<4;j++)q[j]=-k[i][j];leg(q,M,2,&p[i]);}
 for(int e=0;e<6;e++){int a=PM[e][0],b=PM[e][1],c=PM[e][2];int ix[3];
  for(ix[b]=0;ix[b]<4;ix[b]++)for(ix[c]=0;ix[c]<4;ix[c]++){C H[2][4];
   for(int i=0;i<2;i++)for(int j=0;j<4;j++){C s=0;for(int n=0;n<4;n++)s+=l[c].L[0][ix[c]][i][n]*G[ix[b]][n][j];H[i][j]=s;}
   for(ix[a]=0;ix[a]<4;ix[a]++){C A[2][2],o[3];for(int i=0;i<2;i++)for(int j=0;j<2;j++){C s=0;for(int n=0;n<4;n++)s+=H[i][n]*l[a].R[0][ix[a]][n][j];A[i][j]=s;}
    spin(A,o);C*d=T[16*ix[0]+4*ix[1]+ix[2]];for(int i=0;i<3;i++)d[i]+=o[i];}}}
 for(int i=0;i<64;i++){double s=g[i>>4]*g[(i>>2)&3]*g[i&3];for(int j=0;j<3;j++)T[i][j]*=s;}
 C tt[8]={0};
 for(int e=0;e<6;e++){int a=PM[e][0],b=PM[e][1],c=PM[e][2];int ix[3];
  for(ix[b]=0;ix[b]<4;ix[b]++)for(ix[c]=0;ix[c]<4;ix[c]++){C Q[2][4][2];memset(Q,0,sizeof Q);
   for(ix[a]=0;ix[a]<4;ix[a]++){C*d=T[16*ix[0]+4*ix[1]+ix[2]];C s00=d[2]/2,s11=-d[2]/2,s01=(d[0]-I*d[1])/2,s10=(d[0]+I*d[1])/2;
    for(int sa=0;sa<2;sa++)for(int n=0;n<4;n++){C x=p[a].R[sa][ix[a]][n][0],y=p[a].R[sa][ix[a]][n][1];Q[sa][n][0]+=x*s00+y*s10;Q[sa][n][1]+=x*s01+y*s11;}}
   for(int sb=0;sb<2;sb++)for(int sa=0;sa<2;sa++){C Z[4][2];for(int n=0;n<4;n++)for(int j=0;j<2;j++){C s=0;for(int q=0;q<4;q++)s+=p[b].V[sb][ix[b]][n][q]*Q[sa][q][j];Z[n][j]=s;}
    for(int sc=0;sc<2;sc++){C s=0;for(int i=0;i<2;i++)for(int n=0;n<4;n++)s+=p[c].L[sc][ix[c]][i][n]*Z[n][i];int sg[3];sg[a]=sa;sg[b]=sb;sg[c]=sc;tt[4*sg[0]+2*sg[1]+sg[2]]+=s;}}}}
 for(int i=0;i<8;i++)t[i]=creal(tt[i])/18;}          // 1/3 spin average, 1/6 orderings
// two-photon exchange: structures t[s1][s2] of the forward amplitude, 1/3 spin average, 1/2 orderings
static void amp2(C k[4],double m,double M,double t[4]){
 C q[4];for(int j=0;j<4;j++)q[j]=-k[j];Leg a,b,c,d;leg(k,m,1,&a);leg(q,m,1,&b);leg(q,M,2,&c);leg(k,M,2,&d);C tt[4]={0};
 for(int mu=0;mu<4;mu++)for(int nu=0;nu<4;nu++){C A[2][2],o[3];for(int i=0;i<2;i++)for(int j=0;j<2;j++){C x=0;for(int n=0;n<4;n++)x+=b.V[0][nu][i][n]*a.R[0][mu][n][j]+a.V[0][mu][i][n]*b.R[0][nu][n][j];A[i][j]=x;}
  spin(A,o);for(int s=0;s<2;s++)for(int u=0;u<2;u++){C B[2][2],p[3];for(int i=0;i<2;i++)for(int j=0;j<2;j++){C x=0;for(int n=0;n<4;n++)x+=d.V[u][nu][i][n]*c.R[s][mu][n][j]+c.V[s][mu][i][n]*d.R[u][nu][n][j];B[i][j]=x;}
   spin(B,p);tt[2*s+u]+=g[mu]*g[nu]*(o[0]*p[0]+o[1]*p[1]+o[2]*p[2]);}}
 for(int i=0;i<4;i++)t[i]=creal(tt[i])/6;}
// form factors; masses in units of m_r; type 0: F1=1,F2=0; 1: Sachs dipoles with Lam_E=a, Lam_M=b; 2: F1 dipole a, F2 dipole b; 3: Kelly-type rational forms: G = (1 + a t + ..)/(1 + ...) given below
typedef struct{int ty;double kap,a,b,p[16];}Mod;
static void ff(const Mod*q,double Q2,double M,double*F1,double*F2){
 double tau=Q2/(4*M*M);
 if(q->ty==0){*F1=1;*F2=0;return;}
 double A=1/(1+Q2/(q->a*q->a)),B=1/(1+Q2/(q->b*q->b));A*=A;B*=B;
 if(q->ty==2){*F1=A;*F2=q->kap*B;return;}
 if(q->ty==3){double n=1,d=1,x=tau;for(int i=0;i<3;i++){n+=q->p[i]*x;x*=tau;}x=tau;for(int i=0;i<5;i++){d+=q->p[3+i]*x;x*=tau;}A=n/d;n=1;d=1;x=tau;for(int i=0;i<3;i++){n+=q->p[8+i]*x;x*=tau;}x=tau;for(int i=0;i<5;i++){d+=q->p[11+i]*x;x*=tau;}B=n/d;}
 double GE=A,GM=(1+q->kap)*B;*F1=(GE+tau*GM)/(1+tau);*F2=(GM-GE)/(1+tau);}
static double lo,hi;static double mapk(double x,double*J){       // k and dk/dx
 const double pl=.04,ph=.12,al=1.5,ah=1.3;double L=log(hi/lo),k;
 if(x<pl){k=lo*pow(x/pl,1/al);*J=k/(al*x);}
 else if(x>1-ph){double y=(1-x)/ph;k=hi*pow(y,-1/ah);*J=k/(ah*(1-x));}
 else{k=lo*exp(L*(x-pl)/(1-pl-ph));*J=k*L/(1-pl-ph);}return k;}
static uint64_t sm;static double rnd(void){uint64_t z=(sm+=0x9E3779B97F4A7C15ULL);z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL;z=(z^(z>>27))*0x94D049BB133111EBULL;return ((z^(z>>31))>>11)*0x1p-53;}   // splitmix64: independent shifts for consecutive seeds
int main(int c,char**v){init();if(c<7)return 1;double r=atof(v[1]);long seed=atol(v[2]);long N=atol(v[3]);int ns=atoi(v[4]);
 double m=1+r,M=(1+r)/r;                         // m_r = 1
 double H=m>M?m:M;Mod md[40];int nm=0;while(nm<40&&scanf("%d %lf %lf %lf",&md[nm].ty,&md[nm].kap,&md[nm].a,&md[nm].b)==4){if(md[nm].ty==3)for(int i=0;i<16;i++)if(scanf("%lf",&md[nm].p[i])!=1)return 1;nm++;}
 double lam[]={.16,.11,.08,.055,.04,.028,.02,.01};int nl=8;double f=atof(v[5]);for(int i=0;i<nl;i++)lam[i]*=f;lo=.005*f;hi=3*H;
 sm=(uint64_t)seed*0xD1342543DE82EF95ULL;
 // rank-1 lattice, Korobov generator
 long gen=atol(v[6]);double z[5];double w=1;for(int i=0;i<5;i++){z[i]=w;w=fmod(w*gen,(double)N);}
 double pre=pow(4*M_PI,3)/pow(2*M_PI,8)*3*(4*M_PI)*(2*M_PI);
 for(int sh=0;sh<ns;sh++){double d[5];for(int i=0;i<5;i++)d[i]=rnd();static double S[81][8];memset(S,0,sizeof S);
  for(long n=0;n<N;n++){double x[5];for(int i=0;i<5;i++){x[i]=fmod(fmod(n*z[i],(double)N)/N+d[i],1.);}
   double J1,J2,k1=mapk(x[0],&J1),k2=mapk(x[1],&J2),mn=k1<k2?k1:k2,mx=k1<k2?k2:k1;double cl=-mn/(2*mx),ct=cl+(1-cl)*x[2];
   // energies: three channels (photon pairs 12, 13, 23) with the balance weight, so that the narrow ridge of a Coulomb-like photon is resolved for each of the three
   double kk[3]={k1,k2,sqrt(k1*k1+k2*k2+2*k1*k2*ct)},w0[3],XX[3],mm=m<M?m:M,wm=30*fmax(fmax(mx,H),mx*mx/(2*mm));for(int i=0;i<3;i++){w0[i]=kk[i]*kk[i]/(sqrt(kk[i]*kk[i]+H*H)+H);XX[i]=asinh(wm/w0[i]);}
   for(int ch=0;ch<3;ch++){static const int CH[3][3]={{0,1,2},{0,2,1},{1,2,0}};double o3[3],pd[3];for(int i=0;i<2;i++)o3[CH[ch][i]]=w0[CH[ch][i]]*sinh(XX[CH[ch][i]]*(2*x[3+i]-1));o3[CH[ch][2]]=-o3[CH[ch][0]]-o3[CH[ch][1]];
   for(int i=0;i<3;i++)pd[i]=fabs(o3[i])<=wm*(1+1e-12)?1/(2*XX[i]*sqrt(o3[i]*o3[i]+w0[i]*w0[i])):0;double om[2]={o3[0],o3[1]},Jo=1/(pd[0]*pd[1]+pd[0]*pd[2]+pd[1]*pd[2]);
   double st=sqrt(fmax(0,1-ct*ct));
   C k[3][4]={{I*om[0],0,0,k1},{I*om[1],k2*st,0,k2*ct},{I*o3[2],-k2*st,0,-k1-k2*ct}};
   double t[8];amp(k,m,M,t);
   double W=pre*J1*J2*Jo*(1-cl)*k1*k1*k2*k2/N;
   double Q[3]={om[0]*om[0]+k1*k1,om[1]*om[1]+k2*k2,o3[2]*o3[2]+k1*k1+k2*k2+2*k1*k2*ct};
   for(int q=0;q<nm;q++){double F[3][2];for(int i=0;i<3;i++)ff(&md[q],Q[i],M,&F[i][0],&F[i][1]);double s=0;for(int a=0;a<8;a++)s+=t[a]*F[0][a>>2]*F[1][(a>>1)&1]*F[2][a&1];
    s*=-W;s/=2*M_PI*(1+(md[q].ty?md[q].kap:0))/(3*m*M);
    for(int l=0;l<nl;l++){double L2=lam[l]*lam[l];double y=s/((Q[0]+L2)*(Q[1]+L2)*(Q[2]+L2));if(isfinite(y))S[q][l]+=y;}}
   // second control variate: soft Coulomb loop x (two-photon exchange - its leading nonrelativistic part), integral 4 D2(lam)/lam exactly
   {double kq[3]={k1*k1,k2*k2,0},wo[3]={om[0],om[1],o3[2]},hs[3],t2[3][4];kq[2]=kq[0]+kq[1]+2*k1*k2*ct;double me=W*pow(2*M_PI,8)/pow(4*M_PI,3)/6;
    for(int i=0;i<3;i++){double A=kq[i]/(2*m),B=kq[i]/(2*M),w2=wo[i]*wo[i];hs[i]=(A+B)/M_PI*A*B/((w2+A*A)*(w2+B*B));amp2(k[i],m,M,t2[i]);}
    for(int q=0;q<nm;q++){double mu=1+(md[q].ty?md[q].kap:0),X2[3];for(int i=0;i<3;i++){double F[2];ff(&md[q],Q[i],M,F,F+1);X2[i]=-(t2[i][0]*F[0]*F[0]+(t2[i][1]+t2[i][2])*F[0]*F[1]+t2[i][3]*F[1]*F[1])*pow(4*M_PI,2)/pow(2*M_PI,4)/(2*M_PI*mu/(3*m*M));}
     for(int l=0;l<nl;l++){double L2=lam[l]*lam[l],Ci[3],Hi[3];for(int i=0;i<3;i++){Ci[i]=2*8*M_PI/(kq[i]*(kq[i]+L2))*hs[i]/pow(2*M_PI,3);Hi[i]=X2[i]/((Q[i]+L2)*(Q[i]+L2))-16*M_PI/((kq[i]+L2)*(kq[i]+L2))*hs[i]/pow(2*M_PI,3);}
      double y=me*(Ci[0]*(Hi[1]+Hi[2])+Ci[1]*(Hi[0]+Hi[2])+Ci[2]*(Hi[0]+Hi[1]));if(isfinite(y))S[nm+1+q][l]+=y;}}}
   // control variate: leading nonrelativistic ladder + crossed, integral a2/lam^2 exactly
   {double k2_=k2,kq[3]={k1*k1,k2_*k2_,0},wo[3]={om[0],om[1],o3[2]};kq[2]=kq[0]+kq[1]+2*k1*k2_*ct;C sl=0,sp=0;
    for(int e=0;e<6;e++){int a=PM[e][0],c=PM[e][2];sl+=1/((I*wo[a]-kq[a]/(2*m))*(-I*wo[c]-kq[c]/(2*m)));sp+=1/((-I*wo[a]-kq[a]/(2*M))*(I*wo[c]-kq[c]/(2*M)));}
    double s=W*creal(sl*sp)/(24*M_PI)*(kq[0]+kq[1]+kq[2]);
    for(int l=0;l<nl;l++){double L2=lam[l]*lam[l];double y=s/((kq[0]+L2)*(kq[1]+L2)*(kq[2]+L2));if(isfinite(y))S[nm][l]+=y;}}
   }
  }
  for(int q=0;q<=2*nm;q++){printf("%d",q);for(int l=0;l<nl;l++)printf(" %.10g",S[q][l]);printf("\n");}fflush(stdout);}
}
