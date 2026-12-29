/* Full-order averaged grid-forming microgrid (Pogaku structure, dynamic RL lines and loads),
   the equations of gfm_reference.py with Omega, zeta held over one secondary period. SI units. */
#include <math.h>
#define MN 12
typedef struct{int n,nl;double wn,Lf,Cf,rf,Lc,rc,wc,mp,nq,Vn,Kpv,Kiv,Kpc,Kic,F,Rsh,RL,LL;}P_;
static P_ q; static int la[MN],lb[MN]; static double lr[MN],lL[MN],gl[MN];
void setup(int n,int nl,const double*p,const int*a,const int*b,const double*r,const double*L){
  q.n=n;q.nl=nl;q.wn=p[0];q.Lf=p[1];q.Cf=p[2];q.rf=p[3];q.Lc=p[4];q.rc=p[5];q.wc=p[6];q.mp=p[7];q.nq=p[8];q.Vn=p[9];
  q.Kpv=p[10];q.Kiv=p[11];q.Kpc=p[12];q.Kic=p[13];q.F=p[14];q.Rsh=p[15];q.RL=p[16];q.LL=p[17];
  for(int k=0;k<nl;k++){la[k]=a[k];lb[k]=b[k];lr[k]=r[k];lL[k]=L[k];}
}
void setload(const double*g){for(int i=0;i<q.n;i++)gl[i]=g[i];}   /* extra shunt conductance, S */
/* per unit 13: delta,P,Q,phd,phq,gd,gq,ild,ilq,vod,voq,iod,ioq ; then lines (2) ; then RL loads (2) */
static void rhs(const double*y,double*f,const double*Om,const double*ze){
  int n=q.n,nl=q.nl; const double*il_=y+13*n,*iL=il_+2*nl; double*fl=f+13*n,*fL=fl+2*nl;
  double jD[MN],jQ[MN],vD[MN],vQ[MN],c[MN],s[MN],w0=q.wn-q.mp*y[1]+Om[0];
  for(int i=0;i<n;i++){const double*u=y+13*i;c[i]=cos(u[0]);s[i]=sin(u[0]);
    jD[i]=c[i]*u[11]-s[i]*u[12]-iL[2*i];jQ[i]=s[i]*u[11]+c[i]*u[12]-iL[2*i+1];}
  for(int k=0;k<nl;k++){jD[la[k]]-=il_[2*k];jQ[la[k]]-=il_[2*k+1];jD[lb[k]]+=il_[2*k];jQ[lb[k]]+=il_[2*k+1];}
  for(int i=0;i<n;i++){double R=1.0/(1.0/q.Rsh+gl[i]);vD[i]=R*jD[i];vQ[i]=R*jQ[i];}
  for(int i=0;i<n;i++){const double*u=y+13*i;double*d=f+13*i;double wn=q.wn;
    double w=wn-q.mp*u[1]+Om[i],vbd=c[i]*vD[i]+s[i]*vQ[i],vbq=-s[i]*vD[i]+c[i]*vQ[i];
    double p=1.5*(u[9]*u[11]+u[10]*u[12]),qq=1.5*(u[10]*u[11]-u[9]*u[12]),vr=q.Vn-q.nq*u[2]+ze[i];
    double ir=q.F*u[11]-wn*q.Cf*u[10]+q.Kpv*(vr-u[9])+q.Kiv*u[3],iq=q.F*u[12]+wn*q.Cf*u[9]-q.Kpv*u[10]+q.Kiv*u[4];
    double vid=-wn*q.Lf*u[8]+q.Kpc*(ir-u[7])+q.Kic*u[5],viq=wn*q.Lf*u[7]+q.Kpc*(iq-u[8])+q.Kic*u[6];
    d[0]=w-w0;d[1]=q.wc*(p-u[1]);d[2]=q.wc*(qq-u[2]);d[3]=vr-u[9];d[4]=-u[10];d[5]=ir-u[7];d[6]=iq-u[8];
    d[7]=(-q.rf*u[7]+vid-u[9])/q.Lf+w*u[8];d[8]=(-q.rf*u[8]+viq-u[10])/q.Lf-w*u[7];
    d[9]=w*u[10]+(u[7]-u[11])/q.Cf;d[10]=-w*u[9]+(u[8]-u[12])/q.Cf;
    d[11]=(-q.rc*u[11]+u[9]-vbd)/q.Lc+w*u[12];d[12]=(-q.rc*u[12]+u[10]-vbq)/q.Lc-w*u[11];
    fL[2*i]=(-q.RL*iL[2*i]+vD[i])/q.LL+w0*iL[2*i+1];fL[2*i+1]=(-q.RL*iL[2*i+1]+vQ[i])/q.LL-w0*iL[2*i];}
  for(int k=0;k<nl;k++){double a=vD[la[k]]-vD[lb[k]],b=vQ[la[k]]-vQ[lb[k]];
    fl[2*k]=(-lr[k]*il_[2*k]+a)/lL[k]+w0*il_[2*k+1];fl[2*k+1]=(-lr[k]*il_[2*k+1]+b)/lL[k]-w0*il_[2*k];}
}
void busv(const double*y,double*out){ int n=q.n; const double*il_=y+13*n,*iL=il_+2*q.nl; double D[MN],Q[MN];
  for(int i=0;i<n;i++){const double*u=y+13*i;double c=cos(u[0]),s=sin(u[0]);D[i]=c*u[11]-s*u[12]-iL[2*i];Q[i]=s*u[11]+c*u[12]-iL[2*i+1];}
  for(int k=0;k<q.nl;k++){D[la[k]]-=il_[2*k];Q[la[k]]-=il_[2*k+1];D[lb[k]]+=il_[2*k];Q[lb[k]]+=il_[2*k+1];}
  for(int i=0;i<n;i++)out[i]=hypot(D[i],Q[i])/(1.0/q.Rsh+gl[i]);}
void advlv(double*y,const double*Om,const double*ze,int steps,double h){
  int N=13*q.n+2*q.nl+2*q.n; double a[256],b[256],c[256],d[256],t[256];
  for(int s=0;s<steps;s++){ rhs(y,a,Om,ze);for(int i=0;i<N;i++)t[i]=y[i]+.5*h*a[i];
    rhs(t,b,Om,ze);for(int i=0;i<N;i++)t[i]=y[i]+.5*h*b[i]; rhs(t,c,Om,ze);for(int i=0;i<N;i++)t[i]=y[i]+h*c[i];
    rhs(t,d,Om,ze);for(int i=0;i<N;i++)y[i]+=h/6*(a[i]+2*b[i]+2*c[i]+d[i]);}
}
