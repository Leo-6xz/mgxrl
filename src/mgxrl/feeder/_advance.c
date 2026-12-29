/* RK4 integration of n averaged grid-forming inverters (LC filter, cascaded PI,
   coupling transformer) against an algebraic Kron-reduced network, over one control
   period with xi, zeta held. Same equations as the numpy version in feeder33.py. */
#include <complex.h>
#include <math.h>
#include <string.h>
#define MAXN 16
typedef double complex cd;
/* y layout per unit: delta,P,Q, phi, gam, il, vo, io (3 reals + 5 complex = 13 doubles) */
static void rhs(int n,const double*y,double*f,const double*xi,const double*ze,
                const double*c,const double*S,const double*on,const double*Z){
  double wn=c[0],m=c[1],Pset=c[2],nq=c[3],Qset=c[4],tf=c[5],Lf=c[6],rf=c[7],Cf=c[8],Lt=c[9],rt=c[10],
         Kpv=c[11],Kiv=c[12],Kpc=c[13],Kic=c[14],F=c[15],Xv=c[16];
  cd is[MAXN],e[MAXN];
  for(int i=0;i<n;i++){const double*u=y+13*i; e[i]=cexp(I*u[0]); is[i]=(u[11]+I*u[12])*e[i]*S[i]*on[i];}
  for(int i=0;i<n;i++){
    const double*u=y+13*i; double*d=f+13*i;
    cd vb=0; for(int j=0;j<n;j++) vb+=(Z[2*(i*n+j)]+I*Z[2*(i*n+j)+1])*is[j];
    vb*=conj(e[i]);
    cd ph=u[3]+I*u[4],ga=u[5]+I*u[6],il=u[7]+I*u[8],vo=u[9]+I*u[10],io=u[11]+I*u[12];
    cd s=vo*conj(io);
    double w=wn-m*(u[1]-Pset)+xi[i], wr=w/wn; cd vr=1.0-nq*(u[2]-Qset)+ze[i]-I*Xv*io;
    cd ir=F*io+I*Cf*vo+Kpv*(vr-vo)+Kiv*ph;
    cd vi=I*Lf*il+Kpc*(ir-il)+Kic*ga;
    d[0]=w-wn; d[1]=(creal(s)-u[1])/tf; d[2]=(cimag(s)-u[2])/tf;
    cd a=vr-vo; d[3]=creal(a); d[4]=cimag(a);
    a=ir-il; d[5]=creal(a); d[6]=cimag(a);
    a=wn/Lf*(vi-vo-rf*il-I*wr*Lf*il); d[7]=creal(a); d[8]=cimag(a);
    a=wn/Cf*(il-io-I*wr*Cf*vo); d[9]=creal(a); d[10]=cimag(a);
    a=on[i]*wn/Lt*(vo-vb-rt*io-I*wr*Lt*io); d[11]=creal(a); d[12]=cimag(a);
  }
}
void advance(int n,double*y,const double*xi,const double*ze,const double*c,const double*S,
             const double*on,const double*Z,int steps,double h){
  double k1[13*MAXN],k2[13*MAXN],k3[13*MAXN],k4[13*MAXN],t[13*MAXN]; int N=13*n;
  for(int s=0;s<steps;s++){
    rhs(n,y,k1,xi,ze,c,S,on,Z); for(int i=0;i<N;i++)t[i]=y[i]+.5*h*k1[i];
    rhs(n,t,k2,xi,ze,c,S,on,Z); for(int i=0;i<N;i++)t[i]=y[i]+.5*h*k2[i];
    rhs(n,t,k3,xi,ze,c,S,on,Z); for(int i=0;i<N;i++)t[i]=y[i]+h*k3[i];
    rhs(n,t,k4,xi,ze,c,S,on,Z);
    for(int i=0;i<N;i++) y[i]+=h/6*(k1[i]+2*k2[i]+2*k3[i]+k4[i]);
  }
}
