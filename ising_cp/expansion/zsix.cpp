// Exact iid draws of Z strings in a Gaussian Ising ground state.
#include <vector>
#include <cmath>
#include <algorithm>
#include <random>
#include <cassert>
using namespace std;
extern "C" double run(int n, double *G, int m, int *rs, int M, int seed, double *out){
  mt19937_64 gen(seed);
  uniform_real_distribution<double> rnd(0.,1.);
  vector<double> A(n*n),z(n);
  double worst=0;
  for(int s=0;s<M;s++){
    copy(G,G+n*n,A.begin());
    for(int k=0;k<n;k++){
      auto *q=A.data()+k*n;
      z[k]=(rnd(gen)<(1.+q[k])*.5)?1.:-1.;
      double d=1./(z[k]+q[k]);
      for(int i=0;i<n;i++){
        if(i==k) continue;
        auto *p=A.data()+i*n;
        double t=p[k]*d;
        for(int j=0;j<n;j++) p[j]-=t*q[j];
        p[k]=t;
      }
      for(int j=0;j<n;j++)q[j]*=-d;
      q[k]=d;
    }
    for(int i=0;i<n;i++){
      for(int j=0;j<n;j++)A[i*n+j]*=2.*z[j];
      A[i*n+i]-=1.;
      worst=max(worst,std::abs(A[i*n+i]));
    }
    for(int l=0;l<m;l++){
      int a=(n-rs[l])/2,b=a+rs[l];
      auto *u=A.data()+a*n,*v=A.data()+b*n;

      double R=std::abs(u[b]),K=0,L=0;
      vector<double> X(n*n),Y(n*n);
      for(int i=0;i<n;i++){
        auto *row=A.data()+i*n;
        for(int j=i+1;j<n;j++){
          double P=std::abs(row[j]);
          double Q=std::abs(u[b]*row[j]-u[i]*v[j]+u[j]*v[i]);
          if(i==a||i==b||j==a||j==b){
            if(i==a&&j==b) Q=1.;
            else if(i==a) Q=std::abs(v[j]);
            else if(i==b) Q=std::abs(u[j]);
            else if(j==a) Q=std::abs(v[i]);
            else Q=std::abs(u[i]);
          }
          X[i*n+j]=X[j*n+i]=P;
          Y[i*n+j]=Y[j*n+i]=Q/R;
          double h=P/(1.+P)-Q/(R+Q);
          K+=h*h;
        }
      }
      int B=min(n*(n-1)/2,600);
      auto correction=[&](const vector<double>&F,int i,int j){
        const double *l=F.data()+i*n,*r=F.data()+j*n;
        double s=0.,p=l[j];
        for(int k=0;k<n;k++){
            s+=l[k]*l[k]/((1.+l[k])*(p+l[k]))+r[k]*r[k]/((1.+r[k])*(p+r[k]));
        }
        return -p*(s-p/(1.+p))/(1.+p); // subtract k=i and k=j
      };
      for(int k=0;k<B;k++){
          int i=int(n*rnd(gen)),j=int((n-1)*rnd(gen));if(j>=i)j++;
          double x=X[i*n+j],y=Y[i*n+j];
          L+=(x/(1.+x)-y/(1.+y))*(correction(X,i,j)-correction(Y,i,j));
      }
      *out++=2.*R/(1.+R*R);
      *out++=K*.5;
      *out++=L*(n*(n-1)/(2.*B));
    }
  }
  return worst;
}
