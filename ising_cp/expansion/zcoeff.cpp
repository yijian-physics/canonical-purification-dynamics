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
      double R=std::abs(u[b]),K=0,Kends=0;
      for(int i=0;i<n;i++){
        auto *row=A.data()+i*n;
        double S=0;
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
          double h=P/(1.+P)-Q/(R+Q);
          if(i==a||i==b||j==a||j==b)Kends+=h*h;
          S+=h*h;
        }
        K+=S;
      }
      *out++=2.*R/(1.+R*R);
      *out++=K*.5;
      *out++=Kends*.5;
    }
  }
  return worst;
}
