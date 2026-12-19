#include <cmath>
#include <algorithm>
#include <cstdint>
// Rows: tile index, ten TP bits, ten ignore bits. Ignore varies across IoUs.
extern "C" void sample(int N,int B,int M,const uint16_t* a,const int* gt,const uint8_t* weights,const double* rec,double* out){
#pragma omp parallel for schedule(dynamic,8)
 for(int k=0;k<B;k++){
  auto w=weights+k*M; int n=0;for(int i=0;i<M;i++)n+=w[i]*gt[i];
  if(!n){out[k]=NAN;continue;}
  int rank=0,skip[10]={},tp[10]={},bin[10]={};double top[10][101]={};
  for(int i=0;i<N;i++){
   int v=w[a[i]];if(!v)continue;rank+=v;
   unsigned b=a[2*N+i];while(b){int t=__builtin_ctz(b);b&=b-1;skip[t]+=v;}
   b=a[N+i];while(b){int t=__builtin_ctz(b);b&=b-1;tp[t]+=v;double r=double(tp[t])/n;
    while(bin[t]<100 && rec[bin[t]+1]<=r)bin[t]++;
    auto &p=top[t][bin[t]];p=std::max(p,double(tp[t])/(rank-skip[t]));
   }
  }
  double total=0.;for(int j=0;j<10;j++){double mx=0;for(int l=100;l>=0;l--){mx=std::max(mx,top[j][l]);total+=mx;}}
  out[k]=total*100/1010;
 }
}
