#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h>
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(){
  size_t n=512ull*1024*1024; // 2 GiB
  float*a; posix_memalign((void**)&a,64,n*4);
  #pragma omp parallel for
  for(size_t i=0;i<n;i++) a[i]=1.f;
  printf("iter  GB/s   MHz\n");
  for(int it=0;it<15;it++){
    double t=now(); double s=0;
    #pragma omp parallel for reduction(+:s)
    for(size_t i=0;i<n;i++) s+=a[i];
    double dt=now()-t;
    printf("%3d %6.1f  %.0f\n",it,n*4.0/dt/1e9, 0.0);
    fflush(stdout);
  }
  return 0;
}
