// bw.c - medir el techo real de memoria para inferencia LLM
// 1) lectura secuencial (pico)
// 2) triad (3 streams)
// 3) GEMV del MLP de un Llama-3-8B (el op dominante en decode)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h>

static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec + t.tv_nsec*1e-9; }

static void *xalloc(size_t bytes){
    void *p = NULL;
    if(posix_memalign(&p, 64, bytes) != 0){ fprintf(stderr,"OOM %zu\n",bytes); exit(1); }
    return p;
}

int main(int argc, char **argv){
    size_t d   = (argc>1)? strtoull(argv[1],0,10) : 4096;   // ancho
    size_t dff = (argc>2)? strtoull(argv[2],0,10) : 14336;  // ancho FFN (Llama-3-8B)
    int    T   = omp_get_max_threads();
    printf("threads=%d  d=%zu  dff=%zu\n\n", T, d, dff);

    // ---------- 1) lectura secuencial ----------
    size_t n = 512ull*1024*1024; // 512M floats = 2 GiB
    float *a = xalloc(n*4);
    memset(a, 0x3f, n*4);
    double best = 1e9, acc = 0;
    for(int it=0; it<3; it++){
        double t0 = now();
        #pragma omp parallel for reduction(+:acc) schedule(static)
        for(size_t i=0;i<n;i++) acc += a[i];
        double t = now()-t0;
        if(t<best) best=t;
        printf("seq_read  %6.2f GB/s  (%.3fs)\n", n*4.0/t/1e9, t);
    }
    double peak = n*4.0/best/1e9;
    printf(">>> PICO LECTURA: %.2f GB/s\n\n", peak);

    // ---------- 2) triad ----------
    float *b = xalloc(n*4), *c = xalloc(n*4);
    memset(b, 0x3e, n*4); memset(c, 0x3d, n*4);
    best = 1e9;
    for(int it=0; it<3; it++){
        double t0 = now();
        #pragma omp parallel for schedule(static)
        for(size_t i=0;i<n;i++) a[i] = b[i] + 2.0f*c[i];
        double t = now()-t0;
        if(t<best) best=t;
        printf("triad     %6.2f GB/s  (%.3fs)\n", 3.0*n*4.0/t/1e9, t);
    }
    printf(">>> TRIAD: %.2f GB/s\n\n", 3.0*n*4.0/best/1e9);
    free(a); free(b); free(c);

    // ---------- 3) GEMV del MLP ----------
    size_t bytes_w = (dff*d + dff*d + d*dff) * 4ull;
    printf("MLP de 1 capa: %.0f MB de pesos (fp32)\n", bytes_w/1e6);
    float *Wg = xalloc((size_t)dff*d*4);
    float *Wu = xalloc((size_t)dff*d*4);
    float *Wd = xalloc((size_t)d*dff*4);
    float *x  = xalloc(d*4);
    float *hh = xalloc(dff*4);
    float *o  = xalloc(d*4);
    for(size_t i=0;i<(size_t)dff*d;i++){ Wg[i]=0.01f; Wu[i]=0.01f; }
    for(size_t i=0;i<(size_t)d*dff;i++) Wd[i]=0.01f;
    for(size_t i=0;i<d;i++) x[i]=1.0f;

    double bestgemv = 1e9;
    for(int it=0; it<5; it++){
        double t0 = now();
        #pragma omp parallel for schedule(static)
        for(size_t r=0;r<dff;r++){
            const float *wr = Wg + r*d; float s=0;
            for(size_t c2=0;c2<d;c2++) s += wr[c2]*x[c2];
            hh[r]=s;
        }
        #pragma omp parallel for schedule(static)
        for(size_t r=0;r<dff;r++){
            const float *wr = Wu + r*d; float s=0;
            for(size_t c2=0;c2<d;c2++) s += wr[c2]*x[c2];
            hh[r]+=s;
        }
        #pragma omp parallel for schedule(static)
        for(size_t r=0;r<d;r++){
            const float *wr = Wd + r*dff; float s=0;
            for(size_t c2=0;c2<dff;c2++) s += wr[c2]*hh[c2];
            o[r]=s;
        }
        double t = now()-t0;
        if(t<bestgemv) bestgemv=t;
        printf("gemv_mlp  %6.2f GB/s  (%.4fs)  eff=%.0f%%\n", bytes_w/t/1e9, t, 100.0*(bytes_w/t)/(peak*1e9));
    }
    printf("\n>>> GEMV MLP: %.2f GB/s  (%.0f%% del pico)\n", bytes_w/bestgemv/1e9, 100.0*(bytes_w/bestgemv)/(peak*1e9));
    double per_layer = bestgemv;
    printf(">>> Prediccion 32 capas (solo MLP, fp32): %.2f tok/s\n", 1.0/(32*per_layer));
    printf(">>> Prediccion 32 capas (solo MLP, Q4 ~= fp32/8 bytes): %.2f tok/s\n", 8.0/(32*per_layer));
    return 0;
}
