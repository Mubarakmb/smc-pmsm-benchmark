/* Per-call execution-time distribution of the six control laws (third revision; worst-case timing).
 * Times every call individually (CLOCK_MONOTONIC), subtracts the median timer overhead, and reports
 * the median, the 99.9th and 99.99th percentiles and the maximum. The maximum on a general-purpose
 * OS includes interrupts and preemption and is therefore an upper bound, not the controller's WCET.
 * Compile: gcc -O2 -std=c11 ctrl_wcet.c -lm -o ctrl_wcet ;  run: ./ctrl_wcet 1000000
 */
#define main bench_main
#include "ctrl_bench.c"
#undef main
static int cmp(const void*a,const void*b){ double x=*(const double*)a,y=*(const double*)b; return (x>y)-(x<y); }
static double q(double*v,long n,double p){ return v[(long)(p*(n-1))]; }
int main(int argc,char**argv){
    long N = argc>1 ? atol(argv[1]) : 1000000L;
    Com c = { 1.5*4*0.1706/15.1e-4, 0.0, 1e-4, 39.6 };
    double G[6][12] = {
        {5800, 400}, {100, 5800, 0, 400}, {100, 0.7, 0, 5800, 400},
        {0, 400, 58, 2e-3, 0.8, 50, 0, 1e3, 58, 14500}, {100, 0.5, 5800, 400}, {1500, 1e6} };
    const char* nm[6] = {"CSMC","ISMC","TSMC","ASMC","FOSMC","STSMC"};
    Fn f[6] = {csmc, ismc, tsmc, asmc, fosmc, stsmc};
    St *s = calloc(1, sizeof(St));
    double al = 0.5; s->wa[0]=1; s->wb[0]=1;
    for (int j=1;j<LM;j++){ s->wa[j]=s->wa[j-1]*(1-(-al+1)/j); s->wb[j]=s->wb[j-1]*(1-((1-al)+1)/j); }
    int NI = 4096; double *E = malloc(NI*sizeof(double)), *W = malloc(NI*sizeof(double));
    srand(1); for (int i=0;i<NI;i++){ E[i] = ((double)rand()/RAND_MAX-0.5)*2.0; W[i] = 300.0 + E[i]; }
    double *T = malloc(N*sizeof(double)); volatile double sink = 0;
    for (long i=0;i<N;i++){ double t0=now(); double t1=now(); T[i]=t1-t0; }
    qsort(T,N,sizeof(double),cmp); double ov = q(T,N,0.5);
    printf("timer overhead median %.1f ns\ncontroller,median_ns,p99.9_ns,p99.99_ns,max_ns,N\n", 1e9*ov);
    for (int k=0;k<6;k++){
        St st = *s; long n = (k==4) ? N/10 : N;
        for (long i=0;i<10000;i++) sink += f[k](&c,&st,G[k],E[i&(NI-1)],W[i&(NI-1)],0.0);
        for (long i=0;i<n;i++){ double t0=now(); sink += f[k](&c,&st,G[k],E[i&(NI-1)],W[i&(NI-1)],0.0); double t1=now(); T[i]=t1-t0-ov; }
        qsort(T,n,sizeof(double),cmp);
        printf("%s,%.1f,%.1f,%.1f,%.1f,%ld\n", nm[k], 1e9*q(T,n,0.5), 1e9*q(T,n,0.999), 1e9*q(T,n,0.9999), 1e9*T[n-1], n);
    }
    return 0;
}
