#include "common.h"
#include "arg.h"
#include <omp.h>
#include <cstdio>
int main(int argc,char**argv) {
 common_params p;
 if(!common_params_parse(argc,argv,p,LLAMA_EXAMPLE_SPECULATIVE))return 1;
 printf("target=%d batch=%d draft=%d draft_batch=%d physical=%d math=%d omp_default=%d\n",p.cpuparams.n_threads,p.cpuparams_batch.n_threads,p.speculative.cpuparams.n_threads,p.speculative.cpuparams_batch.n_threads,cpu_get_num_physical_cores(),cpu_get_num_math(),omp_get_max_threads());
 int requested=p.cpuparams.n_threads,actual=0;
 #pragma omp parallel num_threads(requested)
 {
  #pragma omp single
  actual=omp_get_num_threads();
 }
 printf("explicit_OpenMP_team=%d\n",actual);
}
