#include "common.h"
#include "arg.h"
#include <cstdio>
int main(int argc, char **argv) {
    common_params p;
    if (!common_params_parse(argc, argv, p, LLAMA_EXAMPLE_SPECULATIVE)) return 1;
    std::printf("{\"target\":%d,\"target_batch\":%d,\"drafter\":%d,\"drafter_batch\":%d}\n",
        p.cpuparams.n_threads,p.cpuparams_batch.n_threads,
        p.speculative.cpuparams.n_threads,p.speculative.cpuparams_batch.n_threads);
}
