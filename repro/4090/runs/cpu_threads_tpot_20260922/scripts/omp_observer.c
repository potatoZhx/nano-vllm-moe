/* Smoke-only observer: no affinity, scheduling, or algorithm changes. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdatomic.h>
typedef void (*parallel_t)(void (*)(void *), void *, unsigned, unsigned);
static atomic_int seen[1024];
struct call { void (*fn)(void *); void *data; unsigned requested; };
static void observe(void *arg) {
    struct call *c = arg;
    if (omp_get_thread_num() == 0) {
        fprintf(stderr, "OMP_AUDIT requested=%u actual=%d\n", c->requested, omp_get_num_threads());
        fflush(stderr);
    }
    c->fn(c->data);
}
void GOMP_parallel(void (*fn)(void *), void *data, unsigned n, unsigned flags) {
    parallel_t real = (parallel_t)dlsym(RTLD_NEXT, "GOMP_parallel");
    if (!real) abort();
    if (n < 1024 && !atomic_exchange(&seen[n], 1)) {
        struct call c = {fn, data, n};
        real(observe, &c, n, flags);
    } else real(fn, data, n, flags);
}
