#define _GNU_SOURCE
#include <hwloc.h>
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <stdlib.h>
/* Preserve the native one-core-per-worker placement, within the authorized CPU
 * range. No background rebinding thread or timed polling enters inference. */
int hwloc_set_thread_cpubind(hwloc_topology_t topology, hwloc_thread_t thread, hwloc_const_cpuset_t requested, int flags) {
    static int (*original)(hwloc_topology_t,hwloc_thread_t,hwloc_const_cpuset_t,int);
    if(!original)original=dlsym(RTLD_NEXT,"hwloc_set_thread_cpubind");
    if(!original)abort();
    hwloc_bitmap_t limited=hwloc_bitmap_alloc();
    int cpu;
    hwloc_bitmap_foreach_begin(cpu,requested) {
        hwloc_bitmap_set(limited,(cpu>=32 && cpu<=63)?cpu:32+(cpu%32));
    } hwloc_bitmap_foreach_end();
    int result=original(topology,thread,limited,flags);
    hwloc_bitmap_free(limited);return result;
}
