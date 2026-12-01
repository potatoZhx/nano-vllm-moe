#define _GNU_SOURCE
#include <hwloc.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
int main(){hwloc_topology_t t;hwloc_topology_init(&t);hwloc_topology_load(t);hwloc_bitmap_t b=hwloc_bitmap_alloc();hwloc_bitmap_set(b,0);int rc=hwloc_set_thread_cpubind(t,pthread_self(),b,HWLOC_CPUBIND_STRICT);cpu_set_t c;CPU_ZERO(&c);pthread_getaffinity_np(pthread_self(),sizeof(c),&c);if(rc||CPU_COUNT(&c)!=1||!CPU_ISSET(32,&c))return 1;puts("PASS: native hwloc CPU 0 binding constrained to CPU 32");return 0;}
