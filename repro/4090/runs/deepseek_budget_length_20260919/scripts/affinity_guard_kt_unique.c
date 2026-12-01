#define _GNU_SOURCE
#include <hwloc.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdlib.h>
#include <stdio.h>
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
static int requested_ids[32],assigned[32],count;
int hwloc_set_thread_cpubind(hwloc_topology_t topology,hwloc_thread_t thread,hwloc_const_cpuset_t requested,int flags){
 static int (*original)(hwloc_topology_t,hwloc_thread_t,hwloc_const_cpuset_t,int);
 pthread_mutex_lock(&lock);
 if(!original)original=dlsym(RTLD_NEXT,"hwloc_set_thread_cpubind");
 if(!original || hwloc_bitmap_weight(requested)!=1)abort();
 int id=hwloc_bitmap_first(requested),slot=-1;
 for(int i=0;i<count;i++)if(requested_ids[i]==id)slot=i;
 if(slot<0){
  if(count==32)abort();
  slot=count++; requested_ids[slot]=id;assigned[slot]=32+slot;
  fprintf(stderr,"AFFINITY_MAP requested=%d mapped=%d\n",id,assigned[slot]);
 }
 hwloc_bitmap_t cpus=hwloc_bitmap_alloc();hwloc_bitmap_set(cpus,assigned[slot]);
 int result=original(topology,thread,cpus,flags);hwloc_bitmap_free(cpus);
 pthread_mutex_unlock(&lock);return result;
}
