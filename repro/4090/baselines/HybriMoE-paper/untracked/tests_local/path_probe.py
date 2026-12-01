"""Observe original methods without changing their arguments or results."""
import atexit,json
from collections import Counter
counts=Counter()
def install(out):
    import ktransformers.operators.experts as e
    def save():
        c=e.KExpertsCache._instance
        d=dict(counts=dict(counts),cache_created=c is not None)
        if c is not None and hasattr(c,'fetch_hits'):d.update(fetch_hits=c.fetch_hits,fetch_misses=c.fetch_misses,load_size=c.load_size,prefetch_size=c.prefetch_size)
        out.mkdir(parents=True,exist_ok=True);(out/'path_probe.json').write_text(json.dumps(d,indent=2)+'\n')
    atexit.register(save)
    for cls,names in [(e.KExpertsMarlin,['forward']),(e.KExpertsCache,['calc_experts','prefetch_expert','load_expert_weights']),(e.KScoreAwareCache,['get_expert_to_unload'])]:
        for name in names:
            fn=getattr(cls,name);label=cls.__name__+'.'+name
            def wrap(fn,label):
                def call(self,*args,**kw):
                    counts[label]+=1
                    result=fn(self,*args,**kw)
                    if label.endswith('.calc_experts'):
                        cpu,gpu,positions=result
                        counts['cpu_assignments']+=len(cpu);counts['gpu_assignments']+=len(gpu)
                        counts['mixed_schedules']+=bool(cpu and gpu)
                        if args[3]:
                            mapping=dict(zip(args[0]+args[1],args[2]))
                            counts['routing_position_mismatches']+=sum(p!=mapping[x] for x,p in zip(cpu+gpu,positions))
                    return result
                return call
            setattr(cls,name,wrap(fn,label))
