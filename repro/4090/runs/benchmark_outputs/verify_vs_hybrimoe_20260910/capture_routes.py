import pathlib,json,threading
from nanovllm.expert.runtime_meta import ModelRuntimeMetaRecorder
from nanovllm.engine.prefetch_wiring import PrefetchWiringMixin
original=ModelRuntimeMetaRecorder.__init__
def init(self,*a,**kw):
 original(self,*a,**kw);self.transfer_aware_profile_enabled=True;self.wants_route_status=True;self.verify_cost_profile_enabled=True
ModelRuntimeMetaRecorder.__init__=init
old=PrefetchWiringMixin._record_verify_metadata_profile_from_runtime_meta
rows=[];lock=threading.Lock()
def record(self,runtime_meta,*,mode,step_id=None):
 if mode in {'verify','verify_kt_hybrid'} and runtime_meta:
  with lock:
   for i,meta in runtime_meta.items():
    ids=meta.execution_selected_experts;status=meta.execution_route_status
    if ids is not None and status is not None:
     rows.append({'layer':int(i),'step':step_id,'ids':ids.tolist(),'status':status.tolist()})
   pathlib.Path('/home/linke/benchmark_outputs/verify_vs_hybrimoe_20260910/routes.json').write_text(json.dumps(rows))
 return old(self,runtime_meta,mode=mode,step_id=step_id)
PrefetchWiringMixin._record_verify_metadata_profile_from_runtime_meta=record
