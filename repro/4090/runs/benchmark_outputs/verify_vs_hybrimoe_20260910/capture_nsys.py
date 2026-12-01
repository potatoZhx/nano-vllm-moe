import torch
from nanovllm.engine.model_runner import ModelRunner
original=ModelRunner.run_verify
counter=0
def run(self,*a,**kw):
 global counter
 counter+=1
 selected=counter==12
 if selected:torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStart()
 result=original(self,*a,**kw)
 if selected:torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStop()
 return result
ModelRunner.run_verify=run
