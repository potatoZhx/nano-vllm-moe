import ctypes,threading,time,json
from common import *

class Monitor:
    class Info(ctypes.Structure):
        _fields_=[('total',ctypes.c_ulonglong),('free',ctypes.c_ulonglong),('used',ctypes.c_ulonglong)]
    def __init__(self,out):
        self.lib=ctypes.CDLL('libnvidia-ml.so.1');assert self.lib.nvmlInit_v2()==0
        self.h=ctypes.c_void_p();assert self.lib.nvmlDeviceGetHandleByIndex_v2(1,ctypes.byref(self.h))==0
        self.phase='load';self.peaks={};self.stop=threading.Event();self.out=out
        self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
    def used(self):
        x=self.Info();assert self.lib.nvmlDeviceGetMemoryInfo(self.h,ctypes.byref(x))==0
        return x.used
    def run(self):
        with (self.out/'gpu_memory.jsonl').open('w') as f:
            while not self.stop.is_set():
                phase=self.phase;used=self.used();self.peaks[phase]=max(used,self.peaks.get(phase,0))
                f.write(json.dumps(dict(timestamp=time.time(),phase=phase,used_bytes=used))+'\n');f.flush()
                self.stop.wait(.5)
    def finish(self):
        self.stop.set();self.thread.join();write(self.out/'gpu_memory_summary.json',dict(peaks=self.peaks,peak_bytes=max(self.peaks.values(),default=0),sample_interval_s=.5))

