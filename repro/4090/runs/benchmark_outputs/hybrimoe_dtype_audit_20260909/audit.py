import sys,json,collections
from pathlib import Path
sys.path.insert(0,'/home/linke/baseline_docs')
import bench_hybrimoe_tpot as bench
build_orig=bench.build_model

def build(args):
    b=build_orig(args)
    import torch
    from ktransformers.operators.experts import KTransformersExperts,KExpertsCPU
    from ktransformers.operators.linear import KTransformersLinear
    model=b['model']; layers=[]; linear=[]; loader=None
    for name,m in model.named_modules():
        if isinstance(m,KTransformersExperts):
            e=m.generate_experts;loader=e.gguf_loader
            layers.append({'name':name,'types':{k:int(getattr(e,k+'_type')) for k in ['gate','up','down']},'numpy_dtypes':{k:str(getattr(e,k).dtype) for k in ['gate','up','down']}})
        if isinstance(m,KTransformersLinear):
            e=m.generate_linear
            if getattr(e,'weight',None) is not None:linear.append({'name':name,'backend':type(e).__name__,'weight_dtype':str(e.weight.dtype),'device':str(e.weight.device)})
    result={'config_dtype':str(model.config.torch_dtype),'default_dtype':str(torch.get_default_dtype()),'cpu_expert_layers':layers,'gpu_linears':linear,'cpu_buffers':{k:str(getattr(KExpertsCPU,k).dtype) for k in ['input_tensor_cpu','output_cpu','weights_cpu']},'gguf_type_counts':dict(collections.Counter(str(t['ggml_type']) for t in loader.tensor_info.values()))}
    args.output_dir.mkdir(parents=True,exist_ok=True)
    (args.output_dir/'dtype_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    return b
bench.build_model=build
sys.exit(bench.main())
