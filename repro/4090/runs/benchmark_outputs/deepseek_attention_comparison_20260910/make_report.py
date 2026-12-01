import json,pathlib,csv
r=pathlib.Path(__file__).parent
warm=json.load((r/'results.json').open());cold=json.load((r/'cold_l2/results.json').open());tuned=json.load((r/'cold_l2_split16/results.json').open());mem=json.load((r/'memory/results.json').open())
lookup=lambda xs:{(x['context_tokens_including_queries'],x['query_tokens']):x for x in xs}
w,c,t,m=map(lookup,[warm,cold,tuned,mem]);lengths=[73,128,512,1024,4096,8192]
def us(x,key):return x['timings'][key]['mean_ms']*1000
lines=['# DeepSeek-V2-Lite Attention 差异测试（2026-09-10）','',
'结论：短上下文下HybriMoE的MLA decode只比unified快数微秒/层，不能解释之前11.46 ms的整模型draft耗时。HybriMoE现有固定4-split MLA在长上下文下反而较慢；将split改为16后有明显加速。HybriMoE的9-token路径并不使用MLA decode，而是展开完整历史KV，当前测试中比unified慢。压缩KV的显存优势始终明显。','',
'## 1. 方法与可比性','',
'- RTX 4090 GPU0；同一个nano_moe_refactor Python/PyTorch/CUDA环境同时加载两边的真实attention kernel，避免环境差异。GPU0开始时空闲。','- 使用真实DeepSeek-V2-Lite第1层（0-based）BF16 `kv_b_proj` / `o_proj` 权重。两种路径共享合成的Q-nope、Q-RoPE、已归一化latent KV和K-RoPE输入；FP32数学参考也使用相同输入和权重。FP32 matmul TF32关闭。','- 测试从公共Q/KV-A projection、KV RMSNorm和RoPE之后开始，包含各自不同的KV-B/吸收投影、KV写入、attention和O projection。公共前段以及模型其他层未计入。因此这里是attention差异子图，不是完整Attention模块或整模型TPOT。','- unified直接调用仓库`Attention.forward`：q=1使用FlashAttention KV-cache；q=9使用paged varlen FlashAttention，历史KV保持已展开，仅投影当前query对应的新KV。','- HybriMoE q=1复现`forward_linux_triton`路径，直接调用其`decode_attention_fwd_grouped`真实Triton kernel；q=9按原分支重新展开全部历史latent KV，再调用`flash_attn_func`。不执行CPU expert。','- Batch=1；context长度L包括当前q个query，因果可见长度为L-q+1到L；page size统一为256。query数量分别为1和9。','- 五轮交替测试顺序，每条路径100个CUDA-event计时样本。warm模式每样本5次CUDA graph replay；cold模式每样本先写256 MiB独立buffer，再计时1次replay，缓存扰动本身不计时。GPU L2为72 MiB。cold是模拟跨层缓存竞争的近似，不等于完整模型的真实缓存状态。','- 测量的只有本GPU算子执行；未测实际生成token质量，也未修改任何推理仓库代码或默认配置。','',
'## 2. 单token decode：缓存扰动后的结果','',
'单位：微秒/层/调用，算术均值。split16是本次诊断候选，不是HybriMoE当前默认。','',
'| context tokens | unified | HybriMoE MLA split4（现有） | MLA split16（候选） | split16较同轮unified |','|---:|---:|---:|---:|---:|']
for L in lengths:
 x,y=c[L,1],t[L,1];nu=us(x,'unified_path');h=us(x,'hybrimoe_mla_path');h16=us(y,'hybrimoe_mla_path');nu16=us(y,'unified_path')
 lines.append(f'| {L} | {nu:.2f} | {h:.2f} | {h16:.2f} | {(h16/nu16-1)*100:+.1f}% |')
lines+=['','73-token时，现有两条路径仅相差约3.4微秒/层。按27层线性估算约0.09 ms/次draft；warm-cache条件约0.15 ms。这个量级不足以解释11.46 ms draft，不能把HybriMoE约24 ms TPOT主要归因于Attention更快。该估算只覆盖本次测量的差异子图。','',
'4096-token时，split16将MLA子图从约141微秒降到69微秒，8192-token从236微秒降到90微秒；候选也优于同次测量的unified。原因线索很明确：本模型batch1、16 query heads、1 KV head、BLOCK_H=16，HybriMoE第一阶段grid为(1,1,num_kv_splits)。默认4只启动4个第一阶段program，增加到16提高并行度。这是此GPU/形状上的测试结果，并未证明16在所有上下文或硬件上最优。','',
'## 3. 9-token verify规模：现有实现比较','',
'注意：HybriMoE没有在此分支使用压缩MLA decode；不能把上一表的MLA收益直接外推到verify。','',
'| context tokens | unified（微秒/层） | HybriMoE展开历史路径（微秒/层） | HybriMoE较unified |','|---:|---:|---:|---:|']
for L in lengths:
 x=c[L,9];nu=us(x,'unified_path');h=us(x,'hybrimoe_expand_history_path');lines.append(f'| {L} | {nu:.2f} | {h:.2f} | {(h/nu-1)*100:+.1f}% |')
lines+=['','unified已缓存展开后的历史K/V，只做9行新的KV-B投影；HybriMoE缓存latent KV，q>1时对全部L行重新执行KV-B投影并构造完整K/V。L增大时，这条路径增加计算和临时显存。若未来引入MLA，需要支持真正的多query因果验证，避免直接沿用这个历史展开分支。','',
'## 4. warm-cache敏感性','',
'以下说明单层反复回放会改变绝对延迟，因此正文主要展示缓存扰动结果。','',
'| context | q | unified warm µs | HybriMoE现有路径 warm µs |','|---:|---:|---:|---:|']
for L in lengths:
 for q in [1,9]:
  x=w[L,q];key='hybrimoe_mla_path' if q==1 else 'hybrimoe_expand_history_path';lines.append(f'| {L} | {q} | {us(x,"unified_path"):.2f} | {us(x,key):.2f} |')
lines+=['','## 5. 数值检查','',
f'- split4全部12格：两种实现相对FP32参考的最大relative L2误差为{max(max(x["errors"]["unified"]["relative_l2"],x["errors"]["hybrimoe"]["relative_l2"]) for x in cold)*100:.3f}%；两路径之间最大relative L2差异为{max(x["errors"]["pair_relative_l2"] for x in cold)*100:.3f}%。',
f'- split16全部12格：相对FP32最大relative L2误差为{max(max(x["errors"]["unified"]["relative_l2"],x["errors"]["hybrimoe"]["relative_l2"]) for x in tuned)*100:.3f}%。',
'- 所有输出有限；原始JSON含每格relative L2、max absolute error、cosine。由于BF16下投影和attention运算顺序不同，不要求bitwise一致。合成输入检查不替代真实生成质量和长期稳定性验收。','',
'## 6. 显存','',
'BF16每token每层，unified保存K/V：2×16×192×2=12,288 bytes；HybriMoE保存latent KV及RoPE：576×2=1,152 bytes。**KV cache占用比为10.67倍，压缩后减少90.625%。** 两边page size相同，下面长度恰好整页。','',
'| context | unified KV/层 | MLA KV/层 | unified 27层KV | MLA 27层KV |','|---:|---:|---:|---:|---:|',
'| 4096 | 48 MiB | 4.5 MiB | 1296 MiB | 121.5 MiB |',
'| 8192 | 96 MiB | 9 MiB | 2592 MiB | 243 MiB |','',
'下面是预分配权重和KV之后，单次eager调用额外的PyTorch CUDA峰值allocated bytes（含临时tensor/输出，不含已分配KV、预分配MLA logits workspace和graph pool；不是nvidia-smi总占用）：','',
'| context | q | unified额外峰值MiB | HybriMoE额外峰值MiB |','|---:|---:|---:|---:|']
for L in [73,4096,8192]:
 for q in [1,9]:
  x=m[L,q]['incremental_peak_allocated_bytes'];key='hybrimoe_mla_path' if q==1 else 'hybrimoe_expand_history_path';lines.append(f'| {L} | {q} | {x["unified_path"]/2**20:.3f} | {x[key]/2**20:.3f} |')
lines+=['','MLA的持久KV优势明确；但HybriMoE当前q>1路径的临时展开也需要计算在显存预算里。压缩KV可能为expert cache腾出空间，其端到端收益需要另做容量/接受率实验。','',
'## 7. 对当前优化工作的判断','',
'1. 针对此前短prompt的最快K8实验，Attention实现差异不是首要延迟瓶颈；仍优先CPU expert后端、CPU/GPU重叠、draft规划/元数据。','2. 若目标是长上下文或降低KV显存，MLA值得推进，但不能直接照搬固定4-split版本；本次split16结果展示了明显调优空间。','3. verify需要多query MLA方案及因果/位置/cache回滚正确性测试；直接使用HybriMoE现有q>1分支在本次所有长度都更慢。','',
'## 8. 复现与文件','',
'```bash','CUDA_VISIBLE_DEVICES=0 /home/linke/miniconda3/envs/nano_moe_refactor/bin/python /home/linke/benchmark_outputs/deepseek_attention_comparison_20260910/bench_attention.py --cold-l2 --splits 4 --out /tmp/deepseek_attention_cold4','```','',
'修改`--splits 16`复现候选；去掉`--cold-l2`复现warm；`--memory-only --lengths 73,4096,8192`测峰值显存。','',
'- [测试脚本](bench_attention.py)','- [汇总CSV](summary.csv)','- [cold split4原始结果](cold_l2/results.json)','- [cold split16原始结果](cold_l2_split16/results.json)','- [warm原始结果](results.json)','- [显存结果](memory/results.json)','- [执行环境](cold_l2/environment.json)','- [FP32参考环境](reference_environment.json)','',
'源码依据：`/home/linke/HybriMoE/ktransformers/operators/attention.py:194`、`triton_attention.py:166`；`/home/linke/nano-vllm-moe-unified/nanovllm/models/deepseek_v2.py:246`、`nanovllm/layers/attention.py:75`。']
(r/'REPORT.md').write_text('\n'.join(lines)+'\n')
flat=[]
for mode,ds in [('warm_split4',warm),('cold_split4',cold),('cold_split16',tuned)]:
 for x in ds:
  for name,stats in x['timings'].items():flat.append({'mode':mode,'context':x['context_tokens_including_queries'],'q':x['query_tokens'],'path':name,**stats})
with (r/'summary.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
print('Wrote REPORT.md and summary.csv;',len(flat),'timing rows')
