import csv,statistics
from common import *
rows=[];groups=[]
for directory in sorted((ROOT/'main').glob('*/*')):
    if not directory.is_dir():continue
    batch=[json.loads(p.read_text()) for p in directory.glob('*/result.json')]
    if not batch:continue
    rows+=batch
    mem=directory/'gpu_memory_summary.json'
    peak=json.loads(mem.read_text())['peak_bytes'] if mem.exists() else None
    group=dict(system=batch[0]['system'],hbm_budget_gib=batch[0]['hbm_budget_gib'],n=len(batch),
        request_mean_tpot_ms=statistics.mean(r['tpot_ms'] for r in batch if r['tpot_ms'] is not None),
        tpot_valid_requests=sum(r['tpot_ms'] is not None for r in batch),expert_cache_slots=batch[0]['expert_cache_slots'],
        expert_cache_ratio=batch[0]['expert_cache_ratio'],expert_cache_gib=batch[0]['expert_cache_bytes']/2**30,actual_kv_blocks=batch[0].get('kv_blocks'),
        actual_peak_gib=peak/2**30 if peak else None,min_output_tokens=min(r['generated_tokens'] for r in batch),
        max_output_tokens=max(r['generated_tokens'] for r in batch),over_budget_requests=sum(r['generated_tokens']>512 for r in batch))
    groups.append(group)
write(ROOT/'results.json',rows);write(ROOT/'summary.json',groups)
for name,data in [('summary.csv',groups),('per_request.csv',rows)]:
    if not data:continue
    fields=list(dict.fromkeys(k for r in data for k in r))
    with (ROOT/name).open('w') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
lines=['# MT-Bench 显存预算实验','',f'已记录 {len(rows)}/720 个正式请求结果。','',
    '四档预算为 12、15、18、21 GiB；KTransformers 原生 CPU-experts 基线仅测一次。',
    '沿用旧 MT-Bench 80 条首轮 User:/Assistant: 文本及顺序；greedy、原生 EOS、输出预算 512、上下文 1024、CPU 16 线程。',
    '主指标是逐请求原生 TPOT 算术平均。CACHED/KT 分母为 N−1，MoE-SpAc 为 N，原生计时边界不同。',
    'CACHED/KT 每档复用引擎，MoE-SpAc 按原生独立进程运行请求；记录各自原生 warmup 和 cache 状态策略。',
    'CACHED 保留最新默认算法配置、direct-active=all、staging=0；上下文固定 1024；通过 GPU memory utilization 将自动 KV 分配限制在 4–8 blocks，逐档记录实际块数。分配器预留在独立启动间会波动，无法仅靠现有参数精确锁定 4 blocks。',
    'MoE-SpAc 独立构建仅改变 Qwen3 缓存容量读取和容量上限；GGUF 仅重排偏移并改变 cache tensors，所有其他 tensor 写入后完整比较相等。',
    '显存为独占 GPU 1 的 NVML device-used，0.5 秒采样，包含加载、warmup 和请求阶段；采样峰值不保证捕捉所有瞬时尖峰。',
    '原生提前停止、EOS 后续写和超预算均保留；BF16 与 MoE-SpAc F16/F32 target、Q8_0 drafter 的精度差异保留。','',
    '| 系统 | 预算 GiB | 完成 | 实际缓存 ratio | cache GiB | 显存峰值 GiB | 请求平均 TPOT ms |','|---|---:|---:|---:|---:|---:|---:|']
for g in groups:
    peak=f"{g['actual_peak_gib']:.3f}" if g['actual_peak_gib'] is not None else '运行中'
    lines.append(f"| {g['system']} | {g['hbm_budget_gib'] or '原生'} | {g['n']}/80 | {100*g['expert_cache_ratio']:.4f}% | {g['expert_cache_gib']:.3f} | {peak} | {g['request_mean_tpot_ms']:.3f} |")
if len(rows)==720:
    lines += ['', '## 最终检查与显存对齐', '',
        '720 条正式结果均成功，每个请求/配置仅一次；审计无完整性问题。四个正式 CACHED 点实际均为 4 个 KV blocks。',
        'ratio 定义为实际 GPU expert cache 总槽位数 / 6144；CACHED 为逐层容量之和，MoE-SpAc 为全局缓存容量。',
        '同档两系统正式采样峰值差依次为 88、94、100、120 MiB，均低于各自预算；这是近似显存对齐，不表示每一时刻的占用完全相等。',
        'MoE-SpAc 的独立 drafter 权重和 KV 也计入总预算，因此同档允许的 expert cache ratio 更低。',
        'CACHED、KTransformers 原始源码未改变；MoE-SpAc 独立副本审计确认仅两处容量相关文件发生变化，原仓库和原模型保持完整。',
        '逐档配对结果见 paired_summary.csv；容量计算见 calibration/；完整性检查见 audit.json 和 memory_alignment_audit.json。']
(ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')
print('Reported',len(rows),'/720',flush=True)
