"""Run the fixed TPOT protocol on an idle GPU, preserving per-run provenance.

Examples (from the algorithm worktree):
  python experiments/cache_update_optimization_20260911/run_comparison.py --dry-run
  python experiments/cache_update_optimization_20260911/run_comparison.py --gpu 2 --cpu-list 64-96

The correctness baseline uses its own detached checkout. No weight probes are
installed. External GPU processes make a run ineligible for performance claims.
"""
import argparse
from contextlib import contextmanager
import json
import os
import socket
from pathlib import Path
import subprocess
import sys
import time
import tomllib

from gpu_lease import request as lease_request

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT.parent / 'nano-vllm-moe-cache-correctness-baseline'
HISTORICAL = ROOT.parent / 'nano-vllm-moe-cache-historical-baseline'
HERE = Path(__file__).resolve().parent
PROFILES = ['historical_best', 'baseline', 'qwen_cache_update', 'qwen_cache_update_signal',
            'qwen_cache_update_overlap', 'qwen_cache_update_signal_overlap',
            'qwen_cache_update_budget1', 'qwen_cache_update_signal_overlap_numpy',
            'qwen_cache_update_numpy', 'qwen_cache_update_target_wait',
            'qwen_cache_correctness_copy', 'qwen_cache_update_copy',
            'qwen_cache_update_index', 'qwen_cache_update_margin',
            'qwen_cache_update_lfu', 'qwen_cache_update_budget2',
            'qwen_cache_update_stats', 'qwen_cache_update_metadata',
            'qwen_cache_update_budget4', 'qwen_cache_update_budget6',
            'qwen_cache_update_system', 'qwen_cache_update_system_target_wait',
            'qwen_cache_update_yield', 'qwen_cache_update_stats_yield',
            'qwen_cache_update_system_yield', 'qwen_cache_update_system_target_wait_yield',
            'qwen_cache_update_system_yield_early', 'qwen_cache_update_packed', 'qwen_cache_update_lru_tie', 'qwen_cache_update_latest_history', 'qwen_cache_update_gpu_meta', 'qwen_cache_update_margin_prune', 'qwen_cache_update_backfill', 'qwen_cache_update_lazy_rank', 'qwen_cache_update_packed_slab', 'qwen_cache_update_streaming', 'qwen_cache_update_early_candidates', 'qwen_cache_update_published', 'qwen_cache_update_snapshots', 'qwen_cache_update_packed_slab_lazy', 'qwen_cache_update_packed_slab_backfill', 'qwen_cache_update_packed_slab_streaming', 'qwen_cache_update_packed_slab_snapshots', 'qwen_cache_update_packed_slab_published', 'qwen_cache_update_packed_slab_lazy_target_wait', 'qwen_cache_update_packed_slab_target_wait', 'qwen_cache_update_packed_slab_snapshots_expiry', 'qwen_cache_update_packed_slab_snapshots_incremental', 'qwen_cache_update_packed_slab_snapshots_reuse', 'qwen_cache_update_packed_slab_history', 'qwen_cache_update_packed_slab_history_backfill', 'qwen_cache_update_packed_slab_lazy_history', 'qwen_cache_update_packed_slab_lazy_history_backfill']
SOURCE_PATHS = ['nanovllm', 'configs', 'benchmarks', 'scripts',
                'experiments/cache_update_optimization_20260911/benchmark_entry.py',
                'experiments/cache_update_optimization_20260911/lut_probe.py']
SOURCE_PATHS.append('experiments/baseline_recovery_20260911/benchmark_entry.py')
SOURCE_PATHS.append('experiments/cache_update_optimization_20260911/trace_entry.py')


def source_snapshot(cwd):
    dirty = subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all',
                                     '--', *SOURCE_PATHS], cwd=cwd, text=True).strip()
    if dirty:
        raise RuntimeError(f'Uncommitted benchmark source: {cwd}\n{dirty}')
    return subprocess.check_output(['git', 'ls-tree', 'HEAD', '--', *SOURCE_PATHS],
                                   cwd=cwd, text=True).splitlines()


@contextmanager
def lease_guard(args):
    if not args.lease_socket:
        yield None
        return
    status = lease_request(args.lease_socket, 'status')
    state = query_gpu(args.gpu)
    if status['uuid'] != state['uuid'] or status['pid'] not in {p['pid'] for p in state['processes']}:
        raise RuntimeError('Reservation server does not own the selected GPU')
    status = lease_request(args.lease_socket, 'release')
    try:
        if status['idle_bytes'] or status['owner_pid'] != os.getpid():
            raise RuntimeError(f'Reservation was not released: {status}')
        yield status
    finally:
        status = lease_request(args.lease_socket, 'hold')
        print('GPU reservation restored:', status, flush=True)


def query_gpu(gpu):
    uuid = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=uuid',
                                   '--format=csv,noheader'], text=True).strip()
    output = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
                                      '--format=csv,noheader,nounits'], text=True)
    processes = []
    for line in output.splitlines():
        values = [v.strip() for v in line.split(',')]
        if values[0] == uuid:
            processes.append(dict(pid=int(values[1]), memory_mib=int(values[2])))
    return dict(uuid=uuid, processes=processes)


def descendants(pid):
    rows = subprocess.check_output(['ps', '-eo', 'pid=,ppid='], text=True).splitlines()
    pairs = [tuple(map(int, row.split())) for row in rows]
    owned = {pid}
    while True:
        expanded = owned | {child for child, parent in pairs if parent in owned}
        if expanded == owned:
            return owned
        owned = expanded


def process_memory_status(pid):
    # These are kernel process-accounting fields, not a measurement of unique
    # pinned allocations or a sum across processes with shared mappings.
    wanted = {'VmRSS', 'VmHWM', 'VmLck', 'VmPin', 'RssAnon', 'RssFile', 'RssShmem', 'Threads', 'Cpus_allowed_list'}
    try:
        rows = Path(f'/proc/{pid}/status').read_text().splitlines()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return {key: value.strip() for row in rows if ':' in row
            for key, value in [row.split(':', 1)] if key in wanted}


def available_dist_port(preferred):
    """Avoid known listeners before launch; rendezvous still owns the bind."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind(('localhost', preferred))
        except OSError:
            probe.bind(('localhost', 0))
        return probe.getsockname()[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, default=2)
    parser.add_argument('--cpu-list', default='64-96')
    parser.add_argument('--python', default='/home/linke/miniconda3/envs/nano_moe_refactor/bin/python')
    parser.add_argument('--profiles', nargs='+', choices=PROFILES, default=['baseline', 'qwen_cache_update'])
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--num-samples', type=int, default=8, help='Default historical 8; use more for confirmation')
    parser.add_argument('--sample-offset', type=int, default=16)
    parser.add_argument('--kv-block-cap', type=int, default=0,
                        help='Cap current code and require this exact KV capacity in all runs; '
                             'frozen checkouts retain automatic sizing, which must match; 0 disables the cap')
    parser.add_argument('--control', choices=PROFILES, help='Use a fresh control/variant/variant/control block for each profile')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--lease-socket', help='Optional GPU reservation socket; releases idle memory for this batch')
    args = parser.parse_args()
    if args.num_samples < 8 or args.sample_offset < 0:
        raise SystemExit('Formal comparisons require at least 8 samples and a nonnegative offset')
    if args.kv_block_cap < 0:
        raise SystemExit('--kv-block-cap must be nonnegative')
    # Freeze the exact historical 8x128 protocol, including the six manual
    # overrides needed to keep the older benchmark preset aligned with Qwen auto.
    template = json.loads((HERE/'correctness_baseline_r1/invocation.json').read_text())['argv']
    batch = args.output or HERE / time.strftime('comparison_%Y%m%d_%H%M%S', time.gmtime())
    commands = []
    schedule = []
    if args.control:
        variants = [profile for profile in args.profiles if profile != args.control]
        if not variants:
            raise SystemExit('--control requires at least one distinct variant')
        if args.repeats < 2 or args.repeats % 2:
            raise SystemExit('--control requires an even --repeats >= 2 for balanced ABBA blocks')
        for variant in variants:
            for pair in range(args.repeats // 2):
                for position, profile in enumerate([args.control, variant, variant, args.control]):
                    repeat = pair * 2 + int(position >= 2)
                    schedule.append((f'{variant}_p{pair}_i{position}', repeat, profile, variant))
    else:
        for repeat in range(args.repeats):
            order = args.profiles if repeat % 2 == 0 else list(reversed(args.profiles))
            schedule.extend((f'r{repeat}_{profile}', repeat, profile, None) for profile in order)
    for name, repeat, profile, variant in schedule:
        cwd = HISTORICAL if profile == 'historical_best' else (BASELINE if profile == 'baseline' else ROOT)
        engine_profile = 'qwen_best_20260911' if profile in {'baseline', 'historical_best'} else profile
        intended_config = tomllib.loads((cwd/'configs/experiments'/f'{engine_profile}.toml').read_text())['values']
        out = batch / name
        cmd = list(template)
        cmd[cmd.index('--cpu-list')+1] = args.cpu_list
        cmd[cmd.index('--num-samples')+1] = str(args.num_samples)
        cmd[cmd.index('--sample-offset')+1] = str(args.sample_offset)
        cmd[3] = args.python
        entry = ('experiments/baseline_recovery_20260911/benchmark_entry.py' if profile == 'historical_best'
                 else 'experiments/cache_update_optimization_20260911/benchmark_entry.py')
        cmd[4] = str(cwd / entry)
        cmd[cmd.index('--engine-config')+1] = engine_profile
        # The benchmark has a narrower CLI than the engine. Its defaults override
        # these options even when an engine profile specifies them. Other explicit
        # values travel through --engine-config; validate all of them at startup.
        for key, value in intended_config.items():
            option = {'cache_strategy': '--cache-strategy',
                      'draft_prefetch_max_per_boundary': '--draft-prefetch-max-per-boundary',
                      'draft_prefetch_visible_budget_ms': '--draft-prefetch-visible-budget-ms'}.get(key)
            if option is None:
                continue
            rendered = str(value).lower() if isinstance(value, bool) else str(value)
            if option in cmd:
                cmd[cmd.index(option)+1] = rendered
            else:
                cmd.extend([option, rendered])
        cmd[cmd.index('--output-dir')+1] = str(out/'result')
        if args.kv_block_cap:
            # Preserve frozen benchmark entry points. Their automatic allocation
            # must match the requested capacity at startup; never silently compare
            # it against a different, capped capacity in the current checkout.
            if profile not in {'baseline', 'historical_best'}:
                cmd.extend(['--kv-block-cap', str(args.kv_block_cap)])
                intended_config['benchmark_kv_block_cap'] = args.kv_block_cap
            intended_config['num_kvcache_blocks'] = args.kv_block_cap
        cmd[cmd.index('--dist-port-base')+1] = str(59500+len(commands)*10)
        commands.append(dict(cwd=str(cwd), argv=cmd, profile=profile,
                             intended_config=intended_config,
                             repeat=repeat, comparison_variant=variant, output=str(out), CUDA_VISIBLE_DEVICES=str(args.gpu)))
    if args.dry_run:
        print(json.dumps(commands, indent=2))
        return
    for cwd in {Path(item['cwd']) for item in commands}:
        dirty = subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all',
                                         '--', 'nanovllm', 'configs'], cwd=cwd, text=True).strip()
        if dirty:
            raise SystemExit(f'Commit source changes before a formal comparison: {cwd}\n{dirty}')
    with lease_guard(args) as lease:
        run_batch(args, commands, batch, lease)


def run_batch(args, commands, batch, lease):
    frozen_sources = {item['cwd']: source_snapshot(item['cwd']) for item in commands}
    controlled = {lease['pid']} if lease else set()
    state = query_gpu(args.gpu)
    if any(p['pid'] not in controlled for p in state['processes']):
        raise SystemExit(f'GPU {args.gpu} is occupied: {state}. No benchmark was started.')
    # Only tracked source changes matter here; previous experiment outputs may
    # remain untracked. Source hashes and diff are archived for every run.
    batch.mkdir(parents=True, exist_ok=False)
    (batch/'commands.json').write_text(json.dumps(commands, indent=2)+'\n')
    (batch/'source_snapshot.json').write_text(json.dumps(frozen_sources, indent=2)+'\n')
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(args.gpu)}
    for item in commands:
        state = query_gpu(args.gpu)
        if any(p['pid'] not in controlled for p in state['processes']):
            raise SystemExit(f'GPU became occupied before {item["profile"]}; remaining runs not started.')
        if lease and lease_request(args.lease_socket, 'status') != lease:
            raise RuntimeError('GPU reservation state changed during the batch')
        out, cwd = Path(item['output']), Path(item['cwd'])
        if source_snapshot(cwd) != frozen_sources[str(cwd)]:
            raise RuntimeError(f'Benchmark source changed during batch: {cwd}')
        out.mkdir(parents=True, exist_ok=False)
        port_index = item['argv'].index('--dist-port-base') + 1
        item['argv'][port_index] = str(available_dist_port(int(item['argv'][port_index])))
        # Keep the batch manifest and per-run invocation consistent if a busy
        # rendezvous port had to be replaced. No other process is terminated.
        (batch/'commands.json').write_text(json.dumps(commands, indent=2)+'\n')
        item['commit'] = subprocess.check_output(['git','rev-parse','HEAD'],cwd=cwd,text=True).strip()
        item['source_snapshot'] = frozen_sources[str(cwd)]
        item['gpu_before'] = state
        item['controlled_reservation'] = lease
        item['environment'] = {k: v for k, v in env.items() if k.startswith('NANOVLLM_') or k in {'CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'}}
        (out/'invocation.json').write_text(json.dumps(item,indent=2)+'\n')
        (out/'implementation.patch').write_bytes(subprocess.check_output(['git','diff','HEAD'],cwd=cwd))
        (out/'gpu_before.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        start = time.time()
        contamination = []
        configuration_errors = {}
        configuration_checked = False
        source_errors = []
        resource_path = out / 'resources.jsonl'
        last_resource_time = 0.0
        with (out/'run.log').open('w') as log:
            proc = subprocess.Popen(item['argv'],cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT)
            try:
                while proc.poll() is None:
                    time.sleep(1)
                    resolved_path = out/'result/resolved_config.json'
                    if not configuration_checked and resolved_path.exists():
                        try:
                            resolved = json.loads(resolved_path.read_text())
                        except json.JSONDecodeError:
                            # The child may still be writing the startup record.
                            continue
                        configuration_errors = {k: [v, resolved.get(k)] for k, v in item['intended_config'].items()
                                                if v != resolved.get(k)}
                        configuration_checked = True
                        if configuration_errors:
                            proc.terminate()
                            proc.wait(timeout=30)
                            break
                    if time.time() - last_resource_time >= 5:
                        try:
                            if source_snapshot(cwd) != frozen_sources[str(cwd)]:
                                raise RuntimeError(f'Benchmark source changed: {cwd}')
                        except RuntimeError as exc:
                            source_errors.append(str(exc))
                            proc.terminate()
                            proc.wait(timeout=30)
                            break
                        last_resource_time = time.time()
                        sample = {
                            'elapsed_seconds': time.time() - start,
                            'gpu': subprocess.check_output([
                                'nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu,power.draw,clocks.sm',
                                '--format=csv,noheader,nounits'], text=True),
                            'gpu_processes': subprocess.check_output([
                                'nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
                                '--format=csv,noheader,nounits'], text=True),
                            'loadavg': Path('/proc/loadavg').read_text().strip(),
                            'cpu_stat': [line for line in Path('/proc/stat').read_text().splitlines()
                                         if line.startswith('cpu')],
                        }
                        sample['gpu_process_host_memory'] = {
                            pid: process_memory_status(pid)
                            for row in sample['gpu_processes'].splitlines()
                            for uuid, pid, _ in [[value.strip() for value in row.split(',')]]
                            if uuid == state['uuid']
                        }
                        with resource_path.open('a') as resource_log:
                            resource_log.write(json.dumps(sample) + '\n')
                    owned = descendants(proc.pid) | controlled
                    foreign = [p for p in query_gpu(args.gpu)['processes'] if p['pid'] not in owned]
                    if foreign:
                        contamination.append(dict(elapsed_seconds=time.time()-start, processes=foreign))
                        # Terminate only our benchmark; never act on other jobs.
                        proc.terminate()
                        proc.wait(timeout=60)
                        break
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
        try:
            if source_snapshot(cwd) != frozen_sources[str(cwd)]:
                raise RuntimeError(f'Benchmark source changed: {cwd}')
        except RuntimeError as exc:
            source_errors.append(str(exc))
        result = dict(returncode=proc.returncode, elapsed_seconds=time.time()-start,
                      source_errors=source_errors,
                      external_load=contamination, configuration_errors=configuration_errors,
                      configuration_checked=configuration_checked,
                      valid_performance_run=proc.returncode == 0 and not contamination
                      and configuration_checked and not configuration_errors and not source_errors)
        (out/'exit.json').write_text(json.dumps(result,indent=2)+'\n')
        print(item['profile'], result, flush=True)
        if not result['valid_performance_run']:
            raise SystemExit('Comparison stopped; inspect the preserved run before retrying.')


if __name__ == '__main__':
    main()
