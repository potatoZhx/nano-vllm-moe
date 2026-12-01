"""Metric/affinity regression and end-to-end reporting using temporary fixtures."""
import contextlib, io, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import report
from common import MODELS, PYTHONS, THREADS, SLOTS, EXPERTS, write, read, validate_experts

class HarnessTests(unittest.TestCase):
    def test_smt_collision_rejected(self):
        with self.assertRaises(AssertionError):
            validate_experts([dict(name='numa_0',cpus=[0]),dict(name='numa_1',cpus=[128])],2)

    def test_bad_timing_rejected(self):
        row=dict(tpot_ms=2,decode_token_count=3,decode_time_ms=8,status='ok')
        with self.assertRaises(AssertionError):report.validate_row(row)

    def test_full_report_and_coverage_failure(self):
        with tempfile.TemporaryDirectory(prefix='cpu_tpot_report_test_') as folder:
            root=Path(folder);jobs=[];requests=[dict(request_id=str(i)) for i in range(80)]
            write(root/'metadata/requests.json',requests)
            for model in MODELS:
                for system in PYTHONS:
                    for n in THREADS:
                        job=dict(model=model,system=system,threads=n);jobs.append(job)
                        out=root/'formal'/model/system/f'T{n:02d}'
                        write(out/'complete.json',dict(ok=True,requests=80))
                        write(out/'cache.json',dict(total=SLOTS[system][model]))
                        write(out/'gpu_memory_summary.json',dict(peak_bytes=2**30,error=None))
                        if system!='spac':
                            rows=[dict(tid=i,name=f'numa_{i}',cpus=[i]) for i in range(n)]
                            for stage in ('after_load','after_warmup','complete'):write(out/f'threads_{stage}.json',rows)
                            write(out/'dependencies.json',dict(torch_num_threads=n))
                        else:
                            write(out/'thread_probe.json',dict(parsed={k:n for k in ('target','batch','draft','draft_batch','actual_team')}))
                            for i in (0,1):write(root/'smoke'/model/system/f'T{n:02d}'/str(i)/'thread_audit.json',dict(observed_openmp_teams=[[n,n]]))
                        for req in requests:
                            count=512 if system=='spac' else 511
                            row=dict(**job,**req,tpot_ms=float(n),decode_time_ms=n*count,decode_token_count=count,
                                     status='ok',phase='formal',max_new_tokens=512,generated_tokens=512,
                                     expert_cache_slots=SLOTS[system][model],metric_definition='fixture')
                            write(out/req['request_id']/'result.json',row)
                            if system=='spac':write(out/req['request_id']/'thread_audit.json',dict(ok=True))
            write(root/'metadata/plan.json',dict(jobs=jobs))
            with patch.object(report,'ROOT',root),contextlib.redirect_stdout(io.StringIO()):report.main()
            self.assertTrue(read(root/'audit.json')['ok'])
            self.assertEqual(read(root/'audit.json')['recorded_requests'],2400)
            for model in MODELS:
                for ext in ('png','pdf','svg'):self.assertGreater((root/f'{model}_tpot_threads.{ext}').stat().st_size,100)
            for row in read(root/'summary.json'):
                self.assertAlmostEqual(row['speedup_vs_16_threads'],16/row['threads'])
            (root/'formal/qwen/nano/T04/0/result.json').unlink()
            with patch.object(report,'ROOT',root),contextlib.redirect_stdout(io.StringIO()),self.assertRaises(SystemExit):report.main()
            self.assertFalse(read(root/'audit.json')['ok'])

if __name__=='__main__':unittest.main()
