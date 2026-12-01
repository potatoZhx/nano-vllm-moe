"""Run existing policy-flow tests against the patched function on CPU."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from trace_runtime import patch_policy

ROOT=Path(__file__).resolve().parents[2]
SNAPSHOT=ROOT/'results/overhead_direct_active_20260919_source_snapshot'
sys.path.insert(0,str(SNAPSHOT))
from nanovllm.engine.speculative.spec_engine import SpeculativeEngine
spec=importlib.util.spec_from_file_location('old_instrument',SNAPSHOT/'experiments/overhead_direct_active_20260919/instrument.py')
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
patched,manifest,_=patch_policy(SpeculativeEngine.speculative_step,
    SimpleNamespace(begin=lambda *a,**k:None,end=lambda *a,**k:None),old)
assert manifest['ast_roundtrip_equal']
SpeculativeEngine.speculative_step=patched
import pytest
raise SystemExit(pytest.main([str(SNAPSHOT/'tests/test_spec_engine_flow.py'),'-q','-k',
    'model_free or svip or draft_verify_accept_flow or draft_steps_are_limited',
    '--junitxml='+str(ROOT/'results/overhead_critical_path_20260921/instrumented_flow_tests.xml')]))
