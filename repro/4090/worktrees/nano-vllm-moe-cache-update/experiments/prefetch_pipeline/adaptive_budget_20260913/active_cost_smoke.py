"""Exercise automatic priors with the actual model-free dynamic-K controller."""
import json
from pathlib import Path

from common import create_llm, request
from check_cache import check_resident_weights


def main():
    llm, tokens, result = create_llm('on')
    try:
        calibration = llm.cost_calibration
        assert calibration['route_cost_observations'] > 0, calibration
        assert llm.spec_engine._tpot_system_draft_ms > 0
        assert calibration['verify_samples_by_bucket']
        result['requests'] = [request(llm, tokens), request(llm, tokens)]
        result['weight_check'] = check_resident_weights(llm.model_runner)
        llm.model_runner.prefetch_runtime.poll_adaptive_verify_feedback(block=True)
        result['online_costs'] = llm.model_runner.prefetch_runtime.calibrated_cost_snapshot()
        assert not llm.model_runner.prefetch_runtime._adaptive_verify_pending
        result['profile'] = llm.get_profile()
        assert all(r['generated_output_tokens'] == 64 for r in result['requests'])
        Path(__file__).with_suffix('.json').write_text(json.dumps(result, indent=2, default=str) + '\n')
        print('Calibrated route observations:', calibration['route_cost_observations'])
        print('Cache check:', result['weight_check'])
    finally:
        llm.exit()


if __name__ == '__main__':
    main()
