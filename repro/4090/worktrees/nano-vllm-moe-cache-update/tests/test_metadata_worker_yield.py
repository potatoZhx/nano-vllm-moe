from queue import Queue
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from nanovllm.engine.prefetch_wiring import PrefetchWiringMixin


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('fail', [False, True])
def test_worker_yields_after_releasing_locks_and_metadata_lease(enabled, fail):
    obj = PrefetchWiringMixin()
    obj.config = SimpleNamespace(prefetch_metadata_worker_yield=enabled)
    obj.profile_enabled = True
    obj._ensure_prefetch_internal_state()
    obj._prefetch_worker_queue = Queue()
    key = ('draft', 1)
    handle = object()
    obj._prefetch_worker_queue.put(dict(buffer_key=key, handle=handle, host_buffer_slot=2))
    obj._prefetch_worker_queue.put(None)
    obj._prefetch_worker_outstanding = 1
    obj._prefetch_worker_key_counts[(*key, 2)] = 1
    obj._prefetch_device_handles[key] = [handle]
    error = RuntimeError('metadata failure')
    calls = []

    def process(item, **kwargs):
        with obj._prefetch_runtime_lock:
            calls.append('processed')
            if fail:
                raise error

    def yielded(seconds):
        assert seconds == 0
        assert not obj._prefetch_runtime_lock._is_owned()
        assert not obj._prefetch_worker_cv._is_owned()
        assert obj._prefetch_worker_outstanding == 0
        assert not obj._prefetch_worker_key_counts
        assert not obj._prefetch_device_handles
        assert obj._profile['prefetch_metadata_worker_yield_count'] == 1
        calls.append('yielded')

    obj._process_prefetch_metadata_item = process
    with patch('nanovllm.engine.prefetch_wiring.sleep', side_effect=yielded):
        obj._prefetch_worker_main()
    assert calls == ['processed'] + (['yielded'] if enabled else [])
    assert obj._profile['prefetch_metadata_worker_yield_count'] == int(enabled)
    assert obj._prefetch_worker_error is (error if fail else None)
