#!/usr/bin/env python3
"""Independent, synchronized two-rank forward wall-time calibration server.

This wrapper is ONLY for a disposable calibration pool. The production server
never imports it. Measurements exclude HTTP/queue time, but include CPU model
input construction, GPU launch, GPU work, sampling and device-to-host result
conversion inside ModelRunner._model_forward. They are not pure GPU kernel
measurements. A device synchronization before/after each forward is deliberate
and is prohibited on the formal production path.
"""
import argparse
import ctypes
import functools
import json
import os
from pathlib import Path
import runpy
import sys
import threading
import time

BOUNDARY = ('perf_counter_ns immediately after cudaDeviceSynchronize before '
            'ModelRunner._model_forward on both assigned ranks through cudaDeviceSynchronize on both ranks after it; '
            'includes CPU submission/input/sampling/D2H, excludes HTTP and scheduler queue')


def request_snapshot(request):
    generated = request.get_num_generated_tokens()
    return {
        'request_id': request.request_id,
        'prompt_tokens': request.get_prompt_length(),
        'context_tokens': request.get_total_length(),
        'num_computed_tokens': request.num_computed_tokens,
        'num_local_cached_tokens': request.num_local_cached_tokens,
        'initial_local_cached_tokens': getattr(request, 'initial_local_cached_tokens', None),
        'generated_tokens': generated,
        'num_scheduled_tokens': getattr(request, 'num_scheduled_tokens', None),
        'chunked_prefill_pending': getattr(request, 'chunked_prefill_pending', False),
        'phase': 'prefill' if generated == 0 else 'decode',
        'phase_contract': 'Whole Prefill and no chunking: zero generated IDs is Prefill; positive generated IDs is Decode.',
    }


def make_wrapper(original, synchronize, emit, clock=time.perf_counter_ns):
    @functools.wraps(original)
    def measured(self, scheduler_output):
        requests = [request_snapshot(request) for request in scheduler_output.scheduled_requests]
        record = {'schema_version': 1, 'pid': os.getpid(), 'batch': len(requests),
                  'requests_before': requests, 'timing_boundary': BOUNDARY,
                  'kind': 'synchronized_forward_wall_time_proxy', 'production_path': False}
        synchronize()
        started = clock()
        try:
            result = original(self, scheduler_output)
            synchronize()
            ended = clock()
            record.update(status='OK', elapsed_ns=ended-started,
                          elapsed_ms=(ended-started)/1e6, started_perf_counter_ns=started,
                          ended_perf_counter_ns=ended)
            return result
        except BaseException as error:
            ended = clock()
            record.update(status='ERROR', error=repr(error), elapsed_ns=ended-started,
                          elapsed_ms=(ended-started)/1e6, started_perf_counter_ns=started,
                          ended_perf_counter_ns=ended, end_synchronized=False)
            raise
        finally:
            record['requests_after'] = [request_snapshot(request) for request in scheduler_output.scheduled_requests]
            emit(record)
    return measured


def install(log):
    import torch  # Initialize the linked CUDA lifecycle before native loading.
    from infinilm.llm.model_runner.model_runner import ModelRunner
    if getattr(ModelRunner, '_w64_calibration_installed', False):
        raise RuntimeError('Calibration wrapper was already installed')
    if torch.cuda.device_count() != 2:
        raise RuntimeError("TP2 calibration requires exactly two visible CUDA devices")
    def synchronize():
        for rank in range(2):
            torch.cuda.synchronize(rank)
    log.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    def emit(record):
        raw = (json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n').encode()
        with lock:
            descriptor = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(descriptor, raw)
            finally:
                os.close(descriptor)
    ModelRunner._model_forward = make_wrapper(ModelRunner._model_forward, synchronize, emit)
    ModelRunner._w64_calibration_installed = True


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--calibration-log', type=Path, required=True)
    args, server_args = parser.parse_known_args()
    install(args.calibration_log.resolve())
    sys.argv = ['infinilm.server.inference_server', *server_args]
    runpy.run_module('infinilm.server.inference_server', run_name='__main__')


if __name__ == '__main__':
    main()
