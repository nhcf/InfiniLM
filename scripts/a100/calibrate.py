"""Fit the measured PhaseModel on an isolated, disposable TP2 replica."""
import asyncio
import hashlib
import json
import math
import statistics
import time

import httpx
import numpy as np
from scipy.optimize import nnls

from deployment import rows, save
from source_identity import REPO as ROOT, sha


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


async def measure(deployment, item, destination):
    url = deployment.url(0)
    body = {**item["body"], "stream": False, "model": deployment.model.name}
    # Calibration decode uses the actual target output budget. Original archive
    # requests used 64 outputs; this explicit protocol adaptation keeps 8224.
    if item["source_file"] == "decode.jsonl":
        body["max_tokens"] = 32
    headers = {"Authorization": "Bearer " + deployment.key}
    observation = {"id": item["id"], "source_file": item["source_file"], "group": item.get("group"),
                   "calibration_stage": item.get("calibration_stage"), "body": body,
                   "expected_prompt_tokens": item["prompt_tokens"], "expected_shared_tokens": item["shared_tokens"],
                   "original_output_tokens": item["output_tokens"], "actual_output_budget": body["max_tokens"]}
    async with httpx.AsyncClient(timeout=1800, transport=httpx.AsyncHTTPTransport(retries=0), follow_redirects=False, trust_env=False) as client:
        begin = time.monotonic_ns()
        response = await client.post(url + "/internal/bounded-hash/contract", headers=headers,
                                     json={"request": body, "prefix_tokens": item["shared_tokens"]})
        observation["contract_status"] = response.status_code
        observation["contract"] = response.json()
        if response.status_code != 200:
            write(destination, observation)
            raise RuntimeError("Calibration contract rejected")
        contract = observation["contract"]
        headers.update({"X-InfiniLM-Backend-Instance": contract["backend_instance_id"],
                        "X-InfiniLM-Token-Digest": contract["token_digest"], "X-InfiniLM-Prefix-Tokens": str(item["shared_tokens"])})
        observation["generation_submit_ns"] = time.monotonic_ns()
        response = await client.post(url + "/v1/chat/completions", headers=headers, json=body)
        observation.update({"http_status": response.status_code, "response": response.json(),
                            "complete_ns": time.monotonic_ns(), "contract_start_ns": begin})
        write(destination, observation)
        response.raise_for_status()
        usage = observation["response"]["usage"]
        if usage["prompt_tokens"] != item["prompt_tokens"] or usage["completion_tokens"] != body["max_tokens"]:
            raise RuntimeError("Calibration actual token count differs from contract")
        if observation["response"]["choices"][0]["finish_reason"] not in {"stop", "length"}:
            raise RuntimeError("Calibration response did not finish normally")
    return observation


def fit(folder, observations, raw):
    if not raw or any(r.get("kind") != "synchronized_forward_wall_time_proxy" or r.get("production_path") is not False
                      or r.get("status") != "OK" or not math.isfinite(r.get("elapsed_ms", float("nan")))
                      or r["elapsed_ms"] <= 0 or r.get("ended_perf_counter_ns", 0) <= r.get("started_perf_counter_ns", 0)
                      for r in raw):
        raise RuntimeError("Calibration requires complete independent synchronized-forward observations, never HTTP TTFT")
    prefill = []
    for observation in observations:
        if observation["source_file"] != "prefill.jsonl":
            continue
        response = observation["response"]
        ident = response["id"]
        forwards = [r for r in raw if r["status"] == "OK" and r["batch"] == 1 and r["requests_before"][0]["request_id"] == ident and r["requests_before"][0]["phase"] == "prefill"]
        if len(forwards) != 1:
            raise RuntimeError(f"Expected one complete prefill forward: {ident}, got {len(forwards)}")
        cached = (response["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
        if type(cached) is not int:
            raise RuntimeError("Missing actual initial cache counter")
        if observation["calibration_stage"] == "cold" and cached != 0:
            raise RuntimeError("Independent cold request reused prefix")
        if observation["calibration_stage"] == "warm" and cached < observation["expected_shared_tokens"]:
            raise RuntimeError("Independent warm request did not reuse declared prefix")
        p = response["usage"]["prompt_tokens"]
        q = p - cached
        prefill.append({"id": ident, "p": p, "c": cached, "q": q,
                        "features": [1, q/1000, (q*q+2*q*cached)/1e6], "elapsed_ms": forwards[0]["elapsed_ms"]})
    if len(prefill) != 16:
        raise RuntimeError("Incomplete independent prefill samples")
    X = np.asarray([x["features"] for x in prefill], dtype=float)
    y = np.asarray([x["elapsed_ms"] for x in prefill], dtype=float)
    coefficients, residual = nnls(X, y)
    if not np.all(np.isfinite(coefficients)) or not np.any(coefficients > 0):
        raise RuntimeError("Invalid measured PhaseModel fit")
    decode_ids = {x["response"]["id"] for x in observations if x["source_file"] == "decode.jsonl"}
    grid, steps, contexts, decode_raw = {}, {}, {}, []
    for batch in (1, 2, 3):
        points = []
        for prompt in (2048, 8192):
            selected = [r for r in raw if r["status"] == "OK" and r["batch"] == batch and
                        all(x["request_id"] in decode_ids and x["phase"] == "decode" and x["prompt_tokens"] == prompt for x in r["requests_before"])]
            if len(selected) < 8:
                raise RuntimeError(f"Insufficient all-decoding GPU-completed samples b{batch} p{prompt}: {len(selected)}")
            times = [r["elapsed_ms"] for r in selected]
            context = statistics.median(sum(x["context_tokens"] for x in r["requests_before"]) for r in selected)
            step = statistics.median(times)
            if not math.isfinite(step) or step <= 0:
                raise RuntimeError("Invalid measured decode cost")
            points.append({"context_tokens": context, "step_ms": step})
            decode_raw.append({"batch": batch, "prompt_tokens": prompt, "samples": len(selected), "step_ms": times, "actual_median_total_context": context})
        grid[str(batch)] = points
        steps[str(batch)] = points[-1]["step_ms"]
        contexts[str(batch)] = points[-1]["context_tokens"]
    contract = observations[-1]["contract"]
    phase = {"schema_version": 1, "prefill_coef": coefficients.tolist(), "decode_step_ms": steps,
             "decode_context_tokens": contexts, "decode_context_samples": grid,
             "provenance": "Independent disposable Qwen3-32B TP2 BF16 prefix_lru pool; synchronized GPU-completed ModelRunner._model_forward wall-time proxy. Includes CPU input/submission/sampling/D2H. Excludes HTTP and scheduler queues. NOT pure GPU kernel time and NOT fitted to formal method outcomes.",
             "measurement_boundary": raw[0]["timing_boundary"], "prefill_samples": len(prefill), "fit_L2_residual_ms": float(residual),
             "calibration_source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                 (ROOT / "scripts/a100/calibrate.py", ROOT / "scripts/a100/calibration_server.py", ROOT / "python/infinilm/routing/bounded_hash/phase_router.py")},
             "prefill_fit_MAE_ms": float(np.mean(np.abs(X @ coefficients - y))),
             "raw_observations_sha256": hashlib.sha256((folder / "forward_observations.jsonl").read_bytes()).hexdigest()}
    cost = {"schema_version": 1, "compatibility": {k: contract[k] for k in ("identity", "page_size", "kv_tokens", "cache_policy", "max_inflight")},
            "phase_model": phase, "independent_calibration_path": str(folder)}
    write(folder / "fit_observations.json", {"prefill": prefill, "decode": decode_raw})
    # Validate the real unmodified PhaseModel constructor without native imports.
    import importlib.util
    path = ROOT / "python/infinilm/routing/bounded_hash/phase_router.py"
    spec = importlib.util.spec_from_file_location("measured_phase_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.PhaseModel(phase)
    write(folder / "cost.candidate.json", cost)
    return cost


async def collect(deployment, protocol, dest):
    observations = []
    async def one(item):
        return await measure(deployment, item, dest / (item["id"] + ".json"))
    for source in ("untimed_warmup.jsonl", "prefill.jsonl"):
        for item in protocol:
            if item["source_file"] == source:
                observations.append(await one(item))
    for warm in (r for r in protocol if r["source_file"] == "decode_warmup.jsonl"):
        observations.append(await one(warm))
        group = [r for r in protocol if r["source_file"] == "decode.jsonl" and r["group"] == warm["group"]]
        observations.extend(await asyncio.gather(*(one(item) for item in group)))
    return observations


def calibrate(deployment):
    began = time.monotonic()
    with deployment.own(1):
        deployment.require_smoke()
        protocol = rows(deployment.inputs / "calibration_requests.jsonl")
        formal = rows(deployment.inputs / "workload.jsonl")
        if {x["first_block_digest"] for x in formal} & {x["first_block_digest"] for x in protocol}:
            raise ValueError("Calibration and measured documents overlap")
        rawfile = deployment.session / "forward_observations.jsonl"
        deployment.ready(deployment.backend(0, calibration_log=rawfile), 0)
        observations = asyncio.run(collect(deployment, protocol, deployment.session))
        raw = [json.loads(line) for line in rawfile.read_text().splitlines()]
        cost = fit(deployment.session, observations, raw)
        if len(observations) != 55 or cost["compatibility"]["identity"]["build_identity_sha256"] != deployment.contract_identity():
            raise ValueError("Incomplete calibration or incompatible build identity")
        deployment.children.close()
        save(deployment.cost, cost)
        receipt = dict(status="PASS", calibration_requests=len(observations), forward_observations=len(raw),
                       cost_sha256=sha(deployment.cost), wall_s_including_load_and_cleanup=time.monotonic()-began)
        save(deployment.session / "calibration.json", receipt)
        print(json.dumps(receipt), flush=True)
