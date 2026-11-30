"""Run one foreground owner for an explicit A100 allocation."""
import argparse
from contextlib import contextmanager, ExitStack
import fcntl
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import time

import httpx

from source_identity import REPO, sha, verify
from workload import HASHES

HERE = Path(__file__).resolve().parent


def save(path, data):
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def rows(path):
    if sha(path) != HASHES[path.name]:
        raise ValueError(f"Frozen input digest differs: {path.name}")
    return [json.loads(line) for line in path.read_text().splitlines()]


def checked_response(response, row):
    response.raise_for_status()
    data = response.json()
    usage = data["usage"]
    ids = data["generated_token_ids"]
    if (data["prompt_token_ids"] != row["input_ids"] or len(ids) != 32
            or (usage["prompt_tokens"], usage["completion_tokens"]) != (8192, 32)
            or data["choices"][0]["finish_reason"] != "length"):
        raise ValueError("Engine ID or length contract failed")
    return data


class Deployment:
    def __init__(self):
        self.state = Path(os.environ["A100_STATE"]).resolve()
        self.build = Path(os.environ["A100_BUILD"]).resolve()
        self.model = Path(os.environ["MODEL_DIR"]).resolve()
        self.base = int(os.environ.get("A100_PORT", "7788"))
        self.devices = os.environ["A100_DEVICES"].split(",")
        if len(self.devices) not in (2, 4, 6, 8) or len(set(self.devices)) != len(self.devices):
            raise ValueError("List distinct devices in consecutive TP2 pairs")
        if any(not s.isdecimal() for s in self.devices):
            raise ValueError("Use numeric CUDA ordinals allocated to this job")
        self.state.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.identity = self.state / "build_identity.json"
        self.cost = self.state / "cost.frozen.json"
        self.inputs = self.state / "workload"

    def url(self, pair=None):
        port = self.base if pair is None else self.base + 1 + pair
        return f"http://127.0.0.1:{port}"

    @contextmanager
    def own(self, count):
        # Serialize writes to this manifest, calibration and key across invocations.
        with (self.state / "owner.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.session = self.state / f"run-{time.time_ns()}"
            self.session.mkdir()
            lo, hi = map(int, Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split())
            last = self.base + 4 + 16 * count
            if not 1024 <= self.base <= last <= 65535 or self.base <= hi and last >= lo:
                raise ValueError("Select a free local port block outside the OS ephemeral range")
            with ExitStack() as sockets:
                for port in range(self.base, last + 1):
                    sk = sockets.enter_context(socket.socket())
                    sk.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    sk.bind(("127.0.0.1", port))
            verify(self.build)
            secret = self.state / "replica.key"
            if not secret.exists():
                fd = os.open(secret, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "w") as f:
                    f.write(secrets.token_hex(32))
            self.key = secret.read_text().strip()
            with ExitStack() as self.children:
                yield

    def spawn(self, label, command, devices, extra):
        from importlib.util import find_spec
        torch_lib = Path(find_spec("torch").origin).parent / "lib"
        nccl_lib = Path(next(iter(find_spec("nvidia.nccl").submodule_search_locations))) / "lib"
        cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
        native = REPO / "python/infinilm/_lib"
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (REPO / "python", HERE))),
                   LD_LIBRARY_PATH=os.pathsep.join(map(str, (native, cuda / "lib64", nccl_lib, torch_lib))),
                   INFINI_ROOT=str(self.build / "prefix"), CUDA_VISIBLE_DEVICES=",".join(devices),
                   PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", INFINILM_CXX11_ABI="1", INFINILM_PRELOAD_TORCH="1",
                   INFINILM_MAX_NUM_BATCHED_TOKENS="8192", INFINILM_REPLICA_KEY=self.key,
                   INFINILM_BOUNDED_HASH_BUILD_MANIFEST=str(self.identity), **extra)
        env.pop("USE_TORCH", None)
        log = self.session / f"{label}.log"
        with log.open("wb") as out:
            child = subprocess.Popen(command, cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        self.children.callback(self.stop, child)
        return child, log

    @staticmethod
    def stop(child):
        # InfiniLM creates children. All belong to this fresh process group.
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()

    def backend(self, pair, diagnostic=False, calibration_log=None):
        out = self.session / f"pair{pair}"
        out.mkdir()
        env = {"TP2_EVIDENCE_DIR": str(out), "A_EVIDENCE_DIR": str(out / "first_forward"),
               "TP2_DIAGNOSTIC": str(int(diagnostic))}
        entry = [str(HERE / "production_entry.py")]
        if calibration_log:
            entry = [str(HERE / "calibration_entry.py")]
            env["TP2_CALIBRATION_LOG"] = str(calibration_log)
        args = ["--device", "nvidia", "--model", str(self.model), "--dtype", "bfloat16", "--tp", "2",
                "--host", "127.0.0.1", "--port", str(self.base + 1 + pair),
                "--master-port", str(self.base + 5 + pair * 16), "--enable-paged-attn", "--attn", "flash-attn",
                "--num-blocks", "128", "--block-size", "256", "--max-batch-size", "3", "--max-cache-len", "8224",
                "--max-new-tokens", "32", "--temperature", "0", "--top-p", "1", "--top-k", "1",
                "--ignore-eos", "--moe-ep-backend", "disabled", "--ep", "1",
                "--bounded-hash-backend-key-env", "INFINILM_REPLICA_KEY", "--bounded-hash-max-inflight", "3",
                "--bounded-hash-cache-policy", "prefix_lru", "--bounded-hash-hardware-id", "NVIDIA-A100-SXM4-80GB-2x-TP2"]
        return self.spawn(f"backend{pair}", [sys.executable, *entry, *args], self.devices[2*pair:2*pair+2], env)

    def ready(self, handle, pair=None):
        child, log = handle
        deadline = time.monotonic() + 1500
        with httpx.Client(trust_env=False, timeout=1) as client:
            while time.monotonic() < deadline:
                if child.poll() is not None:
                    raise RuntimeError(f"Child exited with {child.returncode}, see {log}")
                try:
                    r = client.get(self.url(pair) + "/health")
                    if r.is_success and r.json()["status"] in ("ok", "healthy"):
                        return
                except httpx.RequestError:
                    pass
                time.sleep(.5)
        raise TimeoutError(log)

    def direct(self, client, pair, row):
        url = self.url(pair)
        body = dict(row["body"], model=self.model.name, stream=False, return_token_ids=True)
        h = {"Authorization": "Bearer " + self.key}
        r = client.post(url + "/internal/bounded-hash/contract", headers=h,
                        json={"request": body, "prefix_tokens": 7936})
        r.raise_for_status()
        contract = r.json()
        if [contract[k] for k in ("page_size", "kv_tokens", "max_inflight", "shared_tokens")] != [256, 32768, 3, 7936]:
            raise ValueError("TP2 replica advertises an incompatible capacity")
        h.update({"X-InfiniLM-Backend-Instance": contract["backend_instance_id"],
                  "X-InfiniLM-Token-Digest": contract["token_digest"], "X-InfiniLM-Prefix-Tokens": "7936"})
        return checked_response(client.post(url + "/v1/chat/completions", headers=h, json=body), row)

    def gateway(self, policy):
        config = json.loads((REPO / "docs/bounded_hash/a100" / f"{policy}.json").read_text())
        config["port"] = self.base
        config["backends"] = [{"url": self.url(i), "key_env": "INFINILM_REPLICA_KEY"} for i in range(4)]
        config["state_lock"] = str(self.session / "gateway.lock")
        field = "cost_file" if policy == "bounded_hash_v3" else "contract_compatibility_file"
        config[field] = str(self.cost)
        path = self.session / "gateway.json"
        save(path, config)
        return self.spawn("gateway", [sys.executable, str(HERE / "gateway_entry.py"), "--config", str(path)], [],
                          {"TP2_CONTRACT_LOG": str(self.session / "contracts.jsonl")})

    def smoke(self):
        probes = rows(self.inputs / "workload_diagnostic.jsonl")
        self.ready(self.backend(0, diagnostic=True), 0)
        with httpx.Client(trust_env=False, timeout=300) as c:
            results = [self.direct(c, 0, r) for r in probes]
        hits = [r["usage"]["prompt_tokens_details"]["cached_tokens"] for r in results]
        layout = json.loads((self.session / "pair0/native_layout.json").read_text())
        rank = json.loads((self.session / "pair0/first_forward/rank_forward.json").read_text())
        changed = [a != b for a, b in zip(rank["rank_K_before"], rank["rank_K_after"])]
        kv = [r["kv_BF16_bytes"] for r in layout["ranks"]]
        if changed != [True, True] or hits != [0, 7936] or kv != [4 * 1024**3] * 2:
            raise ValueError("Dual-rank prefill, KV layout or cold/warm evidence failed")
        receipt = dict(status="PASS", manifest=sha(self.identity), cache_hits=hits, changed_rank_pages=changed,
                       rank_kv_bytes=kv, input_ids_per_request=8192, generated_ids_per_request=32)
        save(self.state / "smoke.json", receipt)
        print(json.dumps(receipt), flush=True)

    def require_smoke(self):
        receipt = json.loads((self.state / "smoke.json").read_text())
        if receipt["status"] != "PASS" or receipt["manifest"] != sha(self.identity):
            raise ValueError("Run smoke for this deployment first")

    def request(self):
        row = rows(self.inputs / "workload.jsonl")[0]
        with httpx.Client(trust_env=False, timeout=300) as c:
            data = checked_response(c.post(self.url() + "/v1/chat/completions",
                                           json=dict(row["body"], model=self.model.name, return_token_ids=True)),
                                    row)
        admission = data["x_admission"]
        print(json.dumps({"input_tokens": 8192, "output_tokens": 32, "backend": admission["backend"],
                          "contract_rpc_count": admission["contract_rpc_count"], "generated_token_ids": data["generated_token_ids"]}),
              flush=True)

    def serve(self, policy):
        if len(self.devices) != 8:
            raise ValueError("Four TP2 replicas require eight distinct devices")
        self.require_smoke()
        cost = json.loads(self.cost.read_text())
        if cost["compatibility"]["identity"]["build_identity_sha256"] != self.contract_identity():
            raise ValueError("Recalibrate for this deployment identity")
        children = [self.backend(pair) for pair in range(4)]
        probe = rows(self.inputs / "workload_diagnostic.jsonl")[0]
        with httpx.Client(trust_env=False, timeout=300) as c:
            for i, handle in enumerate(children):
                self.ready(handle, i)
                r = self.direct(c, i, probe)
                if r["usage"]["prompt_tokens_details"]["cached_tokens"] != 0:
                    raise ValueError("A newly started backend already had the diagnostic prefix")
        gw = self.gateway(policy)
        self.ready(gw)
        print(f"{policy} ready at {self.url()}", flush=True)
        while all(proc.poll() is None for proc, _ in [*children, gw]):
            time.sleep(1)
        raise RuntimeError(f"A child service exited. See {self.session}")

    def contract_identity(self):
        from source_identity import fingerprint
        return fingerprint(json.loads(self.identity.read_text())["identity"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("smoke")
    commands.add_parser("calibrate")
    commands.add_parser("request")
    serve = commands.add_parser("serve")
    serve.add_argument("--policy", choices=("bounded_hash_v3", "round_robin"), required=True)
    args = parser.parse_args()
    deployment = Deployment()
    if args.action == "request":
        deployment.request()
        return
    def terminate(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, terminate)
    if args.action == "calibrate":
        from calibrate import calibrate
        calibrate(deployment)
    else:
        with deployment.own(4 if args.action == "serve" else 1):
            if args.action == "smoke":
                deployment.smoke()
            else:
                deployment.serve(args.policy)


if __name__ == "__main__":
    main()
