"""Create a deployment identity inside the first diagnostic TP2 process."""
import json
import os
from pathlib import Path

from infinilm.server import bounded_hash_identity as ident
from source_identity import LIBRARIES, REFERENCE, REPO, fingerprint, sha, verify


def prepare(hardware, server):
    import torch
    import _infinilm

    if server.tensor_parallel_size != 2 or server.device.split(":", 1)[0] not in ("nvidia", "cuda"):
        raise ValueError("Expected a CUDA TP2 diagnostic process")
    if Path(ident.__file__).resolve() != REPO / "python/infinilm/server/bounded_hash_identity.py":
        raise ValueError("Backend imported from a different checkout")
    if not all("A100-SXM4-80GB" in g["name"] for g in hardware["common"]["rank_hardware"]):
        raise ValueError("This profile requires an A100-SXM4-80GB pair")
    build = Path(os.environ["A100_BUILD"]).resolve()
    lock = build / "build.lock.json"
    verified = verify(build)
    reference = json.loads(REFERENCE.read_text())
    model = Path(server.model_path).resolve()
    artifacts = []

    def add(kind, path, name=None):
        row = {"kind": kind, "path": str(path.resolve()), "sha256": sha(path)}
        if name is not None:
            row["name"] = name
        artifacts.append(row)
        return row["sha256"]

    mapped = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[-1].startswith("/"):
            path = Path(fields[-1]).resolve()
            if path.is_file():
                mapped.add(path)
    core = Path(_infinilm.__file__).resolve()
    if core.parent != REPO / "python":
        raise ValueError(f"Extension imported from a different checkout: {core}")
    native = {}
    for name in (core.name, *LIBRARIES):
        actual, = [p for p in mapped if p.name == name]
        if not (actual.is_relative_to(REPO / "python") or actual.is_relative_to(build / "prefix/lib")):
            raise ValueError(f"Local native library outside this build: {actual}")
        native[name] = add("native", actual, name)
        if native[name] != verified["built_native_sha256"][name]:
            raise ValueError(f"Loaded DSO differs from the newly built {name}")
    nccl, = [p for p in mapped if p.name.startswith("libnccl.so")]
    cudart = Path(hardware["runtime_path"]).resolve()
    if cudart not in mapped:
        raise ValueError("Verified CUDA runtime is missing from process maps")
    for path in (nccl, cudart):
        native[path.name] = add("native", path, path.name)
    runtime_files = dict(reference["measured_runtime_files"])
    runtime_files.update({k: v["release"] for k, v in reference["release_formatting"].items()})
    for name, expected in {**runtime_files, **verified["release_entrypoints"]}.items():
        if add("source", REPO / name) != expected:
            raise ValueError(f"Source changed: {name}")
    add("source", REFERENCE)
    lock_sha = add("source_lock", lock)
    tokenizer = ident.tokenizer_metadata(model)
    for name in ("config.json", "model.safetensors.index.json", *tokenizer):
        add("model_metadata", model / name)
    model_meta = ident.model_metadata(model)
    if (tokenizer != reference["tokenizer"] or model_meta["config_sha256"] != reference["physical_model_config_sha256"]
            or model_meta["model_index_sha256"] != reference["model_index_sha256"]
            or fingerprint(model_meta) != reference["model_header_fingerprint"]):
        raise ValueError("Model or tokenizer metadata differs from the measured Qwen3-32B profile")
    execution = {k: getattr(server, k) for k in (
        "attn_backend", "enable_graph", "pre_transpose", "max_batch_size", "ignore_eos", "weight_load_mode",
        "chunked_prefill_size", "cache_type", "enable_prefix_caching", "use_mla", "max_cache_len", "max_tokens")}
    execution["max_num_batched_tokens"] = server.engine.engine.scheduler.max_num_batched_tokens
    lineage = dict(reference["measured_lineage"], source_lock_sha256=lock_sha,
                   source_tree_sha256=fingerprint(verified["source_trees"]))
    identity = {"sources": lineage, "native_sha256": native, "model": model_meta, "tokenizer": tokenizer,
                "runtime": {"cuda_runtime_sha256": hardware["runtime_sha256"],
                            "torch_preload_requested": hardware["torch_preload_requested"],
                            "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
                            "cxx11_abi": bool(torch._C._GLIBCXX_USE_CXX11_ABI)},
                "hardware": hardware["common"], "execution_config": execution,
                "dtype": server.dtype, "device": server.device.split(":", 1)[0], "tensor_parallel_size": 2}
    path = Path(os.environ[ident.MANIFEST_ENV])
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps({"schema_version": 1, "identity": identity, "artifacts": artifacts,
                                   "core_module_path": str(core), "builder_device_evidence": hardware,
                                   "header_only_weight_fingerprint": True}, indent=2) + "\n")
    expected = {k: identity[k] for k in ("model", "tokenizer", "dtype", "device", "tensor_parallel_size", "execution_config")}
    ident.validate_build_manifest(str(pending), expected, hardware)
    pending.replace(path)
