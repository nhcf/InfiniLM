"""Observe owning native tensors without changing the logical scheduler or allocator."""
import hashlib
import json
import math
import os
from pathlib import Path
import struct
from _infinilm import InferEngine

def write(name, data):
    output = Path(os.environ["TP2_EVIDENCE_DIR"]) / name
    pending = output.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2) + "\n")
    pending.replace(output)

def metadata(t):
    return {"shape": list(t.shape), "dtype": str(t.dtype), "device": str(t.device),
            "index": t.device.index, "numel": t.numel()}

def verify_layout(model, server, hardware):
    model_dir = Path(server.model_path)
    cfg = json.loads((model_dir / "config.json").read_text())
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    reference = {}
    for shard in sorted(set(index.values())):
        with (model_dir / shard).open("rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
            reference.update({k: v["shape"] for k, v in header.items() if k != "__metadata__"})
    params = InferEngine.state_dict(model)
    cache = InferEngine.get_kv_cache(model)
    ranks = [{"rank": r, "parameters": {k: metadata(t) for k, t in p.items()},
              "kv": [metadata(t) for t in layers]} for r, (p,layers) in enumerate(zip(params, cache))]
    for rank in ranks:
        rank["parameter_BF16_bytes"] = 2 * sum(t["numel"] for t in rank["parameters"].values())
        rank["kv_BF16_bytes"] = 2 * sum(t["numel"] for t in rank["kv"])
    write("native_layout.json", {"pid": os.getpid(), "hardware": hardware, "ranks": ranks})
    if len(params) != 2 or len(cache) != 2 or any(len(r["kv"]) != cfg["num_hidden_layers"] for r in ranks):
        raise ValueError("Missing TP2 native rank or attention layer")
    for r, item in enumerate(ranks):
        for layer in item["kv"]:
            if layer["index"] != r or "BFLOAT16" not in layer["dtype"].upper() or layer["shape"] != [
                    2,server.num_blocks,server.block_size,cfg["num_key_value_heads"]//2,cfg["head_dim"]]:
                raise ValueError(f"TP2 native KV layout mismatch on rank {r}: {layer}")
        if set(item["parameters"]) != set(reference):
            raise ValueError(f"TP2 native state keys differ on rank {r}: {set(item['parameters']) ^ set(reference)}")
        for k,t in item["parameters"].items():
            shape = reference[k].copy()
            if k.endswith(("q_proj.weight","k_proj.weight","v_proj.weight","gate_proj.weight","up_proj.weight")):
                shape[0] //= 2
            elif k.endswith(("o_proj.weight","down_proj.weight")):
                shape[1] //= 2
            elif k in ("lm_head.weight","model.embed_tokens.weight"):
                if t["shape"] != shape:
                    shape[0] //= 2
            if t["shape"] != shape or t["index"] != r or "BFLOAT16" not in t["dtype"].upper():
                raise ValueError(f"rank {r} {k}: expected {shape} BF16 on rank {r}, observed {t}")
    if not Path(os.environ["INFINILM_BOUNDED_HASH_BUILD_MANIFEST"]).exists():
        if os.environ.get("TP2_DIAGNOSTIC") != "1":
            raise ValueError("Missing validation-built TP2 hardware and execution identity")
        from prepare_manifest import prepare
        prepare(hardware, server)
    return ranks
