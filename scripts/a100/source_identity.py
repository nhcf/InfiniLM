"""Fingerprint the opt-in build and verify the sources and artifacts it consumes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

REPO = Path(__file__).resolve().parents[2]
REFERENCE = REPO / "docs/bounded_hash/a100/sources.json"
LIBRARIES = ("libinfinilm_runtime.so", "libinfiniops.so", "libinfiniccl.so", "libinfinirt.so")
NATIVE_EXTENSIONS = {".cc", ".c", ".cpp", ".h", ".hpp", ".cu", ".cuh", ".cmake"}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(items):
    return hashlib.sha256(json.dumps(items, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sources(root, extensions=None):
    items = {p.relative_to(root).as_posix(): sha(p) for p in root.rglob("*")
             if p.is_file() and (extensions is None or p.suffix in extensions)}
    return {"files": len(items), "sha256": fingerprint(items)}


def snapshot(build):
    ref = json.loads(REFERENCE.read_text())
    lm = build / "src/lm"
    trees = {"python/infinilm": sources(REPO / "python/infinilm", {".py"}),
             "csrc": sources(lm / "csrc", NATIVE_EXTENSIONS),
             "pybind11/include": sources(lm / "third_party/pybind11/include")}
    # Check the historical byte stream as well as the published encoding.
    for name, hashes in ref["release_formatting"].items():
        data = (REPO / name).read_bytes()
        if hashlib.sha256(data + b"\n").hexdigest() != hashes["measured"] or sha(REPO / name) != hashes["release"]:
            raise ValueError(f"Archived source correspondence failed: {name}")
    expected = dict(ref["effective_trees"], **{"python/infinilm": ref["release_python_tree"]})
    if trees != expected:
        raise ValueError(f"Runtime source differs from the measured source trees: {trees}")
    if sha(lm / "xmake.lua") != ref["measured_native_profile"]["xmake.lua"]:
        raise ValueError("Effective xmake profile differs")
    ops = build / "src/ops"
    tree = subprocess.check_output(["git", "-C", ops, "write-tree"], text=True).strip()
    if tree != ref["build_generator"]["ordered_generator_tree"]:
        raise ValueError("InfiniOps tree differs from the tested dependency")
    subprocess.run(["git", "-C", ops, "diff", "--quiet"], check=True)
    if sha(REFERENCE.with_name("operator_order.json")) != ref["build_generator"]["order_sha256"]:
        raise ValueError("Recorded operator/provider order changed")
    generated = {name: sources(build / "src" / folder / "generated", NATIVE_EXTENSIONS | {".py"})
                 for name, folder in (("InfiniRT", "rt"), ("InfiniOps", "ops"))}
    if generated != ref["generated_native_sources"]:
        raise ValueError(f"Generated native sources differ from the archived build: {generated}")
    core, = (REPO / "python").glob("_infinilm*.so")
    native = {p.name: sha(p) for p in [core, *(REPO / "python/infinilm/_lib" / n for n in LIBRARIES)]}
    wrappers = {str(p.relative_to(REPO)): sha(p) for p in sorted((REPO / "scripts/a100").glob("*.py"))}
    wrappers["scripts/a100/build.sh"] = sha(REPO / "scripts/a100/build.sh")
    return {"profile": "a100-tp2-greedy-only", "source_trees": trees, "generated_sources": generated, "ops_tree": tree,
            "reference_sha256": sha(REFERENCE), "release_entrypoints": wrappers, "built_native_sha256": native}


def verify(build):
    measured = json.loads((build / "build.lock.json").read_text())
    if measured != snapshot(build):
        raise ValueError("Build inputs, wrappers or native libraries changed. Rebuild this checkout.")
    return measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("record", "verify"))
    parser.add_argument("build", type=Path)
    args = parser.parse_args()
    if args.action == "record":
        data = snapshot(args.build)
        target = args.build / "build.lock.json"
        pending = target.with_suffix(".tmp")
        pending.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        os.replace(pending, target)
    else:
        data = verify(args.build)
    print("Verified source/build", fingerprint(data))


if __name__ == "__main__":
    main()
