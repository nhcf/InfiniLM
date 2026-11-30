#!/usr/bin/env bash
# Build the opt-in A100 profile from verified source in a disposable build directory.
set -euo pipefail
if [[ ${1:-} != --greedy-only || $# != 1 ]]; then
    echo 'Usage: A100_BUILD=/absolute/build/directory bash scripts/a100/build.sh --greedy-only' >&2
    exit 2
fi
repo=$(cd "$(dirname "$0")/../.." && pwd -P)
build=$(realpath -m "${A100_BUILD:?Set A100_BUILD to a dedicated build directory}")
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export INFINI_ROOT="$build/prefix" XMAKE_ROOT=y XMAKE_SKIP_UPDATE=y
export XMAKE_GLOBALDIR="$build/xmake-cache"
export INFINILM_CXX11_ABI=1
py=$(command -v python)
export INFINILM_PYTHON_INCLUDE
INFINILM_PYTHON_INCLUDE=$("$py" -c 'import sysconfig; print(sysconfig.get_path("include"))')
torch_lib=$("$py" -c 'import pathlib, torch; assert torch.__version__.split("+")[0] == "2.8.0" and torch.version.cuda == "12.6" and torch._C._GLIBCXX_USE_CXX11_ABI; print(pathlib.Path(torch.__file__).parent/"lib")')
nccl=$("$py" -c 'from importlib.util import find_spec; print(next(iter(find_spec("nvidia.nccl").submodule_search_locations)))')
export TORCH_LIB="$torch_lib" PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$INFINI_ROOT/lib:$torch_lib:$nccl/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
jobs=${JOBS:-12}
patches="$repo/docs/bounded_hash"
cache=${A100_ARCHIVES:-$build/archives}
mkdir -p "$build" "$cache" "$build/src"
cd "$build"
# Keep submodule pins and source modifications separate from the caller's checkout.
sub=third_party/InfiniCore/submodules
archive_tree() {
    local path=$1 commit=$2 name=$3
    test "$(git -C "$repo/$path" rev-parse HEAD)" = "$commit"
    mkdir -p "$build/src/$name"
    git -C "$repo/$path" archive "$commit" | tar -x -C "$build/src/$name"
}
archive_tree third_party/InfiniCore a87cefa2e96b3a1112b329685c852d9ee46e5c84 core
archive_tree "$sub/InfiniRT" cd1d48258f0a6b8d9f66111d5d6cb1664205e78d rt
archive_tree "$sub/InfiniCCL" 51cc9db31d58aac21643d72f0f77cf5c9ecfaee5 ccl
archive_tree third_party/json 5ed07097faa6c50199c4a3b66e5ed37d4fbfccc2 json
archive_tree third_party/spdlog 88a0e07ad5bb3e2651cd5613530b3f06a15fc400 spdlog
ops="$build/src/ops"
pin=a4b11fb3730d0d39a93072abfe17925671b9d402
test "$(git -C "$repo/$sub/InfiniOps" rev-parse HEAD)" = "$pin"
if [[ ! -d $ops/.git ]]; then
    git clone -q --no-hardlinks "$repo/$sub/InfiniOps" "$ops"
    git -C "$ops" checkout -q --detach "$pin"
fi
test "$(git -C "$ops" rev-parse HEAD)" = "$pin"
if [[ $(git -C "$ops" write-tree) == "$(git -C "$ops" rev-parse 'HEAD^{tree}')" ]]; then
    for patch in "$patches"/metax/patches/000*.patch; do
        git -C "$ops" apply --check --index --whitespace=error-all "$patch"
        git -C "$ops" apply --index --whitespace=error-all "$patch"
    done
fi
if [[ $(git -C "$ops" write-tree) == f1617e0850ef0319702def4807bf17a23ebf3def ]]; then
    git -C "$ops" apply --check --index "$patches/a100/patches/cuda_wrapper_order.patch"
    git -C "$ops" apply --index "$patches/a100/patches/cuda_wrapper_order.patch"
fi
test "$(git -C "$ops" write-tree)" = e24c11b607e2808bec866cbeb672f8d99513d193
export INFINILM_A100_WRAPPER_ORDER="$patches/a100/operator_order.json"
git -C "$ops" diff --quiet

fetch() {
    local name=$1 project=$2 ref=$3 digest=$4 file="$cache/$1.tar.gz"
    if [[ ! -f $file ]]; then
        curl --fail --location --retry 3 "https://codeload.github.com/$project/tar.gz/$ref" -o "$file.partial"
        mv "$file.partial" "$file"
    fi
    printf '%s  %s\n' "$digest" "$file" | sha256sum --check --status
    mkdir -p "$build/src/$name"
    tar -xzf "$file" --strip-components=1 -C "$build/src/$name"
}
fetch flash-attention-060c9188 Dao-AILab/flash-attention 060c9188beec3a8b62b33a3bfa6d5d2d44975fab 64391cfec73fc5a25932b2c0c2fb3b4d9f97af001164e5220af21049fc17e04e
fetch flash-cutlass-dc481792 NVIDIA/cutlass dc4817921edda44a549197ff3a9dcf5df0636e7b f2a3a9df5e6f010c8b02716aa2644a6f071827fafa606fac5f5241cab6a1ab56
fetch infiniops-cutlass-087c84df NVIDIA/cutlass 087c84df83d254b5fb295a7a408f1a1d554085cf 99340f7a8c87f5295b91aecf8295df6693ad954807672c3869a7fb3d0084f709
fetch vllm-marlin-ffc4f08c vllm-project/vllm ffc4f08c8ee130d4ea6347c1bf31ffd4f8af28ab d8f3d663347dff35ea8123d3eb570f67d2dd6c4258ee8b8a8ec2996c42ada678
fetch pybind11-v3.0.4 pybind/pybind11 refs/tags/v3.0.4 74b6a2c2b4573a400cafb6ecbf60c98df300cd3d0041296b913d02b2cbbb2676

configure_build() {
    local component=$1
    shift
    cmake -S "$build/src/$component" -B "$build/cmake/$component" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT" \
        -DAUTO_DETECT_DEVICES=OFF -DWITH_NVIDIA=ON "$@"
    cmake --build "$build/cmake/$component" --parallel "$jobs"
    cmake --install "$build/cmake/$component"
}
cuda=(-DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_ARCHITECTURES=80)
configure_build rt "${cuda[@]}" -DWITH_CPU=ON
configure_build ccl "${cuda[@]}" -DAUTO_DETECT_BACKENDS=OFF -DWITH_NCCL=ON -DCUDAToolkit_ROOT="$CUDA_HOME" \
    -DNCCL_INC="$nccl/include" -DNCCL_LIB="$nccl/lib/libnccl.so.2"
configure_build ops "${cuda[@]}" -DAUTO_DETECT_BACKENDS=OFF -DWITH_CPU=ON -DWITH_TORCH=ON \
    -DPython_EXECUTABLE="$py" -DINFINI_RT_ROOT="$INFINI_ROOT" \
    -DBUILD_NVIDIA_FLASH_INFERENCE=ON -DBUILD_NVIDIA_W4_MARLIN=ON \
    -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON="$build/src/json" \
    -DFETCHCONTENT_SOURCE_DIR_CUTLASS="$build/src/infiniops-cutlass-087c84df" \
    -DFETCHCONTENT_SOURCE_DIR_FLASH_ATTENTION="$build/src/flash-attention-060c9188" \
    -DFETCHCONTENT_SOURCE_DIR_FLASH_ATTENTION_CUTLASS="$build/src/flash-cutlass-dc481792" \
    -DFETCHCONTENT_SOURCE_DIR_VLLM_MARLIN="$build/src/vllm-marlin-ffc4f08c"

lm="$build/src/lm"
mkdir -p "$lm/third_party"
git -C "$repo" archive HEAD csrc xmake.lua test/native | tar -x -C "$lm"
for dep in spdlog json; do ln -sfn "$build/src/$dep" "$lm/third_party/$dep"; done
ln -sfn "$build/src/pybind11-v3.0.4" "$lm/third_party/pybind11"
cd "$lm"
for patch in cuda_greedy_only cuda_xmake; do
    patch --batch --fuzz=0 -p1 < "$patches/a100/patches/$patch.patch"
done
printf '%s  %s\n' a408dd3ff3e79f1f97014de8b4bd5cf08616bcd643c5cd2fe1fbac868baf1cf5 csrc/engine/request_sampling.cpp \
    b53248a1adca060a94ffe1237d82e8d529d9fe21fa9d969af1a9b91387698a42 xmake.lua \
    8171c8ee463f7f5bdb8655ef6eb6aa8e8c34d18b74bb5e07d3e259149dc526ad third_party/pybind11/include/pybind11/pybind11.h | sha256sum --check
xmake f -y -m release --cxx11-abi=1
xmake build -j "$jobs" _infinilm
xmake install infinilm_runtime
xmake install _infinilm
mkdir -p "$repo/python/infinilm/_lib"
cp python/_infinilm*.so "$repo/python/"
cp python/infinilm/_lib/libinfinilm_runtime.so "$INFINI_ROOT"/lib/{libinfinirt,libinfiniops,libinfiniccl}.so "$repo/python/infinilm/_lib/"
"$py" "$repo/scripts/a100/source_identity.py" record "$build"
