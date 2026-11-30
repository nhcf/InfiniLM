# 在 NVIDIA A100 上运行 Qwen3-32B 的 TP2 有界哈希服务

本配置在单机八张 A100-SXM4-80GB 上运行四个独立的双卡副本，每个副本都执行 prefill 和 decode。B 使用 `bounded_hash_v3`，D 使用容量安全轮询。两者使用同一 InfiniLM 构建、BF16 权重和 KV、`prefix_lru`、FlashAttention 和完整请求预留。A100 构建显式启用贪婪采样。实验在三条并发 prefill 后遇到 CUDA 图卡住，正式启动参数采用 eager 执行。

## 构建

需要 Linux x86-64、CPython 3.12 及开发头文件、GCC/G++ 11、CMake 3.31、Make、xmake、git、curl、patch 和 CUDA 12.6 开发工具链。测试环境采用支持 SM80 的 NVIDIA 驱动 570.172.08 和 PyTorch 2.8.0+cu126（C++11 ABI 1）。预先准备完整的 BF16 Qwen3-32B Hugging Face 模型目录，含 17 个 safetensors 分片、索引、配置和 tokenizer。构建目录应有充足空间容纳两套 CUTLASS、原生 FlashAttention 和编译中间文件。

在 Bash 中从干净工作区运行以下命令。将 `MODEL_DIR` 和 `CUDA_HOME` 设为本机路径。源码子模块按 gitlink 检出，InfiniOps 在独立构建目录应用三份实测依赖补丁并核对 Git tree，随后按原构建的 567 个算子及其实现顺序生成包装层，核验生成源码的摘要。构建脚本会核验外部源码包 SHA256。已有同名源码包可用 `A100_ARCHIVES` 指定缓存目录。

```bash
git clone --branch bound-hash-a100 --single-branch https://github.com/nhcf/InfiniLM.git
cd InfiniLM
git submodule update --init --recursive

python3.12 -m venv ../a100-venv
source ../a100-venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install transformers==4.56.1 tokenizers==0.22.0 safetensors==0.6.2 \
    numpy==2.3.3 scipy==1.16.2 janus==2.0.0 fastapi==0.116.2 uvicorn==0.35.0 \
    httpx==0.28.1 jsonschema==4.25.1 jinja2==3.1.6 xxhash==3.5.0 \
    Pillow==11.3.0 tqdm==4.67.1 PyYAML==6.0.2

export MODEL_DIR=/path/to/Qwen3-32B
export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
export A100_BUILD="$(realpath -m ../a100-build)"
export A100_STATE="$(realpath -m ../a100-deployment)"
export A100_DEVICES=0,1,2,3,4,5,6,7
export A100_PORT=7788
JOBS=12 bash scripts/a100/build.sh --greedy-only
python scripts/a100/source_identity.py verify "$A100_BUILD"
```

`--greedy-only` 给私有构建副本中的采样器应用实验补丁，保留原生 Argmax，对其余采样抛出异常。普通项目构建继续使用仓库的通用采样器。该脚本把新编译的扩展和四个 DSO 安装到**这个 clone** 的 `python/` 下。运行器显式从该目录导入，并用运行进程映射核验库来源。原生代码、子模块、补丁、SDK 源码包以及实验和发布入口的对应关系见[源码对应表](PROVENANCE.md)。

## 校准、启动和发请求

在上面设置变量的 shell 中执行。按分配顺序填写八个设备编号，相邻两个组成一个副本。`A100_PORT` 是网关端口，随后四个端口用于后端，从基址加 5 开始每个副本分配 16 个端口。选择操作系统临时端口范围之外的空闲回环地址端口段。

```bash
USE_TORCH=0 python scripts/a100/workload.py --model "$MODEL_DIR" --out "$A100_STATE/workload"
python scripts/a100/deployment.py smoke
python scripts/a100/deployment.py calibrate
python scripts/a100/deployment.py serve --policy bounded_hash_v3
```

冒烟在首对卡加载一个全新 TP2 副本，根据 safetensors 头部核验每个 rank 的权重形状和 BF16 KV 页，从冷、暖请求核对真实输入及生成 ID 数量，并检查两张卡上的 K 页均发生变化。首个诊断进程生成本机 `build_identity.json`，后续后端持续校验。独立校准另起相同设置的单副本，覆盖 16 个 prefill 测点和 batch 1/2/3 的 decode，记录两卡同步的 forward 墙钟、拟合与原始观测。校准池退出后发布 `cost.frozen.json`。换模型、构建、设备配置或校准身份时使用新的 `A100_STATE` 重新冒烟和校准。

服务命令在前台管理四个副本和网关。每个副本各用一个独立文档预热。看到 ready 后，在仓库根目录的第二个 shell 中激活相同环境并设置上述 `MODEL_DIR`、`A100_BUILD`、`A100_STATE`、`A100_DEVICES` 和 `A100_PORT`，发送一条完整的 8192/32 请求。

```bash
python scripts/a100/deployment.py request
```

回执列出真实生成 ID、选中的副本和合同 RPC 次数。按 Ctrl-C 停止前台服务，随后在第一个 shell 启动 D。每次启动都会重新建池并预热。

```bash
python scripts/a100/deployment.py serve --policy round_robin
```

B 并行查询四个副本的真实 token/缓存合同，只向选中的副本发送一次生成。D 在有容量的副本中轮询，只查询选中副本一次。每副本最大在途 3，单请求预留 8448 个 KV 位置。轮询配置读取校准文件中的兼容性字段。运行状态和逐副本日志写入 `A100_STATE/run-*`，其中包含本机标识，请保存在部署端。[B 配置](bounded_hash_v3.json) · [D 配置](round_robin.json) · [A100 原实验结果](REPORT.md)
