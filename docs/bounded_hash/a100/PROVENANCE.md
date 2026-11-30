# 从 A100 实测源码到本分支

发布基线是公开的 W64 提交 `4e48f09274b32ed8c47cbbdc51cf616f2a660385`，其父提交 `82b5687a513778eaec4f3f23664bf4a2189847af` 是 B/D 的 Python 集成起点。公开基线已含轮询和依赖恢复补丁，其历史说明覆盖 TP1。本分支按 A100 的最终 12 个单元恢复 TP2 实现。A 的原生对照提交为 `0cb74fe2fefd7cec2e2c59f8539a9e8130db23a1`。PR 616 head `581eeaab4db5e60954bf61382f3576a937753f4d` 提供了上游功能来源。

| 实测来源 | 公开文件或基线 | 校验及迁移 |
|---|---|---|
| B/D 最终 checkout 的 Python 包、实际推理与网关入口 | `python/infinilm/` | 88 个 Python 文件逐字节相同，另一个文件 tp2_layout.py 仅去掉末尾空行。构建校验同时核对发布摘要与补回该换行后的原始摘要。TP2 后端合同、源码/运行库身份、`tp2_layout.py`、网关断开连接处理和轮询健康状态按最终运行文件恢复。原生推理入口、V3、PhaseModel、prefix_lru、调度和处理器均在内。 |
| C++、原生采样器与构建描述 | `csrc/`、`xmake.lua`、`docs/bounded_hash/a100/patches/` | 私有构建副本应用 `cuda_greedy_only.patch` 与 `cuda_xmake.patch`。有效的 325 个 C/C++ 文件、xmake 描述及 pybind11 3.0.4 的 54 个头文件均按实际内容核对。发布补丁规范化了空白上下文行。源码效果摘要和原补丁摘要均保留。 |
| InfiniCore、InfiniRT、InfiniCCL、json、spdlog | 基线的 gitlinks 与递归子模块 | InfiniCore `a87cefa2`、InfiniRT `cd1d4825`、InfiniCCL `51cc9db3`、json `5ed07097`、spdlog `88a0e07a`。使用源代码和构建时生成的包装层。完整提交及上游 URL 见 [依赖清单](../metax/sources.json)。 |
| 历史 InfiniOps 集成和本地修订 | 公开 pin `a4b11fb3730d0d39a93072abfe17925671b9d402` 和 [三份有序依赖补丁](../metax/patches/) | 保留 rubik 等原作者与 Apache-2.0 许可。应用后的 tree 必须为 `f1617e0850ef0319702def4807bf17a23ebf3def`，对应实测本地提交 `423ba98eb779545b6d2086bf0c3cfc8f85654b41`。NVIDIA 构建启用 CPU、Torch、原生 FlashAttention 和编译期 Marlin 依赖，模型执行 BF16。 |
| FlashAttention、两套 CUTLASS、Marlin、pybind11 | `scripts/a100/build.sh` 中的上游下载地址、提交、版本和 SHA256 | FlashAttention `060c9188`、其 CUTLASS `dc481792`、Ops CUTLASS `087c84df`、vLLM Marlin `ffc4f08c`。按 SM80 编译。pybind11 v3.0.4 头文件来自公开源码包。 |
| 最终正式 B/D 后端启动命令、`tools/production_entry.py` 及端口冲突修复 | `scripts/a100/production_entry.py` 与 `deployment.py` | 保留模型加载前预占监听 socket，并把这个 socket 交给 uvicorn。保留首次预热前后的双 rank 观测，预热后撤销钩子。模型路径改读同一条命令的 `--model`。端口段、设备列表和证据目录由调用者设置。 |
| 实际 B/D 网关命令和合同记录器 | `scripts/a100/gateway_entry.py`、两份策略 JSON | 记录器与原脚本逐字节一致。配置来自成功单元，仅替换部署路径和本机端口。保留全量并行合同、选中后单次生成、准入释放和 D 单合同开关。 |
| 双卡同步校准和身份准备 | `calibration_server.py`、`calibration_entry.py`、`calibrate.py`、`prepare_manifest.py`、`source_identity.py`（均在 `scripts/a100/`） | 保留独立校准的请求队列、并发组、特征、NNLS、解码网格、测量边界和运行时验证器。发布工具将诊断、进程托管、模型路径和原始源码锁映射到新 checkout，绑定新建库的哈希、实际导入路径与本机合同身份。 |
| 原始 W64 生成器和 A100 冻结请求 | `scripts/a100/workload.py` | 从公开生成算法恢复原始合成文本、种子、到达顺序和序列化。正式、冒烟、校准三份清单可在本地重建，程序逐一核对历史 SHA256。 |
| 三轮最终单元、逐请求审计、B/D 进程映射 | `metrics.csv`、`paired.csv`、`audit-summary.json`、`sources.json` | 两份 CSV 直接来自正式审计。B/D 的五个项目原生库哈希分别与真实进程映射相符。部署、预热、独立校准与测量窗口分别记录。早期端口冲突记录只用于恢复启动修复。 |

机器可读的[来源摘要](sources.json)给出历史锁、原始和发布补丁、进程加载文件、模型头部及代表性入口的 SHA256。目录摘要将相对文件名映射到各自的 SHA256，再对按键排序、无额外空白的 UTF-8 JSON 计算 SHA256。新部署的二进制、运行库、模型数据头和源码均验证后再绑定成本文件。私有标识只出现在部署端本地生成的清单中。

InfiniOps 的包装层生成器按文件系统枚举算子。同一依赖提交在不同文件系统上产生了不同的分片和 GEMM 头文件顺序。构建时额外使用 [生成顺序补丁](patches/cuda_wrapper_order.patch) 和 [567 个算子及其提供者顺序](operator_order.json)。生成器先校验算子集合及每个算子的提供者和出现次数，再按原顺序生成。构建身份核对 InfiniRT 和 InfiniOps 全部冻结的生成源文件。
