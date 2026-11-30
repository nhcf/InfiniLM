# 发布 checkout 验证记录

发布验证在原实验的 A100 服务器上执行。下列结果来自按本分支源码编译和启动的新进程。三轮吞吐和尾延迟来自[原 A100 实验报告](REPORT.md)。

| 检查 | 发布验证实测结果 |
|---|---|
| 依赖与源码 | 核对了七个递归子模块的 gitlink 及对应上游 GitHub 提交。三份 InfiniOps 依赖补丁恢复实测 tree，按记录的顺序重新生成的 3,413 个 InfiniOps 和 30 个 InfiniRT 源文件与原运行逐文件摘要一致。编译输入的 325 个 InfiniLM 原生源文件、54 个 pybind11 头文件和 89 个项目 Python 文件也通过[来源校验](PROVENANCE.md)。 |
| 正式入口与输入 | 对照三轮 B/D 共六个成功单元的 24 条后端启动命令、设备配对和网关策略参数。正式、诊断和独立校准三份公开合成清单的 SHA256 均与冻结清单完全相同。 |
| 构建和加载 | 按 `--greedy-only` 构建 CUDA 12.6 / SM80 扩展和四个项目 DSO，并由 `source_identity.py verify` 核验。取实际推理进程的内存映射核验这五个项目文件、NCCL 和 CUDA runtime。项目模块和项目 DSO 均从验证 checkout 或其专用构建目录加载。 |
| 路由和容量 | 19 个现有服务测试通过，覆盖 V3 条件等待、轮询、prefix_lru、整请求预留、取消、异常及释放。原生并行拓扑测试通过 540 个映射和 18,576 个区间检查。 |
| 贪婪开关 | 在新链接的原生采样入口输入 logits `[2,4,-1]`，Argmax 返回 ID 1。使用非贪婪参数的同一入口抛出该构建预期的异常。 |
| TP2 冷、暖请求 | 在一个全新双卡副本中，两条请求都逐一匹配全部 8,192 个输入 ID，并返回 32 个生成 ID。初始缓存命中依次为 0 和 7,936。第一次 prefill 前后，两个 rank 的 K 页摘要均改变。每个 rank 的 BF16 KV 为 4,294,967,296 字节。 |
| 独立成本校准 | 单独启动一个 TP2 副本。55 条校准请求产生 1,120 条双卡同步 forward 观测，覆盖 16 个 prefill 测点及 batch 1/2/3 的 decode。用本次部署身份重建并验证了成本文件。 |
| 四副本网关 B | 四个 TP2 后端均健康。网关对同一请求取得四份真实合同，选中一个副本执行一次生成。实际输入 8,192、输出 32，选中副本峰值预留 8,448。完成后四个副本在途和预留全为 0。 |
| 四副本网关 D | 重新启动四个健康 TP2 后端并使用同一成本兼容身份。轮询对选中的副本查询一份合同并执行一次生成，实际输入 8,192、输出 32。峰值预留 8,448，完成后四个副本的在途和预留全为 0。 |

另一个干净 clone 从空构建目录完整编译，在另一对 A100 上重新完成相同冷暖、ID、双 rank 和 KV 检查。两次构建各自生成并验证本地构建身份。依赖 Git 对象和按摘要核验的外部源码包来自这台服务器的源码缓存。测试结束后八张卡均为 0 MiB，本次验证端口均已释放。

在仓库根目录运行以下命令可复核服务单测和原生拓扑。GPU 验证使用[部署说明](README.md)中的 `smoke`、`calibrate`、`serve` 和 `request` 入口。

```bash
python -m pip install pytest
PYTHONPATH="$PWD/python" python -m pytest -q \
    test/service/test_bounded_hash_router.py \
    test/service/test_round_robin_router.py \
    test/service/test_bounded_hash_prefix_lru.py
g++ -std=c++17 -O2 -Icsrc/engine test/native/parallel_topology_test.cpp \
    csrc/engine/distributed/dist_config.cpp -o "$A100_BUILD/test_parallel_topology"
"$A100_BUILD/test_parallel_topology"
```
