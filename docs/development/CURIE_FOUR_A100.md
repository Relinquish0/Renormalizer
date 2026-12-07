# Curie 四卡 A100 执行记录

2026-12-07，按用户要求将四卡实验部署到 Curie。实现分支为
`codex/curie-four-a100`，测量二进制源码版本为 `14e223a`。
这是 A100 单卡 / 四卡配对实验，不能与 weitang-gpu02 的 V100 耗时混合计算加速比。

## 环境与执行

- Slurm 作业：`449276`，分区 `4A100`，QOS `4gpu`，账户 `shuai-present`。
- 节点：`curie-gpu001`，四张 NVIDIA A100-SXM4-80GB，驱动 550.163.01。
- CPU：AMD EPYC 9654；数值进程固定一个 CPU 核心，各模式一致。
- 开发源码：`/curie-home/zengjj/Renormalizer-cpp`。
- 解释器：`/curie-home/zengjj/.conda/envs/renormalizer-cpp/bin/python`。
- 共享 CUDA：`/software/devtools/nvidia/cuda-12.4.1`，编译架构 80。
- 结果根目录：`/curie-home/zengjj/renormalizer-cpp-audit/amttn-set-sharded-a100-20261207`。

生产 checkout `/curie-home/zengjj/Renormalizer` 及生产 conda 环境不修改。
所有数值测试先用指定开发解释器运行 `verify_environment.py`。
构建、回归与正式测量都在 GPU allocation 内执行；依赖只安装到开发环境。

可复现入口为 `scripts/amttn_multiset/curie_sharded_env.sh` 和
`scripts/amttn_multiset/curie_sharded_all.sh`。提交参数：

```bash
sbatch --partition=4A100 --qos=4gpu --account=shuai-present \
  --nodes=1 --ntasks=1 --gpus-per-node=4 --cpus-per-task=8 --mem=256G \
  --time=3-00:00:00 --job-name=amttn-four-a100-host \
  --output="$ROOT/all-host-transport.log" "$ROOT/curie_sharded_all.sh"
```

这里的 `$ROOT` 为上述结果根目录。脚本与冻结初态均复制到该目录；编译产物、
环境和原始数值结果不进入 Git。

## 跨卡数据完整性

节点拓扑显示 NODE / SYS 链路，没有显示 NVLink。虽然 CUDA 对所有卡对报告
peer-access capability，直接启用 peer access 后，独立非连续张量拷贝探针在
0→2、2→0、1→3、3→1 上出现错误。该现象也使原四卡 sweep 回归失败；
未启用 peer access 时，同一探针复制正确。尚未确定硬件 / 驱动层根因。

当前 Curie 环境显式设置 `RENO_GPU_PEER_COPY=host`：跨卡张量先打包并同步
拷到可复用的主存缓冲，再同步拷到目标卡；不启用 peer access。此选项只改变传输，
保留 SVD、动态 Lanczos、全局收敛判据和 TDVP 程序。默认路径以及 V100 运行未修改。
JSON 记录 `peer_transport=host`；`peer_bytes` 是逻辑跨卡字节数，主存中转同时
计入 D2H / H2D，不表示 NVLink 流量。性能结论必须说明这一传输方式。

## 已完成核验

作业 449276 的回归为 **103 passed**，包含已有单卡 CPU/GPU 核心、动态 Krylov、
完整 Multiset TTNS sweep、四卡全局求解与失败恢复测试。

N=4、D=2、χ=4、三个物理步的小模型配对通过：

- 单卡相对独立 dense expm 的末态误差：`3.0008635078787965e-14`。
- 四卡相对独立 dense expm 的末态误差：`2.917093758274179e-14`。
- 四卡相对单卡的最大占据数差：`3.2307490016592055e-14`。
- 四卡最大范数漂移：`1.965094753586527e-14`。
- 完整末态重叠核验通过；重叠差分距离有浮点舍入底限。

记录：`results/449276/smoke/comparison.json`。这些小模型数据不代表大模型加速比。

## 正式 χ=80 / 128 测量

使用与 V100 相同的冻结初态：25 个电子 set、每声子 128 维、g=4、J=-1、
dt=0.05，100 个物理步到 tω₀=5，共 109 次 sweep。25 个 set 按 7/6/6/6 分片。
精度 complex128，固定 bond、原 thin gesvd('O','S')、Python 原动态 allclose 收敛判据。

执行顺序为四卡 χ80、四卡 χ128、单卡 χ80、单卡 χ128，均在同一四卡分配内。
四卡优先设备显存，只有 OOM 才保留失败记录并重试 managed；单卡使用 managed。
数值失败不会通过切换分配器或放宽判据处理。

逐步保存占据数 / RMSD、Krylov 维数、传输量、耗时和每 0.5 秒的 NVML 显存采样。
端到端计时包含初始子步、演化、每步观测、GC 和输出；构模和末态导出另计。
全轨迹及末态波函数验证通过后，才生成正式性能对比。

原始输出：`results/449276/chi80/` 和 `results/449276/chi128/`。
预定汇总：`final/a100-one-vs-four-100-steps.{json,csv,md,png,pdf}`。
提交和启动成功不代表已完成 100 步；应读取各 JSON 的 `status` 和 `sweeps`。

weitang-gpu02 的单卡三方作业 `523918` 保持运行，不修改源码、环境或测量。
确认 Curie 正式四卡演化已启动后，将原处于依赖等待的 V100 四卡作业 `524191`、
`524192` 及报告作业 `524193` 设为 `JobHeldUser`，避免它们之后重复占用 V100。
这些待运行作业没有取消；V100 单卡三方作业 `523918` 仍为 RUNNING。
