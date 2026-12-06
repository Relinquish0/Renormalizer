# 完整 Multiset TTNS sweep：按电子 set 分片

实现分支 `codex/multiset-four-gpu`，从 `codex/multiset-amttn-gpu` 的 `3e4be36` 派生。
现有单卡测试、环境、源码与二进制保持不动。多卡使用独立 checkout / venv / 结果目录。

## 设备所有权和执行

```python
from renormalizer._core.ms_ttns import NativeMsTtns
native = NativeMsTtns.from_python(state, operator, devices=[0, 1, 2, 3])
native.step(0.05)
population = native.populations()
snapshot = native.to_python()
```

`devices` 为互异 GPU 列表时自动连续分片；25 个 set 分为 7 / 6 / 6 / 6。
也可提供长度等于 nset 的逐 set 放置列表。省略该参数保留原单卡路径。
CUDA 编号只对应 Slurm 已分配的设备。

- 每个 set 的所有树节点、SVD 工作区及系数保存在所属 GPU；按目标电子 set α 放置
  Hamiltonian 块 Hαβ、交叉环境和相应派生寄存器。
- 编译器记录寄存器所有权；跨卡环境输入按寄存器 generation 缓存，写回 / 生命周期结束时失效。
  不按形状缓存数值。每个局部 Hamiltonian 只绑定它的活跃输入。
- 每次耦合 matvec 只交换目标分片实际需要的源 set 系数；同一源 / 目的卡组合只复制一次。
  Holstein 最近邻模型连续分片只跨越三个分界，共六条有向耦合边。
- 各卡在独立 stream / handle 上并发收缩和分解。SVD 沿用 gesvd('O','S')，
  固定 rank、complex128 和原前向 / 逆序反向 TDVP 程序顺序均保留。
- CUDA 可直接访问的邻卡启用 peer access；不能直连的设备由 CUDA peer-copy API 处理。
  `peer_capability` 是能力矩阵，逻辑 peer 字节不等同于 NVLink 物理流量。

## 一个全局 Lanczos 求解

每张 GPU 持有同一个 Krylov 向量的一部分，绝不是独立演化各个 set。
全局 α、β、范数由各卡贡献确定，投影三对角矩阵及指数权重只计算一次。
收敛判断为各卡 elementwise allclose 的逻辑 AND，使用同一 rtol=1e-8、atol=1e-10。
breakdown 使用 `100*n_global*float64_eps`；维数上界是全局局部向量空间维数，
不以一张卡的分片长度或 24 限制迭代。
临时基底按卡缓存并动态增长，后续空间复用保持返回结果 / 快照独立。
失败时恢复全部 set，清理派生环境 / 远端缓存，回退 trace 和 step 计数。

首版是单进程 CUDA 多设备，使用 host 标量归约和同步边界传输。
没有宣称 NCCL / MPI、跨节点分布式或通信计算完全重叠。
CUDA peer-copy / peer access 的行为参考
[NVIDIA Programming Guide](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-c-programming-guide/index.html)。

当前范围沿用完整单卡版本：固定 bond、零物理 / 虚 QN、兼容的逐 set 布局、实时间步、常量算子。
普通 MsTTNS.evolve 及原 Python 回退仍在；不支持的模型继续使用原入口。

## 核验记录

- 独立构建 524182：54 项已有单卡 CPU/GPU 回归通过。
- 四卡 524183：48 项通过，包括完整四 set sweep 对单卡 / 独立 dense expm、
  全局空间超过 24 维、跨卡所有权、快照和旧双设备路径。
- 中途失败回滚与修复后重试 524184：1 项通过。
- 活跃局部输入压紧后的最终构建 524187：54 项通过。
- 最终四卡回归与原生收敛 Holstein 小模型配对 524188：49 项回归及完整轨迹 / 全态核验通过。
  这些小模型结果只证明实现正确性，不代表 χ=80/128 的性能。
- 四卡 managed 分配配对小模型 524190 也通过，确认该分配选项保留全局控制流和数值一致性。
  驻留四卡小模型相对独立 dense expm 的末态误差约 3.45e-14，
  相对单卡的最大占据数差约 2.32e-14；全态距离采用重叠差分，有舍入底限。

## χ=80/128 正式测量

与正在运行的单卡测试使用同一组逐张量冻结初态：N=25、每声子 128 维、g=4、
跃迁系数 -1、dt=0.05、100 个物理步，总计 109 次完整 sweep 到 tω0=5。
每个 χ 在一个四卡 Slurm 分配内先用 GPU0 做单卡控制，再用同四卡执行分片。
两种模式均固定一个 CPU 核心，SVD / Krylov / TDVP 设置相同。
单卡需要 managed memory；四卡优先设备显存。如果设备分配报 OOM，保留失败记录后，
以相同数学过程测试四卡 managed。数值错误不通过切换分配器重试掩盖。

NVML 每 0.5 s 采样各卡实际 framebuffer 使用量，分别报告最大单卡采样峰值和
近同时采样的聚合峰值；它们不是 managed 虚拟分配量，也不能把各卡不同时刻峰值误作聚合峰值。
另记录各 Context 的逻辑活跃分配峰值、host RSS 及跨卡逻辑传输量。
端到端包含启动子步、演化、每步占据数 / RMSD、GC 和输出；构模与末态导出核验另计。

全部 101 帧占据数 / RMSD、范数和整个末态波函数需与单卡对照通过，才生成性能图。
当前单卡三方作业 523934 / 523918 不取消、不暂停、不修改；正式大模型计时排在它们之后，
避免本任务的 PCIe / 主存分页负载影响原测量。小模型检查独立使用空闲 GPU。

独立目录：`/home/225010024/renormalizer-cpp-audit/amttn-set-sharded-20261206`。
解释器为该目录的 `venv/bin/python`，所有数值任务先运行 verify_environment.py。
原始张量、二进制、环境和研究图表均保留在忽略目录 / 服务器，不提交 Git。

2026-12-06 提交记录：正式配对 χ=80 为 524191，依赖现有单卡 χ=128 三方作业 523918 结束；
χ=128 配对为 524192，随后执行。每组均在同一四卡分配内先做单卡控制，再做四卡测量。
524193 仅在两组全部完成、轨迹及全态核验通过后生成 CSV / JSON / Markdown / PNG / PDF。
这些为排队记录，不是已完成的 χ=80/128 多卡性能结论。
