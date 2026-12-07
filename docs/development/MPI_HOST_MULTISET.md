# MPI 主存存储的可选 Multiset TTNS 核心

分支 `codex/mpi-host-multiset`，基于 `codex/curie-four-a100`。
旧 `NativeMsTtns` 单进程设备驻留路径及 `MsTTNS.evolve` Python 入口保留。
新路径必须由 MPI 启动；它不会在普通 Python 进程内隐式启动另外三个进程。

## 构建与调用

在现有 CUDA engine 构建上增加 `-DRENO_BUILD_MPI_ENGINE=ON`，并提供
`MPI_CXX_COMPILER`。该选项默认关闭，普通构建不要求安装或链接 MPI。

```python
from renormalizer._core.mpi_ttns import NativeMpiMsTtns

# 在 mpirun -np 4 启动的每个进程上执行；本地 GPU 由启动器分别映射。
native = NativeMpiMsTtns.from_python(state, operator, device=0)
native.step(0.05)
population = native.populations()  # 每个 rank 得到相同的全局占据数
snapshot = native.to_python()     # 集体调用，仅 rank 0 返回全态独立副本
local_arrays = native.owned_arrays()  # 不通信的所属 set 主存副本
```

每个 rank 必须以相同顺序从 MPI 初始化线程调用集体方法。默认启动器将 Slurm
分配的 GPU 列表按本地 rank 映射到不同物理设备，再令各进程使用本地 device 0。
诊断日志记录 PCI bus ID，不能仅凭四个进程都显示 device 0 判断设备是否重复。

当前范围与既有固定 SVD 核心一致：零 QN、固定 bond、常量算子、实时间步、
单站点 TDVP-PS。尚不支持的模型使用保留的 Python 实现。

## 所有权与生命周期

- 电子 set 连续分给 MPI ranks；25 个 set 在四个 rank 上为 7/6/6/6。
  只导入所属状态和按目标 α 分配的算子张量。`model.build_reno(..., owned_sets=...)`
  可只为所属 set 加载数值，其他 set 仅提供编译用的形状和 QN 元数据。
- 所有长期状态、环境寄存器和回滚保留均使用 CPU Context。形状变换尽可能为
  主存视图。独立所属行的更新并发执行；有远端依赖时才进入共同通信边界。
- 当前局部指令的输入送 GPU，结果写回主存。SVD 使用现有 thin gesvd('O','S')
  和原 sweep 顺序；默认一个 SVD lane，避免多 lane 工作区增加显存。
- 局部 Hamiltonian 只上传当前所需环境/算子，Krylov 系数仅按所属行保留。
  每次 matvec 只通过主存 MPI 消息交换所需 β 边界行，不传 CUDA 指针。
- 一个局部求解结束后，Krylov 基底与局部算子释放引用，不跨树节点/时间步保留
  最大基底。GPU 空闲缓存默认 256 MiB；它不是总显存上限。SVD scratch 可复用。
- 导出和观测独立于演化状态；计时区间、峰值区间和导出阶段分开记录。

导入时广播一份 root 编译的指令元数据，并验证各 rank 的布局/指令一致。
仍复制全局编译元数据；主存状态/环境按 set 分片。大规模模型的编译元数据成本
需要单独测量，不能把“状态分片”理解为全部 Python/C++ 元数据均按 rank 缩减。

## 数值规则与错误处理

每个 rank 仅计算自己拥有的向量部分；范数、α、β、breakdown 维数和收敛是全局的。
没有每 rank 独立终止，也没有 24/50 维硬停止。保留 `100*n_global*eps`，以及
m=5/7 开始、之后每两维比较的 `allclose(rtol=1e-8, atol=1e-10)` 判据。
投影指数权重由 rank 0 计算后广播；所有 rank 用同一组权重。

普通局部错误在共同通信/求解边界传播。独立行更新出现错误后记录待处理错误，
继续到共同边界，不让其他 rank 留在未匹配的接收中。失败恢复所属主存态、trace
及步数；参数不同、无效布局和部分 rank 的导入失败也进行集体检查。

这保留当前共同 SVD 基准的数学过程，不等于原生产 Python 的 QR 程序未经适配。

## Curie 的独立验证

结果根目录：
`/curie-home/zengjj/renormalizer-cpp-audit/amttn-mpi-host-20261207`。
开发解释器仍显式使用 `/curie-home/zengjj/.conda/envs/renormalizer-cpp/bin/python`；
每个数值任务先核验该环境和开发 editable import。

MPI 编译位于独立 worktree/build/stage，不安装覆盖当前驻留实验的 `.so`。
`mpi_loader.py` 在独立验证进程中显式加载该二进制及新 facade。GPU 作业进一步
冻结源码快照和二进制，记录各自版本/哈希；不修改生产 checkout 或生产环境。

CPU 核验记录：449531 的 1/2/4 ranks 检查通过，包含独立 dense expm、51维
Lanczos、零占据分片、批处理开关、快照、单 rank 参数错误和中途失败回滚。
449550 的同组检查及冻结小模型三步 1/4-rank 完整波函数对照通过。
独立行并发调度的新版 449601 也已通过全部核验；449609 补充验证不同进程使用
不同 Python hash seed，以及五 set 的 2/1/1/1 非均匀分片，动态 Lanczos 达到57维。
449593 在测试开始前因计算节点没有 Git 命令退出，已改为从登录节点显式传递版本；
它不是数值不收敛。

GPU 验证入口 `curie_mpi_gpu.sh`，作业 449610。先执行现有 103 项 GPU/CPU
核心回归及 1/4 MPI-rank dense/sweep 核验，然后比较同一冻结初态的 χ=80/128：

1. 四 MPI ranks，主存状态/环境；
2. 单 MPI rank，主存状态/环境；
3. 原四 GPU 单进程驻留控制。

三种模式各五个物理步。沿用 AMTTN 启动网格，实际为十四次完整 sweep。
全部占据数、范数、RMSD、调用次序及复末态重叠通过，才生成对比图和 CSV/JSON。
GPU 峰值为演化阶段 0.5 s NVML 采样；同时记录进程/整卡口径。主存 RSS 明确
包含初始化/导出阶段；不把不同 rank 不同时刻峰值的总和标成同时峰值。

此次比较还包括工作区/缓存策略变化：MPI 主存路径默认一个 SVD lane、256 MiB
空闲 GPU 缓存，原驻留控制为四个 lane、2 GiB 缓存。因此不同存储模式的计时是
实际策略比较，不能把全部差异单独归因于 MPI、C++ 语言或主存卸载一项。

当前原四 GPU 100步实验保持完成；调度辅助程序只在两组四卡数据和导出均完成、
单卡尚未进入演化时释放原分配，优先运行 MPI 测量。单卡 A100 控制续跑作业
449611 排在 MPI 测试之后；若单卡已经进入演化，调度辅助程序不取消它。
现有 V100 单卡三方实验不变。取消的待运行 449588 已由 449610 替代，原因是
冻结驱动修正了计算节点没有 Git 的工具差异。

## 与上传论文 Figure 3 的关系

论文 arXiv:2611.40851v1 Figure 3(b,c) 是 21×21 二维 Holstein、D=8、g=0.5、
χ=64、MPS 拓扑，前五个 TDVP 步，在 1/2/4/6/8 张 V100 上测量最高 rank 峰值。
其主存保留 MPS 与环境，GPU 主要持有 Krylov 基底和 Heff·v 临时量。

当前同模型控制为 25 站点强耦合 Holstein、D=128、g=4、χ=80/128 的 TTNS，
GPU 为 A100，且带对数启动子步。因此可检验主存存储策略是否减少显存及 1→4
rank 的缩放，但不能称为该论文原图数值的复现，也不能直接套用其 25.3/3.6 GB。
严格复现原图还需独立配置同一 MPS 模型、初始化、QR、时间网格和硬件。
