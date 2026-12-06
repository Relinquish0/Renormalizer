# AMTTN v1 固定 χ Multiset：C++ 扩展与验证协议

本文保留旧匹配适配器实验的历史记录。Lanczos 硬上限已在后续提交修复，
新的原生收敛三方协议及重新测试见 [AMTTN_NATIVE_CONVERGENCE.md](AMTTN_NATIVE_CONVERGENCE.md)。
下文旧短测数据不代表新协议的 100 步结果。

实现分支 `codex/multiset-amttn-gpu`。本任务的正式目标是三方各跑 100 个物理时间步，
当前已实现核心并通过下述核验；完整尺寸三方 100 步结果尚未完成。

## 模型与计时口径

案例来自 [arXiv:2611.28181v1](https://arxiv.org/html/2611.28181v1)，III.1 与 Appendix D
所述 g=4 Holstein 开链：25 个电子态 / 25 个声子模式，声子基底 128 维，χ=80/128，
ω0=1、论文 J=1，Hamiltonian 跃迁项的有符号系数为 -1。
电子初始位于站点 12，声子真空。原文 tω0=50、dtω0=0.05，本次只演化至 tω0=5。
按作者示例首个物理步用 10 个对数子步，其余 99 步不变，共 109 个完整 sweep，输出 101×25 占据数和 RMSD。

固定作者 `pyttn/pyTTN` 源码 `72dc190cf82184d0cde2f8928c866d495e606465` 的
`examples/AMTTN/holstein.py`：MPS-tree、lhd=min(χ,128)，order-4 Krylov 初态扩充后 pad_to 固定容量。
冻结逐节点、逐 set 的全部张量，另独立检查非根等距性及真空重叠，作为三方共同输入。
旧的 periodic Holstein 示例与 Curie 的 g=1.5、75 站点案例均不作为本次模型。

三方共同策略 `matched-ms-svd-v1`：固定秩薄 SVD、CPU gesdd / GPU gesvd，
GPU gesvd 不换为 Jacobi、随机 SVD 或 QR；Lanczos 最大维数 24，rtol=1e-10、atol=1e-12，
共同 dstev 投影、残差与 breakdown；前向后序 / 逆序反向 TDVP 半扫。
Python 与 pyTTN 的基准进程使用匹配适配器，原 Python 默认 QR/Krylov 入口保持不变。
pyTTN 选择 decomposition_mode.gesvd，并关闭 freeze_saturated_nodes，以核对相同的完整 sweep：
χ=128 的叶节点覆盖完整声子空间，pyTTN 默认会精确省略对应相消更新，该默认优化不属于本次统一路径。
本协议是匹配路径的工程比较，不是三个库默认设置的性能排序，也不复现 AMTTN 的自适应 spawning / set freezing。

每个物理步计算全部 set 占据数及 RMSD，保存进度 JSON，按作者示例每 20 步写 HDF5。
演化、观测、必要输出和 GC 计入工作负载；构模 / 导入 / 初始观测 / 独立末态核验另计。
完整末态导出为逐节点 NPY，核验整个电子-声子波函数，不只检查占据数。

## 实现

`NativeMsTtns.from_python(..., policy="matched-ms-svd-v1")` 保持整个 Multiset 态和环境在设备上。
每个 Hamiltonian 活跃块分别绑定 bra α / ket β 环境；所有 set 的局部系数拼为统一 Lanczos 向量，
保留跨 set 相干性、全部活跃耦合与所有固定维数，不用占据数阈值丢弃 set。

- 完整 C++ sweep，释放 GIL，无 Python 数值回调；派生环境按数据流生命周期释放，步失败恢复原态。
- GPU Krylov / SVD 工作区复用，继承上一轮的转置 GEMM 与完整元素打包。
- 精确的 scalar×identity Hamiltonian 块移除物理 δ 和单例算符腿，保留 α/β 交叉重叠；不作浮点阈值近似。
- 相同且连续的收缩图合并为 batched GEMM，GPU 按固定顺序累加；无 complex atomic 求和。
  指针和 scatter 描述符单独上传，计入 h2d_bytes / pointer_h2d_bytes，不宣称整个执行完全零传输。
- 兼容布局的独立 SVD 可用持久 CUDA 流 / 求解器句柄 / launcher 线程重叠。
  每个矩阵仍是 gesvd('O','S')，输入克隆、固定 rank、相同 U 与 S*Vh 约定；
  线程继承同一 CPU affinity，数值 BLAS/OMP 线程仍为 1。分配和寄存器发布只在主线程。
  跨流等待输入事件保护原单流内存池的重用；状态检查使用固定的小型 pinned 缓冲区。
- 根规范下在 GPU 求各 set 根系数范数平方，一次仅返回 Nset×8 bytes（25 set 为 200 bytes）。
- 原 `MsTTNS.evolve`、旧局部 native 接口、完整独立快照保持可用。
  当前完整核心范围为兼容固定 rank、零物理/虚量子数、单位外部系数、complex128、常量算子、实时间步。

```python
from renormalizer._core.ms_ttns import NativeMsTtns
native = NativeMsTtns.from_python(state, operator, device=0,
    policy="matched-ms-svd-v1", cache_bytes=2*1024**3,
    reuse_workspace=True, strided_gemm=True, simplify_identity=True,
    batch_pairs=True, svd_workers=4, krylov_cap=24)
native.step(0.05)
populations = native.populations()
snapshot = native.to_python()
```

`batch_pairs=False` / `svd_workers=1` 为各项受控回退，不影响默认 Python API。

## 已完成核验与开发探测

- SAI A100 80GB 上 32 项 CPU/GPU 检查通过：复数初态、实非平凡跨 set 算符、
  独立全局稠密 expm、连续三步、快照独立性、精确 identity 简化、批量与逐 pair 路径、
  串行与并发 SVD，以及上一轮 singleset 内核回归。并发 SVD 检查固定到一个逻辑 CPU。
  构建 / 检查作业 3303613。
- 4 set、4 个二能级声子、χ=4，三方共同首步子步及完整 sweep 的 CPU 交叉核验通过，
  3 个物理步 / 12 个完整 sweep / 264 次局部求解，稠密 H 的维数为 64。
  Python / C++ / pyTTN 相对独立稠密 expm 的末态误差分别为
  5.2464e-10 / 5.1116e-10 / 5.4913e-10；相对 Python 的占据数最大差异为
  2.5013e-12（C++）、3.2735e-12（pyTTN），全态重叠核验通过。
  计算作业 3304304、最终独立核验作业 3304393。该结果只用于数学核验，不作为 GPU 性能数据。
- 历史初态的 χ=80 两个物理步仅作开发探测，status=timing_probe，不能冒充正式 100 步结果。
  A100 80GB / 同型号 CPU 下，第二步逐 pair 50.880 s、批量 GEMM 48.766 s、
  再加重叠 SVD 30.916 s；来自不同分配，不给出严格成对加速比。
  两个时间点 RMSD 均一致；完整 100 步数值与性能结论仍待三方正式测量。

## 参考记录与当前硬件状态

只读参考 Curie 的 Codex 会话与
`/curie-home/zengjj/Renormalizer/202612/pyttnv2_repo/L25_g4_chi80_a100_fp64/launch_20261130_223105`，
用于核对导出树、初态扩充、首步子步、局部 Krylov 上限及已有 GPU gauge 工作。
历史运行包含 QR / hybrid 调度等不同实现，不将其耗时放入本次表格。
Curie 原生产 checkout / 环境与旧 pyTTN 的修改均保持不动。

SAI 探测 3302772：A100-SXM4-80GB、AMD Threadripper PRO 5975WX、CuPy 12.3.0、
CUDA 12.4.1、NumPy 1.24.3 / SciPy 1.10.1、MKL 2024.2。
CPU 与论文 Xeon 6338 不同，原文 8.5 / 39.9 小时只作背景。
2026-12-05 SAI 节点 `8a100m80n01` 的 Lustre I/O 卡住，Slurm 记录
`MIXED+DRAIN; Reason=Kill task failed (JobId=3303635 StepId=batch)`。
本轮待启动 A100 准备作业已取消，用户要求先用其他硬件测试。

后续 V100 32GB 结果单独标记硬件与分配策略；χ=128 的态、备份与工作区超过物理显存时，
使用可选 managed-memory 测试保持完整模型与算法，记录虚拟分配 / 分页影响，不混算成 A100 驻留结果。
该分配策略只在实验进程显式启用，不更改库默认分配。
CUDA 12 的 device-only 异步池不转换成 managed pointer；在该实验进程中让
`cudaMemPoolCreate` 返回不支持，pyTTN 随即使用其已有同步分配回退。
`managed_probe.py` 独立检查 CuPy / C++ 的 pointer type=3，以及 pyTTN 的分配计数增加。
managed allocation 使用 cudaFree 释放，不把它交给 cudaFreeAsync。

V100 构建作业 523745、回归 / 三方小模型作业 523746 已完成：
Tesla V100-PCIE-32GB / AMD EPYC 74F3 / driver 580.105.08；32 项检查在 7.37 s 通过。
小模型相对 Python 的占据数最大差异为 C++ 4.5363e-14、pyTTN 7.9785e-13，
三方相对独立稠密 expm 的误差约 4.9e-10，全态核验通过。
managed-memory 分配预检 523754、相同 32 项与三方小模型复核 523755 也通过。
这些小模型数据只用于数学 / 分配核验，不能代替 χ=80/128 的完整模型性能数据。

V100 完整模型初测 523749 的 C++ 两步完成，但 pyTTN 在首次环境更新触发 719；
此运行不作为有效三方数据。compute-sanitizer 523756 配合 launch blocking 将问题定位到
`ptr_batch_table::grouped`。固定源码的 `gemm_ptr_batch.cuh` 中，FP64 grouped DMMA / cp.async
在 `__CUDA_ARCH__ < 800` 明确调用 `__trap()`，V100 为 sm70。
通过 pyTTN 公开的 `ttnpp.cuda.set_grouped_gemm_limits(max_work=0)` 将矩阵乘路由到
全精度 cuBLAS；该 API 文档明确 0 把全部 product 交给 cuBLAS，无需更改 pyTTN 数值源码。
`build_pyttn` 只对 compute capability < 80 设置该兼容选项，A100 保持原设置。
每份 pyTTN GPU 报告保存 `pyttn_grouped_gemm_limits`；V100 核验要求 max_work=0。
小模型回归 / 三方重检 523757 通过；完整模型的独立 memcheck 523758 单独记录。
旧 χ=128 作业 523750 在两个启动子步后由本任务取消以统一驱动版本，未完成物理步或三方核验。
使用兼容设置的完整模型短测为 523759（χ=80）、523760（χ=128，managed）。
两者通过后启动 523761（χ=80、100 步），再启动 523762（χ=128、100 步、managed），
避免本任务的 managed 大模型与正式驻留计时并发干扰。
523763 只在两份 100 步三方结果及全态核验成功后生成
`final/v100-100-step-comparison.{csv,png,pdf}`；短测图使用独立名称及明确的 short validation 标记。
上述为作业提交记录，不代表已经完成 100 步。禁止将短测耗时外推后作为实测值绘图。

## 2026-12-06 结果检查与收敛处理溯源

短测 523759 / 523760 均 COMPLETED，通过了三方占据数和整个末态重叠核验。
每组为完整 25 站点、声子维数 128 模型的两个物理步（tω0=0.1），共 11 个 sweep。
这些结果使用 `matched-ms-svd-v1` 适配器；Python 与 pyTTN 均替换了默认局部传播器，
不能称作未修改原版的性能。原始结果与对比图放在忽略目录，不随 Git 提交。

100 步作业 523761 的 C++ 完成 18 步后在第 19 步抛出
`matched TTNS Lanczos did not converge`，该作业未运行后续 Python / pyTTN。
因此尚无完整三方 100 步结果；依赖作业 523762 / 523763 没有启动，已在本次检查中取消。
兼容设置后的 memcheck 523758 在 30 分钟超时，不计为 memcheck 通过。

硬停止的来源是早期 singleset 匹配实现提交 `b796171`：
`matched_krylov_impl` 使用 `limit=min(n,cap)`，到 limit 且残差不达标就抛错。
Multiset 提交 `df1751` 沿用此处理并把 cap 设为作者示例中的 24。
共享 `matched.cpp` 同样在 m=24 未收敛时返回 -4；Python / pyTTN 匹配适配器据此抛异常。
`prepare_pyttn.py` 替换了 pyTTN 原 complex expmv 的整个 operator() 主体，去掉了原来的
局部子步推进循环。这是迁移 / 实验适配的行为差异，不是原库要求到 24 就结束演化。

实际 Python 参考 `renormalizer/lib/krylov/krylov.py` 中，block_size=50 是分配 / 扩容批量，
迭代上界是局部向量空间维数；工作区不足就增长，按相邻指数作用结果的 allclose 判据收敛。
Multiset 入口实际传 rtol=1e-8、atol=1e-10；当前匹配器使用另一套 residual 判据与
rtol=1e-10、atol=1e-12，因此恢复原行为还需要对齐收敛判断，而非只调大 cap。
未修改 pyTTN 的 krylov_dim=24 限制单次子空间，但外层会调整局部时间子步完成目标 dt。

现有日志能证明 C++ 在第 19 步达到 24 维仍未满足当前残差条件；未记录失败节点及残差值，
无法据此确定需要增加多少维，也不能据此断定物理演化发散。
本次溯源没有修改数值内核；动态扩展、参考收敛判断的恢复与完整轨迹重测仍待完成。

## 文件

源码 / 驱动：`scripts/amttn_multiset/`。
SAI：`/org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-results/amttn-multiset-20261205`。
Weitang：`/home/225010024/renormalizer-cpp-audit/amttn-multiset-20261205`。
本地忽略目录 `audit-results/amttn-multiset-20261205/` 保存开发探测与来源；原始张量、环境、
compiled artifacts 和凭证不进入 Git。
pyTTN 的 Python 3.8 annotation / optional logging 兼容修补与共同 Lanczos 适配仅位于独立源码副本。
适配复用 pyTTN 已有 Q / 临时工作空间，避免额外预留第二套巨大 Krylov 基底。
