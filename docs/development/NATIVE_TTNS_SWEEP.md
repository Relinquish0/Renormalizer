# 完整 singleset TTNS 原生 sweep

后续的 [GPU 驻留占据数观测](TTNS_RESIDENT_OBSERVATIONS.md) 可直接从原生状态取得物理基底占据数，
避免每步完整 Python 快照。本页性能值是该观测优化之前的历史配对数据。

同硬件加入 pyTTN 的后续三方实测见 [Python / C++ Core / pyTTN 对比](TTNS_THREEWAY.md)。

2026-12-05，在 `core/native-ttns-sweep` 中实现。此功能是独立、显式选择的
`matched-svd-v1` 模式，保持原 5×5 lattice 基准的固定秩 SVD、Lanczos 和 TDVP 数学过程。
普通 `TTNS.evolve` 的 Python 实现和默认行为保留。

## 原生执行边界

`NativeTtns.from_python` 只在导入阶段处理树连接、形状、索引和 opt_einsum 路径。
编译后是 C++ 的整数/形状描述程序，不保存 Python 数值函数或环境数组。
`step(dt)` 释放 GIL，在一次 C++ 调用中完成：

- 子/父方向环境构建与更新、正向后序遍历、逆序反向半扫。
- 单站点和零站点局部算子、Lanczos 全循环及其投影指数与停止判断。
- 向父/子分解、SVD 因子恢复、canonical center 移动和节点合并。
- 临时张量释放和状态异常回滚。

节点、算子、环境和 SVD 工作数组使用已有的 `Tensor` / `Storage` / `Context` 所有权模型。
GPU 步进中的整张量保持在设备端；原有 NumPy `TreeNodeTensor` 不进入局部循环。
每步仍按原方法重建派生环境，不复用过期环境。失败时恢复进入该步之前的节点，清除可重建的环境和未完成的 trace。
快照独立导出，修改 Python 快照不会写入原生状态。

## 数学过程

原图参考配置是 `lattice5-matched-20261203/renormalizer_adapter.py` 的 fixed-SVD / matched-Lanczos 模式。
这与常规 Renormalizer 中以 `QR=True` 调用的 QR 路径不同，不能静默替换。
因此构造时必须显式传 `policy="matched-svd-v1"`。

- GPU SVD 按实际安装的 CuPy 12.3 二维 `svd(full_matrices=False)` 实现使用 cuSOLVER `Zgesvd`，
  同样的转置选择、`jobu=O`、`jobvt=S` 和 thin 因子；计算 `R = S * Vh`。
  不以 QR/RQ 因子替代 SVD，也不切换到 gesvdj。
- CPU SVD 使用与 NumPy thin SVD 同类的 `gesdd`；已做复数、宽/高/方形及非连续视图验证。
- Lanczos 保留原双项递推、最大维数 12、每个维数上的 `dstev` 投影、
  残差 `abs(tau)*beta[m-1]*abs(y[m-1])`、门槛 `1e-12 + 1e-10*norm`，
  breakdown 为 `64*eps*max(1,abs(alpha),previous_beta)`。
- 不添加重正交、重启、截断、归一化或自适应子步。
- 小型三对角投影继续由 CPU 原生 LAPACK 执行；其标量结果不经过 Python。
- 50 个节点的每步 **196 次 SVD、198 次局部演化** 保留；20 步共 3960 次局部求解。

编译器只删除写入后从未读取的派生环境结果，不删除 SVD 或局部演化。
本例由 1962 条导入时指令变为 1860 条，保留所有 SVD / 演化阶段的顺序和次数。
所有 live 张量计算遵循原方程及收缩路径。测试中没有减小 chi、声子基底、步数或 Krylov 精度。

## 支持范围与 Python 回退

当前原生模式支持 singleset、零 QN / 零物理 sigmaQN、固定且已 sanitise 的秩、
float64 / complex128 输入、定常 TTNO、实数时间步和固定步长单站点 TDVP-PS。
非零 QN、结构性缩秩、标准 QR 策略、虚时、自适应、两站点和 Multiset 继续使用 Python 原实现。
显式请求不支持的原生配置会报错；不在演化中静默更改算法。
`available()` 用于检测可选扩展，缺少扩展时原 Python `TTNS.evolve` 仍可正常运行。

```python
from renormalizer._core.ttns import NativeTtns, available

# The caller must explicitly choose the same fixed-SVD reference policy.
if available():
    native = NativeTtns.from_python(
        state, operator, device=0, policy="matched-svd-v1",
        cache_bytes=8 * 1024**3,  # this benchmark's V100 32GB setting
    )
    for _ in range(20):
        native.step(0.01)
    state = native.to_python()
else:
    # Retain the caller's existing, correctly configured Python reference route.
    # Do not silently substitute the normal QR policy for matched-svd-v1.
    for _ in range(20):
        state = state.evolve(operator, 0.01, normalize=False)
```

普通 Python 入口没有自动启用新策略。基准中的 Python 模式原样复用旧参考目录的策略安装器；
原生模式导入后禁止 Python 局部传播、半扫、Krylov 和 `cupy.linalg.svd`，误调用会使任务失败。
构造后原生步骤数和 trace 都必须为零，不能以 Python 启动演化替代第一步。

## 内存与搬运

初版较大 chi 的收益被频繁系统分配抵消。独立 Nsight 捕获中，旧 512MiB 缓存配置的
chi=256 / 512 步分别出现 2113 / 3311 次 `cudaMalloc`、2050 / 3251 次 `cudaFree`。
API 等待时间含 GPU 工作等待，不能直接视为全部时间的因果分摊。

本轮做了保持数学过程不变的内存调整：

- 扩展 `Context` 的显式有界缓存设置与分配/释放计数；MPS 的默认 512MiB 缓存保持原样。
- TTNS 默认 GPU 缓存上限 4GiB；本轮 V100 32GB 测试显式用 8GiB，上限不是预分配量。
- 回滚只备份状态节点，不备份可由节点重建的环境；派生值在最后一次读取后释放。
- 局部算子的常量子图在一次局部求解内只计算一次，Krylov matvec 不再反复传输或规划。

原 Python 的节点 setter 和 SVD 接口把完整数组恢复到 NumPy。
按实际 SVD 形状计算，单计 SVD 输入 H2D 与 U/R 输出 D2H，chi=512 的逻辑 payload 为
**4044034176 bytes/step**；这是源代码边界的计算量，不是硬件 PCIe 计数。
新模式的这些完整 SVD 数组不跨主机边界。
显式 Context 计数在每步演化内为 H2D=0、D2H=784 bytes（196 个 SVD 状态整数）。
此计数不包含 cuBLAS/cuSOLVER 内部搬运、归约标量和 kernel 参数，不能解释为整个程序零 PCIe 流量。
逐步观测需要的 Python 快照仍有 D2H，完整工作负载计时包含这部分。

## 验证协议

同一节点 `weitang-gpu02`，每组在同一 Slurm 分配中依次跑 Python 和 C++，共享同一
V100 PCIe 32GB 和相同的 EPYC 74F3 单核 affinity。结果保存实际 GPU PCI bus ID 和 CPU affinity 并断言两端相同。
独立开发目录与 venv 为 `/home/225010024/renormalizer-cpp-audit/ttns-sweep-20261205` 下的 `repo` / `venv`。
数值运行前使用该显式解释器验证 prefix 和 editable import。
旧研究目录、旧环境和原基准目录保持只读。

- 5×5 开边界 Holstein、J=-1、omega=1、g=0.5，每声子模式基底维数 4，中心单电子和声子真空。
- 同一冻结逐节点初态和树拓扑，chi=64/256/512，complex128，dt=0.01，20 步，总时间 0.20。
- 纯演化：连续 20 步，中间不导出快照或计算观测，最后核验；保留所有步骤。
- 工作负载：独立配对运行，每步导出并计算 25 个占据数，计入快照、观测、输出、清理。
- 两端每步都做同样的不可达 Python 对象清理，成本计入演化时间。
- 初始化、导入/计划和初始观测单独记录；循环工作负载不含这些准备开销。
- 完整轨迹检查 21×25 个占据数，rtol=1e-6 / atol=1e-8；归一化误差 <1e-10。
- 额外通过整棵树的 overlap 检查末态，态距离门槛 1e-6；差法有相消底噪，零值不表示逐张量相同。
- 每条轨迹核对 3960 次局部求解的节点、维数和正反时间方向，不把浮点舍入引起的迭代次数微小差别强行抹平。
- 每配置、每协议一条配对轨迹，不提供重复测量置信区间；不与历史不同分配的绝对时间混算加速比。

## 结果

三档全部完成。原生阶段均为 **20 个完整 C++ 步骤、零 Python 数值回调**。
每个纯演化计时配对在同一张 GPU 和同一个 CPU affinity 中运行；工作负载来自另一次同条件配对，
按本次重跑的 Python 基线计算比值，不用历史图中的耗时作分母。

| chi | Python 演化（s） | C++ 演化（s） | 演化加速 | Python 含逐步观测（s） | C++ 含逐步观测（s） | 工作负载加速 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 28.277 | 15.623 | **1.810×** | 40.701 | 27.654 | **1.472×** |
| 256 | 141.423 | 117.434 | **1.204×** | 164.584 | 142.290 | **1.157×** |
| 512 | 537.941 | 466.275 | **1.154×** | 615.490 | 539.560 | **1.141×** |

| chi | 21×25 占据数最大绝对差 | 末态距离最大值（两次配对） | 一次性原生导入（s） |
| ---: | ---: | ---: | ---: |
| 64 | 1.19008e-11 | 2.10734e-8 | 0.169 |
| 256 | 2.75047e-12 | 相消精度内为 0 | 0.381 |
| 512 | 3.55786e-12 | 相消精度内为 0 | 1.703 |

全部预设数值门槛、归一化、树结构和逐边 rank 检查通过，6 个配对作业及额外末态验证作业均为 `COMPLETED / 0:0`。
没有以较短轨迹、较低 rank 或较松精度换取收益。
含逐步观测时，20 次快照累计为 0.115 / 0.368 / 0.971 s，已包含在工作负载耗时中。
这些值不是完整进程启动耗时；模型构建、导入和初态观测仍单独记录。

缓存与分配统计也保留在 CSV 中。chi=512 在首步后仍有 7552 次自有系统分配、7524 次自有释放（19 步合计），
没有宣称分配全部消失。原生存储峰值活跃约 6.81GB，结束时缓存约 8.59GB；两者不是同时峰值之和，
也不包含 cuSOLVER 内部或 CuPy 观测工作区。较大 chi 的收益较小，仍可继续优化工作区与分配策略。

## 测试和来源

新 SVD / Lanczos / 小树精确解 / 非连续视图 / 缓存释放检查 12 项通过，作业 523460。
原生存储/MPS 与 Python TTNS 回退检查 37 项通过，作业 523486；未选择 Multiset 检查。
基准使用 NumPy 1.24.3、SciPy 1.10.1、CuPy 12.3.0、CUDA 12.4、GCC 11.4.1、pybind11 2.13.6。
原生小矩阵与 CPU BLAS 链接 MKL 2025.1，数值线程均为 1。
实现与测试代码冻结于 `288a6b7`；后续仅添加汇总、图表和文档。
被测二进制 SHA256 为 `c2dae046eb61213f29d377e5b6662d552b1bbdf1ca5a327572ff90306fb0f5e8`。
代码在 `cpp/engine/ttns.cu`、`ttns.hpp`、`renormalizer/_core/ttns.py`，测试入口位于 `scripts/lattice5_native/*ttns*`。

| chi | 连续演化计时 | 逐步观测/轨迹检查 |
| ---: | --- | --- |
| 64 | 523461 | 523462 |
| 256 | 523463 | 523464 |
| 512 | 523465 | 523466 |

额外末态检查作业 523467。开发期两步、profiling 和缓存配置试验不参与最终计时表。
完整数据保存在独立目录的 `results/<job>/`，大型 `.final.npz` 保留在远端。
本地忽略目录 `audit-results/ttns-sweep-20261205/` 保存摘要、轨迹占据数、校验和及图表，不进入 Git。
下载后核对了 90 个数据/源文件 SHA256。可读副本另放在原工作目录
`C:\Users\ADMIN\Documents\ChatGPT\renormalizer-cpp\audit-results\ttns-full-sweep-20261205`。
图为 `ttns_full_sweep_comparison.png` / `.pdf` / `.svg`；数据表为 `summary.csv`。
