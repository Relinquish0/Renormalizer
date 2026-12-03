# FMO chi=64：完整测试结果与未通过项

2026-12-03，SAI 作业 `3200006`，同一张 Tesla V100-SXM2-32GB，先原 Python、后 C++ Core，各完成 250 步。

**性能已测量，数值验收未通过。不能将下面的耗时收益视为已通过验收的生产加速。**

## 条件

- 原始 `example/fmo.py`，仅将 chi 从 32 改为 64；35 个声子模式/分子，252 个 MPS site。
- dt=160，总时间=40000；原始耦合矩阵、初态扩维、Krylov 容差及观测/输出均保留。
- 两条路径使用数值相同的初态；Python 写出冻结文件后继续使用内存态，native 从文件载入。文件 SHA256：`22f2c5444718f68f2f6af7854990db4e9e4bf8a18a023b67de089ddc9797f2d1`。此轮未强制两条路径的原始 strides 相同；后续实验改为两条路径都重新载入，排除这一混杂因素。
- 原 Python：独立检出 `875c181d496e6c30dd943562b1d26787e5961181`。
- 被测 native wrapper：`4a017cb200beb73eccd768412a39ebe0a495315a`；C++ 数值实现对应 `59ed01f`（后者到前者只增加 C++ 来源注释及 Python 边界检查/模板存储优化）。
- FP64/complex128，CPU 线程数 1，CuPy 12.3.0、NumPy 1.24.3、SciPy 1.10.1、CUDA toolkit 12.4.1。
- 完整演化时间包括每一步的 energy、electron/phonon occupation、bond entropy、结果导出及输出；包含第一步，不是热启动微基准。

## 实测耗时

| 范围 | 原 Python | C++ Core | Python / Core |
| --- | ---: | ---: | ---: |
| 250 步演化，含 native 导出 Python 快照 | 630.378 s | 406.373 s | 1.551× |
| 250 步观测 | 400.294 s | 388.604 s | — |
| 输出函数 | 1.095 s | 1.305 s | — |
| 演化＋观测＋输出完整工作负载 | 1032.303 s | 796.805 s | 1.296× |
| 初始化，含初始观测和冻结态读写 | 8.553 s | 8.697 s | — |
| native 初始导入 | — | 0.051 s | — |

纯演化耗时下降约 35.5%，完整工作负载下降约 22.8%。这里只完成了一对完整运行，不提供独立重复运行的置信区间。观测仍由 Python 完成，其小幅时间差不能归因于 C++ 核心。

native 内存计数：峰值活跃分配 378488624 bytes，结束时缓存分配 400409148 bytes；累计显式 H2D 29420252928 bytes、D2H 42368436000 bytes。计数不包含全部 CuPy 分配和标量同步；该路径仍有 CPU QR/RQ 和每步 Python 快照，不能称为整个工作流零搬运。

## 数值失败

全部 251 个时间点（含初态）的最大差值：

| 检查 | 实测最大绝对差 | 结果 |
| --- | ---: | --- |
| energy | 3.1614e-9 au | 未通过预设 rtol=1e-6 / atol=1e-9 |
| electron occupation | 2.6407e-4 | 未通过预设 rtol=1e-6 / atol=1e-8 |
| phonon occupation | 5.1049e-5 | 未通过同上门槛 |
| bond entropy | 7.8410e-4 | 未通过同上门槛 |
| 末态相减后 QR 得到的范数 | 0.079586573 | 未通过预设 1e-6 |

两者末态范数都在 1 的约 1e-15 范围内，但范数正确并不意味着态矢量正确。
末态 overlap 为 `0.996832988700404 - 7.180599017542751e-05j`；直接相减后 QR 的误差与 overlap 计算相符，排除了仅由相消误差造成的假象。

偏差逐步增长。例如电子占据最大差在第 2/20/50/100/200 步约为
`7.1e-15 / 2.1e-11 / 1.1e-7 / 2.4e-6 / 1.2e-4`。
这说明两步试运行通过不能替代完整轨迹验收，尚不能据此认定根因是非厄米性、低秩敏感性或某个单独内核。

实际完整 MPO 的一个厄米性反例：对重排后电子位置 4、6、声子真空的两个乘积态，
`H_pq=5.4675934844360297e-5 au`，`H_qp=5.011960694066319e-5 au`，差值为 1 cm^-1。
测试按用户要求保留该矩阵；它是原例兼容性测试，不是厄米模型的物理正确性验证。

## 排查与发布状态

原型最初使用 LAPACK `stev`；原 Python 的 SciPy 1.10 默认使用 `stemr`。
后续提交 `69519cf` 已对齐这个 driver，并通过小系统回归；**上面的完整性能与误差结果属于修正前版本，不能移作修正后完整验证结果**。
`scripts/diagnose_fmo_native.py` 正在区分同初态单步误差、累计误差、纯 Python 对微扰的响应与迭代次数差异。

pyTTN 的相关设计及哪些做法会改变现有数值算法，见 [源码对照](PYTTN_NATIVE_REVIEW.md)。
默认路径仍为 Python，FMO native 路径在解决长时间一致性问题前保持实验状态。

## 原始产物

SAI：`/org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-results/fmo-native-3200006/`。
包含两个 result.json、完整 trajectory.npz、初态/末态 NPZ、日志、GPU 信息、native 二进制摘要及 comparison.json。
这些数值输出没有纳入 Git。

| 文件 | SHA256 |
| --- | --- |
| python/result.json | a7cd481f6ebc3c9b26dc692934c0816d3d2e67c605284295eb8b38ea82098c49 |
| python/trajectory.npz | 72485feae2b6926448ab583579a4e899a27598bb6261b1bf26222f89b13514b3 |
| native/result.json | ce6b4992950802ead7192b6c0e7a9659d73b5385891d217b302cf18acfbc453a |
| native/trajectory.npz | 0f0572fcf928dc7a1213792060b1d2567ee8136568a79b600c5453e3285b14fa |
