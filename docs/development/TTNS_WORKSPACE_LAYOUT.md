# Singleset TTNS：工作区复用、内存布局与四方 GPU 对照

2026-12-05。实现分支 `codex/ttns-workspace-layout`，数值实现与驱动冻结于 `c45e299`。
继续保留 Python API / 回退，不改默认 `TTNS.evolve()`，不启用 Multiset。

## 工程改动

1. `TtnsEngine` 持有独立 `TtnsWorkspace`。GPU SVD 的复数 work、实数奇异值临时区、
   device info 与按矩阵尺寸缓存的工作区查询跨 sweep 复用；Krylov 基向量缓冲区按需要增长后复用。
   状态、SVD 输出和局部传播结果保持独立存储，工作区不会成为已提交状态或导出快照的可变别名。
   第一步按需增长的成本保留在演化计时中。CPU SVD 仍走原来的 gesdd 路径。
2. 对可表示为连续矩阵转置的分组布局，使用 GEMM 的 transpose 标志，避免先复制成连续数组。
   不改变收缩指标或指标展平的顺序，复数转置使用 T 而非共轭转置。
3. 局部算子的常量因子在一次 Lanczos 求解内只准备一次所需布局；下一次局部求解重新绑定当前环境。
   不缓存旧环境数值，不改变常量子图合并和局部算子本身。
4. GPU 非连续数组打包按完整 float/double/complex 元素读写，替代逐字节循环。
   四种 dtype 的多轴转置复制逐元素完全相同，输入保持不变。

借鉴 pyTTN 持久引擎、逻辑形状与容量分离、按容量增长的工作区组织方式：
[TDVP engine](https://github.com/llindoy/pyttn/blob/72dc190cf82184d0cde2f8928c866d495e606465/ttnpp/ttns_lib/sweeping_algorithm/update/tdvp_engine.hpp)、
[CUDA SVD](https://github.com/llindoy/pyttn/blob/72dc190cf82184d0cde2f8928c866d495e606465/ttnpp/linalg/decompositions/singular_value_decomposition/singular_value_decomposition_cuda.cuh)。
没有引入 pyTTN 的重正交、自适应子步、QR-first 或其他数值策略。

```python
native = NativeTtns.from_python(state, operator, device=0,
    policy="matched-svd-v1", cache_bytes=8*1024**3,
    reuse_workspace=True, strided_gemm=True)
native.step(dt)
population = native.populations(electronic_node, physical_axis=0)
snapshot = native.to_python()  # 仅在需要完整快照时显式导出
```

两项开关同时关闭时使用之前的工作区分配/布局路径，供同环境消融；Context 的通用布局优化默认关闭，
由 NativeTtns 显式启用。因此现有 MPS、QN 和参考算术上下文不自动改变。
适用范围仍是零 QN、固定秩、常量算子、complex128、实数时间步的 singleset 单站点 TDVP-PS。
非支持配置保留 Python 路径，显式原生请求会报错，不自动替换数学过程。

## 公平对照与版本边界

- 相同 weitang-gpu02 / 单张 V100 PCIe 32GB；每档 chi 在一个 Slurm 分配内顺序运行五个模式：
  冻结 Python、最新 GitHub Python、关闭优化的 C++、优化 C++、匹配版 pyTTN。
  比较脚本核对实际 GPU PCI bus、CPU affinity、冻结初态 SHA、模型 SHA、共同策略与驱动 SHA。
- 5×5 开边界 Holstein、J=-1、omega=1、g=0.5、每声子模式维数 4、中心单电子/声子真空、
  同一冻结初态和树、chi=64/256/512、dt=0.01、20 步。
- 固定秩薄 SVD；GPU C++ 仍是原 `gesvd('O','S')`；匹配 Lanczos 最大维数 12、相同残差、
  breakdown 与 dstev 投影，保留原正反 TDVP 半扫与逆序反向遍历。
- Python 与最新主线都使用进程内、仅基准使用的共同策略适配器，匹配上述 SVD、Lanczos 和遍历顺序；
  不修改主线的跟踪源码。冻结模型构造器仅删除了主线未导出的 Multiset 类型导入，singleset 分支不变。
  pyTTN 仍使用上一轮相同匹配版二进制。结果不是三种库原厂默认算法的对比。
- 最新主线固定 `3507afde83fd6f408c1c2198aad4dfe455d88312`，跟踪源码保持干净。
  主线声明 Python >=3.10、NumPy >=1.26、SciPy >=1.13，因此使用独立 Python 3.12 / NumPy 2.4.3 /
  SciPy 1.17.1 / CuPy 13.6.0 / opt_einsum 3.4.0 环境。冻结 Python 和 C++ 使用原 Python 3.8 /
  NumPy 1.24.3 / SciPy 1.10.1 / CuPy 12.3.0 / opt_einsum 3.3.0。
  所有数值线程均为 1，任务固定到同一个逻辑 CPU。
- 四方比较包含各自依赖栈的实现影响。关闭优化/优化 C++ 的同二进制、同依赖消融用于归因本轮改动。
- 占据数每步观测全部 25 个电子态：初始加 20 步共 21×25。计时包含 20 步演化、20 次观测、
  必要结果搬运、输出、GC；初始化、导入、初始观测与末态独立核验不计入循环。
  观测不包含能量、声子数、纠缠熵或关联函数。原生仍是每次传回 10000 bytes 的小密度矩阵。

## 验证

24 项 TTNS CPU/GPU 检查通过（SVD、稠密 expm、非连续数组、缓存、连续三步、快照独立性、
优化开关、复数转置 GEMM 与四 dtype 打包）；41 项存储/MPS/Python 回退检查通过，10 项其他模式未选。
构建 523600，单元检查 523601，chi=512 两步同卡消融 523602，轨迹与完整末态核验 523603。
被测核心 SHA256：`75f3d42778881fa096bff0baad52c0fc505d36567beb4186385791ca6e19c125`。
两步消融的占据数与完整末态检查通过；overlap 相消为零不能解释为逐张量完全相同。

正式作业 523604 / 523605 / 523606，分别为 chi=64 / 256 / 512；独立核验 523610 / 523611 / 523612。
全部占据数门槛仍是 rtol=1e-6、atol=1e-8，归一化误差 <1e-10，末态距离门槛 1e-6。
每条完整轨迹检查 3960 次局部求解的节点、维数、时间方向，并禁止原生路径调用 Python 数值内核。
不同实现的舍入可能带来少量实际 Lanczos 迭代数差别，停止准则、容差和上限不变。
chi=512 另有两组完整 C++ / pyTTN 配对 523613 / 523614，分别以 C++ / pyTTN 先运行；核验为 523615。
四方主表每档一次完整测量，512 的两组补测单独报告，不将不同分配的绝对时间交叉计算比值。

## 剖析依据

CUDA Nsight 单独捕获第二个 sweep，不把剖析耗时作为正式端到端数据。
关闭优化的基线 523597 中，逐字节 pack 内核累计 6.617330 s，占 GPU 内核总时长 30.1%；
最终优化版 523607 中，按元素 pack 内核累计 0.920595 s，占 5.7%。二者来自独立分配，
用于解释执行开销，严格速度收益以同分配、同二进制的完整消融为准。
API 中 memcpy / free 的阻塞时间可能包含等待 GPU 的时间，不能把它们直接解释为 PCIe 传输成本。
显式复制统计也不包含 cuBLAS/cuSOLVER 内部标量或参数传输。

工作区复用不等于消除所有临时 Tensor 或驱动分配。更多驻留工作区会增加活跃存储，
内存池上限仍为 8 GiB；报告中的自有活跃存储峰值不包含 CUDA 库内部和 CuPy 分配。

同卡完整 C++ 消融的含观测耗时（秒）：

| chi | 关闭本轮优化 | 工作区与布局优化 | 加速 | 耗时降低 |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 15.373 | 13.478 | 1.141× | 12.32% |
| 256 | 117.404 | 88.854 | 1.321× | 24.32% |
| 512 | 465.105 | 347.639 | 1.338× | 25.26% |

chi=512 在首步后的 19 步中，自有 Context 系统分配由 6599 次降至 1424 次，释放由 6587 次降至 1400 次。
GPU 内非连续打包的逻辑输出字节累计由 8.520 TB 降至 6.405 TB；该计数与 PCIe 搬运分别记录。
自有活跃存储峰值从 6.896 GB 增至 7.612 GB，约增加 10.4%。这些是十进制 GB/TB，
8 GiB 内存池预算另计，峰值活跃量与缓存上限不能当成同时出现的实测峰值相加。

## 四方完整实测

同分配、单卡 V100 PCIe 32GB、20 步含逐步占据数、输出与 GC，单位秒：

| chi | 冻结 Python | 最新 GitHub Python | 优化 C++ Core | 匹配版 pyTTN | C++ 对 pyTTN 加速 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 40.956 | 57.314 | 13.478 | 19.939 | 1.479× |
| 256 | 162.016 | 172.905 | 88.854 | 125.684 | 1.415× |
| 512 | 610.137 | 616.823 | 347.639 | 377.562 | 1.086× |

本轮三档均快于匹配版 pyTTN。C++ 相对冻结 Python 为 3.039× / 1.823× / 1.755×，
相对最新主线为 4.252× / 1.946× / 1.774×。这些比例描述本例、共同数值策略和各自依赖栈，
主线没有合入 C++ 开发分支，结果也不代表库默认算法或全部功能的性能排序。

chi=512 的三组完整配对（每组在各自同一分配内计算比例）：

| 作业 | C++（s） | pyTTN（s） | 加速 |
| ---: | ---: | ---: | ---: |
| 523606 | 347.639 | 377.562 | 1.0861× |
| 523613 | 344.505 | 370.536 | 1.0756× |
| 523614 | 347.019 | 377.028 | 1.0865× |

三组中位配对加速 1.0861×，观察范围 1.0756–1.0865×。主表每档只采用正式四方作业的实测值，
没有把补测均值和其他模式的一次测量拼接。三组不足以建立精确的置信区间。

全部 19 条完整轨迹完成。正式三档的全部 21×25 占据数、归一化、rank、3960 次局部求解顺序与
12 份候选完整末态检查通过；两组补测的占据数和完整末态配对检查也通过。
C++ 相对冻结 Python 的占据数最大绝对差为 1.19007e-11；包含 pyTTN 在内的候选最大为 8.94631e-11。
正式完整末态距离最大 3.65003e-8，补测最大 4.21469e-8；overlap 相消底噪仍适用。
补测末态以同组 pyTTN 为参考，正式末态以同组冻结 Python 为参考。
原生路径全部执行 20 个 C++ 步骤，无 Python 数值回调；每步显式 H2D=0、D2H=784 bytes（SVD info），
观测另计每次 10000 bytes。初始化数据、CUDA 库内部参数和标量不包含在该自有计数内。

正式测量、独立核验与汇总作业均为 COMPLETED / 0:0；最终收集绘图作业 523632。
下载后核对了 100 个文件 SHA256，全部一致，并检查 PNG 布局。

## 产物与复现

独立远端目录 `/home/225010024/renormalizer-cpp-audit/ttns-workspace-20261205`。
开发解释器为其中 `venv/bin/python`；主线解释器为 `upstream-venv/bin/python`。
各模式在运行前验证实际 prefix、editable source；生产环境和旧研究副本保持只读。
`scripts/ttns_workspace/` 提供构建、测试、同卡测试、数值核验、收集、绘图及 Nsight 驱动。
`bench.sh` 参数为 chi、步数、是否逐步观测；默认五模式，其中关闭优化的 C++ 是额外消融。
`MODES` 可限定试跑模式。原始 final.npz 保留远端；JSON、trace、CSV、图和日志保存于忽略目录。
本工作树完整小型证据包在 `audit-results/ttns-workspace-20261205/`。
供用户查看的图、CSV 和报告副本在
`C:\Users\ADMIN\Documents\ChatGPT\renormalizer-cpp\audit-results\ttns-workspace-fourway-20261205`。
图名 `ttns_workspace_fourway.png` / `.pdf` / `.svg`，数据 `summary.csv` / `summary.json`，
补测为 `repeats512.csv` / `.json`。源代码归档 `source-final.tar` 对应 c45e299，
SHA256 `c0a6784c17479223d78fc972a8e39593d06efbfe67e9090079dccd8841b2b5d5`。
