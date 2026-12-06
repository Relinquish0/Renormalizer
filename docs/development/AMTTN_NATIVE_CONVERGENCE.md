# AMTTN Multiset：恢复原生收敛处理

分支 `codex/multiset-amttn-gpu`，接续旧的 `matched-ms-svd-v1` 实验。
旧的短测与 100 步失败记录保持不动，不能混入本轮性能结果。

## 内核

正常 TTNS 执行接回从 Python 移植的 `krylov_reusing`：

- Lanczos 向量增长到收敛或局部空间维数；50 是工作区增长参数，不是迭代上限。
- 保留原 Python 的 `beta < 100*n*float64_eps` breakdown、完整空间返回，
  以及 j>3 且 j 为偶数时比较相邻两次指数作用结果的 elementwise allclose。
- Multiset 默认 rtol=1e-8、atol=1e-10，与实际 Python Multiset 调用相同。
- 工作区按需缓存独立设备向量，扩展不要求同时保留两套巨大的连续 GPU 基底。
- 原 capped compatibility 内核也接回动态求解器，旧 cap 参数只作分配批量。
  原 `matched-ms-svd-v1` API 拼写保留为动态实现的别名；历史复现应使用旧提交。
- `python-ms-svd-v2` 是新的 Multiset 默认策略。普通 `MsTTNS.evolve` 和 Python 回退入口不变。
  singleset 可显式选择 `python-svd-v2`。
- sweep 异常仍恢复完整原态，错误信息补充节点、指令和 dt。

新增回归用例让 CPU / GPU 的局部求解超过 24 维，比较原 Python 与独立 dense expm；
同时验证重复演化、非连续复数输入、完整空间和 breakdown，以及兼容入口不再硬停止。
V100 第一轮 93 项通过，最终内核含兼容入口回归共 95 项通过、2 项需要双 GPU 分配的检查跳过。
最终构建 / 检查作业 523914。
补充判据回归 523923 的 CPU / GPU 两项检查通过，确认小时间区间依然先比较
m=5 / m=7 近似，不会退回旧的 residual 提前终止。

## 三方协议

完整模型仍为 25 站点、每声子 128 维、g=4、Hamiltonian 跃迁系数 -1，
χ=80/128、dt=0.05、100 个物理步到 tω0=5。首步 10 个对数子步，总计 109 次完整 sweep。
复用原先逐张量冻结、通过等距性与独立真空重叠检查的同一组初态。

三方保留共同的固定 rank SVD、前向后序 / 逆序反向 TDVP 遍历、全部 set 与 Hamiltonian 块。
Python 只适配 SVD / 遍历并被动记录局部调用，不替换 `expm_krylov`、不修改其容差和动态增长。
因此这里的“原生收敛”不等同于整个 Python 程序完全不作实验配置。
pyTTN 从固定上游 `72dc190cf82184d0cde2f8928c866d495e606465` 干净副本构建：
`expmv.hpp` 与 `tdvp_engine.hpp` 校验为上游原始字节，未插入 matched helper 或 callback。
保留其 krylov_dim=24、expmv_tol=1e-10 和原生局部子步处理，不要求与 Python 有相同 matvec 次数。
V100 仍通过公开 API 将不支持 sm70 的 FP64 grouped tile 路由到 cuBLAS；数学精度不变。
Python 3.8 annotation、optional logging 与缺失标准头的兼容修补不涉及数值算法。

每个 χ 的三方在同一单卡 V100-PCIE-32GB、同一个 CPU 核心顺序运行。
两组均统一使用 managed memory，以支持不设固定上限的 Lanczos 增长；
驱动隐式分页不计入显式传输计数，但包含在端到端实测时间中。
两组正式计时顺序执行，以避免本任务的分页竞争。
端到端计时包含启动子步、演化、每步占据数 / RMSD、GC、进度与定期 HDF5 输出，
构模、初态导入和独立全态导出 / 核验另计。

核验 101 个时间点的全部占据数、范数、RMSD，以及整个末态的电子-声子波函数重叠。
Python 与 C++ 核对完整局部调用顺序；pyTTN 保留原控制流，不为了相同 trace 改写其 expmv。
尚未完成的作业不产生可接受性能图，不用短轨迹外推 100 步耗时。

## 文件与运行目录

入口：`scripts/amttn_multiset/run_original_convergence.py`。
核验：`validate_original_convergence.py`。
构建 / 配对执行：`wei_dynamic_*.sh`。
独立 V100 目录：`/home/225010024/renormalizer-cpp-audit/amttn-native-convergence-20261206`。
独立解释器：该目录的 `venv/bin/python`，每个构建 / 测试脚本先执行环境验证。
原始数据、初态、图像、环境和二进制保留在忽略目录 / 服务器，不进入 Git。

2026-12-06 提交记录：原生收敛三方小模型 523915（常规显存）与 523916（managed）均通过，
三方相对独立 dense expm 的误差约为 Python 4.07e-14、C++ 2.64e-14、pyTTN 2.07e-12。
最初 χ=80 的驻留显存试跑 523917 已完成 25 个物理步，Krylov 最大维数实际达到 39，
越过旧第 19 步停止点和旧 24 维上限，逐步范数检查通过。
第 23 步附近实测显存使用 28,940 MiB / 32,768 MiB；为后续动态增长留出主存承接能力，
本任务主动取消该诊断片段，将 χ=80 三方也统一改为 managed memory 从共同初态重测。
这次取消不是数值不收敛，片段没有当作完整 100 步结果。
当前正式 100 步为 523934（χ=80，managed）与 523918（χ=128，managed，等待前者结束）。
每个作业内一种实现失败仍继续检查另两种，避免再次把整个对照链提前中断；
两组全部完成并通过独立全态核验后，523935 生成 CSV / JSON / Markdown / PNG / PDF。
这仅为启动记录，目前没有完整 100 步三方结论。
