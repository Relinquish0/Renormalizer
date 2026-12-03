# TDVP 收缩路径规划复用

本页记录 CPU 阶段的设计与测量。后续 CuPy 规划缓存及 GPU TDVP 验证见 [GPU_TDVP.md](GPU_TDVP.md)；下文 CPU 数据仍对应所列原提交。

目标：减少 MPS/TTNS 每次 sweep 重复的 opt_einsum 路径搜索与执行计划构造，保持 TDVP、Krylov、QN 分解、截断、规范中心移动和积分容差不变。

结论：两次独立 Curie 作业中，单线程 TTNS 完整 TDVP 热缓存约加速 1.48–1.61 倍，连续五步从冷缓存开始仍约加速 1.4–1.5 倍；已达到审计中的端到端改善目标。MPS 单线程改善较小，多线程部分案例回退，不能将 TTNS 的倍率推广到所有 TDVP。

最终验证源码为 `548dfcfd5c570a5bc5bf1fe041c9e8d96c656539`；之后提交只补充文档。
作业 443596、443597 均 COMPLETED，分别用时 4:50、4:58；每次通过 26 项专项测试和 27 项既有回归（54 项未选择）。两次共 12×3×9×2×2 = **1296 个无 profiler 计时样本**。
最终四个 JSON 均 complete=true；基准脚本 SHA256 为 `3cd8f04d7da54e73c0a3144c8d094977b344e8c607b946b5f564cbef3ecc55b9`。

最大最终态相对差异约 `1.6e-14`；两种缓存模式与关闭缓存的参考一致到双精度舍入误差量级。既有参考轨迹、保存恢复及单/双站点测试也通过，但未声称逐比特相同。
四线程 12 自旋 MPS 五步在第二次作业中热缓存耗时从 526.74 ms 增至 569.46 ms（约慢 8.1%）；该配置建议保留关闭开关并按实际负载复测。TTNS 四线程两次均有端到端收益。

## 实现边界

修改集中在 `renormalizer/mps/oe_contract_wrap.py`，MPS 与 TTNS 的原有调用点继续通过同一个包装器。
已在现有固定依赖 opt_einsum 3.3.0 上验证；升级该依赖时应重跑这些契约与端到端测试。

1. **即时环境收缩**：对 CPU NumPy 输入，用归一化后的表达式与形状编译没有 constants 的 ContractExpression。缓存的对象只有收缩元数据，每次调用仍传入全部当前数组，因此不会缓存环境数值。
2. **有效 Hamiltonian 表达式**：只缓存 contraction path；每次构造新的表达式并绑定当前 constants。不能复用上次含环境张量的 ContractExpression，否则 Krylov 会使用过期环境。
3. **标签归一化**：先由原 parser 解析 interleaved、implicit output 和 ellipsis，再按首次出现顺序映射标签。保持操作数、轴及输出顺序，去掉对象 id 和标签拼写对缓存复用的影响。
4. **有界元数据缓存**：两类缓存各最多 256 项；键含表达式、全部输入形状、CPU 数组 dtype/strides、optimizer、memory_limit、use_blas，常量表达式还含 constants 的位置。运行时输入占位符没有 dtype/strides，因此路径缓存记录为 None；它只控制形状规划，不缓存运行时数值。
5. **纯形状占位符**：`tn/hop_expr.py` 原先创建 `np.empty(x_shape)` 仅供 parser 获取 shape；现在使用只含 shape 的描述，消除这次随局部态尺寸增长的分配。

默认仍沿用原来的 optimal/dp/auto 等规划选择策略。第一次遇到某个缓存键仍执行同种搜索。
归一化或最优路径并列时的选择可能改变浮点归约次序，要求数值一致而非逐比特相同；未改变物理/数值算法。
显式路径、自定义 optimizer、随机优化器（包括 auto-hq）、特殊执行 kwargs 保留原分支，不做缓存。
CPU 以外的即时收缩和带非 NumPy 常量的表达式也保留原分支；没有增加设备数据搬运。

shape-only 表达式的路径本身与执行设备无关；但本轮所有实测均为 CPU，GPU 性能与完整行为尚未验证。

## 控制与观测

本分支默认开启适用范围内的路径缓存；关闭可恢复原来的规划方式：

```bash
export RENO_OE_PATH_CACHE=0
```

启用使用 `RENO_OE_PATH_CACHE=1`。它与 `RENO_CONTRACTION_BACKEND` 独立；本轮性能验证始终把后者设为 `python`，没有混入上一阶段 native 内核的收益。

```python
from renormalizer.mps.oe_contract_wrap import clear_path_cache, path_cache_info
print(path_cache_info())
clear_path_cache()
```

缓存不持有 NumPy 数组、TreeNode、TTNS 或 TTNO。线程并发使用不同数组时独立执行；LRU 允许并发首次 miss 时重复规划，但不会共享数值结果。建议在任务边界清理缓存，避免把并发清理时的统计数当作单任务统计。

## 验证设计

专项测试覆盖：四精度、C/F/负 strides、ellipsis、广播、对角/标量/零维度、隐式输出、标签重命名、out、shape/dtype/layout/规划选项失效、常量原位更新后的重新绑定、弱引用释放、LRU 容量、并发及关闭开关。针对 TTNS shape-only 解析，用禁止 np.empty 的测试确认没有大数组占位分配。

既有回归选择 TTNS/MPS/MpDm 的 TDVP-PS/PS2、树环境/算符、规范移动、压缩与保存恢复。它覆盖单/双站点路径、ancilla、非二叉及多物理轴树、QuTiP 参考轨迹；没有更改测试容差。
此前一次宽泛回归包含 VMF 用例，耗时较长而中止，不能计为 VMF 通过；本轮不声称覆盖完整测试套件或 VMF 长时稳定性。

## 端到端基准方法

`scripts/benchmark_path_cache.py` 使用相同随机种子和初态，比较：

- `off`：禁用路径缓存，原有规划/执行方式。
- `cold`：每次完整演化前清空两类缓存，计入清理及首次搜索开销；演化内部允许复用。
- `warm`：已预热缓存，仍重新复制初态并创建每步需要的环境/有效算符。

三种模式共同使用新的 shape-only 占位符，因而此 A/B 比较隔离的是路径缓存收益；没有把消除占位大数组分配的收益混入倍率。`off` 是本分支禁用缓存的参考路径，并非重新检出旧提交运行。

每种状态预热 2 次，9 个独立 wall-clock 样本；轮换三种状态的执行次序。分别测 1 步和连续 5 步 TDVP-PS，dt=0.01；包含初态复制、全部环境更新、局部求解、分解与默认归一化，不含模型/初态构造。

负载为 8/12 自旋 Heisenberg（最大 bond 16、默认自旋 QN=0）和三分子 Holstein（每个振动模式 2 个基态、最大 bond 5、总 QN=1）；各有 MPS 和 binary TTNS。总共 12 个案例。
校验启用/关闭缓存的最终态差异、范数及能量；这里与关闭缓存的参考对照，并不把受限 bond 的演化声称为精确演化。

每个配置另做 cProfile 与 cache_info 采集，和计时分开。热缓存仍可能调用 contract_path 解释显式路径，不能把函数调用次数当作昂贵 optimizer 搜索次数；应同时看缓存 miss 与 optimizer 子调用。

通过 Slurm CPU 分区申请 4 CPU/8G；分别配置并记录 MKL 实际 1/4 线程及 affinity。共享节点负载和跨 NUMA 的影响仍存在；结果只代表这些负载和配置。
源代码版本、基准脚本哈希、全部样本及 profiler 输出保存于 JSON。测试生成文件放在仓库外的作业目录。

## 复现

```bash
cd /curie-home/zengjj/Renormalizer-cpp
export AUDIT_SOURCE_COMMIT=$(git rev-parse HEAD)
sbatch scripts/validate_path_cache.slurm
```

任务先运行 `scripts/verify_environment.py`，全程使用
`/curie-home/zengjj/.conda/envs/renormalizer-cpp/bin/python`。
原始结果在 `/curie-home/zengjj/renormalizer-cpp-audit/path-<job>-t<threads>.json`；本地副本在 Git 忽略的 `audit-results/`。
正式结果必须 complete=true 且包含 12 个案例。

## 规划复用证据与限制

在作业 443596 的单线程 12 自旋 TTNS 单步中：

- 原路径需要处理 112 个环境收缩表达式和 46 个有效算符表达式。
- 冷缓存时，环境表达式产生 49 次 miss、63 次 hit；常量表达式的路径产生 13 次 miss、33 次 hit。
- 随后的热缓存步新增 112 次环境表达式 hit 和 46 次路径 hit，两个缓存均没有新增 miss。
- 同一对照中，关闭、冷缓存和热缓存的 Krylov 调用数均为 46；局部求解次数没有减少。热缓存只省去重复的规划工作。
- 热缓存 cProfile 中主要成本已转到实际收缩、Krylov 与 wrapper/索引解析；不能将 profiler 时间当作正常 wall-clock，也不能把父子 cumulative 时间相加。

这证明复用的是规划而非数组结果。源数组修改、常量重新绑定和弱引用释放测试同时检查了数值与所有权。
有界缓存只限制条目数，不是严格按字节数限额；本轮没有宣称减少所有算例的总峰值内存。

MPS 单线程热缓存收益较小（约 6%–8% 的倍率改善），单步冷缓存可能略慢；新增 key/解析开销需要通过重复使用摊薄。
TTNS 连续五步即使从冷缓存开始也获益，因此加速不只存在于人为预热条件。
这些是小中规模 CPU 任务结果，不能外推为大型 GPU/Multiset 的速度，也不能取代 VMF 或长时间科学轨迹的专项验证。

## 作业 443596：单线程端到端结果

源码 548dfcf，curie-cpu001，MKL 2023.1 实际 1 线程，CPU affinity [0,1,101,119]。单位 ms，时间为 9 次样本的中位数。
倍率为 off/warm，减时比例为 1-warm/off；两者不是同一百分比。

| 案例 | 关闭缓存 | 冷缓存 | 热缓存 | 热缓存加速 | 减时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mps_n8_steps1 | 44.64 | 45.67 | 41.76 | 1.07× | 6.5% |
| mps_n8_steps5 | 214.76 | 206.77 | 201.34 | 1.07× | 6.3% |
| ttns_n8_steps1 | 78.05 | 67.21 | 49.78 | 1.57× | 36.2% |
| ttns_n8_steps5 | 386.79 | 263.13 | 243.20 | 1.59× | 37.1% |
| mps_n12_steps1 | 72.49 | 72.63 | 68.30 | 1.06× | 5.8% |
| mps_n12_steps5 | 356.23 | 340.06 | 335.47 | 1.06× | 5.8% |
| ttns_n12_steps1 | 136.25 | 111.84 | 91.78 | 1.48× | 32.6% |
| ttns_n12_steps5 | 638.49 | 451.96 | 425.26 | 1.50× | 33.4% |
| mps_holstein3_steps1 | 32.06 | 33.14 | 29.93 | 1.07× | 6.6% |
| mps_holstein3_steps5 | 154.91 | 147.09 | 143.54 | 1.08× | 7.3% |
| ttns_holstein3_steps1 | 55.88 | 48.45 | 34.71 | 1.61× | 37.9% |
| ttns_holstein3_steps5 | 273.32 | 185.38 | 169.69 | 1.61× | 37.9% |

## 作业 443596：四线程结果

MKL 实际 4 线程，使用相同 affinity 与输入；单位 ms。共享节点及跨 NUMA 条件下，勿将其视为最佳线程配置。

| 案例 | 关闭缓存 | 冷缓存 | 热缓存 | 热缓存加速 |
| --- | ---: | ---: | ---: | ---: |
| mps_n8_steps1 | 53.14 | 54.28 | 49.78 | 1.07× |
| mps_n8_steps5 | 260.55 | 249.98 | 238.26 | 1.09× |
| ttns_n8_steps1 | 85.34 | 75.43 | 57.78 | 1.48× |
| ttns_n8_steps5 | 446.71 | 324.34 | 305.23 | 1.46× |
| mps_n12_steps1 | 107.54 | 107.49 | 103.14 | 1.04× |
| mps_n12_steps5 | 522.13 | 529.90 | 521.00 | 1.00× |
| ttns_n12_steps1 | 176.14 | 150.74 | 129.74 | 1.36× |
| ttns_n12_steps5 | 762.52 | 575.70 | 549.11 | 1.39× |
| mps_holstein3_steps1 | 33.32 | 34.43 | 31.17 | 1.07× |
| mps_holstein3_steps5 | 158.01 | 150.78 | 146.82 | 1.08× |
| ttns_holstein3_steps1 | 56.13 | 48.88 | 35.50 | 1.58× |
| ttns_holstein3_steps5 | 282.10 | 195.46 | 179.77 | 1.57× |

## 独立复测：443597（单线程）

与首轮使用相同源码、脚本、节点与 affinity；再次通过 26 项专项测试、27 项既有回归。单位 ms。

| 案例 | 关闭缓存 | 冷缓存 | 热缓存 | 热缓存加速 |
| --- | ---: | ---: | ---: | ---: |
| mps_n8_steps1 | 44.03 | 45.78 | 41.34 | 1.07× |
| mps_n8_steps5 | 208.21 | 199.20 | 194.88 | 1.07× |
| ttns_n8_steps1 | 76.58 | 65.73 | 48.66 | 1.57× |
| ttns_n8_steps5 | 382.30 | 260.67 | 240.81 | 1.59× |
| mps_n12_steps1 | 72.05 | 72.19 | 67.64 | 1.07× |
| mps_n12_steps5 | 352.19 | 335.66 | 331.08 | 1.06× |
| ttns_n12_steps1 | 127.17 | 108.59 | 85.12 | 1.49× |
| ttns_n12_steps5 | 632.50 | 445.97 | 421.17 | 1.50× |
| mps_holstein3_steps1 | 31.34 | 32.69 | 29.22 | 1.07× |
| mps_holstein3_steps5 | 151.45 | 144.83 | 141.07 | 1.07× |
| ttns_holstein3_steps1 | 54.75 | 47.93 | 33.97 | 1.61× |
| ttns_holstein3_steps5 | 272.31 | 183.86 | 167.44 | 1.63× |

## 独立复测：443597（四线程）

| 案例 | 关闭缓存 ms | 冷缓存 ms | 热缓存 ms | 热缓存加速 |
| --- | ---: | ---: | ---: | ---: |
| mps_n8_steps1 | 66.52 | 65.63 | 61.79 | 1.08× |
| mps_n8_steps5 | 333.92 | 313.72 | 324.76 | 1.03× |
| ttns_n8_steps1 | 102.17 | 84.54 | 69.75 | 1.46× |
| ttns_n8_steps5 | 432.80 | 322.51 | 301.98 | 1.43× |
| mps_n12_steps1 | 130.07 | 130.85 | 125.87 | 1.03× |
| mps_n12_steps5 | 526.74 | 583.22 | 569.46 | 0.92× |
| ttns_n12_steps1 | 183.20 | 165.41 | 135.75 | 1.35× |
| ttns_n12_steps5 | 833.85 | 612.11 | 595.04 | 1.40× |
| mps_holstein3_steps1 | 34.01 | 35.49 | 31.95 | 1.06× |
| mps_holstein3_steps5 | 165.34 | 158.03 | 155.19 | 1.07× |
| ttns_holstein3_steps1 | 58.07 | 50.70 | 37.39 | 1.55× |
| ttns_holstein3_steps5 | 287.36 | 198.49 | 182.33 | 1.58× |
