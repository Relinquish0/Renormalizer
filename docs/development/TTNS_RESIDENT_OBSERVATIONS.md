# 驻留 TTNS 占据数观测与三方端到端测量

后续演化工作区与布局优化、最新 GitHub 主线加入后的四方重测见 [工作区与布局报告](TTNS_WORKSPACE_LAYOUT.md)。
本页保留只优化观测边界时的历史结果。

2026-12-05。本轮只优化观测边界，原 singleset 固定秩 SVD、Lanczos、TDVP sweep、模型和初态不变。
新增 `NativeTtns.populations(node, physical_axis=0)`，保留完整独立快照 `to_python()` 和原 Python 路径。

## 观测实现

参考原 pyTTN 基准的设备端 `matrix_element` 调用：观测直接使用驻留态，不为每一步创建整棵 NumPy 快照。
原生 sweep 结束时以根为规范中心，非根节点为等距张量。因此目标节点所在路径以外的分支在
态与共轭态的收缩中约化为恒等矩阵。新实现沿根到目标节点的路径传播约化密度，在 C++ 中执行收缩；
路径和形状在首次观测时缓存，后续绑定当前状态张量，绝不缓存旧数值结果。
这与完整期望值收缩在该规范条件下数学等价；没有裁剪概率、重新归一化或改变张量。
pyTTN 对照源码 `ttns_lib/observables/matrix_element.hpp` 使用 `m_is_identity`、
`has_orthogonality_centre()` 与 `ancestor_indexing()` 选择观测路径，并复用 `matrix_element_buffer`。
本轮借鉴其驻留和规范路径处理方式，新增接口不调用 pyTTN，也不复用其数值结果。

```python
# native 已由 NativeTtns.from_python(..., policy="matched-svd-v1") 构造
native.step(dt)
populations = native.populations(electronic_node, physical_axis=0)
# 需要存档或其他 Python 观测时，仍可显式取得独立快照：
snapshot = native.to_python()
```

5×5 singleset 的电子自由度是一个 25 维物理叶节点。一次返回 25 个占据数，避免分别构建/收缩
25 个投影算子。GPU 仅向主机传回 25×25 complex128 密度矩阵，即 **10000 bytes/observation**；
随后在 CPU 上取对角线。观测的显式 H2D 为 0。
该计数来自自有 Tensor 复制边界，不包含 CUDA 库内部标量或参数，不宣称零 PCIe 流量。

原实现每步 `to_python()` 的整棵树导出及 25 次 Python 观测不再位于新观测循环中。
最终正确性检查仍导出一次完整快照，在工作负载计时之后执行。需要其他 Python 观测时，调用者仍可显式导出。
初始化可从根规范 TTNS 导入；不支持的 QN / 数值算法配置继续使用原 Python API。

## 验证条件

- 同一 `weitang-gpu02`，一张 V100 PCIe 32GB、相同 CPU affinity、单数值线程。
- 每档 chi=64/256/512，在同一 Slurm 分配内依次运行原 Python、驻留观测 C++ Core、pyTTN 匹配版。
- 原 5×5 开边界 Holstein 模型、冻结初态、树结构、固定秩 SVD、12 维 matched Lanczos、dt=0.01、20 步。
- 每步计算全部 25 个占据数；循环端到端计时包含演化、观测、必要的结果搬运、输出和 Python 对象清理。
- 初始化、计划导入、初始观测和额外末态核验单独记录。
- 保持 rtol=1e-6 / atol=1e-8 的占据数门槛、归一化误差 <1e-10、末态距离 ≤1e-6。
- 每条轨迹核对 3960 次局部求解的节点/维数/时间方向；原生阶段禁止 Python sweep/Krylov/SVD。
- 新观测在 CPU/GPU 小树上与独立 Python RDM 对角线比较，包含复数状态及 sweep 后状态；12 项基础检查通过。
- 每配置一次完整三方测量，顺序固定，不提供跨作业重复测量置信区间。

## 结果

含每步占据数的 20 步端到端实测（秒）：

| chi | 原 Python | 驻留观测 C++ Core | pyTTN |
| ---: | ---: | ---: | ---: |
| 64 | 40.520 | 15.507 | 19.935 |
| 256 | 163.577 | 117.368 | 123.654 |
| 512 | 608.788 | 465.289 | 379.925 |

这是同分配内新测量，每档只有一次三方完整运行；不将旧分配上的绝对时间作为本轮比值分母。

C++ 相对同组 Python 的端到端加速为 **2.613× / 1.394× / 1.308×**。
相对同组 pyTTN 为 **1.286× / 1.054× / 0.817×**；因此 chi=512 的 pyTTN 仍更快。
这里最后一个比值小于 1，不能称为 C++ 加速。chi=512 剩余差异主要已在演化计时中，
本轮没有进一步分摊到 SVD、Lanczos、收缩或设备分配。

| chi | Python 20 次观测（s） | C++ 20 次观测（s） | pyTTN 20 次观测（s） | C++ 占据数最大绝对差 |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 11.834248 | 0.007667 | 0.058160 | 1.19007e-11 |
| 256 | 21.728176 | 0.006465 | 0.058452 | 2.75047e-12 |
| 512 | 72.513819 | 0.009582 | 0.059741 | 3.55794e-12 |

全部 21×25 时间点占据数、归一化、树结构和局部求解序列检查通过。
C++ / pyTTN 相对 Python 的完整末态距离最大均为 2.10734e-8（overlap 差法有相消底噪）。
每次原生观测传输记录均为 H2D=0、D2H=10000 bytes；20 个演化后的观测共 200000 bytes。
收集脚本断言每份 C++ 结果只有一次完整快照，发生在计时循环之后的最终核验阶段。
正式作业 523564/523565/523566 与核验 523567 均为 COMPLETED / 0:0。

前一轮历史 C++ 含快照观测耗时为 27.519 / 141.625 / 538.932 s；本轮为 15.507 / 117.368 / 465.289 s。
它们来自不同分配，不能作为严格同卡成对消融的加速比；本轮表格中的三方比值来自同分配重测。
直接观测时间与搬运计数支持新接口确实去掉了大部分观测边界开销。

## 复现与产物

独立目录 `/home/225010024/renormalizer-cpp-audit/ttns-observations-20261205`；其中 `repo` 和 `venv`
是新建的开发副本与环境，不写入旧基准或生产环境。显式解释器为该目录 `venv/bin/python`，数值运行前验证 editable prefix。
复用只读 `lattice5-matched-20261203` 模型、匹配版 pyTTN 与参考 Python，及 `lattice5-rank20-20261203` 冻结初态。
构建作业 523561，单元检查 523562，短轨迹 523563；正式三方作业 523564/523565/523566，末态核验 523567。
被测二进制 SHA256：`19bc1c9d46961888f548049f8fcbefe1776e7d4ed61d6fde41a55c6dceeedeb2`。
原始状态和结果在远端 `results/<job>/`。本地忽略目录 `audit-results/ttns-observations-20261205/` 保存摘要与图，不进入 Git。
实现提交 `ddacf88`；驱动通过 `--resident-populations` 显式启用，原快照观测分支仍保留。
复现脚本在 `scripts/ttns_observations/`，位置参数为 chi、步数、逐步观测开关。
本地可读副本另放于 `C:\Users\ADMIN\Documents\ChatGPT\renormalizer-cpp\audit-results\ttns-resident-observations-20261205`。
