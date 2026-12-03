# pyTTN 原生实现对照

后续 singleset 工作已完成全程 250 步 C++ 的 FMO 验证，未采用重正交或自适应子步；
见 [初始舍入误差与完整修复结果](FMO_SINGLESET_NATIVE.md)。下文的 20 步 Python 启动方案是前一轮结果。

2026-12-03，阅读用户指定的 [llindoy/pyttn](https://github.com/llindoy/pyttn)，固定版本
`72dc190cf82184d0cde2f8928c866d495e606465`（当日 main）。以下是源码审阅结果，不是 pyTTN 在 SAI 上的性能测量。

## 可以借鉴的工程结构

| 主题 | pyTTN 的具体写法 | 本库对应状态 / 应用方向 |
| --- | --- | --- |
| 存储与副本有效性 | owning buffer 区分 host/device/both/none；`read`、`write`、`read_write` 表达不同访问意图；view 指向根 buffer，局部写入保留其他区域 | 当前 C++ Tensor 已有共享 Storage、独立 Context 和拥有存储的 Python 边界。进一步做双端缓存时应引入明确的有效性状态，而非按需隐式 `asnumpy/asarray` |
| shape 与 capacity | 节点与工作区分别维护逻辑形状和预留容量；容量不足才增长；临时数组可标记 scratch | 当前内存池和连续 Krylov workspace 已减少分配。下一步可将 workspace 从单次求解提升到 sweep 生命周期，并给 Multiset 的每设备工作区统一预算 |
| 设备驻留 | 节点驻留与分解位置分开选择；上下阈值形成滞回区间；允许逐节点实测 placement profile | 本库先保持显式设备选择；未来混合 CPU/GPU 路径应实测阈值，防止节点尺寸变化时来回搬运。不能照抄其默认阈值作为 V100 最优值 |
| Multiset 布局 | 连续 block layout 包含 offset/size/shape/total_size/generation；变长 set 共用布局；selection 由有作用域的 execution context 管理 | 当前 BlockVector 支持异形 set 与多设备，MPS/TTNS 共用 CoupledOperator。后续压紧存储和重用 view 时需以 generation 失效，而不是仅用 shape 或对象地址 |
| 批量执行 | grouped GEMM 预先记录乘积、输出、scatter 和 scratch；部分大操作交给 cuBLAS | 当前 GraphOperator 编译连接关系、复用 shape-only 路径，但仍逐 pair 执行；按同形块批量发射是后续 GPU 优化方向 |

对应源码：

- [CUDA owning buffer](https://github.com/llindoy/pyttn/blob/72dc190cf82184d0cde2f8928c866d495e606465/ttnpp/linalg/backends/cuda/buffer.cuh)
- [buffer view](https://github.com/llindoy/pyttn/blob/72dc190cf82184d0cde2f8928c866d495e606465/ttnpp/linalg/backends/buffer_view.hpp)
- [residency bindings](https://github.com/llindoy/pyttn/blob/72dc190cf82184d0cde2f8928c866d495e606465/python/ttns/ttn/residency_bindings.hpp)
- [block layout](https://github.com/llindoy/pyttn/blob/72dc190cf82184d0cde2f8928c866d495e606465/ttnpp/ttns_lib/ttn/ttn_nodes/block_layout.hpp)、[Multiset node](https://github.com/llindoy/pyttn/blob/72dc190cf82184d0cde2f8928c866d495e606465/ttnpp/ttns_lib/ttn/ttn_nodes/multiset_node_data.hpp)
- [execution context](https://github.com/llindoy/pyttn/blob/72dc190cf82184d0cde2f8928c866d495e606465/ttnpp/ttns_lib/ttn/multiset_helpers/multiset_execution_context.hpp)
- [grouped GEMM plan](https://github.com/llindoy/pyttn/blob/72dc190cf82184d0cde2f8928c866d495e606465/ttnpp/linalg/backends/grouped_gemm_plan.hpp)

## 数值算法方面的重要差异

### 厄米性不是一个未经检查的假设

`tdvp_engine` 根据算子属性及是否存在 source 设置 Hermitian 模式。
`hermitian_krylov_eigensolver` 检查投影 Hessenberg 的反厄米部分相对其最大元素的大小；默认阈值为 `sqrt(epsilon)`。
违反声明会抛出专门异常，该异常不作为一般数值失败吞掉。

本库原 Python 的 `expm_krylov` 默认使用 Hermitian Lanczos，不做相同检查。
pyTTN 的检查利用实际 Arnoldi 投影产生的 Hessenberg。不能检查一个已被实现强制设成实对称的 Lanczos 三对角矩阵，再声称原算子已通过厄米性验证；原三项递推需要另加独立算子检查或实际投影诊断。
FMO 的实际完整 MPO 已测得一对反向跃迁为 12 和 11 cm^-1，因此不能把“沿用旧算法”理解为“已验证算子厄米”。
pyTTN 的区分方式是值得加入的诊断契约；将 FMO 改用非厄米 Arnoldi 则属于算法变更，不能混入当前原算法对比。

源码：[TDVP update engine](https://github.com/llindoy/pyttn/blob/72dc190cf82184d0cde2f8928c866d495e606465/ttnpp/ttns_lib/sweeping_algorithm/update/tdvp_engine.hpp)、[Hermitian projected solver](https://github.com/llindoy/pyttn/blob/72dc190cf82184d0cde2f8928c866d495e606465/ttnpp/utils/iterative_linear_algebra/hermitian_krylov_eigensolver.hpp)。

### Krylov 稳定性与 GPU 同步同时考虑

pyTTN 的 Arnoldi 正交化使用矩阵向量运算；CPU 路径按第一次投影损失判断是否进行第二遍，GPU 路径执行两遍，并把投影系数及范数一起回传，减少逐标量同步。
`expmv` 使用误差估计选择阶数和局部子步，并处理数值失败、尺度和不可靠估计；它不是原 Renormalizer 的相邻结果 `allclose` 停止准则。

因此可以学习“批量读取诊断标量”和“工作区生命周期”，但不能直接把重正交、容差、子步或 Padé 分支套上，再将结果称为仅改变实现语言。

源码：[Arnoldi iteration](https://github.com/llindoy/pyttn/blob/72dc190cf82184d0cde2f8928c866d495e606465/ttnpp/linalg/decompositions/sparse/arnoldi_iteration.hpp)、[expmv](https://github.com/llindoy/pyttn/blob/72dc190cf82184d0cde2f8928c866d495e606465/ttnpp/utils/iterative_linear_algebra/expmv.hpp)。

### 分解需求与分解方法分开

pyTTN 明确记录是否需要奇异值，再决定 QR-only、QR-first/SVD 等路径；截断、保存谱和只需等距矩阵不是同一个请求。
扩充等距矩阵时有明确的补基程序：投影候选标准基向量，必要时再投影一次并检查残差。
其随机化和 Gram 模式也属于显式策略。

当前 Renormalizer 的固定单站点 PS 需要保持既有 QR/RQ、QN sector 和零空间约定。
可以借鉴策略分层和残差检查，不应自动引入随机 SVD、Gram 分解、不同补基或新的截断规则。
这些代码提示应检查 FMO 初态扩维后的小奇异值与子空间敏感性，但尚不能证明它就是本次偏差的根因。

源码：[decomposition engine](https://github.com/llindoy/pyttn/blob/72dc190cf82184d0cde2f8928c866d495e606465/ttnpp/ttns_lib/ttn/orthogonality/decomposition_engine.hpp)。

## 当前 FMO 排查顺序

1. 保留原矩阵、chi=64、dt=160 和原始 Krylov 容差。
2. 将小三对角 eigensolver 与 SciPy 1.10 默认的 `stemr` 对齐；原型最初使用 `stev`。这是兼容性修正，不能预先宣称已解决长时间偏差。[SciPy 1.10 文档](https://docs.scipy.org/doc/scipy-1.10.1/reference/generated/scipy.linalg.eigh_tridiagonal.html)
3. 同时测量：从同一参考态出发的一步误差、各自连续推进的轨迹误差、纯 Python 对 1e-14 初态扰动的响应，以及局部 Krylov 迭代次数差异。
4. 若单步误差小而长期误差放大，进一步检查局部正交性、分解条件和初始扩维子空间；不以放宽验收阈值代替定位。
5. 完整 FMO 未通过数值门槛前，仅报告实测耗时，不把该加速作为已通过验收的生产收益。

本轮阅读未把 pyTTN 的源码复制进数值核心，也未宣称 pyTTN 的多 GPU 性能已经在本环境验证。
这里引用的 Multiset execution context 管理选择集、布局代次和作用域；它本身不是已验证的跨 GPU 调度器。

## 60 步诊断之后的应用判断

driver 对齐后的同态单步误差在第 2/10/20/30/50/60 步约为 3e-14 至 9e-14，局部 Krylov 迭代次数一致。
但连续 CPP/Python 之差在第 60 步为 6.72e-4；纯 Python 的 1.17e-14 初态扰动也放大到 7.91e-4。
因此优先关注初始子空间敏感性有实测依据，不能只凭语言迁移或性能收益判断正确性。

显式的 Python 启动后移交 C++ 模式已通过本例完整验证：保留原算法和全部参数，以 Python 推进初始 20 步、C++ 推进后续 230 步。
末态误差 4.82e-10、完整工作负载加速 1.618 倍，详见 [FMO 结果](NATIVE_FMO_RESULTS.md)。
它仍是兼容性回退配置，与 pyTTN 的重正交、自适应子步等算法性改变分开评估；全程 native 的长时间一致性尚未验收。
