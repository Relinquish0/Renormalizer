# Renormalizer C++ 迁移架构审计

日期：2026-12-03。算法基线：`875c181d496e6c30dd943562b1d26787e5961181`。
范围：新库当前 Python 实现的全模块静态清单、核心数值路径人工审阅、独立 CPU 基准及 Multiset 分支差异审阅。没有改动 `renormalizer/` 算法文件。
这不是逐行证明，也不代表所有物理模型、GPU 或分布式路径已经运行验证。

## 结论与边界

建议采用 Python 科研接口 + C++ 数值执行层，按“收缩计划执行 → QN 数据组织 → 局部求解 → sweep”逐层迁移。首先测量并减少重复解析、临时数组与主机/设备搬运，继续调用成熟 BLAS/LAPACK。单纯把 NumPy 调用翻译成 C++，没有足够依据保证加速。

当前基线的后端是 `mps/backend.py` 中导入时选定的 NumPy/CuPy 全局状态；没有独立的 `renormalizer/backend/`、JAX/Torch 后端或 `block_env.py`。当前工作分支也没有 Multiset 实现。它在导入的 `feature/R178-multiset` 分支，不能把两份代码的能力混在同一基线上评价。

## 模块覆盖

AST 清单覆盖 126 个 Python 文件、27,499 行；其中非 tests 路径 80 个文件、20,976 行（包含注释和空行）。逐文件入口和行号见 [MODULE_INVENTORY.md](MODULE_INVENTORY.md)，原始 imports/definitions 清单由 `scripts/audit_inventory.py` 生成。

| 层/目录 | 当前职责与依赖 | 迁移处理 |
| --- | --- | --- |
| `__init__.py` | 配置日志/线程并导入 Model、MPS；导入会触发后端初始化 | 保留入口；未来延迟初始化执行上下文 |
| `model/` | Basis、Op/OpSum、量子数、Hamiltonian 项、Holstein/SBM/量化学模型 | 保留 Python；向 native 层导出不可变数值描述 |
| `mps/symbolic_mpo.py`, `mpo.py` | 算符去重、二分图/QR 分解、MPO 数值构造和应用 | 符号层保留；数值应用复用收缩内核 |
| `mps/matrix.py`, `backend.py` | 数组包装、设备转换、精度、tensordot | 第一批接口边界；不先替换全部 Matrix |
| `mps/svd_qn.py`, `lib.py` | QN 分解、截断、左右环境、张量收缩 | 重点迁移候选 |
| `mps/mp.py` | MPS/MPO 共用容器、规范化/压缩、量子数、磁盘溢出与存储 | Python facade 保留，按功能下沉 |
| `mps/mps.py`, `gs.py` | TDVP/传播压缩、DMRG、有效 Hamiltonian、本征求解 | 局部操作稳定后迁移 sweep |
| `mps/mpdm.py`, `thermalprop.py`, `tda.py` | 密度矩阵、有限温度、激发态 | 保留上层；必须纳入兼容性回归 |
| `tn/node.py`, `treebase.py`, `tree.py` | 树拓扑、节点张量/QN、TTNO/TTNS、树环境 | 拓扑先保留 Python，数值层共用核心 |
| `tn/symbolic_ttno.py`, `hop_expr.py` | 符号 TTNO 和有效算符表达式 | Python 编译计划，native 执行 |
| `tn/gs.py`, `time_evolution.py` | 递归优化、VMF、单/双节点 PS | 后于 MPS 局部求解迁移 |
| `lib/krylov`, `davidson`, `integrate` | Lanczos 指数作用、Davidson、内置积分器 | Krylov 优先；保留来源许可证及数值语义 |
| `lib/bipartite_matching` | MPO 构造的图算法 | 无性能证据前保留 |
| `spectra/`, `transport/`, `sbm/`, `cv/` | 光谱/输运/SBM/修正向量工作流 | Python；CV 局部求解后续接入共同算子接口 |
| `property/`, `vibration/`, `vibronic/` | 观测量、VSCF、vibronic 动力学 | Python，作为端到端兼容性用例 |
| `utils/` | 配置、单位、日志、RK 系数、TdMpsJob 驱动与结果输出 | Python，避免 native 直接依赖科研输出格式 |

## 核心调用链

```mermaid
flowchart TD
  A[Python Model / Basis / Op] --> B[符号 MPO / TTNO]
  B --> C[MPS.evolve / TTNS.evolve]
  C --> D[左右或树环境]
  D --> E[hop_expr / opt_einsum 计划]
  E --> F[Krylov / Davidson / IVP]
  F --> G[tensordot / BLAS 数值操作]
  G --> H[QN QR / SVD / 截断]
  H --> D
  C --> I[观测量 / TdMpsJob / 存储]
```

MPS PS 入口在 `mps/mps.py:644`，局部路径在约 1285–1395 行：构造 Environ → hop_expr → Krylov → QN QR → 更新环境 → 反向局部演化。双站点路径约 1424 行开始，加入合并/截断。DMRG 的 `gs.single_sweep` 复用环境和 hop，求解器为直接对角化或迭代本征求解。

TTNS `tree.py:1385` 分派 `time_evolution.py`；PS 递归遍历父子节点，`evolve_0site/1site/2site` 把 reshape/ravel 包在 Python lambda 中交给 Krylov。MPS 与 TTNS 可以共用计划执行、QN 分解和局部求解接口，但树遍历顺序、节点轴语义不能硬套为 MPS 链。

## 数据所有权、设备与缓存

1. `Matrix.__init__` 先 `asnumpy` 再 `np.asarray`。相同 dtype 的 NumPy 输入可能共享存储；不能默认包装即复制。`reshape/transpose` 也可能产生 view。C++ 接口须明确只读借用、拥有存储、别名和生命周期。
2. `TreeNodeTensor.tensor` setter 同样转 CPU，并按全局 backend 精度转换。节点轴约定为 children → physical → parent；需成为稳定元数据。
3. `Environ.write/read`（`mps/lib.py:114`）分别调用 asnumpy/asxp。GPU 环境写回主机、读取回设备的潜在传输边界是源码事实；传输耗时尚未用 GPU 实测。
4. `MatrixProduct` 可把大张量 dump 到磁盘再按需加载。新 storage 不能绕开该能力或在构造时强制加载全部张量。序列化含 tensor、QN、方向、系数等；首轮继续由 Python 做现有 NPZ 兼容存储。
5. `backend.py` 是进程级单例，导入时选设备、设随机种子和精度；多个上下文/设备并发没有独立语义。未来执行上下文应显式拥有 device、dtype、stream、内存池与线程预算，逐步桥接旧 backend。
6. Environ 的缓存和 TTN 父子环境依赖当前张量。计划缓存键必须包含 shapes、strides、dtype、轴/QN 布局和设备；常量张量内容改变时须版本失效，不能只靠对象地址复用。

## QN、分解与数值契约

`svd_qn.py:99` 对稠密系数 reshape，枚举左 QN，用 `qntot - nl` 寻找右块；ravel/take 提取块，调用 SciPy SVD/QR/RQ，再用 `blockrecover` 分配零填充稠密矩阵并 concatenate。QN 分块计算已经存在，持久 block-sparse 存储尚不存在。

必须保留的契约：

- QN 是多分量整数向量，左右加和等于总 QN；不能只实现单个 U(1)。
- 返回的 `v` 是 `Vh.T`，重构用 `(u*s) @ v.T`；对复数再加一次 conjugate 会出错。
- `full_matrices=False` 时全局排序奇异值，并同步重排量子数；简并奇异值的向量不应逐元素比较。
- full matrices、极不平衡矩阵扩展正交基、QR 的 L/R 方向，以及 gesdd 失败回退 gesvd 都是兼容性要求。
- 截断判据、Mmax/percent 与规范中心移动属于算法语义；移植时保持，不能把改变阈值算作性能优化。
- `lib/krylov` 是 Hermitian Lanczos 指数作用，三对角求解仍走 SciPy；有 Python 回调、动态扩容及收敛检测。默认 allclose 容差与 float64 breakdown 阈值需显式记录。首轮不擅自添加重正交或更换停止准则。
- 当前压缩含 assert 下的规范性检查。比较基准须使用相同 `python`/`python -O` 模式，不能靠关闭检查伪造语言加速。

## 性能假设及验证顺序

| 源码证据 | 推断 | 应测/应做 |
| --- | --- | --- |
| `multi_tensor_contract` 每次 split 字符串、构造 set、找轴 | 小张量时 Python 调度可占比高 | 固定收缩路径与执行分开计时；先试计划复用 |
| hop_expr 构造 constants 的 opt_einsum expression | 规划成本和常量预计算与应用不同 | 分开 plan / warmed apply，不重复算为同一热点 |
| QN 提取、零恢复、拼接 | 多小块场景可能受元数据和内存分配支配 | 固定总尺寸改变块数，比较 LAPACK 与包装成本 |
| 稠密 tensordot/SVD 已落到 native 库 | C++ 重写不能消除 BLAS/LAPACK 成本 | 保持 BLAS、线程与布局相同，报告端到端收益 |
| Python 局部算子回调 + 多次 Lanczos | 只移植 Krylov 循环仍可能频繁跨语言 | 让 native Krylov 消费 native plan，避免每次回 Python |
| MPS/TTNS 显式复制、转换和环境更新 | 完整一步收益可能不同于微基准 | 端到端 TDVP、误差和峰值内存一并验收 |

实测数据与方法见 [PERFORMANCE_BASELINE.md](PERFORMANCE_BASELINE.md)。cProfile 的 cumulative 时间会重叠；不能把父子函数时间相加，也不能把 NumPy 函数包装时间全部视为解释器开销。

## Multiset 差异审阅

对比导入 `master` 与 `feature/R178-multiset`（`5bcc0b4`）：新增 `multiset/` 及 `tn/multiset_{ttn,hop_expr,time_evolution}.py`，包含分组/批量收缩、跨 set 算子结构和环境释放；sweep 有细分计时，finally 中 release 与 gc。大量原文件差异仅是执行权限变化，不代表算法重写。

Krylov 分支将 allclose 从默认容差收紧到 rtol=1e-8/atol=1e-10，并用最多 8 个向量逐次扩容。此分支的运行时间、内存和误差不能直接与当前基线混比。后续应抽取代表性 set-pair 数据及不等 bond dimension 情况，先统一比较条件，再决定哪些能力进入 C++ 共同层。生产目录未提交的多 GPU 脚本不属于本次 Git 基线，也未移入新库。

## 工程风险与回归范围

- Python 元数据声称 >=3.6，但固定 NumPy/SciPy 依赖和现行开发环境的可用范围更窄；打包支持矩阵应单独收敛。本次不换构建系统。
- 保持 setuptools Python 安装可用，CMake/pybind11 先作可选扩展；源码安装未构建扩展时必须明确回退。
- vendored Davidson、积分器、Krylov 带来源许可证；迁移时保留 attribution，不以重写文件名删除来源。
- 现有测试包含导入期构造模型/精确参考，测试总时长不等于算法计时；benchmark 必须排除 setup。
- 必须覆盖：四种浮点/复数精度、非连续/负 strides、零大小/单元素、别名、无效 axes/QN、QR/SVD 重构、截断误差、范数/能量、短轨迹、MpDm ancilla、有限温度、非二叉树、保存恢复。
- 本轮测量以 double/complex double、CPU 小中规模为主。GPU、MPI/NCCL、32 位精度、完整业务轨迹、长时内存稳定性是明确待补项，不能据此承诺其性能。

## 分阶段实施与验收

| 阶段 | 交付与目标文件 | 依赖 / 验收 / 停止条件 |
| --- | --- | --- |
| 0：基线固定 | 本报告、清单、基准；补真实 Holstein/Multiset 轨迹 | 固定源码/输入/容差/线程，基准无污染；先复测变异大的案例 |
| 1：可选 C++ 边界 | `cpp/` C++17/CMake，pybind11；只读 TensorView、dtype/shape/stride/owner，显式选择 `_core` | Python fallback；四精度、strides、生命周期、异常映射通过；不替换 Mps/TTNS |
| 2：收缩执行 | 编译后的轴/转置/GEMM plan；`matrix.py` 和 `hop_expr` 可选调用 | 对比相同 BLAS 的 Python 计划复用方案；小中大尺寸测时与临时内存；若收益在噪声内，保留边界但不扩大迁移 |
| 3：QN 核心 | 整数 QN 索引、块表、gather/scatter、分解调度；再引入 block storage | 多 QN、复数 QR/RQ/SVD、简并谱、零块、不等块、截断守恒；先桥接 dense，再消除恢复成本 |
| 4：局部 Krylov/DMRG | native operator.apply + workspace + Krylov；后续 Davidson | 与同容差 Python 比迭代数/残差/范数；避免 matvec 回 Python；局部求解通过后才接 sweep |
| 5：MPS/TTNS sweep | Environment 生命周期、规范中心、节点更新；保留 Python facade | MPS→MpDm→TTNS 顺序；短/长轨迹、能量/观测量、存储恢复；端到端提升可重复且内存不回退 |
| 6：Multiset/QN 整合 | 变长 set/block 元数据、set-pair 计划、批量任务 | 对照独立 Multiset 分支；相同误差和 Krylov 条件；先单设备，后多设备 |
| 7：GPU/分布式 | device-resident storage、stream、CUDA array/DLPack 边界、通信 | 先单 GPU 传输字节和驻留率，再多 GPU 强/弱扩展、通信/计算重叠；明确设备间 ownership |

阶段 1–2 的首个可审阅 PR 应只实现一个已测量的 CPU 环境收缩入口，并附对照 benchmark。阶段 3 不以“调用一次 LAPACK”冒充 block-sparse 内核；阶段 4–5 不同时改变积分器和截断策略。

### 第一版接口草案（仅设计）

```python
# Python 负责确定连接关系、验证输入并选择 reference/native 路径。
plan = _core.ContractionPlan(axes=axes, shapes=shapes, dtype=dtype)
result = plan.execute(inputs, out=None, workspace=None)
```

计划首版只处理 CPU；通过 NumPy buffer 接受 shape/stride/dtype，持有输入 owner 引用。
连续数组只读借用；不支持的 strides 要显式受控复制并记录，不能无声改变 dtype。
输出独立拥有存储；out 参数必须检测大小、dtype、可写性与别名重叠。
释放 GIL 仅发生在完全不调用 Python API 的执行段。异常按 invalid argument / allocation /
linear algebra failure 映射回 Python。显式选择失败时应抛错；自动选择只对未支持能力回退，
不能吞掉数值错误后静默重跑。

QN BlockLayout 后续加入：多分量 charge、各轴方向、sector offset/shape、合法块表和稳定排序。
结构与数据分离，以便不同 set 使用不同维度；同形块可批量执行，不强制 padding 到全局最大维度。
第一版无需公开完整 C++ Mps 类；可先让 Python 把局部数据交给 native 执行，确保旧序列化与 facade 可用。

建议验收门槛是项目目标而非本次实测承诺：代表性核心案例 median 至少改善 20%、完整一步至少改善 10%，跨独立作业复现，峰值内存不显著增加，数值误差不劣于参考。否则先分析复制/布局/线程因素，不继续扩大重写。

用 Amdahl 定律评估可达收益：若真正可优化部分占 p，局部提速 s，则整体上限为 `1 / (1-p+p/s)`。例如 p=0.3、s=3 只有 1.25 倍；这些是假设示例，不能从 profiler 重叠项直接代入 p。
