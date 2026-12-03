# QN 索引、提取与恢复核心

本页记录 CPU QN 数据整理阶段。后续可选 GPU 分解及驻留 TDVP 见 [GPU_TDVP.md](GPU_TDVP.md)。

日期：2026-12-03。本轮把 QN-SVD/QR/RQ 的数据整理下沉到可选核心；SciPy 数值分解、截断逻辑和 TDVP 算法保持原实现。

结果：32 个小块的 complex128 数据整理热缓存约加速 9.8 倍，完整 QN-SVD 约 1.68 倍、QR 约 1.95 倍；完整 TDVP 的增量收益多数约 0%–7%，没有普遍达到审计的 10% 端到端目标，默认仍为 Python。
SAI GPU 的上传、构建、驻留缓存优化与实际收益另见 [SAI_GPU.md](SAI_GPU.md)。GPU 路径目前继续使用 CPU SciPy 分解；没有把 CPU QN 内核称为 CUDA 分解。

## 改动与数值契约

- `cpp/qn.cpp`：多分量 int64 charge 分组、合法左右 sector 配对、原生 gather、批量稠密恢复。索引和数据尺寸先校验，数据复制段释放 GIL。
- `renormalizer/_core/qn.py`：元数据快照、内容键 LRU，以及纯 Python 的 indexed 路径。相同内容可复用，QN 原位修改会换键；系数、奇异值和分解结果都不进缓存。
- `mps/svd_qn.py`：保留一个数值分解循环，用可选 layout 替换 mask/ravel/take 和逐块恢复。`optimized_svd`、gesdd→gesvd 回退、QR/RQ 方向、完整矩阵补基、奇异值排序和 QN 重排代码保持不变。
- 原生分组先记录 charge 首次出现顺序，再按 Python set 的原有顺序遍历，保证分块顺序与参考一致。完整矩阵随机补基的随机数消费顺序也纳入验证。
- 保留复数 `v = Vh.T` 的返回约定，不额外共轭；保持左右 QN 输出标签的原整数类型与 NumPy 的类型提升规则。
- 先保留紧凑的 U/V 分块，按“主列在前、补充列在后”的原顺序一次性分配和恢复最终矩阵，省去每块稠密恢复列表及后续 concatenate 的复制。

尚未迁移 `eigh_qn`、其他调用者的独立 `blockrecover`、SVD/QR 本身，也尚未把 MPS/TTNS 存储替换成持久 block-sparse 格式。这是审计阶段 3 的索引/数据整理部分。

## 选择与回退

```bash
export RENO_QN_BACKEND=python   # 默认：原参考路径
export RENO_QN_BACKEND=indexed  # 纯 Python 的分组 + 单次恢复路径
export RENO_QN_BACKEND=native   # 显式要求 QN C++ 模块
export RENO_QN_BACKEND=auto     # 可用且受支持时 native，否则参考路径
```

native 支持 CPU NumPy float32/64、complex64/128，含 F 连续、负 strides、未对齐输入及多分量有符号整数 QN。
元数据正规化为 int64；拒绝会溢出的 charge 补值。`svd_qn` 的 auto 对不支持的 metadata/dtype 或 QN 模块缺失回退到原 Python 路径，溢出场景也回退，以保留参考路径行为。低层 `get_qn_layout` 仍对无效元数据严格报错。
显式 native 的无效形状、溢出等错误会抛出，不静默改换算法。

```python
from renormalizer._core.qn import get_qn_layout, qn_native_available
from renormalizer._core.qn import clear_qn_cache, qn_cache_info

# left/right: (dimension, qn_components), total: (qn_components,)
layout = get_qn_layout(left, right, total, backend="native")
blocks = layout.gather(coefficient_matrix)
# 在外部对每个块进行现有数值操作，再组装相同布局的列块：
assembled = layout.assemble(blocks, side="L", full_matrices=False)
```

上述 assemble 示例把提取块按 sector 列顺序拼接并恢复左行位置，不是把系数矩阵恢复到原始全列索引；SVD/QR 适配器用它恢复 U 或 V 的列基。
`layout.records` 是 charge 与索引的元数据；调用方不应修改布局对象的属性。native 内部元数据与返回给 Python 的 records 副本独立。

## 缓存与内存

LRU 最多 64 项，仅对左右 QN 与总 QN 的原始字节总量不超过 64 KiB 的布局缓存。更大布局每次创建而不驻留缓存。
这限制的是缓存项及键的字节数，并非整个缓存的严格字节预算；索引向量和 Python 元数据仍有额外开销。
每次查键需要读取并复制 QN 字节（O(metadata size)），不会依赖可能失效的数组地址。

gather 不生成二维 flat-index 网格，也不把整个非连续系数矩阵先 ravel 复制；它返回独立、连续的合法块。
`svd_qn` 入口保留的原有 reshape 对某些高阶非连续张量仍可能产生复制；这里的改进不等于所有输入都零复制。
本轮 gather 一次持有全部合法输入块；原路径逐块提取。因此不能仅凭恢复阶段减少分配，就声称所有输入的总峰值内存都降低。
组装仍是稠密输出，数值块/输出每次分配；没有通用 workspace 池或输出缓冲复用。
复制过程只读输入并保持 owner 存活，输出独立；执行期间调用方不得在其他线程修改输入数据。同一布局可并发用于不同输入，已用并发 gather 测试验证。

## 构建

沿用已有的 C++17/pybind11 核心构建，新增独立开关，默认 ON：

```bash
cd /curie-home/zengjj/Renormalizer-cpp
cmake -S cpp -B build/native -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE=/curie-home/zengjj/.conda/envs/renormalizer-cpp/bin/python \
  -DRENO_BLAS_LIBRARY=/curie-home/zengjj/.conda/envs/renormalizer-cpp/lib/libmkl_rt.so \
  -DRENO_BUILD_QN_CORE=ON
cmake --build build/native -j 2
cmake --install build/native --prefix /curie-home/zengjj/Renormalizer-cpp
```

`RENO_BUILD_QN_CORE=OFF` 保留已有收缩扩展，仅不编译 QN 类。已在独立构建目录实际构建 OFF 版本并用独立 Python 进程验证：收缩扩展可用、QN auto 成功回退。
旧版本扩展缺少 QN 类时也会被识别；纯 Python 安装流程仍不强制编译 C++。

## pyTTN 参考

按用户补充要求，核对 [llindoy/pyttn](https://github.com/llindoy/pyttn) 的提交 `72dc190cf82184d0cde2f8928c866d495e606465`。

| 源码观察 | 本项目采用或保留的边界 |
| --- | --- |
| [CMakeLists.txt](https://github.com/llindoy/pyttn/blob/72dc190cf82184d0cde2f8928c866d495e606465/CMakeLists.txt) 显式区分 Python bindings、CUDA/OpenMP 和 BLAS/LAPACK，并设置 C++17 | 采用独立 QN 构建开关；本轮保持已有 Python 安装方式和选定 BLAS，避免同时迁移全部后端 |
| [SVD BLAS 实现](https://github.com/llindoy/pyttn/blob/72dc190cf82184d0cde2f8928c866d495e606465/ttnpp/linalg/decompositions/singular_value_decomposition/singular_value_decomposition_blas.hpp) 分离工作区、查询、数据访问及失败回退 | 借鉴数据整理/数值分解分层；本轮继续调用 Renormalizer 的 SciPy 分解和回退。以后迁移 LAPACK 时再设计工作区复用 |
| [decomposition_engine.hpp](https://github.com/llindoy/pyttn/blob/72dc190cf82184d0cde2f8928c866d495e606465/ttnpp/ttns_lib/ttn/orthogonality/decomposition_engine.hpp) 显式区分 gesvd、QR-first、randomised、Gram 等模式 | 这些是不同分解策略，不能为追求速度直接替换本库既有算法；本轮只改索引和字节复制 |
| [residency bindings](https://github.com/llindoy/pyttn/blob/72dc190cf82184d0cde2f8928c866d495e606465/python/ttns/ttn/residency_bindings.hpp) 暴露设备驻留阈值与节点放置策略 | GPU 阶段可参考显式驻留/测量驱动策略；本轮仅 CPU，没有隐藏设备搬运 |

这里是设计对照，未将 pyTTN 实现拷贝进本库，也未用其不同分解策略替换参考算法。

## 验证与性能方法

```bash
cd /curie-home/zengjj/Renormalizer-cpp
export AUDIT_SOURCE_COMMIT=$(git rev-parse HEAD)
sbatch scripts/validate_qn.slurm
```

所有数值工作使用独立开发环境，并先运行 verify_environment。
契约测试逐项对照 Python 输出，覆盖四精度、SVD/QR/RQ、full/economic 模式、多 QN、简并谱、非平衡矩阵补基及随机序列、原位元数据更新、缓存界限、数组所有权、并发和溢出。
端到端回归覆盖已有 MPS/MpDm/TTNS 的 PS/PS2、环境更新、压缩、规范移动和保存恢复。

基准分三层：256×256 的 1/8/32 sector 数据整理、完整 SVD/QR、完整 TDVP 三步。
TDVP 使用 QN 全零的 12 自旋链作控制、显式 U(1) 总 QN=6 的 12 自旋链（bond≤32）和三分子 Holstein（总 QN=1、bond≤5）；MPS/TTNS、PS/PS2 共 12 个端到端案例，连同 18 个微基准共 30 个案例。
U(1) 自旋基中 [0,1] 为局域 charge，sigma_+ / sigma_- 明确标记 -1/+1；验证最终态在其他总 charge 扇区的范数，以及三后端的最终 bond dimension 一致。

每模式预热两次，记录七个 wall-clock 样本并轮换模式顺序。原 Python、indexed、native 使用相同输入和同一 SciPy 分解；路径规划缓存始终 ON，原生收缩始终 OFF。
端到端另测每次清空 QN 缓存后的 native 时间（清缓存操作不计时，但重新建立布局计时）。冷布局创建时间另列，不混作稳态加速。
MKL/SciPy 原有库和线程设置保持一致；CPU 任务分别设置 1/4 线程，并记录实际 MKL 线程数。原始 SciPy 构建为 OpenBLAS，本轮没有替换其分解后端。

原始 JSON/日志在 Curie home 的 `renormalizer-cpp-audit/` 及本地忽略目录 `audit-results/`。
有限的共享节点测试不覆盖 GPU、多 GPU、长时轨迹或所有块尺寸分布；完整分解/TDVP 的收益必须与单独数据整理倍率分开解释。

### 数值一致性与复测

最终作业 443613 中，所测单步数据整理/分解结果与参考逐项相等，12 个三步 TDVP 案例在 native、indexed 和冷 native 模式下与参考的最终态差异均为零，bond dimension 一致；U(1) 自旋链禁戒扇区检查通过。这是本轮输入与运行时的观测，不保证跨 BLAS/平台的逐比特一致。
PS2 的有限 bond 截断仍可能产生约 1e-6 的能量漂移，参考与优化路径相同；这里验证的是重构未增加误差，不能把漂移说成全部消失。

同一 C++ 二进制还在 443610、443611 两个独立作业中测量过，主要 native 收益一致。例如 U(1) TTNS-PS 三步单线程为 334.09→312.59 ms、326.98→306.55 ms，最终为 331.35→309.60 ms。
这两次较早作业的 indexed 路径尚未修正 set(dict)/set(list) 的 sector 顺序差异，因此只作为未变化的 reference/native 的复测证据；主表全部采用最终 443613 数据。

最终 C++ SHA256：`7a8aed56483df19d1e7bf7d15cf7f4c9742f8e6fef0192a921d99d767ddcf5b4`。
基准脚本 SHA256：`45828082c014dfb1022f0cb683527d1b5c0b7a5b3de63e5debd496b957a142c6`。
443613 的两个 JSON 均 complete=true、30 个案例；标准计时样本为 30×3×7×2=1260，另有 12×7×2=168 个冷 native TDVP 样本，及各布局的独立创建样本。
脚本中的 reference 是本分支的 Python 参考路径，数值循环相同，但包含本轮新增的轻量分派/generator 边界；不是切回旧提交的完整进程计时。

GPU 测试也验证了 QN 核心和设备环境缓存的组合，详见独立 GPU 报告。CPU 与 GPU 的绝对耗时来自不同机器与运行时，不直接拿来计算 GPU 相对 CPU 的加速倍率。

## 最终 CPU 实测：443613

源码 a691675，curie-cpu003，affinity [66,67,68,69]；单位 ms，七次样本中位数。
最终版本通过 164 项核心测试（80 项 QN＋84 项已有收缩接口）和 27 项既有数值回归。新增 GPU 存储选项后，作业 443619 又通过同样的 191 项 CPU 测试。

### 单线程微基准

| 案例 | Python | indexed | native | native 倍率 |
| --- | ---: | ---: | ---: | ---: |
| svd_float64_q1 | 15.641 | 15.475 | 15.545 | 1.01× |
| qr_float64_q1 | 4.317 | 4.218 | 4.320 | 1.00× |
| movement_float64_q1 | 0.375 | 0.267 | 0.243 | 1.54× |
| svd_float64_q8 | 2.766 | 2.279 | 2.234 | 1.24× |
| qr_float64_q8 | 1.186 | 0.771 | 0.741 | 1.60× |
| movement_float64_q8 | 0.471 | 0.136 | 0.072 | 6.53× |
| svd_float64_q32 | 3.401 | 2.178 | 1.949 | 1.75× |
| qr_float64_q32 | 2.699 | 1.597 | 1.384 | 1.95× |
| movement_float64_q32 | 0.997 | 0.266 | 0.075 | 13.27× |
| svd_complex128_q1 | 37.866 | 37.614 | 37.663 | 1.01× |
| qr_complex128_q1 | 10.392 | 10.350 | 10.240 | 1.01× |
| movement_complex128_q1 | 0.457 | 0.376 | 0.279 | 1.64× |
| svd_complex128_q8 | 3.549 | 3.029 | 2.971 | 1.19× |
| qr_complex128_q8 | 1.467 | 0.997 | 0.946 | 1.55× |
| movement_complex128_q8 | 0.536 | 0.169 | 0.096 | 5.61× |
| svd_complex128_q32 | 3.777 | 2.460 | 2.254 | 1.68× |
| qr_complex128_q32 | 2.801 | 1.659 | 1.439 | 1.95× |
| movement_complex128_q32 | 1.018 | 0.287 | 0.104 | 9.83× |

### 完整 TDVP 三步

| 案例 | 单线程 Python | indexed | native | 冷 native | 热倍率 | 四线程热倍率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mps_spin12_tdvp_ps | 202.39 | 201.47 | 199.94 | 200.67 | 1.012× | 1.002× |
| mps_spin12_tdvp_ps2 | 291.66 | 289.81 | 288.20 | 289.90 | 1.012× | 1.006× |
| ttns_spin12_tdvp_ps | 252.54 | 248.93 | 246.81 | 247.46 | 1.023× | 1.022× |
| ttns_spin12_tdvp_ps2 | 556.57 | 555.02 | 553.82 | 556.35 | 1.005× | 1.003× |
| mps_spin12_u1_tdvp_ps | 255.90 | 249.98 | 247.23 | 249.27 | 1.035× | 1.031× |
| mps_spin12_u1_tdvp_ps2 | 423.42 | 412.67 | 405.16 | 405.60 | 1.045× | 1.041× |
| ttns_spin12_u1_tdvp_ps | 331.35 | 314.01 | 309.60 | 311.08 | 1.070× | 1.063× |
| ttns_spin12_u1_tdvp_ps2 | 782.25 | 779.01 | 768.78 | 768.29 | 1.018× | 1.017× |
| mps_holstein3_tdvp_ps | 87.97 | 87.10 | 86.90 | 87.68 | 1.012× | 1.020× |
| mps_holstein3_tdvp_ps2 | 111.65 | 109.72 | 109.28 | 110.10 | 1.022× | 1.028× |
| ttns_holstein3_tdvp_ps | 102.15 | 100.73 | 99.83 | 99.72 | 1.023× | 1.020× |
| ttns_holstein3_tdvp_ps2 | 160.71 | 160.44 | 159.24 | 160.93 | 1.009× | 1.009× |
