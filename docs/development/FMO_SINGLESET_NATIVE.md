# Singleset FMO：chi=64 全程 250 步 C++ 验证

2026-12-03，SAI 作业 **3223390**，节点 `4v100n11`，单张 Tesla V100-SXM2-32GB。
原 Python 与 C++ 在同一分配中依次完成 250 步。**C++ 路径没有 Python 启动步骤，完整轨迹通过预设验收门槛。**
本轮范围仅为 singleset；没有推进 Multiset 功能。

后续 chi=32 / 128 的完整配对测量见 [补充验证报告](FMO_CHI_SCALING.md)。

## 结果

| 范围 | 原 Python | 全程 C++ | 加速 |
| --- | ---: | ---: | ---: |
| 250 步演化，包含 C++ 快照导出 | 644.248 s | 413.138 s | **1.559×** |
| 250 步观测 | 405.720 s | 396.027 s | — |
| 输出函数 | 1.079 s | 1.154 s | — |
| 演化＋观测＋输出 | **1051.577 s** | **810.804 s** | **1.297×** |
| 初始化，含初态观测与冻结态读写 | 8.690 s | 8.866 s | — |
| C++ 导入及一次性计划准备 | — | 0.189 s | — |

完整工作负载耗时下降约 **22.9%**；纯演化下降约 **35.9%**。
没有删去第一步、观测、输出或慢样本。模型构建、初始导入及额外正确性核验与循环计时分开记录。
这是一次完整配对测量，不提供跨作业重复测量的置信区间，也不与前次不同节点的绝对耗时交叉比较。

完整检查结果：

- 原生步骤 **250**，Python 演化步骤 **0**，启动回退步骤 **0**。
- 原生阶段禁止调用 `Mps.evolve` 和 Python `expm_krylov`，误调用会直接使任务失败。
- `comparison.json`：`complete=true`、`numerical_passed=true`、`all_native_execution=true`。
- 全部 **251** 个时间点的 energy、electron occupation、phonon occupation、bond entropy，最大逐值差均为 **0**。
- 两份 `trajectory.npz` 的 SHA256 完全相同。
- 末态 **252/252** 个张量逐值相同，形状与 bond QN 标签相同。
- 差态经 QR 后的范数为 `9.3361e-15`。张量已逐值相同，这个非零数是差态构造/QR 的数值底噪，不是测得的轨迹偏离。

验收阈值没有放宽：态差上限 1e-6；观测量 rtol=1e-6 / atol=1e-8；energy atol=1e-9。

## 初始误差如何被放大

逐操作诊断作业 **3214101** 在原 Python 首步的相同输入上重放 C++ 内核，共 1006 次局部求解。
相同输入的 C++ 与 SciPy QR/RQ 所得 U/V **逐值相同**，说明不能把偏差直接归咎于 QR 数学实现不同。
差别主要在 QR 之前的浮点计算路径。

一个明确的放大点是第 6 次局部求解（从零计数，单站点系数形状 `63×8×64`）：

| 项目 | 测量值 |
| --- | ---: |
| QN=0 块形状 | 256×33 |
| 最大 / 最小奇异值 | 0.99999336 / 3.1674e-17 |
| 低于 `eps × 最大奇异值` 的奇异值数 | 17 |
| 原生/参考局部 Krylov 输出差 | 1.9177e-15 |
| 随后的正交子空间差 | 2.7154e-5 |

初态扩维形成了近低秩的 QN 块。这里不同的等价重排会注入舍入差，随后影响 QR 选择的弱子空间。
此前的纯 Python 微扰对照也表明 1e-14 量级输入变化可被轨迹放大。
本轮解决的是**后端间浮点执行路径不一致**，没有把原算法改成新的稳定化方法，也没有消除模型对任意初态微扰的敏感性。

## 实现修正

1. **归约与递推顺序。** 匹配 CuPy 12.3 的复数模长平方/求和、内积、复数除法，以及“分别乘、相加、再相减”的 Lanczos 递推。保持原停止准则和 breakdown 阈值。
2. **小矩阵投影。** 保持 SciPy 的 `stemr`，并匹配 NumPy 混合实矩阵/复向量乘法的 C-order 转换与 row-major GEMV。仅改成相同 eigensolver 还不足以消除差异。
3. **收缩计划。** 记录原 opt_einsum 的操作数、归约轴和中间输出顺序；环境更新则单独沿用原 `multi_tensor_contract` 手写路径，不能把两者混为同一种执行顺序。计划只在导入时准备，本例共 164 个元数据计划。
4. **布局边界。** 匹配 C/F 连续数组与一般主机视图传入 CuPy 时的布局选择；保留必要的 Fortran 布局。BlockSparseTensor 的恢复布局、reshape、共轭及 GEMM 转置选项随之保持一致。

参考的原始实现包括 CuPy 12.3 的 [norm](https://github.com/cupy/cupy/blob/v12.3.0/cupy/linalg/_norms.py)、
[张量乘法](https://github.com/cupy/cupy/blob/v12.3.0/cupy/_core/_routines_linalg.pyx)、
[逐元素算术](https://github.com/cupy/cupy/blob/v12.3.0/cupy/_core/_routines_math.pyx)，以及
[SciPy 1.10 的三对角求解约定](https://docs.scipy.org/doc/scipy-1.10.1/reference/generated/scipy.linalg.eigh_tridiagonal.html)。

后续局部重放作业 **3220477** 的 9 个捕获案例中，修正路径的 Krylov 输出与 Python 全部逐值相同。
作业 **3222184** 的前 20 步检查点（1、2、5、10、20）均有 252 个张量逐值相同，所有局部迭代次数相同。
首步差态范数与“参考态减去自身”的计算底噪也相同。

## 没有改变的科学设置

- 原 `example/fmo.py`，只按要求将 chi=32 改为 chi=64；35 个声子模式/分子、252 个 sites。
- dt=160、总时间=40000、250 步；原耦合矩阵和同一个冻结初态。
- 原单站点 TDVP-PS、QR/RQ、Krylov rtol=1e-5 / atol=1e-8 与原归一化流程。
- 没有对称化矩阵，没有改初态扩维系数，没有新截断、重正交或自适应子步。

原例的 MPO 存在此前记录的 12/11 cm^-1 不对称项；本次验收验证的是对原程序的数值一致性，不是把该模型重新认定为厄米。

## C++ 与依赖边界

`arithmetic="reference"` 是显式、可选的 singleset MPS 模式。整个 TDVP 步、局部算子、Krylov 和 QR/RQ 在 C++ 中执行，sweep 内没有 Python 数值回调。
模型准备、一次性整数/收缩计划编译和观测接口仍由 Python 提供。

为复现原有舍入路径，此模式直接调用已安装库的**原生**入口：CuPy 的 CUB 二进制函数、NumPy 的 ILP64 OpenBLAS 和原生复指数，以及既有 SciPy LP64 LAPACK。
这不是在 C++ 中回调 CuPy/NumPy 的 Python 函数，也不是把 Python 演化计入原生步骤。

目前显式校验 **CuPy 12.3.0、NumPy 1.24.3、V100/sm70**，并检查所需原生符号；CUB 入口属于版本相关的内部 ABI。
更换这些依赖或硬件需重新验证，不能将本例逐值一致外推到其他版本。旧二进制会提示重新构建。
适配器默认不参与构建；普通 Python API、Python 回退和 `arithmetic="standard"` 保留。
本模式尚不覆盖 MpDm；没有为 Multiset 启用它。

```bash
cmake -S cpp -B build/engine \
  -DPython_EXECUTABLE="$DEVELOPMENT_PYTHON" \
  -DRENO_BLAS_LIBRARY="$SCIPY_LP64_BLAS_LIBRARY" \
  -DRENO_BUILD_CUDA_ENGINE=ON -DRENO_REFERENCE_ARITHMETIC=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_BUILD_TYPE=Release
cmake --build build/engine -j2
cmake --install build/engine --prefix "$DEVELOPMENT_CHECKOUT"
```

调用：

```python
state = NativeMps.from_python(mps, mpo, device=0, arithmetic="reference")
for _ in range(250):
    state.step(160)
    snapshot = state.to_python()
```

精确复现测试选择：

```bash
RENO_NATIVE_ARITHMETIC=reference FMO_NATIVE_STARTUP=0 FMO_REQUIRE_ALL_NATIVE=1 \
  sbatch --partition=4V100,8V100V0 --time=02:00:00 scripts/benchmark_fmo_native.slurm
```

也可运行 `sbatch scripts/benchmark_fmo_singleset.slurm`；该入口固定 250 步、零 Python 启动和全原生验收要求。

运行环境固定 `PYTHONHASHSEED=0`、单 CPU 数值线程、FP64/complex128，并关闭参考 Python 路径的额外规划/QN/环境驻留优化。

## 验证与产物

- SAI **3223167**：36 项现有 singleset 核心检查、12 项参考算术检查通过；未运行 Multiset/Coupled 测试。
- Curie **445195**：2 项 singleset Python 回退/旧扩展提示检查通过。
- `RENO_REFERENCE_ARITHMETIC=OFF` 独立构建成功；按正常 NumPy/SciPy 依赖加载后导入成功，显式请求未构建特性会报错。
- 其后的格式整理验证了 Python AST、C++ 非注释/空白文本一致，没有改变被测算术。

原 Python 提交：`875c181d496e6c30dd943562b1d26787e5961181`。
被测 native 提交：`624dbb1053ec075c7df26f8d35d644a3f5fb5d6e`。
原生二进制 SHA256：`dc43de05cd341e93b529a7c00a137606f6be545064aad7bc56034c0d8fb2cd8c`。

SAI 原始产物：`/org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-results/fmo-native-3223390/`。
本地摘要/轨迹副本在本 worktree 的忽略目录 `audit-results/fmo-native-3223390/`，不进入 Git。

| 文件 | SHA256 |
| --- | --- |
| python/result.json | c27bc9fe0bccef7bb79eec191296abe078f3cd22d2a19035d8262aa20cf0e2aa |
| native/result.json | acd2573aa96198e1aedeb19e02d39ee1c5f1e5098473de4f118f61b22b1ca7c2 |
| 两份 trajectory.npz | 72485feae2b6926448ab583579a4e899a27598bb6261b1bf26222f89b13514b3 |

原生分配计数的峰值活跃 bytes 为 374656956，结束时缓存 bytes 为 396701593；这不包含 CuPy 的观测工作区。
仍使用 CPU QR/RQ 和每步 Python 快照，没有宣称整个应用零数据搬运。

相关设计对照见 [pyTTN 阅读笔记](PYTTN_NATIVE_REVIEW.md)；前次失败及混合回退结果保留在 [历史 FMO 报告](NATIVE_FMO_RESULTS.md)。
