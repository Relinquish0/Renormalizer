# 可选 CPU C++ 收缩核心

第一版实现 C++17/pybind11 + LP64 CBLAS 的显式收缩计划，不改变积分器、QN 分解或截断规则。
目前仅在 `mps.lib.contract_one_site` 的 CPU 环境收缩处提供显式选择；hop_expr、Krylov、TTNS 的独立收缩仍使用已有实现。

## 安装与构建

普通 `pip install -e . --no-deps --no-build-isolation` 仍是 Python 安装，不需要 C++ 编译器。
Curie 的可选构建命令：

```bash
cd /curie-home/zengjj/Renormalizer-cpp
/curie-home/zengjj/.conda/envs/renormalizer-cpp/bin/python -m pip install --index-url https://pypi.org/simple pybind11==2.13.6
cmake -S cpp -B build/native -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE=/curie-home/zengjj/.conda/envs/renormalizer-cpp/bin/python \
  -DRENO_BLAS_LIBRARY=/curie-home/zengjj/.conda/envs/renormalizer-cpp/lib/libmkl_rt.so
cmake --build build/native -j 2
cmake --install build/native --prefix /curie-home/zengjj/Renormalizer-cpp
```

CMake 最低 3.19。BLAS 必须是带 CBLAS 符号的 **LP64** 共享库，不支持 ILP64；本轮显式链接 NumPy 使用的 MKL。
保留原 Python 构建后端；尚未提供自动编译 native wheel 的打包流程。扩展仅供当前环境/ABI 使用，升级 Python/编译器/BLAS 后重新构建。
二进制安装至 `_core/`，通过 .gitignore 排除；C++ 源码由 MANIFEST.in 纳入源码分发。

## 使用

```python
import numpy as np
from renormalizer import _core

a = np.ones((3, 4), dtype=np.float64)
b = np.ones((4, 5), dtype=np.float64)
plan = _core.ContractionPlan(
    axes=((1,), (0,)), shapes=(a.shape, b.shape), dtype=a.dtype,
    backend="auto",  # python / native / auto
)
result = plan.execute([a, b])
result, info = plan.execute_with_info([a, b])
print(_core.native_status(), info)
```

- `python`：计划化的 NumPy tensordot；`native`：显式要求扩展，缺失时抛错；`auto`：扩展可导入时选 native，否则回退 Python，并可从 native_status 查看原因。
- 支持 float32、float64、complex64、complex128，本机字节序；输入必须是 NumPy 数组，形状和 dtype 必须与计划一致。公共计划不会自动把 GPU 数组复制到 CPU，也不会隐式改变精度。
- 多步计划 `ContractionSequence(shapes, steps, dtype, backend)`，每步为 `(left_index, right_index, left_axes, right_axes)`，消费两个输入并把结果追加到操作数列表末尾。
- `execute_path` 支持环境收缩现用的固定路径；解析后的 shape/axes 元数据最多缓存 128 项。它不是完整 einsum：不支持重复标签、共享自由轴和额外输出置换；这些情况明确报错。
- `out` 必须 C 连续、可写、形状/dtype 匹配且不与输入重叠。首版先计算独立输出再 copyto(out)，并报告 out_copy_bytes；没有承诺零临时内存。外部 workspace 尚未支持，传入时抛 NotImplementedError。

现有 MPS 环境收缩通过环境变量启用：

```bash
export RENO_CONTRACTION_BACKEND=native
# python（默认原路径） / python-plan（缓存的 NumPy 计划） / native / auto
```

适配器解包现有 Matrix，将混合浮点/复数输入按 NumPy result_type 显式提升，GPU 或不支持的 dtype 只在 auto 模式回退；native 模式明确报错。提升产生的复制计入整个环境收缩计时，但不计入核心 packed_bytes。
auto 是可用性选择，不是基于性能的自动调优。默认保持 python；任何 native 运行时/数值错误都传播，不静默重新计算。

## 内存、线程与数值语义

- 内部 View 保存 shape、byte strides 与只读指针；执行期间强引用所有 NumPy owner。计划不缓存输入数值，也不持有上次调用数组。
- 连续矩阵和可由 BLAS transpose 表达的视图借用原存储。其他布局、负 stride、broadcast 或未对齐输入会打包；execute_with_info 返回精确的 native 输入打包字节数。
- 输出独立拥有存储。首版为每一步分配中间数组，直到调用结束才释放；没有实现 workspace 复用或全局内存池，不能声称内存峰值已优化。
- GEMM/打包执行段释放 GIL，不调用 Python API；计划可以并发执行，每次调用的临时数据独立。调用期间调用方不得并发修改输入数组。
- axis 顺序遵循 tensordot，复数收缩不隐式 conjugate。环境适配器在外部构造 bra 的共轭，保持既有语义。
- BLAS dim 检查 INT_MAX，array 字节数检查 ssize_t 上限；非法输入转为 Python 异常，不允许越界到 BLAS。
- 仅 dense 收缩，没有引入新的 QN 算法。用 sector 禁止元素为零的输入检查结构零保留；完整 QN-SVD 等仍走原算法。

## 验证与性能复现

```bash
cd /curie-home/zengjj/Renormalizer-cpp
export AUDIT_SOURCE_COMMIT=$(git rev-parse HEAD)
sbatch scripts/validate_core.slurm
```

脚本首先检查独立环境，运行核心契约测试及开启 native 后的既有 Krylov/MPS/MpDm TDVP-PS/PS2 回归，然后比较原路径、缓存 Python 计划和 native。计时预热 2 次、每种模式 9 个样本，并轮换模式顺序。验证使用相同输入、dtype、MKL 与线程配置；记录真实 MKL max threads、affinity 和二进制哈希。

原始 JSON 与日志在 `/curie-home/zengjj/renormalizer-cpp-audit/` 及本地忽略目录 `audit-results/`。
GPU、Windows native 编译、native wheel、外部 workspace 和分布式执行尚未验证。

实测结果及适用范围见 [CPP_CORE_RESULTS.md](CPP_CORE_RESULTS.md)。可选核心与数值契约已通过验证，
但完整 TDVP 的单线程收益约 1%–2%，未达到审计的 10% 端到端目标，因此保持显式启用。
