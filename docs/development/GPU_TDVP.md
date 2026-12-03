# GPU 驻留 TDVP 与 GPU QN 分解

2026-12-03，SAI 单卡 V100-SXM2-32GB 实测。本轮保留原 Python 路径，新增可选的完整单站点 MPS/MpDm TDVP-PS 驻留 sweep，并扩展 CuPy 收缩规划缓存。

主要结果：20 站点、bond=128/256 的三步 MPS 演化分别约加速 1.30/1.90 倍；小 bond 与多小 QN 块需要 CPU 分解回退。GPU TTNS 的原 sweep 通过规划复用约加速 1.25 倍。具体样本、内存与限制见下表。

## 算法与后端边界

- `mps/gpu_tdvp.py` 保持原单站点 PS 的两次 sweep、局部正向/反向演化、QR/RQ、规范中心移动及结束归一化顺序。仍调用原 `expm_krylov`，没有改变其停止准则或容差。
- 一次 sweep 内，MPS、MPO 快照和 Environ 位于 GPU。最后再导出到原 CPU `Matrix` facade，因此现有观测量、复制、保存恢复接口继续使用原对象。
- `_core/gpu_qn.py` 在 GPU 上提取合法 QN 块、执行经济型 QR/RQ/SVD、恢复 U/V；QN 标签留在 CPU，保持原 sector 顺序。RQ 通过翻转矩阵的转置 QR 精确构造，复数情况下不额外添加共轭。
- GPU QR/RQ 可以产生不同的相位/规范基，但数学分解和 TDVP 方法不变。以重构、等距性、QN 守恒和完整态矢量作验证，不要求分解向量逐元素相同。
- GPU SVD 是独立的经济型接口/校准实验，尚未接入 PS2 的截断 sweep。CuPy 12.3 的二维 SVD 走 cuSOLVER gesvd，CPU 参考使用 SciPy gesdd 并在失败时回退 gesvd，不能声称两者使用相同底层 driver。[CuPy SVD 文档](https://docs.cupy.dev/en/v12.3.0/reference/generated/cupy.linalg.svd.html)
- 完整矩阵及额外零空间补基在 auto 模式回到原 CPU 实现；显式 device 请求 full_matrices 会报不支持。数值秩不足的 QR/RQ 块回到 SciPy，以保留参考零空间约定。没有引入随机 SVD、Gram 近似或新截断准则。
- GPU 块检查有限值，并使用 `cupyx.errstate(linalg='raise')`；solver 错误向上传播，不在错误后静默接受结果。[CuPy QR 文档](https://docs.cupy.dev/en/v12.3.0/reference/generated/cupy.linalg.qr.html)

## 参考 pyTTN 的取舍

参考其[设备驻留策略](https://github.com/llindoy/pyttn/blob/72dc190cf82184d0cde2f8928c866d495e606465/python/ttns/ttn/residency_bindings.hpp)和[分解引擎](https://github.com/llindoy/pyttn/blob/72dc190cf82184d0cde2f8928c866d495e606465/ttnpp/ttns_lib/ttn/orthogonality/decomposition_engine.hpp)，将驻留、分解选择、工作数据生命周期分别控制。
本轮借鉴的是显式策略与测量驱动的设计方式，阈值来自本次 SAI 实测，没有照搬 pyTTN 的默认值，也没有采用其其他分解算法。
每个 sweep 有独立 GPUQNContext；只复用 QN 索引，CuPy 管理数值工作数组。尚未实现跨步 GPU 状态对象或专用 cuSOLVER workspace 池。

## 使用与回退

```bash
export RENO_GPU_TDVP=auto
export RENO_GPU_QN=auto
```

| 选项 | 行为 |
| --- | --- |
| `RENO_GPU_TDVP=reference` | 默认，原 MPS sweep |
| `RENO_GPU_TDVP=resident` | 显式要求 GPU 单站点 TDVP-PS、Krylov、内存中的 MPS/MPO；不支持的配置报错 |
| `RENO_GPU_TDVP=auto` | 满足能力条件时驻留，否则保留原路径；不更改用户选定的 TDVP 方法 |
| `RENO_GPU_QN=host` | 默认，驻留 sweep 内的分解仍使用 CPU SciPy |
| `RENO_GPU_QN=device` | 对支持的经济型分解使用 GPU；秩不足 QR/RQ 保留 CPU 零空间回退 |
| `RENO_GPU_QN=auto` | 按块大小选择 CPU/GPU；多个块都小时整次分解回 CPU，避免逐小块传输 |
| `RENO_GPU_QN_MIN_ELEMENTS` | 可覆盖 auto 的元素数阈值，必须非负 |
| `RENO_OE_PATH_CACHE=0/1` | 独立控制收缩规划缓存，当前支持同后端 NumPy/CuPy 数组 |

当前默认阈值只针对 complex128 在 V100/CuPy 12.3 上校准：QR/RQ 每块 32768 元素，SVD 每块 131072 元素。
其他精度的 auto 默认保留 CPU 分解；显式阈值或 device 模式可用于进一步测量。面积阈值是保守启发式，不是完整的形状/硬件自动调优器。
原 Python 安装和 CPU-only 导入继续可用；CPU 上 auto 回到原 sweep。显式 GPU-only 选项仍需要实际 GPU。

驻留路径目前覆盖 MPS/MpDm 的单站点 PS；PS2 使用 auto 时回到原路径，显式 resident 则报错。TTNS 本轮只扩展 CuPy 规划缓存，未替换其存储或 sweep。
驻留需要足够显存；auto 做能力判断，不做显存预算或 OOM 后的静默重试。磁盘溢出的 MPS/MPO 保留参考路径。

## CuPy 规划缓存

即时收缩复用没有 constants 的执行表达式，每次传入全部当前数组。带环境常量的有效算符只复用路径，并重新绑定当前常量。
缓存键含 backend、device id、dtype、strides、shape、连接关系及规划选项，不保留状态或环境数组。混合后端/跨设备输入、特殊选项及自定义 optimizer 保留原分支。
GPU 弱引用释放、原位更新常量和反复执行测试验证了无旧数据复用；原 CPU 缓存测试仍通过。

## 验证范围

- 最终 SAI 作业 3194536：42 项 GPU 专项测试、9 项既有 TTNS PS/PS2/保存恢复测试通过。
- 后续作业 3194928 再次通过同样 51 项测试，包含补充的旧式非整数 QN auto 回退检查。
- GPU 专项覆盖四精度、矩形/负 strides、多分量 QN、QR/RQ/SVD 重构与等距性、简并谱排序、零空间回退、实时间/虚时间、非零总 QN、MpDm、自适应步长、CPU facade 与保存恢复。
- Curie 作业 443769：59 项 CPU-only 导入/自动回退、路径缓存、Krylov 和原 PS/PS2 回归通过。没有要求 CPU 环境安装 CuPy。
- 两个端到端作业 3194461、3194536 使用相同数值实现，后者补充了序列化检查和 CPU-safe 基准导入。主表取最终 3194536，前者作为独立复测。
- 所有 MPS 案例均在计时外作完整 dense 态矢量比较，包括 20 站点的 2^20 个复数幅度；没有依赖可能相消的 overlap 距离。生产 `Mps.todense` 的大小保护未修改。
- 最大 MPS 相对态误差约 3.5e-14；bond dimension 一致，能量检查通过。GPU 分解因 driver/相位不同不保证跨硬件逐比特一致。

## 端到端方法

基准为 SAI V100-SXM2-32GB、CuPy 12.3.0、CUDA 12.4、NumPy 1.24.3、SciPy 1.10.1。
CPU 线程设为 1；每种模式预热两次、五个 wall-clock 样本，轮换模式顺序，计时前后同步 GPU。
每样本是三个 dt=0.01 的完整 PS 步骤，含输入复制、输出回 CPU 和原归一化，不含模型准备、正确性检查、传输计数与内存观察。

MPS 的五个对照组：

1. reference：上一阶段的原 sweep＋GPU Environ＋native CPU QN，GPU 规划缓存关闭。
2. cached-reference：只打开 CuPy 规划缓存。
3. host：驻留 sweep＋CPU QN 分解＋规划缓存。
4. device：驻留 sweep＋GPU QN 分解＋规划缓存。
5. auto：驻留 sweep＋按阈值混合分解＋规划缓存。

因此基线已包含前一阶段的 GPU 环境缓存优化，没有把那部分收益再次计入。
测试负载为 8/20 站点 QN=0 的 Heisenberg MPS，以及 12 站点总 QN=6 的模型；另测 12/20 站点 binary TTNS 的规划缓存 off/on。

## 传输与显存代价

20 站点、bond=256 的三步 MPS 中，记录到的显式数组转换 payload：

| 模式 | H2D bytes | D2H bytes | 合计 bytes |
| --- | ---: | ---: | ---: |
| reference | 640625152 | 135590848 | 776216000 |
| cached-reference | 640625152 | 135590848 | 776216000 |
| 驻留＋CPU 分解 | 284597728 | 101353792 | 385951520 |
| 驻留＋GPU 分解 | 181283168 | 33554304 | 214837472 |
| 驻留＋auto | 187949536 | 37914944 | 225864480 |

auto 的这部分 payload 下降约 71%。计数覆盖显式 NumPy/CuPy array/asarray/asnumpy 调用，包含小 Krylov 数组，但不包含所有隐式标量同步、设备内部搬运或硬件 PCIe 事务。计数在额外运行中采集，未混入计时。
每步末尾仍回到 CPU facade，归一化和观测量也沿用原实现；不是整条科学工作流零传输。

同一额外运行中，CuPy pool reserved 从 reference 的 367889920 bytes 增至 auto 的 421753856 bytes，约增加 51.4 MiB；运行后 pool used 均为 7680 bytes。
这是清理空闲池后观察到的池容量，包含分配/碎片影响，不是整个 CUDA 进程或精确峰值活跃显存。没有做长期泄漏或多 GPU 认证。

## 复现与产物

```bash
ssh c1.sai.ai-4s.com
cd /org/cuhksz-shuaizhigang/zengjj/Renormalizer-cpp
export AUDIT_SOURCE_COMMIT=$(git rev-parse HEAD)
sbatch scripts/validate_gpu_resident.slurm
```

脚本先验证独立环境，再运行 GPU 测试和基准；固定默认 64 位、单卡可见设备和上述阈值，避免继承交互 shell 的实验选项。CPU 回退验证在 Curie 使用 `scripts/validate_resident_cpu.slurm`。
源码/环境位置仍遵循 [SAI_GPU.md](SAI_GPU.md)，原科研库和环境未替换。
最终基准提交为 `d15babbdecc939a88680f11110c0d9be925b86bf`；后续补充了非整数/溢出 QN 元数据的 auto 回退、错误提示和文档。所测整型 QN 数值路径不变。
最终脚本 SHA256 为 `323a49f449e21f190847a7bc75d5c5936e6ebabd8fc3a31badd1136e021647cd`。
JSON 必须 complete=true，包含 18 个分解案例、5 个 MPS 案例及 2 个 TTNS 案例。原始 JSON/日志保存在 SAI results 目录及本地忽略的 `audit-results/`。

结论边界：中大 bond 获得明确端到端收益，小块强制 GPU 反而可能变慢。默认继续使用 reference/host，推荐在已验证模型上显式选择 auto，并在更换硬件、精度或块分布后重新校准。

## MPS 三步端到端结果

单位 ms，中位数；auto 倍率为 reference/auto。

| 案例 | reference | 仅缓存 | 驻留＋CPU | 驻留＋GPU | auto | auto 倍率 | 复测倍率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mps_n8_m16_q0 | 142.62 | 138.04 | 132.47 | 145.41 | 133.12 | 1.07× | 1.08× |
| mps_n12_m32_q6 | 223.30 | 216.88 | 208.71 | 285.28 | 208.88 | 1.07× | 1.06× |
| mps_n20_m64_q0 | 438.82 | 425.14 | 410.15 | 447.83 | 412.68 | 1.06× | 1.07× |
| mps_n20_m128_q0 | 600.22 | 588.87 | 562.04 | 478.03 | 462.56 | 1.30× | 1.31× |
| mps_n20_m256_q0 | 1284.29 | 1271.48 | 1218.78 | 691.58 | 675.67 | 1.90× | 1.92× |

## TTNS GPU 三步结果

| 案例 | 缓存关闭 ms | 缓存开启 ms | 倍率 | 复测倍率 |
| --- | ---: | ---: | ---: | ---: |
| ttns_n12_m16 | 303.73 | 239.28 | 1.27× | 1.27× |
| ttns_n20_m32 | 569.49 | 456.52 | 1.25× | 1.24× |

## GPU QN 分解校准

输入已在 GPU，CPU 方案包括返回 CPU 分解和把因子上传 GPU；三方案均输出 GPU 因子。单位 ms。

| 案例 | CPU | GPU | auto |
| --- | ---: | ---: | ---: |
| qr_64x32_q1 | 0.143 | 0.522 | 0.177 |
| rq_64x32_q1 | 0.142 | 0.520 | 0.178 |
| svd_64x32_q1 | 0.358 | 2.205 | 0.410 |
| qr_256x128_q1 | 2.890 | 0.967 | 0.931 |
| rq_256x128_q1 | 3.314 | 1.361 | 1.328 |
| svd_256x128_q1 | 7.758 | 13.659 | 7.774 |
| qr_512x256_q1 | 18.002 | 2.252 | 2.182 |
| rq_512x256_q1 | 15.979 | 2.144 | 2.067 |
| svd_512x256_q1 | 53.022 | 40.089 | 40.009 |
| qr_1024x512_q1 | 124.964 | 5.892 | 5.703 |
| rq_1024x512_q1 | 102.885 | 5.193 | 4.965 |
| svd_1024x512_q1 | 369.960 | 134.426 | 134.349 |
| qr_512x256_q8 | 1.127 | 3.597 | 1.197 |
| rq_512x256_q8 | 1.138 | 3.597 | 1.200 |
| svd_512x256_q8 | 3.116 | 16.706 | 3.183 |
| qr_1024x512_q8 | 5.274 | 6.786 | 5.334 |
| rq_1024x512_q8 | 5.520 | 5.537 | 5.544 |
| svd_1024x512_q8 | 14.991 | 42.432 | 15.113 |
