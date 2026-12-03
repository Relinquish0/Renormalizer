# SAI 单卡 GPU 验证与环境驻留优化

本页记录首轮 MPS 环境缓存优化。后续完整 sweep 驻留、GPU QN 分解探索与较大 bond 端到端收益见 [GPU_TDVP.md](GPU_TDVP.md)。

日期：2026-12-03。按用户补充要求，通过 SSH 上传并在 SAI 实际运行测试。
本轮新增的是 **MPS 环境缓存的可选 GPU 驻留**，并验证与 native QN 数据整理组合使用。
QN-SVD/QR 仍由 CPU SciPy 执行，native QN 也仍是 CPU 索引/复制代码；本轮没有切换到 cuSOLVER 分解算法。

## 独立测试工作区

| 项目 | 位置/配置 |
| --- | --- |
| SSH | `c1.sai.ai-4s.com`，沿用本地 SSH 配置 |
| 新源码 | `/org/cuhksz-shuaizhigang/zengjj/Renormalizer-cpp` |
| 显式 Python | `/org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-env/bin/python` |
| 依赖基底 | `/org/cuhksz-shuaizhigang/zengjj/miniforge3/envs/reno`，只读复用 |
| GPU | 单张 Tesla V100-SXM2-32GB |
| CUDA / CuPy | CUDA 12.4.1，CuPy 12.3.0 |
| Python / NumPy / SciPy | 3.8.20 / 1.24.3 / 1.10.1 |
| 调度 | Slurm `4V100`，1 GPU，账户 `cuhksz-shuaizhigang`，QoS `improper-gpu` |
| 结果目录 | `/org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-results/` |

新环境是 system-site-packages venv：源码 editable 安装和新增测试工具独立，数值依赖复用原环境。
因此它能保护原安装免受本轮 pip 写入影响，但不是依赖版本完全隔离的环境；原环境未来升级会影响继承的依赖。
已检查新环境的 import path、sys.prefix 和 editable metadata；原 SAI Renormalizer 和原环境没有被替换。
本机通过源码归档/Git bundle 初始化独立 SAI Git 仓库，后续用本地 `sai` remote 推送临时分支，再在 SAI 快进。

按 SAI 提供的 GPU 模板申请资源，不指定站点禁止的 cpus-per-task/mem 等字段；所有 GPU 测试在分配到的计算节点完成。
探测作业 3193282 检验了 GPU 后端、cuBLAS 计算和实际设备，避免把 CPU 回退误记为 GPU 结果。

## 驻留模式

```bash
export RENO_ENV_STORAGE=host     # 默认：原有 CPU 环境缓存
export RENO_ENV_STORAGE=device   # 可选：CuPy GPU 环境缓存
export RENO_QN_BACKEND=native    # 可选：组合 CPU native QN 数据整理
```

`Environ.write` 在 device 模式中保存设备端快照，`read` 返回设备端副本。
这样保持 GPU 输入的快照语义及读结果可独立修改的语义，不让调用方通过修改读结果破坏缓存。
设备端复制仍存在，替代的是缓存边界的 GPU→CPU→GPU 数据传输。
此选项只作用于 MPS 的 Environ，未改动 TTNS 环境实现；device 模式要求实际 CuPy GPU 后端，CPU 上显式请求会报错。
该实现增加显存驻留，不自动选择阈值、不自动改变算法，也不在 OOM 后静默切换模式。默认保留 host。

这与本轮参考的 [pyTTN 显式驻留策略](https://github.com/llindoy/pyttn/blob/72dc190cf82184d0cde2f8928c866d495e606465/python/ttns/ttn/residency_bindings.hpp) 在设计方向上一致：驻留位置应显式控制并测量。
本轮没有搬用 pyTTN 的自动阈值、设备调度或分解路径。

## SAI 本机编译

没有复制 Curie 的二进制。SAI 使用本机 GCC 13.3/CMake 和独立 venv 中的 pybind11 2.13.6 编译：

```bash
cd /org/cuhksz-shuaizhigang/zengjj/Renormalizer-cpp
cmake -S cpp -B build/native -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE=/org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-env/bin/python \
  -DRENO_BLAS_LIBRARY=/org/cuhksz-shuaizhigang/zengjj/miniforge3/envs/reno/lib/python3.8/site-packages/scipy.libs/libopenblasp-r0-41284840.3.18.so \
  -DRENO_BUILD_QN_CORE=ON
cmake --build build/native -j 2
cmake --install build/native --prefix /org/cuhksz-shuaizhigang/zengjj/Renormalizer-cpp
```

此模块链接 SAI 的 LP64 OpenBLAS；GPU 基准不使用 C++ CPU 收缩接口，native QN 的 gather/assemble 也不调用 BLAS。
三模式的实际分解始终走同一个 SciPy 后端，GPU 收缩始终使用同一个 CuPy/cuBLAS 后端。

## 验证与方法

正式作业 3193466、3193522 各通过 **92 项测试**：80 项 QN 契约测试、12 项 GPU 存储/TDVP/守恒量组合测试。
测试包括四精度 GPU 缓存快照及独立读取、环境值一致性、PS/PS2、native QN 与 host/device 两种缓存组合，以及显式 U(1) 模型。

基准源码为 `5646824f5d880097b5ed57f93a35cbdfded41557`，使用 8 个 MPS 三步演化案例：8/12/20 站点的 QN=0 自旋链，和 12 站点总 QN=6 自旋链，各测 PS/PS2。
每模式预热两次，七个 wall-clock 样本，三模式轮换顺序；计时前后同步 GPU，因此包含真实设备执行与传输时间。

- host：原 CPU 环境缓存＋参考 QN。
- device：GPU 环境缓存＋参考 QN。
- device-native-qn：GPU 环境缓存＋native CPU QN 数据整理。

每次运行复制同一初态，包含三个完整 TDVP 步骤，不包含模型/初态准备。末态 bond dimension 与参考一致。
8/12 站点用 dense 态比较（阈值 1e-10）；20 站点用 MPS overlap 距离（阈值 1e-6，受相消舍入影响）及能量比较（阈值 1e-9），不声称对大模型做了逐元素 dense 比较。
两个正式作业的相应误差指标均记录为零；U(1) 禁戒扇区检查通过。

## 实际收益与代价

两次独立作业中，组合模式的端到端加速约 **1.005–1.026 倍**。这是真实但较小的增量，没有达到普遍 10% 的目标，不能宣称已完成高效 GPU-native TDVP。
仍有 CPU 张量存储、SciPy 分解及其他传输/调度开销；本轮没有定量分摊全部剩余成本。

20 站点/bond 64/PS 三步的额外计数运行中，host 缓存有 240 次读取、240 次写入，约 39.47 MB H2D 和 40.93 MB D2H。
device 缓存这两个数值传输计数均为零，替代为约 80.41 MB D2D 复制。计数仅针对 Environ 边界，不代表整个程序或硬件 PCIe 流量为零。
在清理空闲 pool 后的独立计数运行中，CuPy pool reserved 从 15,579,648 bytes 增至 24,317,440 bytes，体现驻留代价；这不是完整进程峰值显存。
计数/内存观察在额外运行中完成，没有混入计时样本。

两次正式作业都在 32GB V100 上完成，节点分别为 4v100n33 和 4v100n36，用时均为 1:27；重复测试保持同一脚本与二进制。
共 8×3×7×2 = 336 个正式计时样本。早期 3193388 为仅两种存储模式的诊断测试，不纳入正式三模式表。

SAI native SHA256：`633a82b8a043d8d4b0f25eb8227dce31d938cfb80c11458036d9d99af20a87b3`。
脚本 SHA256：`4abd049a4a7e5df04197e47c05daa9b4730892ec3902d81befcc7481db751335`。

## 复现

```bash
ssh c1.sai.ai-4s.com
cd /org/cuhksz-shuaizhigang/zengjj/Renormalizer-cpp
export AUDIT_SOURCE_COMMIT=$(git rev-parse HEAD)
sbatch scripts/validate_sai_gpu.slurm
```

脚本设置 CUDA 路径并验证独立环境。原始日志在个人工作目录的 `renormalizer-cpp-gpu-<job>.log`；JSON 在 results 目录，本地副本存放于 Git 忽略的 `audit-results/`。
当前只验证了单卡 MPS，尚未覆盖 TTNS GPU 环境驻留、多 GPU、GPU QN 分解和长时内存稳定性。

## 完整三步 TDVP 计时

单位 ms，七个样本中位数；倍率为 host/组合模式。

| 案例 | host | device | device＋native QN | 倍率 | 复测倍率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mps_n8_m16_q0_tdvp_ps | 147.57 | 146.85 | 146.51 | 1.007× | 1.009× |
| mps_n8_m16_q0_tdvp_ps2 | 182.53 | 181.92 | 181.45 | 1.006× | 1.005× |
| mps_n12_m32_q0_tdvp_ps | 239.18 | 238.43 | 237.52 | 1.007× | 1.010× |
| mps_n12_m32_q0_tdvp_ps2 | 312.19 | 309.46 | 309.40 | 1.009× | 1.009× |
| mps_n20_m64_q0_tdvp_ps | 461.38 | 451.70 | 450.36 | 1.024× | 1.023× |
| mps_n20_m64_q0_tdvp_ps2 | 776.67 | 769.91 | 763.55 | 1.017× | 1.017× |
| mps_n12_m32_q6_tdvp_ps | 234.34 | 232.22 | 230.70 | 1.016× | 1.021× |
| mps_n12_m32_q6_tdvp_ps2 | 317.96 | 315.91 | 309.96 | 1.026× | 1.024× |
