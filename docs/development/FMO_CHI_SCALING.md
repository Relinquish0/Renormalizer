# Singleset FMO：chi=32 / 128 单卡 V100 补充验证

运行时间跨 2026-12-03 / 04。本轮沿用 [chi=64 已验证的参考算术模式](FMO_SINGLESET_NATIVE.md)，
仅参数化基准的 bond dimension；没有修改 C++ 数值内核、原 Python 算法或验收阈值。
两组均完整通过：250 步原生演化、零 Python 演化回退，全部观测量和末态张量逐值一致。

## 测试条件

| chi | SAI 作业 | 节点 | GPU | 执行顺序 |
| ---: | --- | --- | --- | --- |
| 32 | 3235185 | 16v100n79 | 单张 Tesla V100-SXM2-16GB | Python 250 步，然后 C++ 250 步 |
| 128 | 3233639 | 16v100n83 | 单张 Tesla V100-SXM2-16GB | Python 250 步，然后 C++ 250 步 |

每组在同一 Slurm 分配、同一张 GPU 上完成配对。两组使用不同节点。
此前 chi=64 作业使用 `4v100n11` 的 V100-SXM2-32GB；不能把三组的绝对耗时当作严格的同机 scaling 曲线。
本轮每组只做一次完整配对，不提供重复测量的置信区间。

- 原 `example/fmo.py`；252 个站点、每个分子 35 个声子模式、dt=160、250 步、总时间 40000 a.u.。
- singleset、FP64/complex128、原 TDVP-PS、QR/RQ、Krylov 停止准则和归一化方式。
- 每组 Python 生成并重新加载冻结初态，C++ 加载同一个初态文件。
- 原例耦合矩阵保持原样，包括既有不对称项；本次验证复现原程序，不重新认定模型的厄米性。
- C++ 使用 `RENO_NATIVE_ARITHMETIC=reference`，启动回退为 0；原生阶段禁止 Python `Mps.evolve` / `expm_krylov`。
- CPU 数值线程为 1；CuPy 12.3.0、NumPy 1.24.3、SciPy 1.10.1；两个解释器均先通过环境验证。

## 完整计时

完整工作负载包含 250 步演化、每步观测、输出和循环内日志/记账开销。
初始化、一次性导入/计划准备和额外正确性检查单独记录；没有删去首步或慢样本。

| chi | Python 纯演化 | C++ 纯演化 | 纯演化加速 | Python 完整工作负载 | C++ 完整工作负载 | 端到端加速 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 1304.711 s | 294.549 s | **4.430×** | 2077.555 s | 1104.096 s | **1.882×** |
| 128 | 2251.952 s | 1377.900 s | **1.634×** | 3663.666 s | 2739.149 s | **1.338×** |

chi=32 的观测耗时分别为 Python 766.506 s、C++ 路径 805.895 s；观测仍由 Python 接口执行。
因此纯演化的加速没有全部转化成端到端加速。完整工作负载耗时下降约 46.9%。
chi=128 的观测耗时分别为 1405.287 s / 1352.390 s，完整工作负载耗时下降约 25.2%。
在 C++ 路径中，观测分别占完整耗时约 73.0% / 49.4%；每步快照导出已计入纯演化时间。
初态初始化（含初态观测与冻结态读写）分别为 chi=32 的 14.419 / 14.922 s、chi=128 的 35.970 / 35.860 s；
C++ 一次性导入/计划准备分别为 0.222 / 0.688 s，均单独记录。

## 数值验收

| 检查 | chi=32 | chi=128 |
| --- | --- | --- |
| 原生 / Python 演化步数 | 250 / 0 | 250 / 0 |
| 251 点 energy 最大绝对差 | 0 | 0 |
| 251×7 electron occupation 最大绝对差 | 0 | 0 |
| 251×245 phonon occupation 最大绝对差 | 0 | 0 |
| 251×251 bond entropy 最大绝对差 | 0 | 0 |
| 末态逐值相同张量 | 252 / 252 | 252 / 252 |
| 末态形状、bond QN 标签 | 相同 | 相同 |
| 差态 QR 范数 | 6.09413e-15 | 1.13748e-14 |
| 完整轨迹验收 | 通过 | 通过 |

每组内两份 `trajectory.npz` 的 SHA256 相同。末态逐值相同时，非零的差态 QR 范数是相消/分解底噪。
固定门槛保持为：energy rtol=1e-6 / atol=1e-9，其他观测量 rtol=1e-6 / atol=1e-8，
差态范数 ≤1e-6，归一化误差 ≤1e-10。
两个 Slurm 作业均为 `COMPLETED`，退出码 `0:0`；总分配用时分别为 00:53:46 / 01:48:40。

| chi | Python / C++ 共用的 trajectory.npz SHA256 |
| ---: | --- |
| 32 | `dc1a0a2c129987a50ff809c0adec00a0118f86d895e18d5b7eece3f2e531ada5` |
| 128 | `99b3325167f892df97a661962d0d421069185799bf1510ed65f9616d4de8908e` |

## 复现与源码

实际配对命令等价于：

```bash
RENO_NATIVE_ARITHMETIC=reference FMO_NATIVE_STARTUP=0 FMO_REQUIRE_ALL_NATIVE=1 \
  FMO_STEPS=250 FMO_CHI=32 sbatch --partition=16V100 --qos=flood-1o2gpu \
  --time=02:00:00 scripts/benchmark_fmo_native.slurm
RENO_NATIVE_ARITHMETIC=reference FMO_NATIVE_STARTUP=0 FMO_REQUIRE_ALL_NATIVE=1 \
  FMO_STEPS=250 FMO_CHI=128 sbatch --partition=16V100 --qos=flood-1o2gpu \
  --time=04:00:00 scripts/benchmark_fmo_native.slurm
```

也可用 `scripts/benchmark_fmo_chi_scaling.slurm` 在一次分配中顺序跑两组。
分区、QoS 和时限须满足站点当时的组合规则；本轮 `16V100` 不接受 `improper-gpu`，改用账户已允许的 `flood-1o2gpu`。
最早的一小时 chi=32 分配 3233638 因节点实际耗时较长而提前取消，未纳入上述计时。

Python 源码：`875c181d496e6c30dd943562b1d26787e5961181`。
被测开发 checkout：`4421193a2b1ef94fc764a7591f8a281ac7b153d3`。
原生二进制 SHA256：`dc43de05cd341e93b529a7c00a137606f6be545064aad7bc56034c0d8fb2cd8c`，
与此前 chi=64 验证使用的二进制相同。其后提交仅修正批处理分区列表和记录结果。

## 数据位置

SAI 完整原始数据位于 `/org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-results/` 下：

- `fmo-native-3235185/`：chi=32。
- `fmo-native-3233639/`：chi=128。

每组包含 `initial.npz`，`python/` 和 `native/` 中的 `result.json`、`trajectory.npz`、`final.npz`、`fmo.npz`，
以及日志、`gpu.txt` 和 `comparison.json`。
本地 worktree 的忽略目录 `audit-results/fmo-native-<job>/` 保存摘要、计时和完整观测量轨迹副本；大型态文件仍保留在 SAI。
绘图脚本和运行记录在 `audit-results/fmo-chi-scaling/`，研究原始数据与图片不进入 Git。
两组占据数对比图为该目录中的 `fmo_chi32_chi128_populations.png` / `.pdf` / `.svg`。
图使用原 FMO 分子编号 1–7，时间单位 fs；实线为 Python，虚线与空心标记为 C++。
所有 251 个点参与误差计算；绘图前核对摘要及轨迹文件 SHA256，绘图不重新演化。
