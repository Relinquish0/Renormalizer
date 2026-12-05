# Singleset 5×5 lattice：Python、完整 C++ Core、pyTTN

后续针对 C++ 观测和快照开销的优化及重测见 [驻留观测报告](TTNS_RESIDENT_OBSERVATIONS.md)。
本页保留使用 Python 快照观测的历史实测。

2026-12-05，在 `weitang-gpu02` 重新实测三种实现。
本轮不拼接历史不同分配中的绝对耗时：每档、每个计时协议都在一次 Slurm 分配内，
依次运行原 Python、新完整 C++ Core、pyTTN，共享同一张 V100 PCIe 32GB 和相同的 EPYC 74F3 单核 affinity。
记录实际 GPU PCI bus ID 和 CPU affinity，并在比较脚本中断言三者相同。

## 保持一致的设置

- singleset；5×5 开边界 Holstein，J=-1、omega=1、g=0.5，25 个声子模式，每模式基底维数 4。
- 同一中心单电子/声子真空初态，使用原图冻结的逐节点数据和树连接。
- chi=64/256/512，边界处遵循相同的 sanitised 逐边 rank；complex128。
- 固定秩 SVD，不改为 QR，不作自适应扩维或按奇异值阈值截断。
- 相同单站点 TDVP 正反半扫、逆序反向遍历、dt=0.01、20 步，总物理时间 0.20。
- 匹配 Lanczos：最大维数 12、nstep=1、系数 -i、rtol=1e-10、绝对残差项 1e-12、相同 breakdown 规则和 dstev 投影。
- 三者都保留第一步、全部 20 步，以及步内的不可达 Python 对象清理成本；数值线程数 1。

pyTTN 使用原图已经构建的匹配版，Lanczos 被配置为上述共同策略，不是上游默认自适应策略的计时。
其 CUDA SVD 使用既有 gesvd 路径；保留各库的工作区和覆盖存储实现，活动基底与固定秩设置一致。
没有重新编译或修改 C++ Core / pyTTN 数值内核，也没有为了速度切换 SVD 算法、精度或模型。

初态不仅检查形状：三种实现都逐节点与同一个 NPZ 的数值比较。
结束后检查树结构与 rank；每条轨迹核对 3960 次局部求解的节点、维数和时间方向。
由于浮点舍入，Lanczos 实际迭代数可有微小差别，但停止规则不变。
C++ 原生阶段继续禁止 Python 半扫、局部传播、Krylov 和 CuPy SVD，必须完成 20 个原生步骤。

## 计时和数值检查

图的上排为连续 20 步演化，不在步骤之间导出快照或计算占据数。
下排为独立三方配对运行的实际循环工作负载：每步测量同样的 25 个格点占据数，
包含必要的快照、观测、进度输出及清理，初始观测、建模和原生导入/计划准备单独记录。

观测量相同，但执行方式保留各实现原有接口：Python/C++ Core 使用 Renormalizer 的占据数接口，
C++ Core 需要独立快照；pyTTN 使用其设备端 matrix-element 接口。
因此下排衡量整个实际工作流程，不能把下排差异全部归因于 TDVP sweep。

占据数门槛固定为 rtol=1e-6 / atol=1e-8，概率归一化误差 <1e-10。
独立轨迹协议检查全部 21×25 个值。
另将 pyTTN 的节点导出到与 Renormalizer 相同的树张量约定（内部节点补 dimension-one dummy 轴），
通过完整树 overlap 检查两候选实现相对 Python 的末态，态距离门槛 1e-6。
overlap 差法有相消底噪，不能用零值声称逐张量相同。

每个配置/协议只有一次完整三方测量，顺序固定为 Python → C++ Core → pyTTN；不提供重复测量置信区间。
独立的两步导出检查不参与正式耗时表。

## 结果

20 步纯演化耗时（秒）：

| chi | 原 Python | 新完整 C++ Core | pyTTN |
| ---: | ---: | ---: | ---: |
| 64 | 28.553 | 15.501 | 19.790 |
| 256 | 144.744 | 117.826 | 130.154 |
| 512 | 535.160 | 462.174 | 382.525 |

含每步占据数观测的循环工作负载（秒）：

| chi | 原 Python | 新完整 C++ Core | pyTTN |
| ---: | ---: | ---: | ---: |
| 64 | 39.915 | 27.519 | 20.079 |
| 256 | 164.529 | 141.625 | 130.930 |
| 512 | 613.112 | 538.932 | 385.601 |

本轮纯演化下，C++ Core 在 chi=64/256 较快，pyTTN 在 chi=512 较快；
含逐步观测时，pyTTN 在三档都较快。后者包含不同观测接口的实现成本，不能直接用它推断 sweep 内核的排序。

数值检查结果（最大值均来自独立完整轨迹）：

| chi | C++ / Python 占据数最大绝对差 | pyTTN / Python 占据数最大绝对差 | 两候选末态距离最大值（两协议） |
| ---: | ---: | ---: | ---: |
| 64 | 1.19008e-11 | 8.94630e-11 | 2.10734e-8 |
| 256 | 2.75047e-12 | 1.33402e-11 | 2.10734e-8 |
| 512 | 3.55786e-12 | 1.55322e-11 | 相消精度内为 0 |

全部概率归一化、树结构、逐边 rank、局部求解顺序与预设误差门槛通过。
6 个三方作业及末态验证作业均为 `COMPLETED / 0:0`，没有使用未完成的部分耗时。

## 来源与复现

C++ Core 二进制 SHA256：`c2dae046eb61213f29d377e5b6662d552b1bbdf1ca5a327572ff90306fb0f5e8`。
pyTTN 二进制 SHA256：`10269ecbf8bffaaa4cc8734f423d7e4e1b819366273dc36acfc73e22c5ab375b`。
二者均与本轮之前已验证的版本相同。
参考模型、策略和初态目录保持只读；数值运行均在 Slurm GPU 分配内，运行前验证显式解释器与 editable prefix。

- 三方驱动与结果：`/home/225010024/renormalizer-cpp-audit/ttns-threeway-20261205`。
- C++ 开发解释器：`/home/225010024/renormalizer-cpp-audit/ttns-sweep-20261205/venv/bin/python`。
- 原 Python / pyTTN 解释器：`/home/225010024/renormalizer-cpp-audit/lattice5-matched-20261203/venv/bin/python`。
- 原冻结初态：`/home/225010024/renormalizer-cpp-audit/lattice5-rank20-20261203/initial-singleset-<chi>.npz`。
- NumPy 1.24.3、SciPy 1.10.1、CuPy 12.3.0，CUDA 12.4，单数值线程。

| chi | 纯演化三方计时 | 逐步观测/轨迹检查 |
| ---: | --- | --- |
| 64 | 523503 | 523504 |
| 256 | 523505 | 523506 |
| 512 | 523507 | 523508 |

额外末态验证：523533。两步预检查 523498 / 523502 排除在正式计时外。
脚本入口为 `scripts/lattice5_native/bench_ttns_threeway.sh`；位置参数为 chi、步数、是否逐步观测（0/1）。
`compare_ttns_threeway.py`、`state_ttns_threeway.py` 和 `collect_ttns_threeway.py` 执行数值门槛与硬件一致性检查。
大型末态 NPZ 保留在远端；摘要、轨迹、图与校验和放在本地忽略目录，不进入 Git。
本轮测试驱动冻结于 `0820fea`，C++ 数值内核没有变化。
本地完整副本在本 worktree 的 `audit-results/ttns-threeway-20261205/`，下载后核对了 69 个文件 SHA256。
供用户查看的图、PDF、CSV 和报告副本位于
`C:\Users\ADMIN\Documents\ChatGPT\renormalizer-cpp\audit-results\ttns-threeway-20261205`。
图为 `ttns_threeway_comparison.png` / `.pdf` / `.svg`，数据为 `summary-threeway.csv`。
