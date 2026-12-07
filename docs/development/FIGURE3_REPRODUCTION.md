# Figure 3：原 Python / C++ 的 1、2、4 卡复测

本任务只测 **1 / 2 / 4 张 GPU**，不安排6或8卡。原机虽然装有八张卡，正式作业只申请四张。

## 固定实验协议

上传论文 arXiv:2611.40851v1 Figure 3(b,c)：21×21 开边界 Holstein 格点，
441 个电子 set、每振动模式8个 Fock 基、MPS 拓扑、χ=64，J=ω=1、g=0.5。
中心电子激发位置220，时间步0.1，前五步，不使用对数启动子步。
仅观测电子占据数；固定 rank 上限、QR，保留原动态 Lanczos：初始/增长块24，
rtol=1e-8、atol=1e-10，以及基于全局向量维数的 breakdown 和收敛判据。

这与25站点、D=128、χ=80/128的 TTNS/SVD 对照是两个独立实验，不能混合计时或峰值。

## 实现

- `NativeMpiMps.from_reference` 从原实现的已初始化 MPS/MPO 导入。MPO 数值直接使用
  原实现，包含能量 offset；不重新猜测 Holstein 耦合符号或重组能常数。
- 根节点对应最后一个物理 site。原右向左、再左向右的半步/零站点逆传播顺序保留。
  分解使用 cuSOLVER geqrf/ungqr；R方向采用转置 QR，沿用原矩阵约定。
- 原状态、算子、环境按 α 归属存主存，只有当前局部计算上 GPU。24维基底块按需增长，
  不以24/50截断迭代；范数、投影权重和 elementwise allclose 均为全局判据。
- 主存环境在完整 sweep 间复用。仅由显式 MPS `begin_sweep` 标记启用缓存，普通
  TTNS 默认路径不改变。按原论文 consuming/in-place 协议导入时不保留回滚旧态。
- 导入真实 FP64 初态后将其转换为 complex128。计时单列精度转换/导入，并纳入 C++
  五步工作负载；形状规划/编译属于初始化，末态导出属于验证，不纳入演化计时。
- 针对主存非连续数据，按连续尾块/步进索引复制，并在状态写回时只打包一次。
  所有复制保持逐字节一致，不改变 SVD、QR、Lanczos 或 TDVP 的数值公式。

原源码以只读快照加载，Python控制保留原实现；编译器放在独立模块命名空间。
保留普通 Python API 与旧 GPU 驻留 C++ 路径。正式脚本同时记录实际 import 来源、
模型/求解器源码哈希、二进制哈希、GPU PCI bus、CPU线程配置与初始逐 set 张量哈希。

## 验证门槛

`validate_paper_figure3.py` 检查1/2/4卡全部初态哈希、完整 sweep 次序/向量维数、
五步全部占据数和范数，以及整个复末态波函数重叠（不消除全局相位）。
完整波函数距离阈值1e-6，重叠相减存在舍入底限。未完成或未通过的结果不生成接受图。

只有 `report_paper_figure3.py` 检测到 N=441、D=8、χ=64、五步和真实 V100，且
三组验证全部通过，才生成正式图。RTX小模型验证带 `functional_check` 标记，
不能被当作论文大算例的 V100 性能点。

## 环境与作业

Curie独立开发目录：
`/curie-home/zengjj/renormalizer-cpp-audit/figure3-mpi-host-20261207`。
数值解释器使用指定开发 prefix `/curie-home/zengjj/.conda/envs/renormalizer-cpp`。
未覆盖正在进行的25站点实验的二进制，也未修改生产 checkout/环境。

Weitang独立目录：
`/home/225010024/renormalizer-cpp-audit/figure3-mpi-host-20261207`。
其 `venv/bin/python` 继承只读 reno 依赖栈；新增项目、构建/采样包仅安装在此 venv，
每次测试先用 `verify_environment.py --expected-prefix` 核验。

已完成核验：

- Curie CPU 449757/449772/449843：1/2/4 MPI的 QR sweep 对原Python、缓存/不缓存对照通过。
- Curie 原源码全流程 CPU 协议 449785：初态哈希、调用顺序、占据数、复末态通过。
- Curie A100分配449701内的1/2/4 MPI小模型 GPU QR检查通过。
- Weitang GPU03的 RTX4090仅用于功能验证：524871 QR检查、524877原源码协议检查通过。
  正式图不使用它们的性能数据。
- Weitang 524879：5×5、D=8、χ=64、两步的原源码完整流程在1/2/4卡全部通过。
  Python/C++占据数最大差异分别为5.42e-16、1.23e-15、1.03e-15；初态哈希、
  sweep次序与复末态重叠检查通过。该RTX4090缩小模型不代表论文V100大模型的性能。
  原始核验保存在独立目录 `protocol-medium/524879/comparison.json`。
- CPU打包449863：float32/64、complex64/128、单维轴和多个非连续置换均逐字节通过。
  这些微基准不是完整TDVP加速比。

原图原始记录确认测量机器为 **weitang-gpu02 / V100-PCIE-32GB**。
此节点的原单卡三方任务523918保持不动；正式复测作业 **524878** 依赖其结束，
随后在同一四卡分配内顺序完成 Python/C++ 的1、2、4卡五步对照。
申请480 GiB主存以容纳论文的 MPS/环境，避免影响正在运行的原单卡任务。

正式源码和二进制在作业内冻结。原始数据在 `results/<job>/`；通过后汇总至
`final/figure3-python-cpp-1-2-4gpu.{json,csv,png,pdf}`。
研究结果、环境、原始快照及编译产物均不提交 Git。

## Curie 调度注意

站点 `/software/slurm/scripts/taskprolog.bash` 会取消在4A100/4V100中使用非4倍数GPU
且QOS不是 normal/max_cpu 的作业。取消记录使用作业用户UID，不表示数值算法停止。
四卡使用4gpu；短双卡检查使用明确允许的低优先级max_cpu。该规则与SAI模板不同。
