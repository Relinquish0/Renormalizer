# Python 模块清单

由 `scripts/audit_inventory.py` 静态解析生成；行数包含注释和空行。测试数据模块也计入 tests。

| 文件 | 行数 | 顶层类与函数（行号） |
| --- | ---: | --- |
| `renormalizer/__init__.py` | 51 |  |
| `renormalizer/cv/__init__.py` | 3 |  |
| `renormalizer/cv/finitet.py` | 716 | SpectraFtCV:30 |
| `renormalizer/cv/spectra_cv.py` | 204 | batch_run:17, SpectraCv:52 |
| `renormalizer/cv/zerot.py` | 417 | SpectraZtCV:25 |
| `renormalizer/lib/__init__.py` | 7 |  |
| `renormalizer/lib/bipartite_matching/__init__.py` | 0 |  |
| `renormalizer/lib/bipartite_matching/bipartite_matching.py` | 128 | augment:12, max_bipartite_matching:23, max_bipartite_matching2:39, _alternate:56, bipartite_vertex_cover:67 |
| `renormalizer/lib/davidson/__init__.py` | 0 |  |
| `renormalizer/lib/davidson/davidson.py` | 581 | _fill_heff_hermitian:54, davidson:73, davidson1:154, make_diag_precond:444, _qr:453, _gen_x0:479, _sort_elast:489, LinearDependenceError:511, H5TmpFile:515, _Xlist:545 |
| `renormalizer/lib/davidson/logger.py` | 212 | flush:89, log:94, error:98, warn:103, info:109, note:113, debug:117, debug1:121, debug2:125, debug3:129, debug4:133, stdout:137, timer:142, timer_debug1:157, Logger:167, new_logger:194 |
| `renormalizer/lib/integrate/__init__.py` | 0 |  |
| `renormalizer/lib/integrate/_ivp/__init__.py` | 6 |  |
| `renormalizer/lib/integrate/_ivp/base.py` | 280 | check_arguments:6, OdeSolver:27, DenseOutput:221, ConstantDenseOutput:263 |
| `renormalizer/lib/integrate/_ivp/common.py` | 436 | validate_first_step:13, validate_max_step:22, warn_extraneous:29, validate_tol:49, norm:65, select_initial_step:72, OdeSolution:129, num_jac:254, _dense_num_jac:328, _sparse_num_jac:370 |
| `renormalizer/lib/integrate/_ivp/ivp.py` | 535 | OdeResult:20, prepare_events:24, solve_event_equation:49, handle_events:77, find_active_events:127, solve_ivp:151 |
| `renormalizer/lib/integrate/_ivp/rk.py` | 454 | rk_step:20, RungeKutta:86, RK23:204, RK45:293, RkDenseOutput:432 |
| `renormalizer/lib/integrate/integrate.py` | 17 | solve_ivp:12 |
| `renormalizer/lib/krylov/__init__.py` | 0 |  |
| `renormalizer/lib/krylov/krylov.py` | 84 | _expm_krylov:15, expm_krylov:27 |
| `renormalizer/model/__init__.py` | 9 |  |
| `renormalizer/model/basis.py` | 1048 | BasisSet:14, BasisSHO:110, BasisHopsBoson:342, BasisSineDVR:387, BasisMultiElectron:755, BasisMultiElectronVac:813, BasisSimpleElectron:882, BasisHalfSpin:932, BasisDummy:999, x_power_k:1020, p_power_k:1046 |
| `renormalizer/model/h_qc.py` | 196 | read_fcidump:14, int_to_h:50, generate_ladder_operator:72, simplify_op:85, qc_model:127 |
| `renormalizer/model/model.py` | 543 | Model:18, HolsteinModel:231, SpinBosonModel:410, TI1DModel:442, construct_j_matrix:513, load_from_dict:523, heisenberg_ops:536 |
| `renormalizer/model/mol.py` | 60 | Mol:13 |
| `renormalizer/model/op.py` | 528 | Op:11, OpSum:406 |
| `renormalizer/model/phonon.py` | 154 | all_positive_or_all_negative:14, Phonon:22 |
| `renormalizer/mps/__init__.py` | 7 |  |
| `renormalizer/mps/backend.py` | 216 | try_import_cupy:29, get_git_commit_hash:53, Backend:97 |
| `renormalizer/mps/gs.py` | 745 | construct_mps_mpo:34, optimize_mps:54, single_sweep:174, get_ham_direct:307, sign_fix:372, eigh_direct:383, get_ham_iterative:410, func_sum:480, eigh_iterative:486, DmrgFCISolver:579 |
| `renormalizer/mps/hop_expr.py` | 117 | hop_expr:7 |
| `renormalizer/mps/lib.py` | 457 | Environ:12, contract_one_site_multi_mpo:121, contract_one_site:169, select_basis:253, update_cv:325, select_Xbasis:347, compressed_sum:417, _sum:434, cvec2cmat:442 |
| `renormalizer/mps/matrix.py` | 335 | Matrix:13, zeros:188, eye:194, ones:200, einsum:206, tensordot:210, moveaxis:214, vstack:218, dstack:222, concatenate:226, allclose:231, multi_tensor_contract:243, pair_tensor_contract:283, asnumpy:298, asxp:314, asxp_oe_args:325 |
| `renormalizer/mps/mp.py` | 1227 | MatrixProduct:34 |
| `renormalizer/mps/mpdm.py` | 161 | MpDm:15 |
| `renormalizer/mps/mpo.py` | 494 | Mpo:28, StackedMpo:483 |
| `renormalizer/mps/mps.py` | 2169 | adaptive_tdvp:46, Mps:118, projector:1819, integrand_func_factory:1849, transferMat:1892, _mu_regularize:1926, expand_bond_dimension:1934, expand_bond_dimension_general:1963, normalize:2025, BraKetPair:2061, min_abs:2091, _construct_freq_environ:2103, _get_freq_environ:2149 |
| `renormalizer/mps/oe_contract_wrap.py` | 58 | log_error:12, update_kwargs:24, oe_contract:37, oe_contract_expression:47 |
| `renormalizer/mps/svd_qn.py` | 317 | optimized_svd:12, add_orthonormal_basis:52, blockappend:66, blockrecover:89, svd_qn:99, eigh_qn:243, add_outer:305, get_qn_mask:316 |
| `renormalizer/mps/symbolic_mpo.py` | 726 | construct_symbolic_mpo:22, _construct_symbolic_mpo:164, _construct_symbolic_mpo_one_site:189, _decompose_graph:216, _decompose_qr:291, _compute_qn:350, _terms_to_table:356, _deduplicate_table:420, compose_symbolic_mo:443, symbolic_mo_to_numeric_mo:457, _format_symbolic_mpo:471, multiply_out_op_sum_list_by_out_op:519, expand_out_op_sum_list:530, check_swap_consistency:538, _grouped_to_list:571, table_row_swapped_jw:582, table_and_factor_swapped_jw:638, swap_site:650 |
| `renormalizer/mps/tda.py` | 516 | TDA:18, merge:509 |
| `renormalizer/mps/thermalprop.py` | 168 | ThermalProp:13, load_thermal_state:151 |
| `renormalizer/property/__init__.py` | 1 |  |
| `renormalizer/property/ops.py` | 85 | e_ph_static_correlation:8, x_average:72, x_square_average:79 |
| `renormalizer/property/property.py` | 81 | Property:4 |
| `renormalizer/sbm/__init__.py` | 4 |  |
| `renormalizer/sbm/lib.py` | 217 | DebyeSpectralDensityFunction:18, SpectralDensityFunction:38, ColeDavidsonSDF:142, param2mollist:205 |
| `renormalizer/sbm/sbm.py` | 92 | SpinBosonDynamics:13 |
| `renormalizer/spectra/__init__.py` | 6 |  |
| `renormalizer/spectra/base.py` | 46 | SpectraTdMpsJobBase:11 |
| `renormalizer/spectra/exact.py` | 104 | SpectraExact:15 |
| `renormalizer/spectra/finitet.py` | 150 | BraKetPairEmiFiniteT:16, BraKetPairAbsFiniteT:21, SpectraFiniteT:25 |
| `renormalizer/spectra/zerot.py` | 82 | SpectraZeroT:15, SpectraOneWayPropZeroT:68, SpectraTwoWayPropZeroT:75 |
| `renormalizer/tn/__init__.py` | 6 |  |
| `renormalizer/tn/gs.py` | 131 | optimize_ttns:18, optimize_recursion:31, optimize_2site:60, eigh_iterative:79, vec2tensor:128 |
| `renormalizer/tn/hop_expr.py` | 154 | hop_expr0:10, hop_expr1:46, hop_expr2:76, _contract_expression:120, _get_hdiag:135 |
| `renormalizer/tn/node.py` | 257 | TreeNode:8, TreeNodeBasis:59, TreeNodeTensor:136, TreeNodeEnviron:197, TreeNodeText:208, copy_connection:218, build_connection_adj_mat:246 |
| `renormalizer/tn/symbolic_ttno.py` | 103 | compose_symbolic_mo_general:16, symbolic_mo_to_numeric_mo_general:36, construct_symbolic_ttno:55 |
| `renormalizer/tn/time_evolution.py` | 298 | time_derivative_vmf:22, regularized_inversion:48, evolve_tdvp_vmf:55, evolve_prop_and_compress_tdrk4:70, evolve_tdvp_ps:79, _tdvp_ps_forward:102, _tdvp_ps_backward:143, evolve_tdvp_ps2:177, _tdvp_ps2_recursion_forward:190, _tdvp_ps2_recursion_backward:226, evolve_2site:262, evolve_1site:272, evolve_0site:281 |
| `renormalizer/tn/tree.py` | 1809 | TTNBase:24, TTNO:116, TTNS:320, TTNEnviron:1577, from_mps:1723, compress_recursion:1747, truncate_tensors:1761, moveaxis:1770, get_skip_pidx:1794 |
| `renormalizer/tn/treebase.py` | 422 | Tree:12, BasisTree:82, approximate_partition:398, print_as_tree:408 |
| `renormalizer/tn/utils_eph.py` | 41 | max_entangled_ex:6 |
| `renormalizer/transport/__init__.py` | 5 |  |
| `renormalizer/transport/dynamics.py` | 295 | InitElectron:24, ChargeDiffusionDynamics:32, calc_r_square:289 |
| `renormalizer/transport/kubo.py` | 365 | TransportKubo:18 |
| `renormalizer/transport/spectral_function.py` | 137 | SpectralFunctionZT:15 |
| `renormalizer/utils/__init__.py` | 18 |  |
| `renormalizer/utils/configs.py` | 416 | CompressCriteria:13, OFS:27, CompressConfig:41, OptimizeConfig:267, EvolveMethod:302, parse_memory_limit:324, EvolveConfig:342 |
| `renormalizer/utils/constant.py` | 62 | nm2au:45, au2nm:48 |
| `renormalizer/utils/elementop.py` | 172 | get_op_matrix:12, e_op_matrix:25, ph_op_matrix:29, ph_element_op:44, e_element_op:112, construct_e_op_dict:161, construct_ph_op_dict:168 |
| `renormalizer/utils/log.py` | 48 | getLogger:15, init_log:19, set_stream_level:29, disable_stream_output:33, register_file_output:38 |
| `renormalizer/utils/quantity.py` | 103 | convert_to_au:30, Quantity:35 |
| `renormalizer/utils/qutip_utils.py` | 124 | get_clist:12, get_blist:27, get_holstein_hamiltonian:42, get_peierls_hamiltonian:58, get_gs:75, get_qnidx:83, get_sigma_list:88, get_spin_hamiltonian:109 |
| `renormalizer/utils/rk.py` | 230 | TaylorExpansion:28, RungeKutta:37 |
| `renormalizer/utils/tdmps.py` | 223 | TdMpsJob:19 |
| `renormalizer/utils/utils.py` | 58 | sizeof_fmt:15, cached_property:23, calc_vn_entropy:41, calc_vn_entropy_dm:51 |
| `renormalizer/vibration/__init__.py` | 3 |  |
| `renormalizer/vibration/vscf.py` | 123 | Vscf:16 |
| `renormalizer/vibronic/__init__.py` | 3 |  |
| `renormalizer/vibronic/vibronic.py` | 120 | VibronicModelDynamics:11 |
