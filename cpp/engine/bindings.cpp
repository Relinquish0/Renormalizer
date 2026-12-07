#include "core.hpp"
#include "ttns.hpp"
#include <algorithm>
#include <cstring>
#include <tuple>
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using namespace reno;
static py::dtype numpy_dtype(DType d) {
    switch (d) {
    case DType::f32:
        return py::dtype("float32");
    case DType::f64:
        return py::dtype("float64");
    case DType::c64:
        return py::dtype("complex64");
    default:
        return py::dtype("complex128");
    }
}
static DType dtype_from(py::dtype d) {
    for (auto t : {DType::f32, DType::f64, DType::c64, DType::c128})
        if (d.equal(numpy_dtype(t)))
            return t;
    throw py::type_error("native-endian float32/64 or complex64/128 required");
}
static Tensor from_numpy(py::array input, std::shared_ptr<Context> context) {
    auto d = dtype_from(input.dtype());
    auto a = py::array::ensure(input, py::array::c_style);
    if (!a)
        throw py::type_error("NumPy array required");
    Shape shape(a.shape(), a.shape() + a.ndim());
    Tensor out(context, shape, d);
    const void *source = a.data();
    {
        py::gil_scoped_release release;
        out.copy_from_host(source);
    }
    return out;
}
static py::array to_numpy(const Tensor &t) {
    std::vector<py::ssize_t> shape(t.shape.begin(), t.shape.end());
    py::array out(numpy_dtype(t.dtype), shape);
    void *destination = out.mutable_data();
    {
        py::gil_scoped_release release;
        t.copy_to_host(destination);
    }
    return out;
}
static Tensor from_cuda(py::object obj, std::shared_ptr<Context> context) {
    if (context->device < 0)
        throw py::value_error("CUDA import requires a CUDA context");
    py::dict info = obj.attr("__cuda_array_interface__").cast<py::dict>();
    auto shape = info["shape"].cast<Shape>();
    auto d = dtype_from(py::dtype(info["typestr"].cast<std::string>()));
    if (info.contains("strides") && !info["strides"].is_none()) {
        auto strides = info["strides"].cast<Shape>();
        int64_t expected = itemsize(d);
        for (int i = int(shape.size()) - 1; i >= 0; --i) {
            if (shape[i] > 1 && strides[i] != expected)
                throw py::value_error("CUDA import requires C-contiguous input");
            expected *= shape[i];
        }
    }
    auto pointer = reinterpret_cast<void *>(info["data"].cast<py::tuple>()[0].cast<uintptr_t>());
    Tensor out(context, shape, d);
    if (!out.size())
        return out;
    cudaPointerAttributes attributes{};
    check(cudaPointerGetAttributes(&attributes, pointer), "CUDA input pointer");
    {
        py::gil_scoped_release release;
        DeviceGuard source(attributes.device);
        check(cudaDeviceSynchronize(), "producer synchronize");
        DeviceGuard target(context->device);
        check(cudaMemcpyPeerAsync(out.data(), context->device, pointer, attributes.device,
                                  out.nbytes(), context->stream),
              "import CUDA copy");
        context->synchronize();
    }
    return out;
}
static std::vector<TtnsInstruction> parse_ttns_program(py::list definitions) {
    std::vector<TtnsInstruction> program;
    auto plan=[](py::list value) {
        std::vector<ReferenceStep> result;
        for(auto item:value) {
            auto s=py::cast<py::tuple>(item);
            result.push_back({py::cast<int>(s[0]),py::cast<int>(s[1]),py::cast<Shape>(s[2]),
                              py::cast<Shape>(s[3]),py::cast<Shape>(s[4])});
        }
        return result;
    };
    for(auto item:definitions) {
        auto d=py::cast<py::dict>(item);TtnsInstruction op;
        op.kind=py::cast<std::string>(d["kind"]);
        op.inputs=py::cast<Shape>(d["inputs"]);op.outputs=py::cast<Shape>(d["outputs"]);
        if(d.contains("shape"))op.shape=py::cast<Shape>(d["shape"]);
        if(d.contains("permutation"))op.permutation=py::cast<Shape>(d["permutation"]);
        if(d.contains("node"))op.node=py::cast<int>(d["node"]);
        if(d.contains("sign"))op.sign=py::cast<int>(d["sign"]);
        if(d.contains("plan"))op.plan=plan(py::cast<py::list>(d["plan"]));
        if(d.contains("terms"))for(auto entry:py::cast<py::list>(d["terms"])) {
            auto term=py::cast<py::dict>(entry);TtnsInstruction::Term t;
            t.target=py::cast<int>(term["target"]);t.source=py::cast<int>(term["source"]);
            t.inputs=py::cast<Shape>(term["inputs"]);t.plan=plan(py::cast<py::list>(term["plan"]));
            op.terms.push_back(std::move(t));
        }
        program.push_back(std::move(op));
    }
    return program;
}
PYBIND11_MODULE(_engine, m) {
    m.doc() = "Owned tensor storage and native execution (no Python callbacks inside operators, "
              "Krylov or sweep).";
    py::enum_<DType>(m, "DType")
        .value("float32", DType::f32)
        .value("float64", DType::f64)
        .value("complex64", DType::c64)
        .value("complex128", DType::c128);
    py::class_<Context, std::shared_ptr<Context>>(m, "Context")
        .def(py::init<int>(), py::arg("device") = -1)
        .def_readonly("device", &Context::device)
        .def_readwrite("strided_gemm", &Context::strided_gemm)
        .def("set_cache_limit", &Context::set_cache_limit, py::call_guard<py::gil_scoped_release>())
        .def("set_reference_flags",
             [](Context &c, unsigned flags) {
                 std::lock_guard<std::recursive_mutex> lock(c.mutex);
                 if (flags > 127 || (flags && (c.device < 0 || !reference_runtime_ready())))
                     throw py::value_error(
                         "reference arithmetic requires a configured CUDA context");
                 c.reference_flags = flags;
             })
        .def_readonly("reference_flags", &Context::reference_flags)
        .def("synchronize", &Context::synchronize, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("stats", [](Context &c) {
            std::lock_guard<std::recursive_mutex> lock(c.mutex);
            py::dict d;
            d["live_bytes"] = c.live_bytes;
            d["peak_live_bytes"] = c.peak_bytes;
            d["cached_bytes"] = c.cached_bytes;
            d["h2d_bytes"] = c.h2d_bytes;
            d["d2h_bytes"] = c.d2h_bytes;
            d["peer_bytes"] = c.peer_bytes;
            d["cache_limit_bytes"] = c.cache_limit_bytes;
            d["system_allocations"] = c.system_allocations;
            d["system_frees"] = c.system_frees;
            d["pack_calls"] = c.pack_calls;
            d["pack_bytes"] = c.pack_bytes;
            d["transpose_gemms"] = c.transpose_gemms;
            d["batched_gemms"] = c.batched_gemms;
            d["batched_pairs"] = c.batched_pairs;
            d["pointer_h2d_bytes"] = c.pointer_h2d_bytes;
            return d;
        });
    py::class_<Tensor>(m, "Tensor")
        .def(py::init<std::shared_ptr<Context>, Shape, DType, bool>(), py::arg("context"),
             py::arg("shape"), py::arg("dtype") = DType::c128, py::arg("zero") = false)
        .def_static("from_numpy", &from_numpy)
        .def_static("from_cuda", &from_cuda)
        .def("to_numpy", &to_numpy)
        .def("to", &Tensor::to, py::call_guard<py::gil_scoped_release>())
        .def("clone", &Tensor::clone, py::call_guard<py::gil_scoped_release>())
        .def("reshape", &Tensor::reshape, py::call_guard<py::gil_scoped_release>())
        .def("transpose", &Tensor::transpose, py::call_guard<py::gil_scoped_release>())
        .def("conjugate", &Tensor::conjugate, py::call_guard<py::gil_scoped_release>())
        .def("scaled", &Tensor::scaled, py::call_guard<py::gil_scoped_release>())
        .def("axpy", &Tensor::axpy, py::call_guard<py::gil_scoped_release>())
        .def("norm", &Tensor::norm, py::call_guard<py::gil_scoped_release>())
        .def("dot", &Tensor::dot, py::arg("other"), py::arg("conjugate") = true,
             py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("shape", [](const Tensor &t) { return t.shape; })
        .def_property_readonly("strides",
                               [](const Tensor &t) {
                                   auto s = t.strides;
                                   for (auto &x : s)
                                       x *= itemsize(t.dtype);
                                   return s;
                               })
        .def_property_readonly("dtype", [](const Tensor &t) { return numpy_dtype(t.dtype); })
        .def_property_readonly("device", [](const Tensor &t) { return t.context()->device; })
        .def_property_readonly("nbytes", &Tensor::nbytes)
        .def("shares_storage",
             [](const Tensor &a, const Tensor &b) { return a.storage == b.storage; })
        .def_property_readonly("__cuda_array_interface__", [](const Tensor &t) {
            if (t.context()->device < 0)
                throw py::attribute_error("CPU tensor has no CUDA array interface");
            t.context()->synchronize();
            py::dict d;
            d["version"] = 3;
            d["shape"] = py::tuple(py::cast(t.shape));
            Shape strides = t.strides;
            for (auto &x : strides)
                x *= itemsize(t.dtype);
            d["strides"] = py::tuple(py::cast(strides));
            d["typestr"] = numpy_dtype(t.dtype).attr("str");
            d["data"] = py::make_tuple(reinterpret_cast<uintptr_t>(t.data()), true);
            d["stream"] = py::none();
            return d;
        });
    m.def("contract", &reno::contract, py::call_guard<py::gil_scoped_release>());
    m.def("configure_reference_runtime", &configure_reference_runtime);
    m.def("_register_reference_plan",
          [](std::shared_ptr<Context> context, std::string equation, std::vector<Shape> shapes,
             std::vector<std::tuple<int, int, Shape, Shape, Shape>> definitions) {
              std::lock_guard<std::recursive_mutex> lock(context->mutex);
              std::vector<ReferenceStep> steps;
              auto current = shapes;
              for (auto &shape : current)
                  product(shape);
              for (auto &x : definitions) {
                  ReferenceStep step{std::get<0>(x), std::get<1>(x), std::get<2>(x), std::get<3>(x),
                                     std::get<4>(x)};
                  if (step.left < 0 || step.right < 0 || step.left == step.right ||
                      size_t(step.left) >= current.size() || size_t(step.right) >= current.size())
                      throw py::value_error("invalid reference operand indices");
                  const auto &a = current[step.left];
                  const auto &b = current[step.right];
                  if (step.left_axes.size() != step.right_axes.size())
                      throw py::value_error("reference axes mismatch");
                  std::vector<bool> la(a.size()), rb(b.size());
                  Shape natural, out;
                  for (size_t i = 0; i < step.left_axes.size(); ++i) {
                      auto l = step.left_axes[i], r = step.right_axes[i];
                      if (l < 0 || r < 0 || size_t(l) >= a.size() || size_t(r) >= b.size() ||
                          la[l] || rb[r] || a[l] != b[r])
                          throw py::value_error("invalid reference contraction axes");
                      la[l] = rb[r] = true;
                  }
                  for (size_t i = 0; i < a.size(); ++i)
                      if (!la[i])
                          natural.push_back(a[i]);
                  for (size_t i = 0; i < b.size(); ++i)
                      if (!rb[i])
                          natural.push_back(b[i]);
                  if (step.permutation.size() != natural.size())
                      throw py::value_error("invalid reference output rank");
                  std::vector<bool> used(natural.size());
                  for (auto i : step.permutation) {
                      if (i < 0 || size_t(i) >= natural.size() || used[i])
                          throw py::value_error("invalid reference permutation");
                      used[i] = true;
                      out.push_back(natural[i]);
                  }
                  current.erase(current.begin() + std::max(step.left, step.right));
                  current.erase(current.begin() + std::min(step.left, step.right));
                  current.push_back(out);
                  steps.push_back(step);
              }
              if (current.size() != 1)
                  throw py::value_error("incomplete reference contraction plan");
              context->reference_plans[{equation, shapes}] = steps;
          });
    m.def("_reference_weight_product", &reference_weight_product);
    m.def("_krylov_weights", &exponential_coefficients, py::arg("alpha"), py::arg("beta"),
          py::arg("norm"), py::arg("dt"), py::arg("reference") = false);
    m.def("_reference_divide", [](const Tensor &a, double b) {
        Tensor out(a.context(), a.shape, a.dtype);
        reference_divide(out, a, b);
        return out;
    });
    m.def("_reference_residual",
          [](Tensor w, const Tensor &q, double a, const Tensor &p, double b) {
              reference_residual(w, q, a, &p, b);
              return w;
          });
    py::class_<BlockSparseTensor>(m, "BlockSparseTensor")
        .def_static("from_dense", &BlockSparseTensor::from_dense, py::arg("tensor"),
                    py::arg("charges"), py::arg("flows"), py::arg("total"),
                    py::arg("validate") = true, py::call_guard<py::gil_scoped_release>())
        .def("dense", &BlockSparseTensor::dense, py::call_guard<py::gil_scoped_release>())
        .def("scaled", &BlockSparseTensor::scaled, py::call_guard<py::gil_scoped_release>())
        .def("to", &BlockSparseTensor::to, py::call_guard<py::gil_scoped_release>())
        .def("contract", &BlockSparseTensor::contract, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("shape", [](const BlockSparseTensor &t) { return t.shape; })
        .def_property_readonly("stored_elements", &BlockSparseTensor::stored_elements)
        .def_property_readonly("block_keys",
                               [](const BlockSparseTensor &t) {
                                   std::vector<std::vector<Charge>> keys;
                                   for (auto &b : t.blocks)
                                       keys.push_back(b.key);
                                   return keys;
                               })
        .def_property_readonly("blocks", [](const BlockSparseTensor &t) {
            std::vector<Tensor> out;
            for (auto &b : t.blocks)
                out.push_back(b.values);
            return out;
        });
    py::class_<Operator, std::shared_ptr<Operator>>(m, "Operator");
    m.def("svd_split", &svd_split, py::call_guard<py::gil_scoped_release>());
    m.def("qr_split_many",[](const std::vector<Tensor> &values) {
        TtnsWorkspace workspace;py::gil_scoped_release release;return qr_split_many(values,workspace);
    });
    m.def("matched_krylov", [](const Operator &op, const Tensor &x, double tau) {
        KrylovResult result;
        { py::gil_scoped_release release; result=matched_krylov(op,x,tau); }
        return py::make_tuple(result.value,result.iterations);
    });
    py::class_<TtnsEngine>(m, "TtnsEngine")
        .def(py::init([](std::vector<Tensor> initial, size_t nodes, size_t count, size_t keep, py::list definitions) {
            std::vector<TtnsInstruction> program;
            for(auto item:definitions) {
                auto d=py::cast<py::dict>(item);
                TtnsInstruction op;
                op.kind=py::cast<std::string>(d["kind"]);
                op.inputs=py::cast<Shape>(d["inputs"]); op.outputs=py::cast<Shape>(d["outputs"]);
                if(d.contains("shape")) op.shape=py::cast<Shape>(d["shape"]);
                if(d.contains("permutation")) op.permutation=py::cast<Shape>(d["permutation"]);
                if(d.contains("node")) op.node=py::cast<int>(d["node"]);
                if(d.contains("sign")) op.sign=py::cast<int>(d["sign"]);
                if(d.contains("plan")) for(auto step:py::cast<py::list>(d["plan"])) {
                    auto s=py::cast<py::tuple>(step);
                    op.plan.push_back({py::cast<int>(s[0]),py::cast<int>(s[1]),py::cast<Shape>(s[2]),
                                       py::cast<Shape>(s[3]),py::cast<Shape>(s[4])});
                }
                if(d.contains("terms")) for(auto item:py::cast<py::list>(d["terms"])) {
                    auto td=py::cast<py::dict>(item);
                    TtnsInstruction::Term term;
                    term.target=py::cast<int>(td["target"]); term.source=py::cast<int>(td["source"]);
                    term.inputs=py::cast<Shape>(td["inputs"]);
                    for(auto step:py::cast<py::list>(td["plan"])) {
                        auto s=py::cast<py::tuple>(step);
                        term.plan.push_back({py::cast<int>(s[0]),py::cast<int>(s[1]),py::cast<Shape>(s[2]),
                                             py::cast<Shape>(s[3]),py::cast<Shape>(s[4])});
                    }
                    op.terms.push_back(std::move(term));
                }
                program.push_back(std::move(op));
            }
            return std::make_unique<TtnsEngine>(std::move(initial),nodes,count,keep,std::move(program));
        }))
        .def("step", &TtnsEngine::step, py::call_guard<py::gil_scoped_release>())
        .def_readwrite("reuse_workspace", &TtnsEngine::reuse_workspace)
        .def_readwrite("krylov_cap", &TtnsEngine::krylov_cap)
        .def_readwrite("python_lanczos", &TtnsEngine::python_lanczos)
        .def_readwrite("krylov_block_size", &TtnsEngine::krylov_block_size)
        .def_readwrite("krylov_rtol", &TtnsEngine::krylov_rtol)
        .def_readwrite("krylov_atol", &TtnsEngine::krylov_atol)
        .def_readwrite("batch_pairs", &TtnsEngine::batch_pairs)
        .def_readwrite("svd_workers", &TtnsEngine::svd_workers)
        .def("root_populations", &TtnsEngine::root_populations, py::call_guard<py::gil_scoped_release>())
        .def("observe", [](const TtnsEngine &engine, size_t count, py::list definitions, size_t output) {
            std::vector<TtnsInstruction> program;
            for(auto item:definitions) {
                auto d=py::cast<py::dict>(item); TtnsInstruction op;
                op.kind=py::cast<std::string>(d["kind"]);
                op.inputs=py::cast<Shape>(d["inputs"]); op.outputs=py::cast<Shape>(d["outputs"]);
                if(d.contains("plan")) for(auto step:py::cast<py::list>(d["plan"])) {
                    auto s=py::cast<py::tuple>(step);
                    op.plan.push_back({py::cast<int>(s[0]),py::cast<int>(s[1]),py::cast<Shape>(s[2]),
                                      py::cast<Shape>(s[3]),py::cast<Shape>(s[4])});
                }
                program.push_back(std::move(op));
            }
            py::gil_scoped_release release;
            return engine.observe(count,program,output);
        })
        .def("export_sites", &TtnsEngine::export_sites, py::call_guard<py::gil_scoped_release>())
        .def_readonly("steps", &TtnsEngine::steps)
        .def_property_readonly("trace", [](const TtnsEngine &e) { return e.trace; });
    py::class_<ShardedTtnsEngine>(m,"ShardedTtnsEngine")
        .def(py::init([](std::vector<Tensor> initial,size_t nodes,size_t count,size_t keep,py::list definitions,
                        std::vector<std::shared_ptr<Context>> contexts,std::vector<int> placement,std::vector<int> owners) {
            return std::make_unique<ShardedTtnsEngine>(std::move(initial),nodes,count,keep,
                parse_ttns_program(definitions),std::move(contexts),std::move(placement),std::move(owners));
        }))
        .def("step",&ShardedTtnsEngine::step,py::call_guard<py::gil_scoped_release>())
        .def("export_sites",&ShardedTtnsEngine::export_sites,py::call_guard<py::gil_scoped_release>())
        .def("root_populations",&ShardedTtnsEngine::root_populations,py::call_guard<py::gil_scoped_release>())
        .def_readwrite("reuse_workspace",&ShardedTtnsEngine::reuse_workspace)
        .def_readwrite("batch_pairs",&ShardedTtnsEngine::batch_pairs)
        .def_readwrite("svd_workers",&ShardedTtnsEngine::svd_workers)
        .def_readwrite("python_lanczos",&ShardedTtnsEngine::python_lanczos)
        .def_readwrite("krylov_cap",&ShardedTtnsEngine::krylov_cap)
        .def_readwrite("krylov_block_size",&ShardedTtnsEngine::krylov_block_size)
        .def_readwrite("krylov_rtol",&ShardedTtnsEngine::krylov_rtol)
        .def_readwrite("krylov_atol",&ShardedTtnsEngine::krylov_atol)
        .def_readonly("steps",&ShardedTtnsEngine::steps)
        .def_readonly("placement",&ShardedTtnsEngine::placement)
        .def_readonly("peer_access",&ShardedTtnsEngine::peer_access)
        .def_property_readonly("trace",[](const ShardedTtnsEngine &e){return e.trace;});
#ifdef RENO_MPI_ENGINE
    m.def("mpi_initialize",&mpi_initialize,py::call_guard<py::gil_scoped_release>());
    m.def("mpi_finalize",&mpi_finalize,py::call_guard<py::gil_scoped_release>());
    m.def("mpi_agree_error",&mpi_agree_error,py::call_guard<py::gil_scoped_release>());
    m.def("mpi_broadcast_bytes",[](py::bytes value) {
        std::string packet=value;
        {py::gil_scoped_release release;packet=mpi_broadcast_string(std::move(packet));}
        return py::bytes(packet);
    });
    m.def("mpi_barrier",[] { if(MPI_Barrier(MPI_COMM_WORLD)!=MPI_SUCCESS)throw std::runtime_error("MPI barrier failed"); },
          py::call_guard<py::gil_scoped_release>());
    py::class_<MpiHostTtnsEngine>(m,"MpiHostTtnsEngine")
        .def(py::init([](std::vector<Tensor> initial,Shape ids,std::vector<Shape> shapes,size_t sites,size_t immutable,
                        py::list definitions,std::vector<int> owners,std::vector<int> placement,
                        std::shared_ptr<Context> host,std::shared_ptr<Context> compute) {
            auto program=parse_ttns_program(definitions);py::gil_scoped_release release;
            return std::make_unique<MpiHostTtnsEngine>(std::move(initial),std::move(ids),std::move(shapes),sites,immutable,
                std::move(program),std::move(owners),std::move(placement),std::move(host),std::move(compute));
        }))
        .def("step",&MpiHostTtnsEngine::step,py::call_guard<py::gil_scoped_release>())
        .def("populations",&MpiHostTtnsEngine::populations,py::call_guard<py::gil_scoped_release>())
        .def("export_sites",&MpiHostTtnsEngine::export_sites,py::call_guard<py::gil_scoped_release>())
        .def("export_owned_sites",&MpiHostTtnsEngine::export_owned_sites,py::call_guard<py::gil_scoped_release>())
        .def("export_owned_site",&MpiHostTtnsEngine::export_owned_site,py::call_guard<py::gil_scoped_release>())
        .def_readonly("rank",&MpiHostTtnsEngine::rank).def_readonly("size",&MpiHostTtnsEngine::size)
        .def_readonly("steps",&MpiHostTtnsEngine::steps)
        .def_readonly("host_context",&MpiHostTtnsEngine::host_context)
        .def_readonly("compute_context",&MpiHostTtnsEngine::compute_context)
        .def_readonly("halo_sent_bytes",&MpiHostTtnsEngine::halo_sent_bytes)
        .def_readonly("halo_received_bytes",&MpiHostTtnsEngine::halo_received_bytes)
        .def_readonly("basis_peak_bytes",&MpiHostTtnsEngine::basis_peak_bytes)
        .def_readonly("local_vector_peak_bytes",&MpiHostTtnsEngine::local_vector_peak_bytes)
        .def_readonly("staged_constants_peak_bytes",&MpiHostTtnsEngine::staged_constants_peak_bytes)
        .def_readwrite("batch_pairs",&MpiHostTtnsEngine::batch_pairs)
        .def_readwrite("svd_workers",&MpiHostTtnsEngine::svd_workers)
        .def_readwrite("krylov_rtol",&MpiHostTtnsEngine::krylov_rtol)
        .def_readwrite("krylov_atol",&MpiHostTtnsEngine::krylov_atol)
        .def_readwrite("basis_chunk_size",&MpiHostTtnsEngine::basis_chunk_size)
        .def_readwrite("cache_environments",&MpiHostTtnsEngine::cache_environments)
        .def_readwrite("persistent_env_end",&MpiHostTtnsEngine::persistent_env_end)
        .def_readwrite("transactional",&MpiHostTtnsEngine::transactional)
        .def_readwrite("normalize_roots",&MpiHostTtnsEngine::normalize_roots)
        .def_readwrite("hamiltonian_shift",&MpiHostTtnsEngine::hamiltonian_shift)
        .def_property_readonly("trace",[](const MpiHostTtnsEngine &e){return e.trace;});
#endif
    py::class_<GraphOperator, Operator, std::shared_ptr<GraphOperator>>(m, "GraphOperator")
        .def(py::init<std::vector<Tensor>, Shape, std::vector<Shape>, Shape,
                      std::vector<std::vector<int>>>())
        .def("apply", &GraphOperator::apply, py::call_guard<py::gil_scoped_release>());
    py::class_<DenseOperator, Operator, std::shared_ptr<DenseOperator>>(m, "DenseOperator")
        .def(py::init<Tensor>())
        .def("apply", &DenseOperator::apply, py::call_guard<py::gil_scoped_release>());
    py::class_<LocalOperator, Operator, std::shared_ptr<LocalOperator>>(m, "LocalOperator")
        .def(py::init<Tensor, Tensor, Tensor>(), py::arg("left"), py::arg("right"), py::arg("mpo"))
        .def(py::init([](Tensor l, Tensor r) { return std::make_shared<LocalOperator>(l, r); }))
        .def("apply", &LocalOperator::apply, py::call_guard<py::gil_scoped_release>());
    m.def(
        "krylov",
        [](const Operator &op, const Tensor &x, Complex dt, int block, double rt, double at) {
            KrylovResult r;
            {
                py::gil_scoped_release release;
                r = reno::krylov(op, x, dt, block, rt, at);
            }
            return py::make_tuple(r.value, r.iterations);
        },
        py::arg("operator"), py::arg("initial"), py::arg("dt"), py::arg("block_size") = 50,
        py::arg("rtol") = 1e-5, py::arg("atol") = 1e-8);
    m.def("qn_qr", [](const Tensor &x, const Charges &l, const Charges &r, const Charge &total,
                      bool system) {
        QRResult q;
        {
            py::gil_scoped_release release;
            q = reno::qn_qr(x, l, r, total, system);
        }
        return py::make_tuple(q.u, q.left, q.v, q.right);
    });
    py::class_<MpsEngine>(m, "MpsEngine")
        .def(py::init<std::vector<Tensor>, std::vector<Tensor>, std::vector<Charges>,
                      std::vector<Charges>, Charge, int, bool>(),
             py::call_guard<py::gil_scoped_release>())
        .def("step", &MpsEngine::step, py::call_guard<py::gil_scoped_release>())
        .def("clone", &MpsEngine::clone)
        .def("norm", &MpsEngine::norm, py::call_guard<py::gil_scoped_release>())
        .def("export_sites", &MpsEngine::export_sites, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("bonds",
                               [](const MpsEngine &s) {
                                   std::lock_guard<std::recursive_mutex> lock(s.context->mutex);
                                   return s.bonds;
                               })
        .def_property_readonly("center",
                               [](const MpsEngine &s) {
                                   std::lock_guard<std::recursive_mutex> lock(s.context->mutex);
                                   return s.center;
                               })
        .def_property_readonly("to_right",
                               [](const MpsEngine &s) {
                                   std::lock_guard<std::recursive_mutex> lock(s.context->mutex);
                                   return s.to_right;
                               })
        .def_property_readonly("last_iterations",
                               [](const MpsEngine &s) {
                                   std::lock_guard<std::recursive_mutex> lock(s.context->mutex);
                                   return s.last_iterations;
                               })
        .def_property_readonly("storage_elements", [](const MpsEngine &s) {
            std::lock_guard<std::recursive_mutex> lock(s.context->mutex);
            size_t n = 0;
            for (auto &t : s.sites)
                n += t.stored_elements();
            return n;
        });
    py::class_<BlockVector>(m, "BlockVector")
        .def(py::init([](std::vector<Tensor> v) { return BlockVector{v}; }))
        .def_readonly("parts", &BlockVector::parts)
        .def("norm", &BlockVector::norm, py::call_guard<py::gil_scoped_release>())
        .def("scaled", &BlockVector::scaled, py::call_guard<py::gil_scoped_release>());
    py::class_<CoupledOperator>(m, "CoupledOperator")
        .def(py::init([](std::vector<Shape> shapes, std::vector<std::shared_ptr<Context>> ctx) {
            return CoupledOperator{{}, shapes, ctx};
        }))
        .def("add_term",
             [](CoupledOperator &op, size_t i, size_t j, std::shared_ptr<Operator> term) {
                 if (i >= op.shapes.size() || j >= op.shapes.size())
                     throw py::value_error("term index out of range");
                 op.terms.push_back({i, j, term});
             })
        .def("apply", &CoupledOperator::apply, py::call_guard<py::gil_scoped_release>());
    m.def(
        "block_krylov",
        [](const CoupledOperator &op, const BlockVector &x, Complex dt, int block, double rt,
           double at) {
            BlockKrylovResult r;
            {
                py::gil_scoped_release release;
                r = reno::krylov(op, x, dt, block, rt, at);
            }
            return py::make_tuple(r.value, r.iterations);
        },
        py::arg("operator"), py::arg("initial"), py::arg("dt"), py::arg("block_size") = 50,
        py::arg("rtol") = 1e-5, py::arg("atol") = 1e-8);
}
