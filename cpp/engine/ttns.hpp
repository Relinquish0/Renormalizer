#pragma once
#include "core.hpp"
#include <array>

namespace reno {
// An import-time compiled tree program. No Python objects/callbacks are retained.
struct TtnsInstruction {
    std::string kind;
    Shape inputs, outputs, shape, permutation;
    std::vector<ReferenceStep> plan;
    int node = -1, sign = 1;
};
std::pair<Tensor, Tensor> svd_split(const Tensor &);
KrylovResult matched_krylov(const Operator &, const Tensor &, double tau,
                           double rtol = 1e-10, double atol = 1e-12, int cap = 12);
struct TtnsEngine {
    std::shared_ptr<Context> context;
    std::vector<Tensor> registers;
    std::vector<TtnsInstruction> program;
    std::vector<int> last_use;
    std::vector<std::array<int, 4>> trace;
    size_t nsites, persistent, immutable_end;
    int steps = 0;
    TtnsEngine(std::vector<Tensor>, size_t nsites, size_t nregisters, size_t persistent,
               std::vector<TtnsInstruction>);
    void step(double dt);
    std::vector<Tensor> export_sites() const;
    Tensor observe(size_t count, const std::vector<TtnsInstruction> &, size_t output) const;
};
} // namespace reno
