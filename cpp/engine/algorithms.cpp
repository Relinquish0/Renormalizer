#include "core.hpp"
// Lanczos recurrence and convergence policy ported from
// renormalizer/lib/krylov/krylov.py (originally pytenet by Christian B. Mendl).
// See LICENSE.krylov for the retained BSD 2-Clause notice.
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace reno {
extern "C" {
void dstemr_(const char *, const char *, const int *, double *, double *, const double *,
             const double *, const int *, const int *, int *, double *, double *, const int *,
             const int *, int *, int *, double *, const int *, int *, const int *, int *, size_t,
             size_t);
void zgeqrf_(const int *, const int *, Complex *, const int *, Complex *, Complex *, const int *,
             int *);
void zungqr_(const int *, const int *, const int *, Complex *, const int *, const Complex *,
             Complex *, const int *, int *);
void zgerqf_(const int *, const int *, Complex *, const int *, Complex *, Complex *, const int *,
             int *);
void zungrq_(const int *, const int *, const int *, Complex *, const int *, const Complex *,
             Complex *, const int *, int *);
}
static Charge add(Charge a, const Charge &b, int sign = 1) {
    if (a.size() != b.size())
        throw std::invalid_argument("charge rank mismatch");
    for (size_t i = 0; i < a.size(); ++i) {
        __int128 v = __int128(a[i]) + __int128(sign) * b[i];
        if (v < INT64_MIN || v > INT64_MAX)
            throw std::overflow_error("charge overflow");
        a[i] = int64_t(v);
    }
    return a;
}
static Shape range(int64_t n) {
    Shape r(n);
    std::iota(r.begin(), r.end(), 0);
    return r;
}
static Shape axes(Shape a, size_t rank) {
    std::vector<bool> seen(rank);
    for (auto &i : a) {
        if (i < 0)
            i += rank;
        if (i < 0 || i >= int64_t(rank) || seen[i])
            throw std::invalid_argument("invalid axes");
        seen[i] = true;
    }
    return a;
}
static Shape free_axes(const Shape &a, size_t rank) {
    Shape r;
    for (size_t i = 0; i < rank; ++i)
        if (std::find(a.begin(), a.end(), i) == a.end())
            r.push_back(i);
    return r;
}
BlockSparseTensor BlockSparseTensor::from_dense(const Tensor &a, std::vector<Charges> labels,
                                                Shape signs, Charge target, bool validate) {
    if (labels.size() != a.shape.size() || signs.size() != a.shape.size() || target.empty())
        throw std::invalid_argument("block metadata rank mismatch");
    BlockSparseTensor out;
    out.shape = a.shape;
    if ((a.context()->reference_flags & 64) && !a.contiguous()) {
        // Match the CPU Matrix -> CuPy boundary: preserve genuinely F-order
        // arrays, but materialize arbitrary NumPy views in C order.
        bool fortran = true;
        int64_t stride = 1;
        Shape canonical(a.shape.size());
        for (size_t i = 0; i < a.shape.size(); ++i) {
            canonical[i] = stride;
            if (a.shape[i] > 1 && a.strides[i] != stride)
                fortran = false;
            stride *= a.shape[i];
        }
        if (fortran)
            out.preferred_strides = canonical;
    }
    out.axes = labels;
    out.flows = signs;
    out.total = target;
    out.context = a.context();
    out.dtype = a.dtype;
    std::vector<std::map<Charge, Shape>> grouped(labels.size());
    size_t combinations = 1;
    for (size_t ax = 0; ax < labels.size(); ++ax) {
        if (int64_t(labels[ax].size()) != a.shape[ax] || (signs[ax] != 1 && signs[ax] != -1))
            throw std::invalid_argument("invalid axis labels/flow");
        for (size_t i = 0; i < labels[ax].size(); ++i) {
            if (labels[ax][i].size() != target.size())
                throw std::invalid_argument("charge rank mismatch");
            grouped[ax][labels[ax][i]].push_back(i);
        }
        if (!grouped[ax].empty() && combinations > 1000000 / grouped[ax].size())
            throw std::invalid_argument("too many sector combinations");
        combinations *= grouped[ax].size();
    }
    std::vector<Charge> key;
    std::vector<Shape> indices;
    std::function<void(size_t, Charge)> visit = [&](size_t ax, Charge q) {
        if (ax == labels.size()) {
            if (q == target)
                out.blocks.push_back({key, indices, gather(a, indices)});
            return;
        }
        for (const auto &entry : grouped[ax]) {
            key.push_back(entry.first);
            indices.push_back(entry.second);
            visit(ax + 1, add(q, entry.first, signs[ax]));
            indices.pop_back();
            key.pop_back();
        }
    };
    visit(0, Charge(target.size(), 0));
    if (validate && !allclose(a, out.dense(), 0, 0))
        throw std::invalid_argument("nonzero values outside allowed QN sectors");
    return out;
}
Tensor BlockSparseTensor::dense() const {
    Tensor out(context, shape, dtype, true);
    if (!preferred_strides.empty())
        out.strides = preferred_strides;
    for (auto &b : blocks)
        scatter(out, b.values, b.indices);
    return out;
}
size_t BlockSparseTensor::stored_elements() const {
    size_t n = 0;
    for (auto &b : blocks)
        n += b.values.size();
    return n;
}
BlockSparseTensor BlockSparseTensor::scaled(Complex x) const {
    auto out = *this;
    for (auto &b : out.blocks)
        b.values = b.values.scaled(x);
    return out;
}
BlockSparseTensor BlockSparseTensor::to(std::shared_ptr<Context> c) const {
    auto out = *this;
    out.context = c;
    for (auto &b : out.blocks)
        b.values = b.values.to(c);
    return out;
}
BlockSparseTensor BlockSparseTensor::contract(const BlockSparseTensor &b, Shape ax,
                                              Shape bx) const {
    if (context != b.context || dtype != b.dtype)
        throw std::invalid_argument("block contraction context/dtype mismatch");
    ax = reno::axes(ax, shape.size());
    bx = reno::axes(bx, b.shape.size());
    if (ax.size() != bx.size())
        throw std::invalid_argument("axes mismatch");
    for (size_t i = 0; i < ax.size(); ++i)
        if (axes[ax[i]] != b.axes[bx[i]] || flows[ax[i]] != -b.flows[bx[i]])
            throw std::invalid_argument(
                "contracted QN axes require equal labels and opposite flows");
    auto af = free_axes(ax, shape.size()), bf = free_axes(bx, b.shape.size());
    BlockSparseTensor out;
    out.context = context;
    out.dtype = dtype;
    out.total = add(total, b.total);
    for (auto i : af) {
        out.shape.push_back(shape[i]);
        out.axes.push_back(axes[i]);
        out.flows.push_back(flows[i]);
    }
    for (auto i : bf) {
        out.shape.push_back(b.shape[i]);
        out.axes.push_back(b.axes[i]);
        out.flows.push_back(b.flows[i]);
    }
    std::map<std::vector<Charge>, size_t> positions;
    for (auto &x : blocks)
        for (auto &y : b.blocks) {
            bool match = true;
            for (size_t i = 0; i < ax.size(); ++i)
                if (x.key[ax[i]] != y.key[bx[i]])
                    match = false;
            if (!match)
                continue;
            std::vector<Charge> key;
            std::vector<Shape> indices;
            for (auto i : af) {
                key.push_back(x.key[i]);
                indices.push_back(x.indices[i]);
            }
            for (auto i : bf) {
                key.push_back(y.key[i]);
                indices.push_back(y.indices[i]);
            }
            auto value = reno::contract(x.values, y.values, ax, bx);
            auto it = positions.find(key);
            if (it == positions.end()) {
                positions[key] = out.blocks.size();
                out.blocks.push_back({key, indices, value});
            } else
                out.blocks[it->second].values.axpy(1, value);
        }
    return out;
}
LocalOperator::LocalOperator(Tensor l, Tensor r, Tensor w) : bond(!w.storage) {
    if (l.context()->reference_flags & 64) {
        reference = reference_local_operator(l, r, w);
    } else {
        left = l;
        right = r.transpose({1, 2, 0}).packed();
        if (!bond)
            mpo = w.transpose({0, 2, 1, 3}).packed();
    }
}
Tensor LocalOperator::apply(const Tensor &x) const {
    if (reference)
        return reference->apply(x);
    if (bond) {
        if (x.shape.size() != 2)
            throw std::invalid_argument("bond operator expects matrix");
        auto t = contract(left, x, {2}, {0});
        return contract(t, right, {1, 2}, {0, 1});
    }
    if (x.shape.size() != 3)
        throw std::invalid_argument("site operator expects rank-three tensor");
    auto a = contract(left, x, {2}, {0});
    auto b = contract(a, mpo, {1, 2}, {0, 1});
    return contract(b, right, {3, 1}, {0, 1});
}
GraphOperator::GraphOperator(std::vector<Tensor> values, Shape shape, std::vector<Shape> labels,
                             Shape output, std::vector<std::vector<int>> path)
    : constants(values), input_shape(shape) {
    if (labels.size() != values.size() + 1)
        throw std::invalid_argument("graph label count mismatch");
    for (size_t i = 0; i < labels.size(); ++i) {
        const auto &sh = i < values.size() ? values[i].shape : shape;
        if (labels[i].size() != sh.size())
            throw std::invalid_argument("graph label rank mismatch");
        auto sorted = labels[i];
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
            throw std::invalid_argument("diagonal graph labels are not supported");
    }
    for (auto &pair : path) {
        if (pair.size() != 2)
            throw std::invalid_argument("graph requires pairwise path");
        int l = pair[0], r = pair[1];
        if (l < 0 || r < 0 || l == r || l >= int(labels.size()) || r >= int(labels.size()))
            throw std::invalid_argument("graph path index");
        Shape la, ra, remaining;
        for (size_t i = 0; i < labels[l].size(); ++i) {
            auto it = std::find(labels[r].begin(), labels[r].end(), labels[l][i]);
            if (it == labels[r].end()) {
                remaining.push_back(labels[l][i]);
                continue;
            }
            if (std::find(output.begin(), output.end(), labels[l][i]) != output.end())
                throw std::invalid_argument("shared free graph axes are not supported");
            for (size_t k = 0; k < labels.size(); ++k)
                if (int(k) != l && int(k) != r &&
                    std::find(labels[k].begin(), labels[k].end(), labels[l][i]) != labels[k].end())
                    throw std::invalid_argument("graph hyperedges are not supported");
            la.push_back(i);
            ra.push_back(it - labels[r].begin());
        }
        for (auto label : labels[r])
            if (std::find(labels[l].begin(), labels[l].end(), label) == labels[l].end())
                remaining.push_back(label);
        steps.push_back({l, r, la, ra});
        labels.erase(labels.begin() + std::max(l, r));
        labels.erase(labels.begin() + std::min(l, r));
        labels.push_back(remaining);
    }
    if (labels.size() != 1 || labels[0].size() != output.size())
        throw std::invalid_argument("incomplete graph path");
    for (auto label : output) {
        auto it = std::find(labels[0].begin(), labels[0].end(), label);
        if (it == labels[0].end())
            throw std::invalid_argument("graph output label");
        output_permutation.push_back(it - labels[0].begin());
    }
}
Tensor GraphOperator::apply(const Tensor &x) const {
    if (x.shape != input_shape)
        throw std::invalid_argument("graph input shape mismatch");
    auto values = constants;
    values.push_back(x);
    for (auto &step : steps) {
        auto out = contract(values[step.left], values[step.right], step.left_axes, step.right_axes);
        values.erase(values.begin() + std::max(step.left, step.right));
        values.erase(values.begin() + std::min(step.left, step.right));
        values.push_back(out);
    }
    return values[0].transpose(output_permutation).packed();
}
std::vector<Complex> exponential_coefficients(const std::vector<double> &alpha,
                                              const std::vector<double> &beta, double norm,
                                              Complex dt, bool reference) {
    int n = int(alpha.size()), info = 0, ld = n, count = 0, il = 0, iu = 0, tryrac = 1;
    auto d = alpha;
    // Match SciPy 1.10 eigh_tridiagonal(select='a', lapack_driver='auto').
    int lwork = std::max(1, 18 * n), liwork = std::max(1, 10 * n);
    std::vector<double> e(n), eigenvalues(n), z(size_t(n) * n), work(lwork);
    std::vector<int> isuppz(2 * n), iwork(liwork);
    for (int i = 0; i < n - 1; ++i)
        e[i] = beta[i];
    char job = 'V', range = 'A';
    double vl = 0, vu = 0;
    dstemr_(&job, &range, &n, d.data(), e.data(), &vl, &vu, &il, &iu, &count, eigenvalues.data(),
            z.data(), &ld, &n, isuppz.data(), &tryrac, work.data(), &lwork, iwork.data(), &liwork,
            &info, 1, 1);
    if (info || count != n)
        throw std::runtime_error("tridiagonal eigensolver failed: " + std::to_string(info));
    std::vector<Complex> weights(n);
    if (reference) {
        std::vector<Complex> projected(n);
        for (int col = 0; col < n; ++col)
            projected[col] = (norm * reference_exp(dt * eigenvalues[col])) * z[col * n];
        return reference_weight_product(z, projected);
    }
    for (int row = 0; row < n; ++row)
        for (int col = 0; col < n; ++col)
            weights[row] +=
                z[row + col * n] * (norm * std::exp(dt * eigenvalues[col]) * z[col * n]);
    return weights;
}
static Tensor basis_row(const Tensor &workspace, size_t row, const Shape &shape) {
    Tensor view = workspace;
    view.offset += row * workspace.shape[1];
    view.shape = {workspace.shape[1]};
    view.strides = {1};
    return view.reshape(shape);
}
KrylovResult krylov(const Operator &op, const Tensor &input, Complex dt, int block_size,
                    double rtol, double atol) {
    return krylov_reusing(op,input,dt,block_size,rtol,atol,nullptr);
}
KrylovResult krylov_reusing(const Operator &op, const Tensor &input, Complex dt, int block_size,
                           double rtol, double atol, std::vector<Tensor> *basis_cache) {
    if (input.dtype != DType::c128 || block_size < 1 || !input.size() ||
        !std::isfinite(rtol) || !std::isfinite(atol) || rtol<0 || atol<0)
        throw std::invalid_argument(
            "Krylov needs nonempty complex128 tensor and positive block size");
    double norm = input.norm();
    if (!(norm > 0) || !std::isfinite(norm))
        throw std::invalid_argument("zero/nonfinite initial norm");
    std::vector<Tensor> basis;
    basis.reserve(block_size);
    size_t capacity = block_size;
    Tensor workspace;
    // A block size is a growth quantum, never an iteration limit. TTNS keeps
    // individually owned vectors so extending a large GPU basis does not
    // temporarily require both an old and a new contiguous basis bank.
    auto cached_row = [&](size_t row) {
        if (basis_cache->size()<=row) basis_cache->resize(row+1);
        auto &buffer=(*basis_cache)[row];
        if (!buffer.storage || buffer.size()<input.size())
            buffer=Tensor(input.context(),{int64_t(input.size())},input.dtype);
        auto view=buffer;view.shape={int64_t(input.size())};view.strides={1};
        return view.reshape(input.shape);
    };
    if (basis_cache) basis.push_back(cached_row(0));
    else {
        workspace=Tensor(input.context(),{int64_t(capacity),int64_t(input.size())},input.dtype);
        basis.push_back(basis_row(workspace,0,input.shape));
    }
    if (input.context()->reference_flags & 4)
        reference_divide(basis[0], input.packed(), norm);
    else
        assign_scaled(basis[0], input, 1 / norm);
    std::vector<double> alpha, beta;
    Tensor previous;
    for (size_t j = 0; j < input.size(); ++j) {
        Tensor w = op.apply(basis[j]);
        if (input.context()->reference_flags & 64)
            w = w.packed();
        double a = w.dot(basis[j]).real();
        if (!std::isfinite(a))
            throw std::runtime_error("nonfinite Krylov alpha");
        alpha.push_back(a);
        auto result = [&]() {
            return project(basis,
                           exponential_coefficients(alpha, beta, norm, dt,
                                                    bool(input.context()->reference_flags & 32)));
        };
        if (j == input.size() - 1)
            return {result(), int(j + 1)};
        if (input.context()->reference_flags & 8)
            reference_residual(w, basis[j], a, j ? &basis[j - 1] : nullptr, j ? beta[j - 1] : 0);
        else {
            w.axpy(-a, basis[j]);
            if (j)
                w.axpy(-beta[j - 1], basis[j - 1]);
        }
        double b = w.norm();
        if (!std::isfinite(b))
            throw std::runtime_error("nonfinite Krylov beta");
        beta.push_back(b);
        if (b < 100 * input.size() * std::numeric_limits<double>::epsilon())
            return {result(), int(j + 1)};
        if (j > 3 && j % 2 == 0) {
            auto value = result();
            if (previous.storage && allclose(previous, value, rtol, atol))
                return {value, int(j + 1)};
            previous = value;
        }
        if (!basis_cache && basis.size() == capacity) {
            capacity += block_size;
            Tensor expanded(input.context(), {int64_t(capacity), int64_t(input.size())},
                            input.dtype);
            for (size_t i = 0; i < basis.size(); ++i) {
                auto target = basis_row(expanded, i, input.shape);
                assign_scaled(target, basis[i], 1);
            }
            workspace = expanded;
            for (size_t i = 0; i < basis.size(); ++i)
                basis[i] = basis_row(workspace, i, input.shape);
        }
        basis.push_back(basis_cache ? cached_row(j+1) : basis_row(workspace,j+1,input.shape));
        if (input.context()->reference_flags & 4)
            reference_divide(basis.back(), w, b);
        else
            assign_scaled(basis.back(), w, 1 / b);
    }
    throw std::runtime_error("Krylov did not terminate");
}
static std::pair<Tensor, Tensor> host_qr(const Tensor &block, bool left) {
    if (block.dtype != DType::c128 || block.shape.size() != 2)
        throw std::invalid_argument("native QR requires complex128 matrix");
    int m = int(block.shape[0]), n = int(block.shape[1]), k = std::min(m, n), info = 0, lwork = -1;
    if (!m || !n)
        throw std::invalid_argument("empty QR block");
    std::vector<Complex> row(size_t(m) * n), a(row.size()), tau(k);
    block.copy_to_host(row.data());
    for (auto value : row)
        if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
            throw std::invalid_argument("nonfinite QR input");
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            a[i + j * m] = row[i * n + j];
    Complex query;
    if (left)
        zgeqrf_(&m, &n, a.data(), &m, tau.data(), &query, &lwork, &info);
    else
        zgerqf_(&m, &n, a.data(), &m, tau.data(), &query, &lwork, &info);
    if (info)
        throw std::runtime_error("QR workspace query failed");
    lwork = std::max(1, int(query.real()));
    std::vector<Complex> work(lwork);
    if (left)
        zgeqrf_(&m, &n, a.data(), &m, tau.data(), work.data(), &lwork, &info);
    else
        zgerqf_(&m, &n, a.data(), &m, tau.data(), work.data(), &lwork, &info);
    if (info)
        throw std::runtime_error("QR factorization failed");
    std::vector<Complex> u(size_t(m) * k), v(size_t(n) * k), q;
    if (left) {
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < n; ++j)
                v[j * k + i] = i <= j ? a[i + j * m] : Complex(0);
        q.resize(size_t(m) * k);
        for (int j = 0; j < k; ++j)
            for (int i = 0; i < m; ++i)
                q[i + j * m] = a[i + j * m];
        lwork = -1;
        zungqr_(&m, &k, &k, q.data(), &m, tau.data(), &query, &lwork, &info);
        lwork = std::max(1, int(query.real()));
        work.resize(lwork);
        zungqr_(&m, &k, &k, q.data(), &m, tau.data(), work.data(), &lwork, &info);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < k; ++j)
                u[i * k + j] = q[i + j * m];
    } else {
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < k; ++j) {
                int fullj = n - k + j;
                u[i * k + j] = fullj >= i + n - m ? a[i + fullj * m] : Complex(0);
            }
        q.resize(size_t(k) * n);
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < n; ++j)
                q[i + j * k] = a[m - k + i + j * m];
        lwork = -1;
        zungrq_(&k, &n, &k, q.data(), &k, tau.data(), &query, &lwork, &info);
        lwork = std::max(1, int(query.real()));
        work.resize(lwork);
        zungrq_(&k, &n, &k, q.data(), &k, tau.data(), work.data(), &lwork, &info);
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < n; ++j)
                v[j * k + i] = q[i + j * k];
    }
    if (info)
        throw std::runtime_error("QR basis generation failed");
    Tensor U(block.context(), {m, k}, DType::c128), V(block.context(), {n, k}, DType::c128);
    U.copy_from_host(u.data());
    V.copy_from_host(v.data());
    return {U, V};
}
QRResult qn_qr(const Tensor &a, const Charges &left, const Charges &right, const Charge &total,
               bool system) {
    auto matrix = a.reshape({int64_t(left.size()), int64_t(right.size())});
    std::map<Charge, Shape> lgroup, rgroup;
    for (size_t i = 0; i < left.size(); ++i)
        lgroup[left[i]].push_back(i);
    for (size_t i = 0; i < right.size(); ++i)
        rgroup[right[i]].push_back(i);
    std::vector<Tensor> us, vs;
    std::vector<Shape> rows, cols;
    Charges ql, qr;
    for (auto &entry : lgroup) {
        auto complement = add(total, entry.first, -1);
        auto it = rgroup.find(complement);
        if (it == rgroup.end())
            continue;
        auto block = gather(matrix, {entry.second, it->second});
        auto factors = host_qr(block, system);
        int64_t k = factors.first.shape[1];
        us.push_back(factors.first);
        vs.push_back(factors.second);
        rows.push_back(entry.second);
        cols.push_back(it->second);
        for (int64_t i = 0; i < k; ++i) {
            ql.push_back(entry.first);
            qr.push_back(complement);
        }
    }
    if (us.empty())
        throw std::invalid_argument("Invalid quantum number");
    return {assemble(us, rows, left.size()), assemble(vs, cols, right.size()), ql, qr};
}
Tensor environment(const Tensor &e, const Tensor &state, const Tensor &w, bool left) {
    auto bra = state.conjugate();
    if (state.context()->reference_flags & 64) {
        if (left) {
            auto a = reference_einsum("abc,adf->bcdf", {e, bra});
            auto b = reference_einsum("bcdf,bdeg->cfeg", {a, w});
            return reference_einsum("cfeg,ceh->fgh", {b, state}).packed();
        }
        auto a = reference_einsum("fda,abc->fdbc", {bra, e});
        auto b = reference_einsum("fdbc,gdeb->fcge", {a, w});
        return reference_einsum("fcge,hec->fgh", {b, state}).packed();
    }
    if (left) {
        auto a = contract(e, bra, {0}, {0});
        auto b = contract(a, w, {0, 2}, {0, 1});
        return contract(b, state, {0, 2}, {0, 1});
    }
    auto a = contract(bra, e, {2}, {0});
    auto b = contract(a, w, {1, 2}, {1, 3});
    return contract(b, state, {1, 3}, {2, 1});
}
static Charges outer(const Charges &a, const Charges &b) {
    Charges out;
    for (auto &x : a)
        for (auto &y : b)
            out.push_back(add(x, y));
    return out;
}
MpsEngine::MpsEngine(std::vector<Tensor> values, std::vector<Tensor> operators,
                     std::vector<Charges> qn, std::vector<Charges> sigma, Charge target, int c,
                     bool direction)
    : bonds(qn), physical(sigma), total(target), center(c), to_right(direction) {
    if (values.empty() || values.size() != operators.size() || bonds.size() != values.size() + 1 ||
        physical.size() != values.size() || center < 0 || center >= int(values.size()))
        throw std::invalid_argument("MPS metadata mismatch");
    context = values[0].context();
    if (center != (to_right ? 0 : int(values.size()) - 1))
        throw std::invalid_argument("native sweep requires an endpoint canonical center");
    sites.resize(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        if (values[i].context() != context || operators[i].context() != context ||
            values[i].dtype != DType::c128 || operators[i].dtype != DType::c128)
            throw std::invalid_argument("MPS engine requires one complex128 context");
        if (values[i].shape.size() != 3 || operators[i].shape.size() != 4)
            throw std::invalid_argument("MPS/MPO rank mismatch");
        set_site(i, values[i]);
        if (!allclose(values[i], sites[i].dense(), 0, 0))
            throw std::invalid_argument("initial MPS contains forbidden QN entries");
        mpo.push_back((context->reference_flags & 64) ? reference_clone_layout(operators[i])
                                                      : operators[i].clone());
    }
}
void MpsEngine::set_site(size_t i, const Tensor &value) {
    Shape signs;
    Charge target(total.size(), 0);
    if (int(i) < center)
        signs = {1, 1, -1};
    else if (int(i) > center)
        signs = {-1, 1, 1};
    else {
        signs = {1, 1, 1};
        target = total;
    }
    sites[i] = BlockSparseTensor::from_dense(value, {bonds[i], physical[i], bonds[i + 1]}, signs,
                                             target, false);
}
double MpsEngine::norm() const {
    std::lock_guard<std::recursive_mutex> lock(context->mutex);
    Tensor e(context, {1, 1}, DType::c128, true);
    Complex one = 1;
    e.copy_from_host(&one);
    for (size_t i = 0; i < sites.size(); ++i) {
        auto a = site(i);
        auto t = contract(e, a, {1}, {0});
        e = contract(t, a.conjugate(), {0, 1}, {0, 1}).transpose({1, 0});
    }
    Complex z;
    e.copy_to_host(&z);
    if (z.real() < -1e-8)
        throw std::runtime_error("negative norm squared");
    return std::sqrt(std::max(0.0, z.real()));
}
std::vector<Tensor> MpsEngine::export_sites() const {
    std::lock_guard<std::recursive_mutex> lock(context->mutex);
    std::vector<Tensor> out;
    for (size_t i = 0; i < sites.size(); ++i)
        out.push_back(site(i));
    return out;
}
void MpsEngine::step(Complex dt) {
    if (!std::isfinite(dt.real()) || !std::isfinite(dt.imag()))
        throw std::invalid_argument("nonfinite time step");
    std::lock_guard<std::recursive_mutex> lock(context->mutex);
    auto backup = *this;
    try {
        int count = int(sites.size());
        Tensor sentinel(context, {1, 1, 1}, DType::c128);
        Complex one = 1;
        sentinel.copy_from_host(&one);
        std::vector<Tensor> left(count + 1), right(count + 1);
        left[0] = sentinel;
        right[count] = sentinel;
        // The environments behind the first sweep are overwritten before use.
        if (to_right) {
            for (int i = count - 1; i > 0; --i)
                right[i] = environment(right[i + 1], site(i), mpo[i], false);
        } else {
            for (int i = 0; i < count - 1; ++i)
                left[i + 1] = environment(left[i], site(i), mpo[i], true);
        }
        last_iterations.clear();
        for (int pass = 0; pass < 2; ++pass) {
            for (int cursor = 0; cursor < count; ++cursor) {
                int i = to_right ? cursor : count - 1 - cursor;
                auto a = site(i);
                auto l = left[i], r = right[i + 1];
                LocalOperator hop(l, r, mpo[i]);
                auto evolved = krylov(hop, a, Complex(0, -1) * dt / 2.0);
                last_iterations.push_back(evolved.iterations);
                auto shape = a.shape;
                Charges ql = to_right ? outer(bonds[i], physical[i]) : bonds[i];
                Charges qr = to_right ? bonds[i + 1] : outer(physical[i], bonds[i + 1]);
                auto factor = qn_qr(evolved.value, ql, qr, total, to_right);
                auto vt = factor.v.transpose({1, 0});
                if (!to_right && i != 0) {
                    bonds[i] = factor.right;
                    center = i - 1;
                    set_site(i, vt.reshape({int64_t(factor.right.size()), shape[1], shape[2]}));
                    right[i] = environment(r, site(i), mpo[i], false);
                    LocalOperator bond_op(l, right[i]);
                    auto update = krylov(bond_op, factor.u, Complex(0, 1) * dt / 2.0);
                    last_iterations.push_back(update.iterations);
                    set_site(i - 1, contract(site(i - 1), update.value, {2}, {0}));
                } else if (to_right && i != count - 1) {
                    bonds[i + 1] = factor.left;
                    center = i + 1;
                    set_site(i,
                             factor.u.reshape({shape[0], shape[1], int64_t(factor.left.size())}));
                    left[i + 1] = environment(l, site(i), mpo[i], true);
                    LocalOperator bond_op(left[i + 1], r);
                    auto update = krylov(bond_op, vt, Complex(0, 1) * dt / 2.0);
                    last_iterations.push_back(update.iterations);
                    set_site(i + 1, contract(update.value, site(i + 1), {1}, {0}));
                } else
                    set_site(i, evolved.value);
            }
            to_right = !to_right;
            center = to_right ? 0 : count - 1;
        }
        double n = norm();
        if (!(n > 0) || !std::isfinite(n))
            throw std::runtime_error("invalid state norm");
        sites[center] = sites[center].scaled(1 / n);
    } catch (...) {
        *this = backup;
        throw;
    }
}
size_t BlockVector::size() const {
    size_t n = 0;
    for (auto &p : parts)
        n += p.size();
    return n;
}
double BlockVector::norm() const {
    double n = 0;
    for (auto &p : parts) {
        double t = p.norm();
        n += t * t;
    }
    return std::sqrt(n);
}
Complex BlockVector::dot(const BlockVector &b) const {
    if (parts.size() != b.parts.size())
        throw std::invalid_argument("block vector mismatch");
    Complex v = 0;
    for (size_t i = 0; i < parts.size(); ++i)
        v += parts[i].dot(b.parts[i]);
    return v;
}
BlockVector BlockVector::scaled(Complex x) const {
    BlockVector out;
    for (auto &p : parts)
        out.parts.push_back(p.scaled(x));
    return out;
}
void BlockVector::axpy(Complex x, const BlockVector &b) {
    if (parts.size() != b.parts.size())
        throw std::invalid_argument("block vector mismatch");
    for (size_t i = 0; i < parts.size(); ++i)
        parts[i].axpy(x, b.parts[i]);
}
BlockVector CoupledOperator::apply(const BlockVector &x) const {
    if (x.parts.size() != shapes.size() || contexts.size() != shapes.size())
        throw std::invalid_argument("coupled operator dimensions");
    BlockVector out;
    for (size_t i = 0; i < shapes.size(); ++i) {
        if (x.parts[i].shape != shapes[i] || x.parts[i].context() != contexts[i])
            throw std::invalid_argument("block vector shape mismatch");
        out.parts.emplace_back(contexts[i], shapes[i], DType::c128, true);
    }
    std::map<std::pair<Context *, size_t>, Tensor> copies;
    for (auto &term : terms) {
        if (term.target >= shapes.size() || term.source >= shapes.size())
            throw std::invalid_argument("coupled term index");
        auto input = x.parts[term.source];
        if (input.context() != contexts[term.target]) {
            auto key = std::make_pair(contexts[term.target].get(), term.source);
            auto found = copies.find(key);
            if (found == copies.end())
                found = copies.emplace(key, input.to(contexts[term.target])).first;
            input = found->second;
        }
        auto y = term.op->apply(input).reshape(shapes[term.target]);
        out.parts[term.target].axpy(1, y);
    }
    return out;
}
static BlockVector project_blocks(const std::vector<BlockVector> &v,
                                  const std::vector<Complex> &w) {
    auto out = v[0].scaled(w[0]);
    for (size_t i = 1; i < v.size(); ++i)
        out.axpy(w[i], v[i]);
    return out;
}
BlockKrylovResult krylov(const CoupledOperator &op, const BlockVector &input, Complex dt,
                         int block_size, double rtol, double atol) {
    if (block_size < 1 || !input.size())
        throw std::invalid_argument("invalid block Krylov input");
    double norm = input.norm();
    if (!(norm > 0) || !std::isfinite(norm) || !std::isfinite(dt.real()) ||
        !std::isfinite(dt.imag()))
        throw std::invalid_argument("zero initial norm");
    std::vector<BlockVector> basis;
    basis.reserve(block_size);
    basis.push_back(input.scaled(1 / norm));
    std::vector<double> alpha, beta;
    BlockVector previous;
    for (size_t j = 0; j < input.size(); ++j) {
        auto w = op.apply(basis[j]);
        double a = w.dot(basis[j]).real();
        if (!std::isfinite(a))
            throw std::runtime_error("nonfinite block Krylov alpha");
        alpha.push_back(a);
        auto result = [&]() {
            return project_blocks(basis, exponential_coefficients(alpha, beta, norm, dt));
        };
        if (j == input.size() - 1)
            return {result(), int(j + 1)};
        w.axpy(-a, basis[j]);
        if (j)
            w.axpy(-beta[j - 1], basis[j - 1]);
        double b = w.norm();
        if (!std::isfinite(b))
            throw std::runtime_error("nonfinite block Krylov beta");
        beta.push_back(b);
        if (b < 100 * input.size() * std::numeric_limits<double>::epsilon())
            return {result(), int(j + 1)};
        if (j > 3 && j % 2 == 0) {
            auto value = result();
            bool close = !previous.parts.empty();
            if (close)
                for (size_t k = 0; k < value.parts.size(); ++k)
                    if (!allclose(previous.parts[k], value.parts[k], rtol, atol))
                        close = false;
            if (close)
                return {value, int(j + 1)};
            previous = value;
        }
        basis.push_back(w.scaled(1 / b));
    }
    throw std::runtime_error("block Krylov did not terminate");
}
} // namespace reno
