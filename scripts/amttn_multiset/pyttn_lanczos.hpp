// Included inside the benchmark's fixed-substep expmv::operator().
// Keep large Krylov vectors on the selected pyTTN BLAS or CUDA backend.
using scalar = std::complex<T>;
using vector = linalg::vector<scalar, backend>;
using matrix = linalg::matrix<scalar, backend>;
auto &basis = base_type::m_arnoldi.Q();
auto &result = base_type::m_tempr;
basis.set_scratch(); result.set_scratch();
const int n = static_cast<int>(x.size());
const int cap = std::min(n, 24);
if (base_type::m_krylov_dim > 24 || std::real(coeff) != 0)
    throw std::runtime_error("Unexpected matched Lanczos configuration");
basis.resize(cap+1,n);
auto work = basis[cap];
result.resize(n);
auto first = basis[0];
first = x.reinterpret_shape(x.size());
const double norm = std::sqrt(std::real(dot_product(conj(first), first)));
if (!(norm > 0)) throw std::runtime_error("Zero or invalid starting vector");
first = first / norm;
double alpha[24]{}, beta[24]{};
std::complex<double> y[24]{};
auto output = work.reinterpret_shape(x.shape());
for (int j=0; j<cap; ++j) {
    auto q = basis[j];
    auto shaped = q.reinterpret_shape(x.shape());
    auto action = [&](auto&& f, auto&&... rest) { f(shaped, rest..., output); };
    action(args...);
    alpha[j] = std::real(dot_product(conj(q),work));
    work -= scalar(alpha[j])*q;
    if (j) work -= scalar(beta[j-1])*basis[j-1];
    beta[j] = std::sqrt(std::real(dot_product(conj(work), work)));
    int status = matched_project(j+1,n,dt*std::imag(coeff),norm,base_type::m_eps,alpha,beta,y);
    if (status < 0) throw std::runtime_error("Matched Lanczos did not converge: "+std::to_string(status));
    if (status == 1) {
        result = y[0]*basis[0];
        for (int k=1;k<=j;++k) result += y[k]*basis[k];
        x.set_buffer(result);
        order_used=j+1; dtsteps_used=1;
        return j+1;
    }
    auto next = basis[j+1];
    next = work/beta[j];
}
throw std::runtime_error("Unreachable matched Lanczos limit");
