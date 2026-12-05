// Shared host-side projected exponential, stopping test and trace for both engines.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <limits>

extern "C" void dstev_(const char*, const int*, double*, double*, double*, const int*, double*, int*);
using Complex = std::complex<double>;
constexpr int cap = 24;
static FILE* log_file = nullptr;
static int current_node = -1;

extern "C" int matched_open(const char* path) {
    log_file = std::fopen(path, "wb");
    return log_file ? 0 : -1;
}
extern "C" int matched_close() {
    int status = log_file ? std::fclose(log_file) : -1;
    log_file = nullptr;
    return status;
}
extern "C" void matched_node(int id) { current_node = id; }

// Returns 0 to extend the basis, 1 to accept, and a negative code on failure.
// tau is the signed real multiplier in exp(i*tau*H).
extern "C" int matched_project(int m, int n, double tau, double norm, double tol,
                                const double* a, const double* b, Complex* y) {
    if (m < 1 || m > cap || m > n || !std::isfinite(norm) || !(tol > 0)) return -1;
    std::array<double,cap> eig{}, off{};
    std::array<double,cap*cap> vec{};
    std::array<double,2*cap> work{};
    std::copy_n(a, m, eig.data());
    std::copy_n(b, m-1, off.data());
    int info = 0;
    dstev_("V", &m, eig.data(), off.data(), vec.data(), &m, work.data(), &info);
    if (info) return -2;
    for (int j=0; j<m; ++j) {
        Complex sum{};
        for (int k=0; k<m; ++k)
            sum += vec[k*m+j] * vec[k*m] * std::exp(Complex(0, tau*eig[k]));
        y[j] = norm*sum;
    }
    const double residual = std::abs(tau)*b[m-1]*std::abs(y[m-1]);
    if (!std::isfinite(residual)) return -3;
    const double threshold = 1e-12 + tol*norm;
    const double breakdown = 64*std::numeric_limits<double>::epsilon()*
                             std::max({1.0, std::abs(a[m-1]), m>1 ? b[m-2] : 0.0});
    const bool closed = b[m-1] <= breakdown || m == n;
    if (!closed && residual > threshold) return m == cap ? -4 : 0;
    if (!log_file || current_node < 0) return 1;
    const std::int32_t fields[] = {current_node,n,m,tau < 0 ? 1 : -1};
    return std::fwrite(fields,sizeof(fields),1,log_file)==1 ? 1 : -6;
}
