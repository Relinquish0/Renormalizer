"""Adapt the private, previously matched pyTTN copy to the paper's Krylov cap."""
from pathlib import Path
import sys
root=Path(sys.argv[1]).resolve()
p=root/'src/ttnpp/linalg/backends/cuda/cuda_backend.hpp'
s=p.read_text()
if '#include <cstdint>' not in s: p.write_text('#include <cstdint>\n'+s)
p=root/'src/ttnpp/utils/iterative_linear_algebra/pyttn_lanczos.hpp'
template=Path(__file__).with_name('pyttn_lanczos.hpp')
s=template.read_text()
if not p.exists() or p.read_text()!=s:p.write_text(s)
p=root/'src/ttnpp/utils/iterative_linear_algebra/expmv.hpp';s=p.read_text()
if '#include "pyttn_lanczos.hpp"' not in s:
    marker=s.index('class expmv<std::complex<T>, backend, true, method>')
    start=s.index('operator()(vec_type &x',marker);begin=s.index('{',start)
    next_template=s.index('\n        template <typename vec_type',begin)
    end=s.rfind('\n        }',begin,next_template)
    assert end>begin
    s=s[:begin+1]+'\n#include "pyttn_lanczos.hpp"\n'+s[end:]
    decl='extern "C" int matched_project(int,int,double,double,double,const double*,const double*,std::complex<double>*);\nextern "C" void matched_node(int);\n\n'
    s=s.replace('namespace utils',decl+'namespace utils',1)
    p.write_text(s)
p=root/'src/ttnpp/ttns_lib/sweeping_algorithm/update/tdvp_engine.hpp';s=p.read_text()
if 'matched_node(h.id());' not in s:
    for marker in ['update_site_tensor(hnode &A','update_bond_tensor(bond_matrix_type &r']:
        start=s.index(marker);begin=s.index('{',start)
        s=s[:begin+1]+'\n            matched_node(h.id());'+s[begin+1:]
    p.write_text(s)
p=root/'matched.cpp';s=p.read_text().replace('constexpr int cap = 12','constexpr int cap = 24')
# Initialisation may use the same exponential without an open trajectory trace.
s=s.replace('    if (!log_file || current_node < 0) return -5;',
            '    if (!log_file || current_node < 0) return 1;')
p.write_text(s)
p=root/'src/python/CMakeLists.txt';s=p.read_text()
s=s.replace('/home/225010024/renormalizer-cpp-audit/lattice5-matched-20261203/libmatched.so',str(root/'libmatched.so'))
if 'target_link_libraries(ttnpp PRIVATE "'+str(root/'libmatched.so') not in s:
    s+='\ntarget_link_libraries(ttnpp PRIVATE "'+str(root/'libmatched.so')+'")\n'
p.write_text(s)
