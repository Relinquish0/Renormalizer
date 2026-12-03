// QN metadata, gather and fused dense recovery. Numerical decompositions stay in SciPy.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>
namespace py=pybind11;
using Charge=std::vector<int64_t>;
using Indices=std::vector<py::ssize_t>;
struct Sector { Charge left,right; Indices rows,cols; };
static void check_size(py::ssize_t rows,py::ssize_t cols,py::ssize_t bytes) {
    if(rows<0 || cols<0 || (rows && size_t(cols)>size_t(PY_SSIZE_T_MAX)/size_t(rows)/size_t(bytes)))
        throw std::overflow_error("QN array size overflow");
}
static void check_numeric(const py::array& x) {
    auto dt=x.dtype();
    if(!dt.equal(py::dtype("float32")) && !dt.equal(py::dtype("float64")) &&
       !dt.equal(py::dtype("complex64")) && !dt.equal(py::dtype("complex128")))
        throw py::type_error("QN gather/assemble requires native-endian float or complex data");
    if(x.ndim()!=2) throw std::invalid_argument("expected a matrix");
}
static Charge read_charge(const py::buffer_info& x,py::ssize_t row,py::ssize_t rank) {
    Charge q(rank);
    for(py::ssize_t j=0;j<rank;++j)
        std::memcpy(&q[j],static_cast<const char*>(x.ptr)+row*x.strides[0]+j*x.strides[1],sizeof(int64_t));
    return q;
}
class QNLayout {
    py::ssize_t nleft,nright;
    std::vector<Sector> sectors;
public:
    QNLayout(const py::array& left,const py::array& right,const py::array& total) {
        for(auto* a:{&left,&right,&total})
            if(!a->dtype().equal(py::dtype::of<int64_t>())) throw py::type_error("QN metadata must be int64");
        if(left.ndim()!=2 || right.ndim()!=2 || total.ndim()!=1 || total.size()==0 ||
           left.shape(1)!=total.size() || right.shape(1)!=total.size())
            throw std::invalid_argument("incompatible QN dimensions");
        nleft=left.shape(0); nright=right.shape(0); auto rank=total.size();
        auto l=left.request(),r=right.request(),t=total.request();
        Charge target(rank);
        for(py::ssize_t i=0;i<rank;++i) std::memcpy(&target[i],static_cast<const char*>(t.ptr)+i*t.strides[0],sizeof(int64_t));
        std::map<Charge,Indices> lg,rg; std::vector<Charge> first_seen;
        {
            py::gil_scoped_release release;
            for(py::ssize_t i=0;i<nleft;++i) {
                auto q=read_charge(l,i,rank);
                auto it=lg.find(q);
                if(it==lg.end()) { first_seen.push_back(q); lg[q].push_back(i); }
                else it->second.push_back(i);
            }
            for(py::ssize_t i=0;i<nright;++i) rg[read_charge(r,i,rank)].push_back(i);
        }
        // Reproduce Python's existing set insertion and iteration order, including
        // collisions, rather than sorting sectors or depending on std::map order.
        py::set order;
        for(auto& q:first_seen) {
            py::tuple key(rank);
            for(py::ssize_t j=0;j<rank;++j) key[j]=py::int_(q[j]);
            order.add(key);
        }
        for(auto key:order) {
            auto q=py::cast<Charge>(key); Charge complement(rank);
            for(py::ssize_t j=0;j<rank;++j) {
                if((q[j]>0 && target[j]<std::numeric_limits<int64_t>::min()+q[j]) ||
                   (q[j]<0 && target[j]>std::numeric_limits<int64_t>::max()+q[j]))
                    throw std::overflow_error("QN complement overflows int64");
                complement[j]=target[j]-q[j];
            }
            auto it=rg.find(complement);
            if(it!=rg.end()) sectors.push_back({q,complement,lg.at(q),it->second});
        }
    }
    py::list records() const {
        py::list out;
        for(auto& s:sectors) out.append(py::make_tuple(s.left,s.right,s.rows,s.cols));
        return out; // copies; mutating returned Python metadata cannot alter this layout
    }
    py::list gather(const py::array& matrix) const {
        check_numeric(matrix);
        if(matrix.shape(0)!=nleft || matrix.shape(1)!=nright) throw std::invalid_argument("matrix/layout shape mismatch");
        auto info=matrix.request(); auto bytes=matrix.itemsize();
        std::vector<py::array> arrays; std::vector<char*> outputs;
        for(auto& s:sectors) {
            check_size(s.rows.size(),s.cols.size(),bytes);
            arrays.emplace_back(matrix.dtype(),std::vector<py::ssize_t>{py::ssize_t(s.rows.size()),py::ssize_t(s.cols.size())});
            outputs.push_back(static_cast<char*>(arrays.back().mutable_data()));
        }
        {
            py::gil_scoped_release release;
            for(size_t k=0;k<sectors.size();++k) {
                auto& s=sectors[k]; auto out=outputs[k];
                for(auto i:s.rows) for(auto j:s.cols) {
                    std::memcpy(out,static_cast<const char*>(info.ptr)+i*info.strides[0]+j*info.strides[1],bytes);
                    out+=bytes;
                }
            }
        }
        py::list result; for(auto& x:arrays) result.append(x); return result;
    }
    py::array assemble(const py::list& blocks,const std::string& side,bool full) const {
        if(side!="L" && side!="R") throw std::invalid_argument("side must be L or R");
        if(sectors.empty() || blocks.size()!=sectors.size()*(full?2:1)) throw std::invalid_argument("wrong block count");
        std::vector<py::array> owners; std::vector<py::buffer_info> info;
        py::ssize_t cols=0,rows=side=="L"?nleft:nright;
        for(size_t k=0;k<blocks.size();++k) {
            if(!py::isinstance<py::array>(blocks[k])) throw py::type_error("blocks must be NumPy matrices");
            auto x=py::reinterpret_borrow<py::array>(blocks[k]); check_numeric(x);
            const auto& index=side=="L"?sectors[k%sectors.size()].rows:sectors[k%sectors.size()].cols;
            if(x.shape(0)!=py::ssize_t(index.size())) throw std::invalid_argument("block row count mismatch");
            if(!owners.empty() && !x.dtype().equal(owners[0].dtype())) throw py::type_error("mixed block dtypes");
            if(x.shape(1)>PY_SSIZE_T_MAX-cols) throw std::overflow_error("column count overflow");
            cols+=x.shape(1); owners.push_back(x); info.push_back(x.request());
        }
        auto bytes=owners[0].itemsize(); check_size(rows,cols,bytes);
        py::array out(owners[0].dtype(),std::vector<py::ssize_t>{rows,cols});
        auto dest=static_cast<char*>(out.mutable_data());
        {
            py::gil_scoped_release release;
            std::memset(dest,0,size_t(rows)*size_t(cols)*size_t(bytes));
            py::ssize_t offset=0;
            for(size_t k=0;k<info.size();++k) {
                const auto& index=side=="L"?sectors[k%sectors.size()].rows:sectors[k%sectors.size()].cols;
                const auto& b=info[k];
                for(size_t i=0;i<index.size();++i) {
                    auto row=dest+(index[i]*cols+offset)*bytes;
                    auto src=static_cast<const char*>(b.ptr)+i*b.strides[0];
                    if(b.strides[1]==bytes) std::memcpy(row,src,size_t(b.shape[1])*bytes);
                    else for(py::ssize_t j=0;j<b.shape[1];++j) std::memcpy(row+j*bytes,src+j*b.strides[1],bytes);
                }
                offset+=b.shape[1];
            }
        }
        return out;
    }
};
void bind_qn(py::module_& m) {
    py::class_<QNLayout>(m,"QNLayout")
        .def(py::init<const py::array&,const py::array&,const py::array&>())
        .def_property_readonly("records",&QNLayout::records)
        .def("gather",&QNLayout::gather)
        .def("assemble",&QNLayout::assemble);
}
