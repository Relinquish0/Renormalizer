"""Content-keyed QN layouts; no coefficient arrays or decomposition results cached."""
import os
from functools import lru_cache
import numpy as np
from renormalizer import _core

_DTYPES = tuple(map(np.dtype, ('float32','float64','complex64','complex128')))


def qn_native_available():
    return _core.native_available() and hasattr(_core._native, 'QNLayout')


class QNLayout:
    """Snapshot of integer charges and ordered legal row/column groups."""
    def __init__(self,left,right,total,backend):
        self.backend=backend
        self.shape=(len(left),len(right))
        self._native=_core._native.QNLayout(left,right,total) if backend=='native' else None
        if self._native is not None:
            records=self._native.records
        else:
            lg={}; rg={}
            for i,row in enumerate(left): lg.setdefault(tuple(row),[]).append(i)
            for i,row in enumerate(right): rg.setdefault(tuple(row),[]).append(i)
            records=[]
            # set(dict) preallocates differently from set(list), which can change
            # collision iteration order. Match the reference's iterable path.
            for nl in set(list(lg)):
                nr=tuple(int(t)-int(q) for t,q in zip(total,nl))
                if any(x<-(2**63) or x>=2**63 for x in nr):
                    raise OverflowError('QN complement overflows int64')
                if nr in rg: records.append((nl,nr,lg[nl],rg[nr]))
        self.records=tuple(tuple(tuple(int(x) for x in part) for part in record) for record in records)
        self._rows=tuple(np.array(record[2],dtype=np.intp) for record in self.records)
        self._cols=tuple(np.array(record[3],dtype=np.intp) for record in self.records)

    def gather(self,matrix):
        if not isinstance(matrix,np.ndarray) or matrix.dtype not in _DTYPES or not matrix.dtype.isnative:
            raise TypeError('native-endian NumPy float/complex matrix required')
        if matrix.shape!=self.shape: raise ValueError('matrix/layout shape mismatch')
        if self._native is not None: return self._native.gather(matrix)
        return [matrix[np.ix_(r,c)] for r,c in zip(self._rows,self._cols)]

    def assemble(self,blocks,side,full_matrices):
        if side not in ('L','R'): raise ValueError('side must be L or R')
        blocks=list(blocks)
        count=len(self.records)
        if not count or len(blocks)!=count*(2 if full_matrices else 1): raise ValueError('wrong block count')
        if self._native is not None: return self._native.assemble(blocks,side,full_matrices)
        indices=self._rows if side=='L' else self._cols
        for k,b in enumerate(blocks):
            if not isinstance(b,np.ndarray) or b.dtype not in _DTYPES or b.dtype!=blocks[0].dtype:
                raise TypeError('blocks must have the same supported NumPy dtype')
            if b.ndim!=2 or b.shape[0]!=len(indices[k%count]): raise ValueError('block shape mismatch')
        out=np.zeros((self.shape[0 if side=='L' else 1],sum(b.shape[1] for b in blocks)),dtype=blocks[0].dtype)
        offset=0
        for k,b in enumerate(blocks):
            out[indices[k%count],offset:offset+b.shape[1]]=b
            offset+=b.shape[1]
        return out


@lru_cache(maxsize=64)
def _cached_layout(ls,lb,rs,rb,ts,tb,backend):
    return QNLayout(np.frombuffer(lb,dtype=np.int64).reshape(ls),
                    np.frombuffer(rb,dtype=np.int64).reshape(rs),
                    np.frombuffer(tb,dtype=np.int64).reshape(ts),backend)


def get_qn_layout(left,right,total,backend='auto'):
    """Return an immutable-content-keyed layout, or None for reference fallback.

    Keys up to 64 KiB are cached (64 entries); larger metadata is not retained.
    Coefficients are always supplied separately to gather().
    """
    if backend=='auto': backend='native' if qn_native_available() else 'python'
    if backend not in ('python','indexed','native'): raise ValueError('invalid QN backend')
    if backend=='python': return None
    if backend=='native' and not qn_native_available(): raise RuntimeError('QN native extension unavailable; rebuild cpp/')
    arrays=[]
    for x in (left,right,total):
        if not isinstance(x,np.ndarray) or x.dtype.kind!='i': raise TypeError('signed integer QN metadata required')
        arrays.append(np.asarray(x,dtype=np.int64))
    # Do not silently reinterpret overflow of legacy narrow-integer arithmetic.
    arithmetic_dtype=np.result_type(left.dtype,total.dtype)
    if arithmetic_dtype.itemsize<8 and left.ndim==2 and total.ndim==1 and left.shape[1]==len(total) and len(left):
        limit=np.iinfo(arithmetic_dtype)
        for i,target in enumerate(total):
            if int(target)-int(left[:,i].max())<limit.min or int(target)-int(left[:,i].min())>limit.max:
                raise OverflowError('QN complement overflows input integer dtype')
    left,right,total=arrays
    if left.ndim!=2 or right.ndim!=2 or total.ndim!=1 or len(total)==0 or left.shape[1]!=len(total) or right.shape[1]!=len(total):
        raise ValueError('incompatible QN dimensions')
    # Snapshot the contents, not pointers: in-place changes cannot hit stale keys.
    if sum(x.nbytes for x in arrays)>65536:
        return QNLayout(left,right,total,backend)
    return _cached_layout(left.shape,left.tobytes(),right.shape,right.tobytes(),total.shape,total.tobytes(),backend)


def decomposition_layout(coef,left,right,total):
    mode=os.environ.get('RENO_QN_BACKEND','python')
    if mode=='auto' and (coef.dtype not in _DTYPES or not coef.dtype.isnative or
                        any(x.dtype.kind!='i' for x in (left,right,total))):
        return None
    if mode!='python' and (coef.dtype not in _DTYPES or not coef.dtype.isnative):
        raise TypeError('unsupported QN coefficient dtype')
    try:
        return get_qn_layout(left,right,total,mode)
    except OverflowError:
        if mode=='auto': return None
        raise


def clear_qn_cache(): _cached_layout.cache_clear()
def qn_cache_info(): return _cached_layout.cache_info()._asdict()
