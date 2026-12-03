"""Optional exact GPU QN decompositions; legacy svd_qn stays the host reference.

Only economic decompositions are supported on device. Full/null-space completion
uses the host reference in auto mode. No approximate or randomized solver is used.
"""
from collections import OrderedDict
import numpy as np
import scipy.linalg
from renormalizer.mps.backend import USE_GPU, xp as cp
if USE_GPU:
    import cupyx
else:
    cupyx = None
from .qn import get_qn_layout,qn_native_available


class GPUQNContext:
    def __init__(self, mode='host', min_elements=None):
        if not USE_GPU: raise RuntimeError('GPU QN context requires an active CuPy backend')
        if mode not in ('host','device','auto'): raise ValueError('QN mode must be host/device/auto')
        if min_elements is not None and min_elements<0: raise ValueError('min_elements must be nonnegative')
        self.mode=mode; self.min_elements=None if min_elements is None else int(min_elements)
        self.indices=OrderedDict()
        self.stats={key:0 for key in ('h2d_bytes','d2h_bytes','host_calls','gpu_blocks','host_blocks','rank_fallback_blocks','index_cache_hits','index_cache_misses')}

    def upload(self,x):
        if not isinstance(x,cp.ndarray): self.stats['h2d_bytes']+=x.nbytes
        return cp.asarray(x)

    def download(self,x):
        if isinstance(x,cp.ndarray):
            self.stats['d2h_bytes']+=x.nbytes
            return cp.asnumpy(x)
        return x

    def host(self,a,l,r,t,QR,system,full_matrices,opt_full_matrices):
        from renormalizer.mps.svd_qn import svd_qn
        self.stats['host_calls']+=1
        result=list(svd_qn(self.download(a),l,r,t,QR=QR,system=system,
                           full_matrices=full_matrices,opt_full_matrices=opt_full_matrices))
        if QR:
            for i in (0,2): result[i]=self.upload(result[i])
        else:
            shared_spectrum=result[1] is result[4]
            for i in (0,1,3): result[i]=self.upload(result[i])
            result[4]=result[1] if shared_spectrum else self.upload(result[4])
        return tuple(result)

    def _indices(self,layout,device):
        key=(device,layout.records)
        if key in self.indices:
            self.stats['index_cache_hits']+=1
            self.indices.move_to_end(key); return self.indices[key]
        self.stats['index_cache_misses']+=1
        indices=[(self.upload(np.array(s[2],dtype=np.int64)),self.upload(np.array(s[3],dtype=np.int64))) for s in layout.records]
        if sum(i.nbytes+j.nbytes for i,j in indices)<=65536:
            self.indices[key]=indices
            if len(self.indices)>64: self.indices.popitem(last=False)
        return indices

    def decompose(self,a,l,r,t,QR=False,system=None,full_matrices=False,opt_full_matrices=True):
        if not isinstance(a,cp.ndarray): raise TypeError('CuPy coefficient array required')
        if a.device.id!=cp.cuda.Device().id: raise ValueError('input is on a different active device')
        if a.dtype not in tuple(map(np.dtype,('float32','float64','complex64','complex128'))): raise TypeError('unsupported dtype')
        if QR and system not in ('L','R'): raise ValueError('QR requires system L or R')
        if self.mode=='host' or full_matrices:
            if self.mode=='device' and full_matrices: raise NotImplementedError('device full/null-space completion is not supported')
            return self.host(a,l,r,t,QR,system,full_matrices,opt_full_matrices)
        # Defaults calibrated for complex128 on SAI V100/CuPy 12.3. Other
        # precisions retain the host path unless a threshold is explicitly set.
        if self.mode=='auto' and self.min_elements is None and a.dtype!=np.dtype('complex128'):
            return self.host(a,l,r,t,QR,system,False,opt_full_matrices)
        threshold=self.min_elements if self.min_elements is not None else (32768 if QR else 131072)
        qsize=len(t)
        left=l.reshape(-1,qsize); right=r.reshape(-1,qsize)
        matrix=a.reshape(len(left),len(right))
        try:
            layout=get_qn_layout(left,right,t,'native' if qn_native_available() else 'indexed')
        except (TypeError,OverflowError):
            # Legacy metadata (e.g. half-integer charges) still belongs to the
            # host reference. Do not coerce or round charges to enable a GPU path.
            if self.mode=='auto': return self.host(a,l,r,t,QR,system,False,opt_full_matrices)
            raise
        if not layout.records: raise ValueError('Invalid quantum number')
        if self.mode=='auto' and all(len(s[2])*len(s[3])<threshold for s in layout.records):
            return self.host(a,l,r,t,QR,system,False,opt_full_matrices)
        indices=self._indices(layout,a.device.id)
        us=[]; vs=[]; ss=[]; ql=[]; qr=[]
        for record,(rows,cols) in zip(layout.records,indices):
            block=matrix[cp.ix_(rows,cols)]
            on_device=self.mode=='device' or block.size>=threshold
            if on_device:
                if not bool(cp.isfinite(block).all()): raise ValueError('nonfinite QN block')
                with cupyx.errstate(linalg='raise'):
                    if QR:
                        if system=='L': u,vh=cp.linalg.qr(block,mode='reduced')
                        else:
                            q0,r0=cp.linalg.qr(block[::-1,::-1].T,mode='reduced')
                            u=r0.T[::-1,::-1]; vh=q0.T[::-1,::-1]
                        # Preserve the reference's choice of null-space basis for
                        # rank-deficient QR/RQ rather than selecting a new one.
                        tri=vh if system=='L' else u[::-1,::-1]
                        diag=cp.abs(cp.diag(tri))
                        tol=np.finfo(block.real.dtype).eps*max(block.shape)*cp.linalg.norm(block)
                        if bool(cp.any(diag<=tol)):
                            self.stats['rank_fallback_blocks']+=1; on_device=False
                    else: u,s,vh=cp.linalg.svd(block,full_matrices=False)
                if on_device: self.stats['gpu_blocks']+=1
            if not on_device:
                host=self.download(block); self.stats['host_blocks']+=1
                if QR:
                    u,vh=(scipy.linalg.qr(host,mode='economic') if system=='L' else scipy.linalg.rq(host,mode='economic'))
                    u,vh=self.upload(u),self.upload(vh)
                else:
                    from renormalizer.mps.svd_qn import optimized_svd
                    u,s,vh=optimized_svd(host,False,False)
                    u,s,vh=self.upload(u),self.upload(s),self.upload(vh)
            k=min(block.shape); us.append(u); vs.append(vh.T)
            ql += [record[0]]*k; qr += [record[1]]*k
            if not QR: ss.append(s)
        columns=sum(u.shape[1] for u in us)
        U=cp.zeros((len(left),columns),dtype=a.dtype); V=cp.zeros((len(right),columns),dtype=a.dtype)
        offset=0
        for (rows,cols),u,v in zip(indices,us,vs):
            k=u.shape[1]; U[rows,offset:offset+k]=u; V[cols,offset:offset+k]=v; offset+=k
        if QR: return U,ql,V,qr
        singular=cp.concatenate(ss)
        # Keep the existing NumPy sorting convention for tied singular values.
        order=np.argsort(self.download(singular))[::-1]; order_gpu=self.upload(order)
        U=U[:,order_gpu]; V=V[:,order_gpu]; singular=singular[order_gpu]
        return U,singular,np.array(ql)[order].tolist(),V,singular,np.array(qr)[order].tolist()
