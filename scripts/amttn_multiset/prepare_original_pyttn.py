"""Prepare a fresh pinned copy without modifying either convergence or TDVP.

Only Python 3.8 annotations, optional logging, and a missing standard header are
made compatible with the host toolchain. Never run the old matched preparer.
"""
from pathlib import Path
import hashlib,subprocess,sys,tarfile
root=Path(sys.argv[1]).resolve()
files=['ttnpp/utils/iterative_linear_algebra/expmv.hpp',
       'ttnpp/ttns_lib/sweeping_algorithm/update/tdvp_engine.hpp']
with tarfile.open(root/'pyttn-upstream.tgz') as archive:
    for name in files:
        pristine=archive.extractfile('upstream/'+name).read()
        actual=(root/'src'/name).read_bytes()
        assert actual==pristine,('Modified original pyTTN numerical source',name)
        print(name,hashlib.sha256(actual).hexdigest(),flush=True)
p=root/'src/ttnpp/linalg/backends/cuda/cuda_backend.hpp'
s=p.read_text()
if '#include <cstdint>' not in s:p.write_text('#include <cstdint>\n'+s)
subprocess.check_call([sys.executable,str(Path(__file__).with_name('prepare_python.py')),str(root)])
