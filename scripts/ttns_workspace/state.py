"""Compare whole final TTNS states by tree overlap, outside benchmark timing."""
import argparse
import json
from pathlib import Path
import numpy as np
import cupy as cp
import opt_einsum as oe

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('directory', type=Path)
parser.add_argument('--initial-dir', required=True, type=Path)
parser.add_argument('--candidate', choices=['native', 'pyttn', 'upstream', 'baseline'], default='native')
parser.add_argument('--reference', default='python', choices=['python','baseline','pyttn'])
args = parser.parse_args()
assert cp.cuda.runtime.getDeviceCount() == 1
file = next(args.directory.glob(args.candidate+'-gpu-chi*.json'))
report = json.loads(file.read_text())
assert report['status'] == 'completed'
mode = '%s-chi%d' % (report['device'], report['chi'])
with np.load(args.initial_dir/('initial-singleset-%d.npz' % report['chi'])) as initial:
    parents = initial['parents'].tolist()
children = [[j for j, p in enumerate(parents) if p == i] for i in range(len(parents))]
a = np.load(args.directory/(args.reference+'-'+mode+'.final.npz'))
b = np.load(args.directory/(args.candidate+'-'+mode+'.final.npz'))

def overlap(left, right):
    env = {}
    for i in reversed(range(len(parents))):
        x = cp.asarray(left['node_%d' % i])
        y = cp.asarray(right['node_%d' % i]).conj()
        nc = len(children[i])
        assert x.shape == y.shape
        # Child axes are distinct; physical axes contract between bra and ket.
        lx, ly = list(range(x.ndim)), list(range(x.ndim, 2*x.ndim))
        for axis in range(nc, x.ndim-1):
            ly[axis] = lx[axis]
        values = [x, lx, y, ly]
        for axis, child in enumerate(children[i]):
            values.extend([env.pop(child), [lx[axis], ly[axis]]])
        values.append([lx[-1], ly[-1]])
        env[i] = oe.contract(*values, optimize='optimal')
    return complex(env[0].item()) * complex(left['coeff']) * complex(right['coeff']).conjugate()

aa, bb, ab = overlap(a, a), overlap(b, b), overlap(a, b)
assert np.isfinite([aa.real, aa.imag, bb.real, bb.imag, ab.real, ab.imag]).all()
distance2 = aa.real + bb.real - 2*ab.real
result = dict(candidate=args.candidate, reference_norm_squared=aa.real, candidate_norm_squared=bb.real,
              overlap=[ab.real, ab.imag], squared_distance_before_clipping=distance2,
              state_distance=float(np.sqrt(max(0, distance2))),
              state_distance_atol=1e-6,
              passed=abs(distance2) <= 1e-12 and abs(aa.real-1) < 1e-10 and abs(bb.real-1) < 1e-10,
              note='Overlap subtraction has a floating-point cancellation floor.')
(args.directory/('state-comparison-'+args.candidate+'.json')).write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
if not result['passed']:
    raise SystemExit(1)
