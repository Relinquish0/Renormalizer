"""Plot completed measurements, with the actual C++ boundary in the legend."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('root', type=Path)
args = parser.parse_args()
data = json.loads((args.root/'timing-comparison.json').read_text())
cases = {(d['device'], d['chi']): d for d in data}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'text.color': 'black', 'axes.labelcolor': 'black',
                     'xtick.color': 'black', 'ytick.color': 'black', 'pdf.fonttype': 42})
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
fig.subplots_adjust(left=.09, right=.97, bottom=.12, top=.82, wspace=.28, hspace=.38)
modes = ['pyttn', 'python', 'native']
names = ['pyTTN', 'Renormalizer\nPython', 'Renormalizer\n+ C++ local']
colors = ['#14675f', '#2563eb', '#ea580c']
for ax, case in zip(axes.flat, [('gpu', 64), ('gpu', 256), ('gpu', 512), ('cpu', 64)]):
    record = cases[case]
    assert record['comparisons']['native']['population_passed']
    values = [record['timings'][mode] for mode in modes]
    bars = ax.bar(range(3), values, width=.6, color=colors)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x()+bar.get_width()/2, value+max(values)*.025,
                '%.2f' % value, ha='center', va='bottom', fontsize=11, weight='bold')
    ax.set_xticks(range(3))
    ax.set_xticklabels(names)
    ax.set_ylim(0, max(values)*1.23)
    ax.set_title(('Single V100 PCIe 32GB' if case[0]=='gpu' else 'Single EPYC 74F3 core')
                 + r'  |  $\chi=%d$' % case[1], loc='left', fontsize=12, weight='bold')
    ax.set_ylabel('20-step evolution time (s)')
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e2e8f0', lw=.7)
fig.text(.09, .945, '5\u00d75 Holstein: matched evolution benchmarks', fontsize=20, weight='bold')
fig.text(.09, .895, 'Continuous 20 steps; same node, initial tensors, fixed-rank SVD and matched Lanczos; dt = 0.01', fontsize=10)
fig.text(.09, .045, 'C++ local = native contractions; Python TTNS sweep / Lanczos and the original SVD backend are retained.', fontsize=10)
fig.text(.09, .015, 'Per-step Python object cleanup is included for all modes; setup and observables are excluded.', fontsize=10)
for ext in ('png', 'pdf', 'svg'):
    fig.savefig(args.root/('lattice5_native_comparison.'+ext), dpi=220)
