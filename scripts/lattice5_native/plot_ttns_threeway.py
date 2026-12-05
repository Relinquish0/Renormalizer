"""Three implementations, three ranks, measured evolution/workload wall times."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('root', type=Path)
args = parser.parse_args()
rows = json.loads((args.root/'summary-threeway.json').read_text())
assert [r['chi'] for r in rows] == [64, 256, 512]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'text.color': 'black', 'axes.labelcolor': 'black',
                     'xtick.color': 'black', 'ytick.color': 'black', 'pdf.fonttype': 42})
fig, axes = plt.subplots(2, 3, figsize=(13, 8), facecolor='white')
fig.subplots_adjust(left=.07, right=.98, bottom=.14, top=.81, hspace=.48, wspace=.31)
modes = ['python', 'native', 'pyttn']
for col, data in enumerate(rows):
    for row, (kind, label) in enumerate([('evolution', 'Evolution only'), ('workload', 'Evolution + populations')]):
        ax = axes[row, col]
        values = [data[mode+'_'+kind+'_seconds'] for mode in modes]
        bars = ax.bar(range(3), values, color=['#2563eb', '#ea580c', '#14675f'], width=.62)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x()+bar.get_width()/2, value+max(values)*.035,
                    '%.2f' % value, ha='center', va='bottom', fontsize=11, weight='bold')
        ax.set_xticks(range(3))
        ax.set_xticklabels(['Original\nPython', 'New C++\nCore', 'pyTTN'])
        ax.set_ylim(0, max(values)*1.28)
        ax.set_ylabel('Wall time (s)')
        ax.set_title(r'$\chi=%d$' % data['chi'], loc='left', fontsize=14, weight='bold')
        ax.text(.98, .96, label, ha='right', va='top', transform=ax.transAxes, fontsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e2e8f0', lw=.65)
fig.text(.07, .95, '5\u00d75 Holstein singleset: Python vs C++ Core vs pyTTN', fontsize=20, weight='bold')
fig.text(.07, .895, 'weitang-gpu02 | Single V100 PCIe 32GB | 20 steps | Same initial tensors, fixed-rank SVD, matched Lanczos and TDVP', fontsize=10)
fig.text(.07, .067, 'Within each panel, all implementations share one GPU and one CPU affinity. All 20 steps are included.', fontsize=9)
fig.text(.07, .035, 'Bottom row includes per-step populations, snapshots where needed, output and cleanup. Setup/import and initial observation are excluded.', fontsize=9)
for ext in ['png', 'pdf', 'svg']:
    fig.savefig(args.root/('ttns_threeway_comparison.'+ext), dpi=220)
