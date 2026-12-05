"""Publication/export plot of accepted, same-allocation full TTNS measurements."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('root', type=Path)
args = parser.parse_args()
rows = json.loads((args.root/'summary.json').read_text())
assert [r['chi'] for r in rows] == [64, 256, 512]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'text.color': 'black', 'axes.labelcolor': 'black',
                     'xtick.color': 'black', 'ytick.color': 'black', 'pdf.fonttype': 42})
fig, axes = plt.subplots(2, 3, figsize=(12.4, 7.8), facecolor='white')
fig.subplots_adjust(left=.075, right=.975, bottom=.14, top=.81, hspace=.48, wspace=.32)
for col, data in enumerate(rows):
    for row, (kind, label) in enumerate([('evolution', 'Evolution only'), ('workload', 'Evolution + populations')]):
        ax = axes[row, col]
        values = [data['python_%s_seconds' % kind], data['cpp_%s_seconds' % kind]]
        bars = ax.bar(range(2), values, color=['#2563eb', '#ea580c'], width=.57)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x()+bar.get_width()/2, value+max(values)*.035,
                    '%.2f' % value, ha='center', va='bottom', weight='bold', fontsize=11)
        ax.set_xticks(range(2))
        ax.set_xticklabels(['Python', 'Full C++\nTTNS sweep'])
        ax.set_ylim(0, max(values)*1.28)
        ax.set_ylabel('Wall time (s)')
        ax.set_title(r'$\chi=%d$  |  %.3f$\times$' % (data['chi'], data[kind+'_speedup']),
                     loc='left', weight='bold', fontsize=13)
        ax.text(.98, .96, label, ha='right', va='top', transform=ax.transAxes, fontsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e2e8f0', lw=.65)
fig.text(.075, .95, '5\u00d75 Holstein: complete native TTNS sweep', fontsize=21, weight='bold')
fig.text(.075, .895, 'Single V100 PCIe 32GB on weitang-gpu02; 20 steps; identical fixed-rank SVD / Lanczos / TDVP policy', fontsize=10.5)
fig.text(.075, .067, 'Each pair shares one GPU and one CPU affinity. All 20 steps are included; setup/import and initial observation are excluded.', fontsize=9)
fig.text(.075, .035, 'Bottom row includes every-step snapshots, 25 site populations, output and cleanup. Python fallback remains available.', fontsize=9)
for ext in ['png', 'pdf', 'svg']:
    fig.savefig(args.root/('ttns_full_sweep_comparison.'+ext), dpi=220)
