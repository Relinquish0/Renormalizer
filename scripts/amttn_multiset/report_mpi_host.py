"""Plot validated same-model memory and timing, without claiming a Fig. 3 reproduction."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('directories',nargs=2,type=Path);p.add_argument('--output',type=Path,required=True)
args=p.parse_args();cases=[];rows=[]
for directory in args.directories:
    v=json.loads((directory/'comparison.json').read_text());assert v['passed'] and v['steps']==5 and v['sweeps']==14
    assert v['resident_check']['passed'];cases.append(v)
cases.sort(key=lambda v:v['chi']);assert [c['chi'] for c in cases]==[80,128]
for c in cases:
    for mode in ['resident_four','one','four']:
        v=c['stats'][mode]
        rows.append(dict(chi=c['chi'],mode=mode,workload_minutes=v['workload_seconds']/60,
            highest_device_sample_peak_gib=v['highest_device_sample_peak_gib'],
            highest_process_sample_peak_gib=v['highest_process_sample_peak_gib'],
            highest_rank_host_peak_rss_gib=max(v['host_rss_peak_gib_per_rank'])))
args.output.parent.mkdir(parents=True,exist_ok=True)
with args.output.with_suffix('.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
fig,axes=plt.subplots(2,2,figsize=(11,8));x=np.arange(2);width=.25
for j,(mode,label,color) in enumerate([('resident_four','4 GPU resident / 1 process','#e45756'),
    ('one','1 GPU host storage / 1 MPI rank','#4c78a8'),('four','4 GPU host storage / 4 MPI ranks','#59a14f')]):
    values=[c['stats'][mode] for c in cases]
    data=[[v['highest_device_sample_peak_gib'] for v in values],
          [v['workload_seconds']/60 for v in values],
          [max(v['host_rss_peak_gib_per_rank']) for v in values]]
    for ax,column in zip([axes[0,0],axes[0,1],axes[1,0]],data):
        bars=ax.bar(x+(j-1)*width,column,width,label=label,color=color)
        ax.bar_label(bars,fmt='%.2f',padding=3,color='black',fontsize=9)
delta=[max(c['population_max_abs'],c['resident_check']['population_max_abs']) for c in cases]
bars=axes[1,1].bar(x,delta,.45,color='#59a14f');axes[1,1].bar_label(bars,fmt='%.2e',padding=3,color='black')
axes[0,0].set(title='Highest GPU sampled memory peak',ylabel='GiB, NVML device usage')
axes[0,1].set(title='End-to-end time including observations',ylabel='Minutes')
axes[1,0].set(title='Highest host RSS peak of an individual rank',ylabel='GiB; initialization/export included')
axes[1,1].set(title='Largest population difference among controls',ylabel='Maximum absolute difference')
for ax in axes.ravel():
    ax.set_xticks(x,[r'$\chi=80$',r'$\chi=128$']);ax.spines[['top','right']].set_visible(False)
    ax.set_ylim(0,max(ax.get_ylim()[1]*1.18,1e-16))
fig.suptitle('A100: owned GPU storage vs owned host storage\nSame 25-site, D=128 TTNS; 5 physical steps / 14 sweeps')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.91),ncol=1,frameon=False,fontsize=9)
fig.text(.5,.015,'Not the paper\'s 21 x 21, D=8, chi=64 MPS benchmark. All full-state checks passed. NVML: 0.5 s.',ha='center',color='black',fontsize=9)
fig.tight_layout(rect=[0,.045,1,.81]);fig.savefig(args.output.with_suffix('.png'),dpi=200);fig.savefig(args.output.with_suffix('.pdf'));plt.close(fig)
args.output.with_suffix('.json').write_text(json.dumps(dict(passed=True,rows=rows,cases=cases),indent=2))
