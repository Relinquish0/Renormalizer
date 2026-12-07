"""Fresh same-model paper reproduction; never substitute historical results."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('comparison',type=Path);p.add_argument('--output',type=Path,required=True)
args=p.parse_args();data=json.loads(args.comparison.read_text());assert data['passed']
cases=data['cases'];counts=[1,2,4];assert set(cases)=={'1','2','4'}
for v in cases.values():
    assert (v['N'],v['D'],v['chi'],v['steps'])==(441,8,64,5)
    assert 'V100' in v['gpu']
rows=[];fig,axes=plt.subplots(2,2,figsize=(11,8));x=np.arange(3);width=.34
for j,(mode,label,color) in enumerate([('python','Original Python','#4c78a8'),('cpp','C++ MPI host storage','#f58518')]):
    values=[cases[str(n)]['stats'][mode] for n in counts]
    for ax,column in zip([axes[0,0],axes[0,1]],[[v['highest_device_sample_peak_gib'] for v in values],
                                             [v['mean_step_seconds']/60 for v in values]]):
        bars=ax.bar(x+(j-.5)*width,column,width,label=label,color=color)
        ax.bar_label(bars,fmt='%.2f',padding=3,color='black')
    for n,v in zip(counts,values):rows.append(dict(gpus=n,mode=mode,peak_device_gib=v['highest_device_sample_peak_gib'],
        peak_process_gib=v['highest_process_sample_peak_gib'],mean_step_minutes=v['mean_step_seconds']/60,
        workload_seconds=v['workload_seconds']))
speedups=[cases[str(n)]['stats']['python']['workload_seconds']/cases[str(n)]['stats']['cpp']['workload_seconds'] for n in counts]
bars=axes[1,0].bar(x,speedups,.5,color='#f58518');axes[1,0].bar_label(bars,fmt='%.2fx',padding=3,color='black')
differences=[cases[str(n)]['population_max_abs'] for n in counts]
bars=axes[1,1].bar(x,differences,.5,color='#f58518');axes[1,1].bar_label(bars,fmt='%.2e',padding=3,color='black')
axes[0,0].set(title='Peak sampled memory of the busiest GPU',ylabel='GiB, NVML device usage')
axes[0,1].set(title='Wall time per physical TDVP step',ylabel='Minutes, first five steps')
axes[1,0].set(title='Python / C++ end-to-end time',ylabel='Speedup')
axes[1,1].set(title='Occupation difference from fresh Python control',ylabel='Maximum absolute difference')
for ax in axes.ravel():
    ax.set_xticks(x,['1 GPU','2 GPUs','4 GPUs']);ax.spines[['top','right']].set_visible(False)
    ax.set_ylim(0,max(ax.get_ylim()[1]*1.2,1e-16))
fig.suptitle(r'Figure 3 configuration: $21\times21$ Holstein MPS, $\chi=64$, D=8'+'\nSame V100 node; QR; dt=0.1; five steps; occupation observations')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.90),ncol=2,frameon=False)
fig.text(.5,.015,'Fresh measured controls. Full-state overlaps passed. NVML: 0.1 s. First precision import included; compilation excluded.',
         ha='center',color='black',fontsize=8.5)
fig.tight_layout(rect=[0,.04,1,.85]);args.output.parent.mkdir(parents=True,exist_ok=True)
fig.savefig(args.output.with_suffix('.png'),dpi=220);fig.savefig(args.output.with_suffix('.pdf'));plt.close(fig)
with args.output.with_suffix('.csv').open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
args.output.with_suffix('.json').write_text(json.dumps(dict(passed=True,rows=rows,comparison=data),indent=2))
