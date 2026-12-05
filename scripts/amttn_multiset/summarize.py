"""Plot only validated, equally long matched trajectories; never extrapolate."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('directories',nargs='+',type=Path)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--short',action='store_true',help='Explicitly label short validation runs instead of 100-step results')
args=p.parse_args();cases=[];steps=set();hardware=set()
for directory in args.directories:
    check=json.loads((directory/'comparison.json').read_text());assert check['passed']
    records={mode:json.loads(next(directory.glob(mode+'-n*-chi*.json')).read_text()) for mode in ['python','native','pyttn']}
    for value in records.values():
        assert value['status']=='completed' and value['N']==25 and value['D']==128
        steps.add(value['steps']);hardware.add((value['node'],value['gpu'],value['cpu']))
        if not args.short:assert value['steps']==100,'Use --short for validation-only runs'
    cases.append((records['python']['chi'],records,check))
assert len(steps)==1 and len(hardware)==1
cases.sort(key=lambda item:item[0]);assert len({c[0] for c in cases})==len(cases)
args.output.parent.mkdir(parents=True,exist_ok=True)
rows=[]
for chi,records,check in cases:
    for mode,value in records.items():
        rows.append(dict(chi=chi,steps=value['steps'],mode=mode,gpu=value['gpu'],cpu=value['cpu'],
                         allocation_policy=value['allocation_policy'],workload_seconds=value['workload_seconds'],
                         evolution_seconds=value['total_evolution_seconds'],observation_seconds=value['total_observation_seconds'],
                         output_seconds=sum(value['output_seconds']),setup_seconds=value['setup_seconds'],
                         export_seconds=value['export_seconds'],
                         population_max_abs=check['comparisons'][mode]['population_max_abs']))
with args.output.with_suffix('.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
fig,ax=plt.subplots(figsize=(7,4.5));x=np.arange(len(cases));width=.23
for index,(mode,label,color) in enumerate([('python','Python','#4c78a8'),('native','C++ Core','#f58518'),('pyttn','pyTTN (matched)','#54a24b')]):
    values=[case[1][mode]['workload_seconds']/60 for case in cases]
    bars=ax.bar(x+(index-1)*width,values,width,label=label,color=color)
    ax.bar_label(bars,fmt='%.2f',padding=3,color='black',fontsize=10)
labels=['chi=%d\n%s'%(chi,records['python']['allocation_policy']) for chi,records,_ in cases]
ax.set_xticks(x,labels);ax.set_ylabel('End-to-end time (minutes)')
ax.set_title('%s: matched AMTTN Holstein\n%d physical steps%s'%(
    next(iter(hardware))[1],next(iter(steps)),' (short validation)' if args.short else ''))
ax.legend(frameon=False);ax.set_ylim(0,ax.get_ylim()[1]*1.15)
ax.spines[['top','right']].set_visible(False)
fig.tight_layout();fig.savefig(args.output.with_suffix('.png'),dpi=200);fig.savefig(args.output.with_suffix('.pdf'));plt.close(fig)
print(json.dumps(rows,indent=2))
