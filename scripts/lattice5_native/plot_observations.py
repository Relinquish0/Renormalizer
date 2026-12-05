"""End-to-end wall time with the same per-step electronic populations."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(); p.add_argument('root',type=Path); root=p.parse_args().root
rows=json.loads((root/'summary.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,3,figsize=(12,4.8),facecolor='white')
fig.subplots_adjust(left=.07,right=.98,top=.76,bottom=.22,wspace=.3)
for ax,row in zip(axes,rows):
    values=[row[m+'_workload_seconds'] for m in ['python','native','pyttn']]
    bars=ax.bar(range(3),values,color=['#2563eb','#ea580c','#14675f'],width=.6)
    for bar,value in zip(bars,values):
        ax.text(bar.get_x()+bar.get_width()/2,value+max(values)*.035,'%.2f'%value,
                ha='center',weight='bold',fontsize=11)
    ax.set_xticks(range(3)); ax.set_xticklabels(['Python','C++ Core\nresident obs.','pyTTN'])
    ax.set_title(r'$\chi=%d$'%row['chi'],loc='left',fontsize=14)
    ax.set_ylabel('End-to-end time (s)'); ax.set_ylim(0,max(values)*1.23)
    ax.set_axisbelow(True); ax.grid(axis='y',color='#e2e8f0')
fig.text(.07,.94,'5\u00d75 Holstein: evolution + resident population observations',fontsize=18,weight='bold')
fig.text(.07,.85,'weitang-gpu02 | Single V100 PCIe 32GB | 20 matched singleset TDVP steps',fontsize=11)
fig.text(.07,.055,'Same populations at every step; includes output and cleanup. Setup/import and initial observation excluded.',fontsize=10)
for ext in ['png','pdf','svg']: fig.savefig(root/('resident_populations_comparison.'+ext),dpi=220)
