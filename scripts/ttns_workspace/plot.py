"""Four-way measured singleset timings; all text is black."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('root',type=Path);root=p.parse_args().root
rows=json.loads((root/'summary.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,
                     'text.color':'black','axes.labelcolor':'black','xtick.color':'black',
                     'ytick.color':'black','axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,3,figsize=(13,5),facecolor='white')
fig.subplots_adjust(left=.065,right=.99,top=.77,bottom=.24,wspace=.32)
for ax,row in zip(axes,rows):
    values=[row[m+'_workload_seconds'] for m in ['python','upstream','native','pyttn']]
    bars=ax.bar(range(4),values,color=['#2563eb','#7c3aed','#ea580c','#14675f'],width=.65)
    for bar,v in zip(bars,values):
        ax.text(bar.get_x()+bar.get_width()/2,v+max(values)*.025,'%.2f'%v,ha='center',weight='bold')
    ax.set_xticks(range(4));ax.set_xticklabels(['Frozen\nPython','GitHub\nPython','C++\nCore','pyTTN'])
    ax.set_title(r'$\chi=%d$'%row['chi'],loc='left',fontsize=15)
    ax.set_ylabel('End-to-end time (s)');ax.set_ylim(0,max(values)*1.2)
    ax.set_axisbelow(True);ax.grid(axis='y',color='#e2e8f0')
fig.text(.065,.94,'5\u00d75 Holstein: measured evolution + population observations',fontsize=18,weight='bold')
fig.text(.065,.85,'weitang-gpu02 | Single V100 PCIe 32GB | 20 matched singleset TDVP steps',fontsize=11)
fig.text(.065,.075,'Same frozen state, ranks and matched SVD/Lanczos/TDVP policy. Latest GitHub uses its supported dependency stack.',fontsize=10)
fig.text(.065,.035,'Includes per-step populations, output and cleanup; setup/import and initial observation excluded.',fontsize=10)
for ext in ['png','pdf','svg']:fig.savefig(root/('ttns_workspace_fourway.'+ext),dpi=220)
