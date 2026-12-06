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
    assert check['chi']==records['python']['chi'] and check['steps']==records['python']['steps']
    for mode in ['native','pyttn']:assert check['comparisons'][mode]['state']['passed']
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
fig,(ax,agreement)=plt.subplots(1,2,figsize=(12.5,5.2),gridspec_kw={'width_ratios':[1.25,1]})
x=np.arange(len(cases));width=.23
native_convergence=all(records['python']['policy']=='original-convergence-svd-v2' for _,records,_ in cases)
reference_label='Python' if native_convergence else 'matched Python'
modes=[('python','Python (native convergence)' if native_convergence else 'Python (matched)','#4c78a8'),
       ('native','C++ Core','#f58518'),
       ('pyttn','pyTTN (native convergence)' if native_convergence else 'pyTTN (matched)','#54a24b')]
peak=max(case[2]['comparisons'][mode]['population_max_abs'] for case in cases for mode,_,_ in modes)
power=int(np.floor(np.log10(peak))) if peak>0 else 0
for index,(mode,label,color) in enumerate(modes):
    values=[case[1][mode]['workload_seconds']/60 for case in cases]
    bars=ax.bar(x+(index-1)*width,values,width,label=label,color=color)
    ax.bar_label(bars,fmt='%.2f',padding=3,color='black',fontsize=10)
    differences=[case[2]['comparisons'][mode]['population_max_abs']/10.**power for case in cases]
    bars=agreement.bar(x+(index-1)*width,differences,width,color=color)
    agreement.bar_label(bars,fmt='%.2f',padding=3,color='black',fontsize=10)
labels=['$\\chi=%d$\n%s'%(chi,records['python']['allocation_policy']) for chi,records,_ in cases]
ax.set_xticks(x,labels);ax.set_ylabel('End-to-end time (minutes)')
ax.set_title('Measured end-to-end time')
agreement.set_xticks(x,['$\\chi=%d$'%chi for chi,_,_ in cases])
agreement.set_ylabel(r'Maximum $|\Delta P|$ / $10^{%d}$'%power)
agreement.set_title('Population difference from '+reference_label)
for panel in [ax,agreement]:
    panel.set_ylim(0,panel.get_ylim()[1]*1.18)
    panel.spines[['top','right']].set_visible(False)
fig.suptitle('%s: AMTTN Holstein\n%d physical steps%s'%(
    next(iter(hardware))[1],next(iter(steps)),' (short validation)' if args.short else ''))
fig.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.89),ncol=3,frameon=False)
fig.text(.5,.02,'Full-state overlap checks against '+reference_label+': passed. '+
         ('Short validation only; no extrapolation to 100 steps.' if args.short else ''),ha='center',color='black',fontsize=10)
fig.tight_layout(rect=[0,.06,1,.79]);fig.savefig(args.output.with_suffix('.png'),dpi=200);fig.savefig(args.output.with_suffix('.pdf'));plt.close(fig)
measured=[]
lines=['# V100 三方实测对比',
       '', '**%d 个物理步%s；单次实测，不作时间外推。**'%(next(iter(steps)),
           '（短轨迹核验）' if args.short else ''), '',
       '模型：25 站点、每个声子模式 128 维、g=4、跃迁系数 -1、dt=0.05。',
       '收敛策略：'+('Python / C++ 使用原 Python 动态扩展及 allclose；pyTTN 保留原生 expmv / 局部子步。'
                    if native_convergence else '旧 matched adapter；不是未修改原版的对照。'),
       '端到端包含启动子步、演化、占据数 / RMSD 观测、GC 与输出；构模及末态导出核验另计。', '',
       '| χ / 内存策略 | Python / min | C++ Core / min | pyTTN / min | Python/C++ 时间比 | pyTTN/C++ 时间比 |',
       '|---|---:|---:|---:|---:|---:|']
for chi,records,check in cases:
    timing={m:r['workload_seconds'] for m,r in records.items()}
    measured.append(dict(chi=chi,steps=records['python']['steps'],
                         allocation_policy=records['python']['allocation_policy'],
                         workload_seconds=timing,python_over_cpp=timing['python']/timing['native'],
                         pyttn_over_cpp=timing['pyttn']/timing['native'],validation=check))
    lines.append('| %d / %s | %.6f | %.6f | %.6f | %.4f | %.4f |'%(
        chi,records['python']['allocation_policy'],timing['python']/60,timing['native']/60,
        timing['pyttn']/60,timing['python']/timing['native'],timing['pyttn']/timing['native']))
lines+=['','时间比定义为同一 χ 下的对照耗时除以 C++ 耗时；内存策略按各组实测记录标注。',
        '', '| χ | 实现 | 最大占据数差 | 最大 RMSD 差 | 完整末态重叠核验 |',
        '|---|---|---:|---:|---|']
for chi,records,check in cases:
    for mode in ['native','pyttn']:
        value=check['comparisons'][mode]
        lines.append('| %d | %s | %.6e | %.6e | %s |'%(
            chi,mode,value['population_max_abs'],value['rmsd_max_abs'],
            '通过' if value['state']['passed'] else '未通过'))
lines+=['', '误差列均以 Python 轨迹为参考。完整末态距离由波函数重叠相减计算，存在舍入底限；',
        '通过容差为 1e-6，距离算成 0 不代表逐位相同。',
        '', '原始记录目录：']+['- '+str(p.resolve()) for p in args.directories]
args.output.with_suffix('.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
args.output.with_suffix('.json').write_text(json.dumps(dict(passed=True,short_validation=args.short,
    native_convergence=native_convergence,cases=measured),indent=2),encoding='utf-8')
print(json.dumps(rows,indent=2))
