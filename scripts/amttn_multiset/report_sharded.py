"""Plot only completed, validated 100-step one/four-GPU experiments."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser();p.add_argument('directories',nargs=2,type=Path);p.add_argument('--output',type=Path,required=True)
args=p.parse_args();cases=[];rows=[]
for directory in args.directories:
    check=json.loads((directory/'comparison.json').read_text());assert check['passed'] and check['steps']==100
    one=json.loads((directory/check['files']['one']).read_text());four=json.loads((directory/check['files']['four']).read_text())
    assert one['N']==four['N']==25 and one['D']==four['D']==128
    for name,value in [('one',one),('four',four)]:
        assert value['status']=='completed' and value['steps']==100
        peak=value['memory']['phases']['evolution']
        rows.append(dict(chi=value['chi'],gpus=value['gpus'],allocation_policy=value['allocation_policy'],
            gpu_family=value.get('gpu_family','V100'),peer_transport=value.get('peer_transport','cuda-peer'),
            workload_seconds=value['workload_seconds'],evolution_seconds=sum(value['evolution_seconds']),
            observation_seconds=sum(value['observation_seconds']),setup_seconds=value['setup_seconds'],export_seconds=value['export_seconds'],
            max_gpu_sample_peak_gib=max(peak['device_peak_bytes'])/1024**3,
            aggregate_gpu_sample_peak_gib=peak['aggregate_device_sample_peak_bytes']/1024**3,
            host_evolution_rss_sample_peak_gib=peak.get('host_rss_sample_peak_bytes',0)/1024**3,
            core_peak_allocated_sum_gib=sum(v['peak_live_bytes'] for v in value['per_gpu_context_stats'])/1024**3,
            peer_copy_gib=sum(v['peer_bytes'] for v in value['per_gpu_context_stats'])/1024**3,
            population_max_abs=check['comparisons'][name]['population_max_abs']))
    cases.append((one['chi'],one,four,check))
cases.sort();assert [c[0] for c in cases]==[80,128]
args.output.parent.mkdir(parents=True,exist_ok=True)
with args.output.with_suffix('.csv').open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
families={c[1].get('gpu_family','V100') for c in cases};assert len(families)==1
family=next(iter(families))
transports={v.get('peer_transport','cuda-peer') for c in cases for v in c[1:3]};assert len(transports)==1
transport=next(iter(transports))
transport_label='host-staged inter-GPU copies' if transport=='host' else 'CUDA peer copies'
fig,axes=plt.subplots(2,2,figsize=(11.5,8));x=np.arange(2);width=.3
for index,(name,label,color) in enumerate([('one','1 '+family,'#4c78a8'),('four','4 '+family,'#f58518')]):
    values=[c[1+index] for c in cases]
    timings=[v['workload_seconds']/60 for v in values]
    maximum=[max(v['memory']['phases']['evolution']['device_peak_bytes'])/1024**3 for v in values]
    aggregate=[v['memory']['phases']['evolution']['aggregate_device_sample_peak_bytes']/1024**3 for v in values]
    for ax,data in zip([axes[0,0],axes[0,1],axes[1,0]],[timings,maximum,aggregate]):
        bars=ax.bar(x+(index-.5)*width,data,width,label=label,color=color)
        ax.bar_label(bars,fmt='%.2f',padding=3,color='black',fontsize=10)
peak=max(c[3]['comparisons']['four']['population_max_abs'] for c in cases)
power=int(np.floor(np.log10(peak))) if peak>0 else 0
differences=[c[3]['comparisons']['four']['population_max_abs']/10.**power for c in cases]
bars=axes[1,1].bar(x,differences,.45,color='#f58518');axes[1,1].bar_label(bars,fmt='%.2f',padding=3,color='black')
axes[0,0].set(title='End-to-end time',ylabel='Minutes')
axes[0,1].set(title='Highest individual GPU memory use',ylabel='Sample peak / GiB')
axes[1,0].set(title='Aggregate GPU memory use',ylabel='Sample peak / GiB')
axes[1,1].set(title='Population difference from one GPU',ylabel=r'Maximum $|\Delta P|$ / $10^{%d}$'%power)
for ax in axes.ravel():
    ax.set_xticks(x,[r'$\chi=80$',r'$\chi=128$']);ax.set_ylim(0,max(ax.get_ylim()[1]*1.17,1e-15))
    ax.spines[['top','right']].set_visible(False)
fig.suptitle('Set-sharded Multiset TTNS: 1 vs 4 '+family+'\n100 physical steps; one CPU core; '+transport_label)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.91),ncol=2,frameon=False)
fig.text(.5,.015,'NVML sampling: 0.5 s. Allocation policies are recorded separately. Full-state overlap checks passed.',ha='center',color='black',fontsize=9)
fig.tight_layout(rect=[0,.04,1,.86]);fig.savefig(args.output.with_suffix('.png'),dpi=200);fig.savefig(args.output.with_suffix('.pdf'));plt.close(fig)
lines=['# 单卡 / 四卡 '+family+' 完整 Multiset sweep 对照','','100 个物理步，均已通过完整轨迹与末态波函数核验。',
       '跨卡传输：'+transport_label+'。全局 Lanczos 使用原动态收敛判据。',
       '端到端包含启动、演化、观测和输出；构模、导出与独立核验另计。',
       '显存为 NVML 每 0.5 s 的采样峰值，含 CUDA 库与上下文；不是 managed 虚拟分配量。',
       '单卡使用 managed memory；四卡优先驻留显存，若驻留运行失败则保留记录并采用 managed 重测。',
       '', '| χ | 单卡 / min | 四卡 / min | 加速比 | 最大占据数差 | 四卡分配策略 |',
       '|---|---:|---:|---:|---:|---|']
for chi,one,four,check in cases:
    lines.append('| %d | %.6f | %.6f | %.4f | %.6e | %s |'%(
        chi,one['workload_seconds']/60,four['workload_seconds']/60,check['speedup'],
        check['comparisons']['four']['population_max_abs'],four['allocation_policy']))
lines+=['','加速比为单卡耗时 / 四卡耗时。四卡总显存与最大单卡显存分别列出；各卡峰值不一定同时发生。',
        '显式 peer 字节是逻辑跨设备复制量；不等同于 NVLink 物理流量。全态距离检查容差 1e-6，存在重叠相减的舍入底限。',
        '', '数据目录：']+['- '+str(d.resolve()) for d in args.directories]
args.output.with_suffix('.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
args.output.with_suffix('.json').write_text(json.dumps(dict(passed=True,gpu_family=family,peer_transport=transport,rows=rows,
    comparisons=[c[3] for c in cases]),indent=2),encoding='utf8')
