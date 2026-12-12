#!/usr/bin/env python3
"""Reproduce the four figures in Performance_Analysis.md.

Run from the project root:
    python GPU_Performance_Analysis/generate_figures.py

Reads the original benchmark CSVs in ../results and the profiling-derived
summary CSVs supplied alongside this script. Only derived outputs are written;
the original experiment files are not changed. Use --output-dir to keep the
existing analysis figures untouched.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

analysis_dir = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--results-dir", type=Path, default=analysis_dir.parent / "results")
parser.add_argument("--output-dir", type=Path, default=analysis_dir)
args = parser.parse_args()
src = args.results_dir
out = args.output_dir
figdir = out / "figures"
figdir.mkdir(parents=True, exist_ok=True)

sizes=[512,1024,2048]
names=['Naive','Tiled','Separable']
raw=pd.concat([pd.read_csv(src/f).assign(run=i) for i,f in enumerate(['benchmark_kernels.csv','benchmark_kernels_run2.csv','benchmark_kernels_run3.csv'],1)],ignore_index=True)
assert len(raw)==27 and set(raw.host_memory)=={'Pinned'}
assert (raw.max_abs_error<=1e-4).all()
agg=raw.groupby(['width','kernel']).agg(cpu_ms=('cpu_ms','mean'),kernel_us=('gpu_kernel_ms',lambda x:x.mean()*1000),kernel_sd_us=('gpu_kernel_ms',lambda x:x.std(ddof=1)*1000),total_ms=('gpu_total_ms','mean'),total_sd_ms=('gpu_total_ms',lambda x:x.std(ddof=1)),max_abs_error=('max_abs_error','max'),mean_abs_error=('mean_abs_error','mean'))
summary=[]
for size in sizes:
 for name in names:
  row=agg.loc[(size,name)].to_dict()
  row.update(width=size,height=size,kernel=name,runs=3,relative_kernel_speedup=agg.loc[(size,'Naive'),'kernel_us']/row['kernel_us'],relative_total_speedup=agg.loc[(size,'Naive'),'total_ms']/row['total_ms'])
  summary.append(row)
pd.DataFrame(summary).to_csv(out/'benchmark_summary.csv',index=False,float_format='%.10g')

original=pd.read_csv(src/'benchmark.csv')
memory=pd.read_csv(src/'benchmark_memory.csv',skipinitialspace=True)
assert len(memory)==6 and (memory.max_abs_error<=1e-4).all()
# The transfer summary preserves the reported total time, count and minimum.
# Estimate the image-only H2D mean by excluding the presumed weight-copy event.
td = pd.read_csv(analysis_dir / "transfer_summary.csv")
td["raw_mean_ns"] = td.total_ns / td["count"]
td["estimated_image_mean_ns"] = np.where(
    td.direction == "H2D",
    (td.total_ns - td.min_ns) / (td["count"] - 1),
    td.raw_mean_ns,
)
td["estimated_bandwidth_GB_s"] = (2048 * 2048 * 4) / td.estimated_image_mean_ns
# These four rows were extracted from the student's original Nsight Compute
# reports; extract_ncu_metrics.py is the optional report extraction helper.
kernels = ["blurNaiveKernel", "blurTiledKernel",
           "blurHorizontalKernel", "blurVerticalKernel"]
metrics = pd.read_csv(analysis_dir / "ncu_metrics_summary.csv")
metrics = metrics.set_index("kernel").loc[kernels].reset_index()

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':13,'axes.titleweight':'semibold','axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#223246','xtick.color':'#223246','ytick.color':'#223246','axes.grid':True,'grid.alpha':.20,'axes.axisbelow':True,'figure.facecolor':'white','savefig.facecolor':'white'})
colors={'Naive':'#315D91','Tiled':'#66898D','Separable':'#DA8344','Pageable':'#8491A0','Pinned':'#147D87','CPU':'#36485E'}
def save(fig,filename):
 fig.savefig(figdir/filename,dpi=210,bbox_inches='tight',pad_inches=.20);plt.close(fig)
def group_bars(ax,series,labels,pal,xticklabels,w=.23,errors=None):
 for i,(v,lab,c) in enumerate(zip(series,labels,pal)):
  offset=(i-(len(labels)-1)/2)*w
  kws={}
  if errors is not None:kws.update(yerr=errors[i],capsize=3,error_kw={'lw':.9,'alpha':.8})
  ax.bar(np.arange(len(xticklabels))+offset,v,width=w*.91,label=lab,color=c,**kws)
 ax.set_xticks(np.arange(len(xticklabels)),xticklabels)
 ax.grid(axis='x',visible=False)
# 1
fig,ax=plt.subplots(figsize=(8.4,4.8))
group_bars(ax,[original.cpu_ms,original.gpu_kernel_ms,original.gpu_total_ms],['Serial CPU','GPU kernel','GPU total'],[colors['CPU'],'#38A4A7','#D88B4E'],[f'{n} × {n}' for n in sizes],w=.25)
ax.set_yscale('log');ax.set_ylabel('Execution time (ms, log scale)');ax.legend(frameon=False,ncol=3,loc='upper left')
ax.set_title('Baseline: serial CPU vs. naive CUDA',loc='left',pad=14)
fig.text(.095,.012,'Initial pageable-memory benchmark; GPU total includes input/output transfers.',fontsize=9,color='#526274')
fig.subplots_adjust(bottom=.17,top=.88)
save(fig,'01_baseline.png')
# 2
fig,axs=plt.subplots(1,2,figsize=(10.8,4.5),gridspec_kw={'wspace':.34})
group_bars(axs[0],[memory[memory.host_memory==mode].sort_values('width').gpu_total_ms for mode in ['Pageable','Pinned']],['Pageable','Pinned'],[colors['Pageable'],colors['Pinned']],[str(n)+'²' for n in sizes],w=.34)
axs[0].set_yscale('log');axs[0].set_ylabel('GPU total time (ms, log scale)');axs[0].set_title('A   End-to-end processing',loc='left');axs[0].legend(frameon=False)
group_bars(axs[1],[td[td.host_memory==mode].estimated_bandwidth_GB_s for mode in ['Pageable','Pinned']],['Pageable','Pinned'],[colors['Pageable'],colors['Pinned']],['H2D*','D2H'],w=.32)
axs[1].set_ylabel('Transfer bandwidth (GB/s)');axs[1].set_title('B   2048² image transfers',loc='left')
axs[1].set_ylim(0,57)
for rect in axs[1].patches:axs[1].text(rect.get_x()+rect.get_width()/2,rect.get_height()+1,f'{rect.get_height():.1f}',ha='center',fontsize=9)
fig.suptitle('Pinned host memory reduces transfer overhead',x=.08,ha='left',fontsize=16,fontweight='bold')
fig.text(.08,.018,'* H2D image-only bandwidth estimate excludes the minimum event, assumed to be the weight copy. D2H uses reported mean.',fontsize=8.6,color='#526274')
fig.subplots_adjust(top=.80,bottom=.16)
save(fig,'02_pinned_memory.png')
# 3
fig,axs=plt.subplots(1,2,figsize=(11,4.6),gridspec_kw={'wspace':.32})
for ax,col,sd,label,title in [(axs[0],'kernel_us','kernel_sd_us','Kernel time (µs)','A   Kernel execution'),(axs[1],'total_ms','total_sd_ms','GPU total time (ms)','B   End-to-end processing')]:
 group_bars(ax,[[agg.loc[(n,k),col] for n in sizes] for k in names],names,[colors[k] for k in names],[str(n)+'²' for n in sizes],w=.26,errors=[[agg.loc[(n,k),sd] for n in sizes] for k in names])
 ax.set_ylabel(label);ax.set_title(title,loc='left')
axs[0].legend(frameon=False,loc='upper left',fontsize=9)
fig.suptitle('Kernel comparison with pinned memory',x=.08,ha='left',fontsize=16,fontweight='bold')
fig.text(.08,.016,'Mean of three benchmark runs; error bars = sample SD of the three run means (10 timed iterations per run).',fontsize=8.6,color='#526274')
fig.subplots_adjust(top=.81,bottom=.16)
save(fig,'03_kernel_comparison.png')
# 4
fig,axs=plt.subplots(2,2,figsize=(10.5,7.9),gridspec_kw={'hspace':.48,'wspace':.32})
short=['Naive','Tiled','Horiz.','Vert.']
pal=[colors['Naive'],colors['Tiled'],colors['Separable'],'#B85A31']
ax=axs[0,0];group_bars(ax,[metrics.L1_hit_percent,metrics.L2_hit_percent],['L1/TEX','L2'],['#315D91','#B5C3D1'],short,w=.31);ax.set_ylim(0,105);ax.set_ylabel('Sector hit rate (%)');ax.set_title('A   Cache efficiency',loc='left');ax.legend(frameon=False,ncol=2,fontsize=9,loc='upper right')
ax=axs[0,1];ax.bar(short,metrics.dram_reads_MB,label='Read',color='#315D91');ax.bar(short,metrics.dram_writes_MB,bottom=metrics.dram_reads_MB,label='Write',color='#9BAFC4');ax.set_ylabel('Recorded DRAM traffic (MB)');ax.set_title('B   Off-chip traffic per launch',loc='left');ax.set_ylim(0,28);ax.legend(frameon=False,fontsize=9,ncol=2,loc='upper right')
ax=axs[1,0];ax.bar(short,metrics.global_load_requests_M,color=pal);ax.set_ylabel('Global load requests (millions)');ax.set_title('C   Load requests at L1/TEX',loc='left')
for rect in ax.patches:ax.text(rect.get_x()+rect.get_width()/2,rect.get_height()+.09,f'{rect.get_height():.2f}',ha='center',fontsize=9)
ax=axs[1,1];group_bars(ax,[metrics.barrier_stall_ratio,metrics.mio_throttle_stall_ratio],['Barrier','MIO throttle'],['#AAB6C4','#D17D42'],short,w=.31);ax.set_ylabel('Warp stall metric (ratio)');ax.set_title('D   Synchronization / MIO stalls',loc='left');ax.legend(frameon=False,fontsize=9)
for ax in (axs[0,1],axs[1,0]):ax.grid(axis='x',visible=False)
fig.suptitle('Nsight Compute counters at 2048²',x=.08,ha='left',fontsize=16,fontweight='bold')
fig.text(.08,.012,'One profiled launch per kernel. Horizontal and vertical are separate passes; cache replay can affect DRAM counts.\nStall ratios are not percentages of elapsed application time.',fontsize=8.7,color='#526274')
fig.subplots_adjust(top=.88,bottom=.11)
save(fig,'04_hardware_counters.png')
print('Regenerated four figures and benchmark_summary.csv in:', out)
