#!/usr/bin/env python3
"""Descriptive individual-level plots; no spot-level inference or pooled tests."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

p=argparse.ArgumentParser(); p.add_argument('--results',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','figure.dpi':120})
COLORS={'Bell test':'#35699A','Elhossiny discovery':'#B66C2D','relative':'#35699A','raw':'#B66C2D'}
types=['Combined_myeloid','Macrophage','CAF','Combined_fibroblast']; names=['Myeloid','Macrophages','CAF','Fibroblasts']
def save(fig,name):
    for ext in ['pdf','svg','png']: fig.savefig(a.out/f'{name}.{ext}',dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def zero(ax): ax.axhline(0,color='0.45',lw=.8,ls='--',zorder=0); ax.grid(axis='y',alpha=.15)
def points(ax,values,x,color):
    v=np.asarray(values,dtype=float); v=v[np.isfinite(v)]; jitter=np.linspace(-.07,.07,len(v)) if len(v)>1 else np.zeros(len(v)); ax.scatter(x+jitter,v,s=34,color=color,alpha=.9,edgecolor='white',linewidth=.5,zorder=3)
    if len(v): ax.plot([x-.12,x+.12],[np.median(v)]*2,color=color,lw=2.7,zorder=4)

d=pd.read_csv(a.results/'cross_cohort_patient_contrasts.csv'); cohorts=['Bell test','Elhossiny discovery']
fig,axs=plt.subplots(2,2,figsize=(10,7.6),constrained_layout=True)
for ax,(scale,metric,title,ylabel) in zip(axs.flat,[('relative','composition_delta','A  Relative composition','PanIN − duct (percentage points)'),('raw','composition_delta','B  Raw composition','PanIN − duct (estimated abundance)'),('relative','exposure_log2','C  Relative neighborhood exposure','log2(PanIN / duct)'),('raw','exposure_log2','D  Raw neighborhood exposure','log2(PanIN / duct)')]):
    for i,ct in enumerate(types):
        for j,co in enumerate(cohorts):
            g=d[(d.scale==scale)&(d.cell_type==ct)&(d.cohort==co)]; v=g[metric]*(100 if scale=='relative' and metric=='composition_delta' else 1); points(ax,v,i+(-.19 if j==0 else .19),COLORS[co])
    zero(ax); ax.set_xticks(range(len(types))); ax.set_xticklabels(names,rotation=15,ha='right'); ax.set_ylabel(ylabel); ax.set_title(title,loc='left',weight='bold')
fig.legend(handles=[Line2D([0],[0],marker='o',color=COLORS[c],label=f'{c} (n={d[d.cohort==c].patient.nunique()})',lw=0) for c in cohorts],loc='upper center',bbox_to_anchor=(.5,1.04),ncol=2,frameon=False)
save(fig,'01_cross_cohort_panin_vs_duct')

g=pd.read_csv(a.results/'bell_grade_contrasts.csv'); g=g[(np.isclose(g.radius,1.35))&(g.graph=='eligible')&(g.n_low>=10)&(g.n_high>=10)&g.cell_type.isin(['Combined_myeloid','Combined_fibroblast'])].copy()
g['label']=g.patient.str.replace('Bell_','',regex=False)+'\n'+g.comparison.map({'paired_grade_specimens':'paired sections','within_section_grade':'same section'})
fig,axs=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
for ax,(ct,metric) in zip(axs.flat,[(c,m) for c in ['Combined_myeloid','Combined_fibroblast'] for m in ['exposure_log2','enrichment_log2']]):
    h=g[g.cell_type==ct]; labels=list(h.sort_values(['comparison','patient']).label.unique()); x=np.arange(len(labels));
    for j,scale in enumerate(['relative','raw']):
        v=h[h.scale==scale].set_index('label')[metric].reindex(labels); ax.scatter(x+(-.12 if j==0 else .12),v,color=COLORS[scale],s=42,label=scale.capitalize())
    zero(ax); ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel('HG vs LG, log2 ratio'); ax.set_title(('Myeloid' if ct=='Combined_myeloid' else 'Fibroblasts')+' — '+('exposure' if metric=='exposure_log2' else 'enrichment'),loc='left',weight='bold'); ax.legend(frameon=False,fontsize=9)
save(fig,'02_bell_panin_grade')

m=pd.read_csv(a.results/'matched_tumor_normal_joint.csv'); m=m[m.scale=='raw'].copy(); m['label']=m.patient.str.extract(r'(patient_\d+)$')[0].str.replace('patient_','P',regex=False); m=m.sort_values('label'); x=np.arange(len(m)); fig,axs=plt.subplots(2,2,figsize=(9.4,6.6),constrained_layout=True)
for ax,col,title,ylab in zip(axs.flat,['relative_composition_delta_pp','raw_composition_delta','exposure_log2','enrichment_delta'],['A  Relative myeloid composition','B  Raw myeloid composition','C  Raw neighborhood exposure','D  Raw spatial enrichment'],['Tumor − adjacent (pp)','Tumor − adjacent (estimated abundance)','log2(tumor / adjacent)','Tumor − adjacent (log2 enrichment)']):
    ax.bar(x,m[col],color=np.where(m[col]>=0,'#35699A','#B66C2D'),width=.62); zero(ax); ax.set_xticks(x); ax.set_xticklabels(m.label); ax.set_ylabel(ylab); ax.set_title(title,loc='left',weight='bold')
fig.suptitle('Matched Lyman tumor–adjacent specimens (diagnoses pending confirmation)',fontsize=11); save(fig,'03_matched_tumor_normal')
print('Saved figures:',a.out)
