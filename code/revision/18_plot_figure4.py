#!/usr/bin/env python3
"""Plot Figure 4 from archived paired composition robustness results, Python 3.8+.
Run from PancSpatial; no refitting or new inferential testing. Frozen inputs unchanged.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

COHORTS=['Bell test','Elhossiny discovery']
LABELS=['Bell','Elhossiny']
COLORS=['#376b8e','#397f78']
TARGETS=['Combined_fibroblast','Combined_myeloid']
TL=['Combined\nfibroblasts','Combined\nmyeloid']
METRICS=['non_ductal_fraction','non_epithelial_fraction','clr12_amalgamated_log2']
RATIOS=['Combined_myeloid:Combined_fibroblast','Combined_myeloid:Endothelial','Combined_fibroblast:Endothelial']
KEYS=['cohort','metric','target']
NAVY='#23465c'

def aggregate(d):
    return d.groupby(KEYS).delta.agg(n='size',median_delta='median',mean_delta='mean',negative=lambda x:(x<0).sum(),positive=lambda x:(x>0).sum(),zero=lambda x:(x==0).sum()).reset_index()

def verify(calc,arch,keys):
    z=calc.merge(arch,on=keys,validate='one_to_one',how='outer',indicator=True,suffixes=('_calc','_arch'))
    if not z['_merge'].eq('both').all(): raise ValueError('Summary key mismatch')
    for c in ['n','median_delta','mean_delta','negative','positive','zero']:
        if not np.allclose(z[c+'_calc'],z[c+'_arch'],rtol=1e-9,atol=1e-10): raise ValueError('Summary mismatch: '+c)
    return len(z)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('PDAC_lab_handoff'));p.add_argument('--out',type=Path);a=p.parse_args()
    r=a.root/'08_REVISION/results/panin_compositional_robustness_v1'; out=a.out or a.root/'08_REVISION/figures/Figure4'
    d=pd.read_csv(r/'patient_contrasts.csv'); s=pd.read_csv(r/'cohort_summary.csv'); t=pd.read_csv(r/'threshold_sensitivity.csv'); sec=pd.read_csv(r/'section_contrasts.csv'); ck=pd.read_csv(r/'baseline_reproduction_check.csv')
    if len(ck)!=256 or not ck['pass'].astype(str).str.lower().eq('true').all(): raise ValueError('Baseline reproduction failed')
    if d.duplicated(KEYS+['patient']).any() or not np.isfinite(d[['normal','panin','delta']]).all().all(): raise ValueError('Invalid patient contrasts')
    if not np.allclose(d.panin-d.normal,d.delta,atol=1e-10): raise ValueError('Delta arithmetic failed')
    ncheck=verify(aggregate(d),s,KEYS)
    # Reconstruct each threshold from section tables (eligibility, then equal section weights per individual).
    threshold_people=[]
    for k in [5,10,20]:
        sub=sec[(sec.n_normal_connected>=k)&(sec.n_panin_connected>=k)]
        q=sub.groupby(KEYS+['patient'],as_index=False)[['normal','panin','delta']].mean(); q['min_connected_spots']=k;threshold_people.append(q)
    th=pd.concat(threshold_people,ignore_index=True)
    parts=[]
    for k,g in th.groupby('min_connected_spots'):
        tmp=aggregate(g);tmp['min_connected_spots']=k;parts.append(tmp)
    ncheck2=verify(pd.concat(parts,ignore_index=True),t,KEYS+['min_connected_spots'])
    q=th[th.min_connected_spots==10].merge(d,on=KEYS+['patient'],how='outer',validate='one_to_one',indicator=True,suffixes=('_threshold','_patient'))
    if not q['_merge'].eq('both').all() or not np.allclose(q.delta_threshold,q.delta_patient,atol=1e-10): raise ValueError('Primary threshold mismatch')
    out.mkdir(parents=True,exist_ok=True)
    main_d=d[d.metric.isin(METRICS)&d.target.isin(TARGETS)].copy(); main_d['plot_value']=main_d.delta*np.where(main_d.metric.str.endswith('_fraction'),100,1)
    main_d['plot_unit']=np.where(main_d.metric.str.endswith('_fraction'),'percentage points','log2 CLR difference')
    main_d.to_csv(out/'Figure4ABC_patient_contrasts.csv',index=False)
    th.to_csv(out/'Figure4_all_threshold_patient_contrasts.csv',index=False)
    t.to_csv(out/'Figure4_all_threshold_summary.csv',index=False)
    d.to_csv(out/'Figure4_all_patient_contrasts.csv',index=False)
    s.to_csv(out/'Figure4_all_cohort_summary.csv',index=False)
    tmain=t[t.metric.isin(METRICS)&t.target.isin(TARGETS)].copy(); tmain['plot_median']=tmain.median_delta*np.where(tmain.metric.str.endswith('_fraction'),100,1);tmain.to_csv(out/'Figure4D_threshold_summary.csv',index=False)
    ratios=d[d.metric.eq('spot_log2_ratio')].copy();ratios.to_csv(out/'Figure4S_pairwise_log_ratios.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','axes.titleweight':'bold','axes.labelcolor':'#263746','text.color':'#20313e','xtick.color':'#334554','ytick.color':'#334554'})
    def save(fig,name):
        for ext in ['png','svg']:fig.savefig(out/(name+'.'+ext),dpi=300,bbox_inches='tight',pad_inches=.12,facecolor='white')
        plt.close(fig)
    def title(ax,letter,text):
        ax.set_title(letter+'   '+text,loc='left',fontsize=11,pad=10)
    def points(ax,data,targets,labels,factor,ylabel):
        ax.axhline(0,color='#7e8b94',lw=.9,ls='--',zorder=1)
        for i,target in enumerate(targets):
            for j,(cohort,c) in enumerate(zip(COHORTS,COLORS)):
                g=data[(data.cohort==cohort)&(data.target==target)].sort_values('patient');v=g.delta.to_numpy()*factor; x=i+(-.18 if j==0 else .18)
                if len(v)!=4: raise ValueError('Unexpected primary pair count')
                ax.scatter(x+np.linspace(-.075,.075,len(v)),v,s=38,color=c,edgecolors='white',linewidths=.55,zorder=4);ax.hlines(np.median(v),x-.13,x+.13,color=c,lw=2.4,zorder=3)
        ax.set_xticks(range(len(targets)));ax.set_xticklabels(labels);ax.set_xlim(-.48,len(targets)-.52);ax.set_ylabel(ylabel,fontsize=9);ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True);ax.tick_params(axis='x',length=0);ax.margins(y=.17)
    def legend(fig):
        fig.legend(handles=[Line2D([0],[0],marker='o',ls='none',color=c,label=l+' (primary n=4)') for c,l in zip(COLORS,LABELS)],loc='upper center',bbox_to_anchor=(.5,.985),ncol=2,frameon=False)
    fig=plt.figure(figsize=(10.8,9.5));gs=fig.add_gridspec(3,2,left=.12,right=.96,top=.91,bottom=.12,hspace=.75,wspace=.38,height_ratios=[1,1, .95])
    for ax,m,letter,name,ylabel,factor in [(fig.add_subplot(gs[0,0]),METRICS[0],'A','Excluding ductal and malignant states','PanIN − duct (percentage points)',100),(fig.add_subplot(gs[0,1]),METRICS[1],'B','Excluding all epithelial states','PanIN − duct (percentage points)',100),(fig.add_subplot(gs[1,0]),METRICS[2],'C','Amalgamated centered log ratio','PanIN − duct (log₂ CLR)',1)]:
        title(ax,letter,name);points(ax,d[d.metric.eq(m)],TARGETS,TL,factor,ylabel)
    ax=fig.add_subplot(gs[1,1]);title(ax,'D','Minimum region-size sensitivity');ax.axhline(0,color='#7e8b94',lw=.9,ls='--')
    for j,(cohort,c) in enumerate(zip(COHORTS,COLORS)):
        for k,target in enumerate(TARGETS):
            z=tmain[(tmain.cohort==cohort)&(tmain.target==target)&tmain.metric.eq(METRICS[1])].sort_values('min_connected_spots');x=z.min_connected_spots.to_numpy()+(-.38 if j==0 else .38); y=z.plot_median.to_numpy();ax.plot(x,y,marker='o' if k==0 else 's',ls='-' if k==0 else '--',color=c,lw=1.6,ms=5.5)
    ax.set_xticks([5,10,20]);ax.set_xlabel('Minimum connected spots per region');ax.set_ylabel('Median nonepithelial difference (pp)',fontsize=8.8);ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True)
    ax.legend(handles=[Line2D([0],[0],marker='o',color='#54616b',label='Fibroblasts'),Line2D([0],[0],marker='s',ls='--',color='#54616b',label='Myeloid')],loc='center left',bbox_to_anchor=(0,-.34),ncol=2,frameon=False,fontsize=8)
    # Include denominators at each threshold and direction counts explicitly.
    ax=fig.add_subplot(gs[2,:]);ax.axis('off');title(ax,'E','Direction of individual-level differences')
    rows=['relative','raw']+METRICS; names=['Original proportion','Estimated abundance','Nonductal proportion','Nonepithelial proportion','Amalgamated CLR']
    vals=[]
    for m,n in zip(rows,names):
        rr=[n]
        for target in TARGETS:
            z=d[(d.metric==m)&(d.target==target)];rr.append(f'{int((z.delta<0).sum())}/{len(z)}')
        vals.append(rr)
    tbl=ax.table(cellText=vals,colLabels=['Measurement','Fibroblasts lower','Myeloid lower'],cellLoc='center',colLoc='center',colWidths=[.46,.27,.27],bbox=[0,.0,1,.92]);tbl.auto_set_font_size(False);tbl.set_fontsize(9)
    for (i,j),cell in tbl.get_celld().items():
        cell.set_edgecolor('white');cell.set_facecolor('#e7eff3' if i==0 else ('#f3f6f8' if i%2 else 'white'));cell.set_text_props(weight='bold' if i==0 else 'normal');
        if j==0:cell.set_text_props(ha='left')
    legend(fig);fig.text(.12,.045,'Points: individual paired contrasts; bars: cohort medians. Thresholds 5/10: Bell n=4, Elhossiny n=4;\nthreshold 20: Bell n=3, Elhossiny n=4. Direction counts are descriptive, not pooled inference.\nAll quantities are derived from estimated abundances; none measures absolute cell density.',fontsize=8,color='#536674',linespacing=1.4);save(fig,'Figure4_compositional_robustness')
    fig,ax=plt.subplots(figsize=(9,4.7));fig.subplots_adjust(left=.13,right=.97,bottom=.25,top=.82);title(ax,'A','Alternative pairwise log ratios');points(ax,ratios,RATIOS,['Myeloid /\nfibroblasts','Myeloid /\nendothelial','Fibroblasts /\nendothelial'],1,'PanIN − duct (log₂ ratio)');legend(fig);fig.text(.13,.06,'Mean spot-level log₂ ratios within each region, followed by paired differences.\nEndothelial abundance is not an invariant reference or independent density measurement.',fontsize=8,color='#536674');save(fig,'Figure4S_pairwise_ratios')
    print('Verified',ncheck,'cohort summaries,',ncheck2,'threshold summaries, and 256 archived baseline checks.')
    print('SUCCESS:',out)
if __name__=='__main__': main()
