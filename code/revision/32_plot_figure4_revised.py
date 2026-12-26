#!/usr/bin/env python3
"""Reorganize Figure 4 from existing Script 11 outputs; no refitting or new tests.
Run from PancSpatial. Default output is a NEW directory, Figure4_v2.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

COHORTS = ['Bell test', 'Elhossiny discovery']
COHORT_LABEL = dict(zip(COHORTS, ['Bell', 'Elhossiny']))
COLORS = dict(zip(COHORTS, ['#376b8e', '#397f78']))
TARGETS = ['Combined_fibroblast', 'Combined_myeloid', 'Endothelial']
TARGET_LABELS = ['Fibroblasts', 'Myeloid', 'Endothelial']
METRICS = ['relative', 'raw', 'non_ductal_fraction', 'non_epithelial_fraction', 'clr12_amalgamated_log2']
METRIC_LABELS = ['Original proportion', 'Estimated abundance', 'Nonductal proportion', 'Nonepithelial proportion', 'Amalgamated CLR']
KEYS = ['cohort', 'metric', 'target']
IDS = {'Bell_P01':'B1', 'Bell_P02':'B2', 'Bell_P03':'B3', 'Bell_P04':'B4',
       'Donor_3':'E1', 'Donor_4':'E2', 'Donor_9':'E3', 'Donor_19':'E4'}
EXPECTED = np.array([[7,8,8],[8,8,8],[7,5,5],[7,5,7],[7,7,8]])

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def agg(d):
    return d.groupby(KEYS).delta.agg(n='size', median_delta='median', mean_delta='mean',
        negative=lambda x:(x<0).sum(), positive=lambda x:(x>0).sum(), zero=lambda x:(x==0).sum()).reset_index()

def verify(calc, arch, keys):
    z = calc.merge(arch, on=keys, validate='one_to_one', how='outer', indicator=True, suffixes=('_calc','_arch'))
    require(z['_merge'].eq('both').all(), 'Summary keys differ')
    for c in ['n','median_delta','mean_delta','negative','positive','zero']:
        require(np.allclose(z[c+'_calc'], z[c+'_arch'], rtol=1e-9, atol=1e-10), 'Summary mismatch: '+c)
    return len(z)

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()

def title(ax, letter, label):
    ax.set_title(f'{letter}   {label}', loc='left', fontsize=11, fontweight='bold', pad=9)

def style_table(table, header='#dfeaf0'):
    for (i,j),cell in table.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor(header if i==0 else ('#f1f5f7' if i%2 else '#ffffff'))
        cell.set_text_props(weight='bold' if i==0 else 'normal', color='#20313e')
        if j==0:
            cell.set_text_props(ha='left')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('PDAC_lab_handoff'))
    p.add_argument('--input-dir',type=Path,help='Override archived Script 11 result directory')
    p.add_argument('--out',type=Path,help='New output directory')
    a=p.parse_args()
    r=a.input_dir or a.root/'08_REVISION/results/panin_compositional_robustness_v1'
    out=a.out or a.root/'08_REVISION/figures/Figure4_v2'
    require(not out.exists() or not any(out.iterdir()),'Output directory is not empty; choose a new --out')
    names=['patient_contrasts.csv','cohort_summary.csv','threshold_sensitivity.csv','section_contrasts.csv','baseline_reproduction_check.csv']
    d,s,t,sec,ck=[pd.read_csv(r/n) for n in names]
    require(len(ck)==256 and ck['pass'].astype(str).str.lower().eq('true').all(),'Archived baseline reproduction failed')
    require(not d.duplicated(KEYS+['patient']).any(),'Duplicate patient contrast')
    require(np.isfinite(d[['normal','panin','delta']]).all().all(),'Nonfinite patient contrast')
    require(np.allclose(d.panin-d.normal,d.delta,atol=1e-10),'Delta arithmetic mismatch')
    require(set(d.patient)==set(IDS),'Unexpected primary patient identities')
    ncheck=verify(agg(d),s,KEYS)
    # Reproduce threshold summaries from already archived section-level contrasts.
    threshold_people=[]
    for k in [5,10,20]:
        sub=sec[(sec.n_normal_connected>=k)&(sec.n_panin_connected>=k)]
        q=sub.groupby(KEYS+['patient'],as_index=False)[['normal','panin','delta']].mean()
        q['min_connected_spots']=k
        threshold_people.append(q)
    th=pd.concat(threshold_people,ignore_index=True)
    parts=[]
    for k,g in th.groupby('min_connected_spots'):
        tmp=agg(g);tmp['min_connected_spots']=k;parts.append(tmp)
    ncheck2=verify(pd.concat(parts,ignore_index=True),t,KEYS+['min_connected_spots'])
    q=th[th.min_connected_spots==10].merge(d,on=KEYS+['patient'],how='outer',validate='one_to_one',indicator=True,suffixes=('_threshold','_patient'))
    require(q['_merge'].eq('both').all() and np.allclose(q.delta_threshold,q.delta_patient,atol=1e-10),'Primary threshold mismatch')
    panel_a=[]
    for m in METRICS:
        for target in TARGETS:
            z=d[(d.metric==m)&(d.target==target)]
            require(len(z)==8 and z.patient.nunique()==8 and set(z.patient)==set(IDS),f'Unexpected sample count: {m}, {target}')
            require(z.groupby('cohort').size().to_dict()=={c:4 for c in COHORTS},f'Unexpected cohort counts: {m}, {target}')
            panel_a.append(dict(metric=m,target=target,n=len(z),negative=int((z.delta<0).sum()),positive=int((z.delta>0).sum()),zero=int((z.delta==0).sum())))
    a_data=pd.DataFrame(panel_a)
    actual=a_data.negative.to_numpy().reshape(5,3)
    require(np.array_equal(actual,EXPECTED),f'Directional counts differ from verified archive:\n{actual}')
    plot=d[d.metric.isin(METRICS[2:])&d.target.isin(TARGETS)].copy()
    plot['display_id']=plot.patient.map(IDS)
    plot['plot_value']=plot.delta*np.where(plot.metric.str.endswith('_fraction'),100,1)
    plot['plot_unit']=np.where(plot.metric.str.endswith('_fraction'),'percentage points','log2 CLR difference')
    thresholds=t[t.metric.eq('non_epithelial_fraction')&t.target.isin(TARGETS)].copy()
    thresholds['median_delta_pp']=100*thresholds.median_delta
    all_counts=d[d.metric.isin(METRICS+['clr14_log2'])].groupby(['metric','target']).delta.agg(n='size',negative=lambda x:(x<0).sum(),positive=lambda x:(x>0).sum(),zero=lambda x:(x==0).sum()).reset_index()
    out.mkdir(parents=True,exist_ok=True)
    a_data.to_csv(out/'Figure4A_direction_counts.csv',index=False)
    plot.to_csv(out/'Figure4BCD_patient_contrasts.csv',index=False)
    thresholds.to_csv(out/'Figure4E_threshold_summary.csv',index=False)
    all_counts.to_csv(out/'Figure4_all_population_direction_counts.csv',index=False)
    d.assign(display_id=d.patient.map(IDS)).to_csv(out/'Figure4_all_patient_contrasts.csv',index=False)
    pd.DataFrame([dict(patient=k,display_id=v) for k,v in IDS.items()]).to_csv(out/'Figure4_individual_ID_key.csv',index=False)
    th.assign(display_id=th.patient.map(IDS)).to_csv(out/'Figure4_all_threshold_patient_contrasts.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','axes.labelcolor':'#263746','text.color':'#20313e','xtick.color':'#334554','ytick.color':'#334554'})
    fig=plt.figure(figsize=(12.5,9.3),facecolor='white')
    gs=fig.add_gridspec(3,3,left=.075,right=.97,top=.965,bottom=.12,hspace=.56,wspace=.42,height_ratios=[1.05,1.35,1.03])
    ax=fig.add_subplot(gs[0,:]);ax.axis('off');title(ax,'A','Direction of individual-level differences')
    vals=[[label]+[f'{v}/8' for v in row] for label,row in zip(METRIC_LABELS,actual)]
    table=ax.table(cellText=vals,colLabels=['Measurement']+[x+' lower' for x in TARGET_LABELS],cellLoc='center',colLoc='center',colWidths=[.40,.20,.20,.20],bbox=[0,0,1,.93]);table.auto_set_font_size(False);table.set_fontsize(10.5);style_table(table)
    for i,row in enumerate(actual,1):
        for j,v in enumerate(row,1):
            table[i,j].set_facecolor({5:'#f2f5f6',7:'#dcebe9',8:'#c7e0db'}[int(v)])
    def points(ax,m,letter,label,ylabel):
        title(ax,letter,label)
        ax.axhline(0,color='#7e8b94',ls='--',lw=.85,zorder=1)
        for i,target in enumerate(TARGETS):
            for j,co in enumerate(COHORTS):
                g=plot[(plot.metric==m)&(plot.target==target)&(plot.cohort==co)].sort_values('display_id')
                require(len(g)==4,'Unexpected plotted group size')
                center=i+(-.23 if j==0 else .23)
                xx=center+np.linspace(-.15,.15,4)
                vv=g.plot_value.to_numpy(); color=COLORS[co]
                ax.hlines(np.median(vv),center-.19,center+.19,color=color,lw=2.0,zorder=2)
                ax.scatter(xx,vv,s=92,color=color,edgecolors='white',linewidths=.55,zorder=3)
                for x,y,ident in zip(xx,vv,g.display_id):
                    ax.text(x,y,ident[-1],ha='center',va='center',fontsize=6.5,color='white',weight='bold',zorder=4)
        ax.set_xticks(range(3));ax.set_xticklabels(TARGET_LABELS,fontsize=8)
        ax.set_xlim(-.55,2.55);ax.set_ylabel(ylabel,fontsize=8.7);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);ax.tick_params(axis='x',length=0);ax.margins(y=.17)
    for i,(m,letter,label,ylabel) in enumerate([
        (METRICS[2],'B','Excluding ductal states','PanIN − duct (pp)'),
        (METRICS[3],'C','Excluding all epithelial states','PanIN − duct (pp)'),
        (METRICS[4],'D','Amalgamated CLR','PanIN − duct (log₂ CLR)')]):
        points(fig.add_subplot(gs[1,i]),m,letter,label,ylabel)
    ax=fig.add_subplot(gs[2,:]);ax.axis('off');title(ax,'E','Minimum region-size sensitivity: median nonepithelial differences (pp)')
    vals=[]
    for co in COHORTS:
        for target,label in zip(TARGETS,TARGET_LABELS):
            z=thresholds[(thresholds.cohort==co)&(thresholds.target==target)].set_index('min_connected_spots')
            require(set(z.index)=={5,10,20},'Missing threshold result')
            require([int(z.loc[k,'n']) for k in [5,10,20]]==([4,4,3] if co==COHORTS[0] else [4,4,4]),'Threshold sample counts changed')
            vals.append([COHORT_LABEL[co]+' — '+label]+[f'{z.loc[k,"median_delta_pp"]:+.2f} (n={int(z.loc[k,"n"])})' for k in [5,10,20]])
    table=ax.table(cellText=vals,colLabels=['Cohort / population','≥5 spots','≥10 spots','≥20 spots'],cellLoc='center',colWidths=[.40,.20,.20,.20],bbox=[0,0,1,.92]);table.auto_set_font_size(False);table.set_fontsize(9.5);style_table(table)
    handles=[Line2D([0],[0],marker='o',ls='',color=COLORS[co],label=COHORT_LABEL[co]+' (n=4)',markersize=7) for co in COHORTS]
    fig.legend(handles=handles,loc='lower left',bbox_to_anchor=(.07,.066),ncol=2,frameon=False,fontsize=9)
    fig.text(.075,.047,'Marker numbers identify individuals within each cohort (Bell B1–B4; Elhossiny E1–E4). Horizontal bars: cohort medians.',fontsize=8.6,color='#536674')
    fig.text(.075,.027,'All contrasts are PanIN minus paired normal duct. Direction counts are descriptive; estimates are not independently measured cell densities.',fontsize=8.6,color='#536674')
    for ext in ['png','svg']:
        fig.savefig(out/('Figure4_compositional_robustness_v2.'+ext),dpi=300,bbox_inches='tight',pad_inches=.14,facecolor='white')
    plt.close(fig)
    (out/'SUCCESS.json').write_text(json.dumps({'status':'PLOT_ONLY','baseline_checks':256,'cohort_summaries_verified':ncheck,'threshold_summaries_verified':ncheck2,'input_sha256':{n:sha(r/n) for n in names},'direction_counts':a_data.to_dict('records'),'id_key':IDS,'no_new_model_fitting_or_inference':True},indent=2)+'\n')
    print(a_data.to_string(index=False))
    print(f'Verified {ncheck} cohort summaries, {ncheck2} threshold summaries, 256 baseline checks.')
    print('SUCCESS:',out)
if __name__=='__main__':
    main()
