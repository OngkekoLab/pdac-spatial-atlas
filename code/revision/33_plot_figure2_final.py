#!/usr/bin/env python3
"""Revised Fig 2, from frozen corrected composition outputs. Python >=3.8.
Run from PancSpatial, or specify --root and --out. No model fitting or new tests.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path('PDAC_lab_handoff')); p.add_argument('--out',type=Path); a=p.parse_args()
out=a.out or a.root/'08_REVISION/figures/Figure2_v2'; assert not out.exists() or not any(out.iterdir()), 'Choose a new --out directory'; out.mkdir(parents=True,exist_ok=True)
base=a.root/'08_REVISION/results/biological_integration_reproduced_v1/composition_revision_v1'
u=pd.read_csv(base/'corrected_analysis_unit_composition.csv'); s=pd.read_csv(base/'corrected_section_composition.csv'); effects=pd.read_csv(base/'all_composition_sensitivity_effects.csv'); within=pd.read_csv(base/'within_cohort_composition_effects.csv')
states=['Healthy','Adjacent','CP','T2D','PanIN','IPMN','Primary_PDAC','Metastasis']; labels=['Healthy','Adjacent','CP','T2D','PanIN','IPMN','Primary PDAC','Metastasis']
cell=['Acinar','Ductal_Normal','Ductal_Metaplastic','Malignant_Epithelial','Endocrine','Endothelial','Fibroblast_PSC','CAF','Macrophage','Monocyte','Dendritic','T_cell','B_cell','Plasma']
cl=['Acinar','Normal ductal','Metaplastic ductal','Malignant epithelial','Endocrine','Endothelial','Fibroblast/PSC','CAF','Macrophage','Monocyte','Dendritic','T cell','B cell','Plasma']
assert len(u)==187 and len(s)==317 and not u.unit_id.duplicated().any() and set(u.state)==set(states)
assert np.allclose(u[cell].sum(axis=1),1,atol=1e-6) and np.allclose(u.Combined_fibroblast,u.CAF+u.Fibroblast_PSC)
assert u.groupby('state').size().reindex(states).tolist()==[17,6,3,3,12,21,100,25]
mean=u.groupby('state')[cell].mean().reindex(states)*100
mean.to_csv(out/'Figure2A_state_mean_percent.csv'); n=u.groupby('state').size().reindex(states)
selected=['Acinar','Combined_fibroblast','Macrophage','Malignant_Epithelial']; u[['unit_id','state','source_cohort','known_patient']+selected].to_csv(out/'Figure2B_unit_proportions.csv',index=False)
contrasts=['panin_vs_pdac_strict_naive','ipmn_vs_pdac_strict_naive']; types=['CAF','Combined_fibroblast','Macrophage']
# Use archived confirmed contrasts; cross-check by calculating differences from corrected units.
e=effects[(effects.scenario=='confirmed')&effects.contrast.isin(contrasts)&effects.cell_type.isin(types)].copy(); assert len(e)==6
for _,r in e.iterrows():
    precursor='PanIN' if r.contrast==contrasts[0] else 'IPMN'
    g1=u[u.state==precursor]; g2=u[(u.state=='Primary_PDAC')&(u.treatment_group=='naive')]
    assert len(g1)==r.n_group1 and len(g2)==r.n_group2
    assert np.isclose(100*(g2[r.cell_type].mean()-g1[r.cell_type].mean()),r.mean_delta_pp)
e.to_csv(out/'Figure2C_descriptive_contrasts.csv',index=False)
w=within[within.scenario=='confirmed'].copy();w.to_csv(out/'Figure2S_within_cohort_descriptive_effects.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','axes.titleweight':'bold','axes.labelcolor':'#263746','text.color':'#20313e','xtick.color':'#334554','ytick.color':'#334554'})
navy='#23465c'; blue='#376b8e'; teal='#397f78'; cmap=LinearSegmentedColormap.from_list('atlas',['#f5f7f8','#b8d2dd','#5f92ae','#234b69']); colors=['#5e91ad','#a5bcc5','#b48b61','#998eaa','#bc755f','#8d78ae','#397f78','#526b9a']
fig=plt.figure(figsize=(12.5,10.3),facecolor='white'); gs=fig.add_gridspec(3,2,height_ratios=[2.0,3.35,1.65],left=.12,right=.95,bottom=.12,top=.94,hspace=.65,wspace=.32)
def title(ax,letter,txt):
    ax.set_title(txt,loc='left',fontsize=11,pad=10); ax.text(-.095,1.06,letter,transform=ax.transAxes,fontsize=15,fontweight='bold',ha='right',va='bottom',color=navy)
ax=fig.add_subplot(gs[0,:]); title(ax,'A','Mean estimated composition by disease state')
im=ax.imshow(mean,aspect='auto',cmap=cmap,vmin=0,vmax=60); ax.set_xticks(range(len(cell)));ax.set_xticklabels(cl,rotation=38,ha='right',rotation_mode='anchor',fontsize=8.5);ax.set_yticks(range(8));ax.set_yticklabels([f'{l} ({v})' + ('*' if v==3 else '') for l,v in zip(labels,n)],fontsize=9);ax.tick_params(length=0)
for tick,count in zip(ax.get_yticklabels(),n):
    if count==3: tick.set_color('#747474'); tick.set_fontweight('bold')
for i in range(8):
 for j in range(14):
    v=mean.iloc[i,j];ax.text(j,i,f'{v:.1f}',ha='center',va='center',fontsize=7.6,color='white' if v>32 else navy)
for sp in ax.spines.values():sp.set_visible(False)
cb=fig.colorbar(im,ax=ax,fraction=.018,pad=.015);cb.set_label('Mean estimated proportion (%)',fontsize=8);cb.ax.tick_params(labelsize=8)
sub=gs[1,:].subgridspec(2,2,hspace=.70,wspace=.32); rng=np.random.default_rng(22)
for k,(c,lab) in enumerate(zip(selected,['Acinar','Combined fibroblasts (CAF + PSC)','Macrophage','Malignant epithelial reference'])):
    ax=fig.add_subplot(sub[k//2,k%2]); ax.set_title(lab,fontsize=10,pad=7)
    if k==0:ax.text(-.18,1.15,'B',transform=ax.transAxes,fontsize=15,fontweight='bold',ha='right',va='bottom',color=navy)
    vals=[u.loc[u.state==st,c].to_numpy()*100 for st in states]
    bp=ax.boxplot(vals,positions=np.arange(8),widths=.53,showfliers=False,patch_artist=True,medianprops={'color':navy,'linewidth':1.4},boxprops={'edgecolor':'#71818b','linewidth':.9},whiskerprops={'color':'#71818b','linewidth':.8},capprops={'color':'#71818b','linewidth':.8})
    for i,(patch,vs) in enumerate(zip(bp['boxes'],vals)):
        patch.set_facecolor(colors[i]);patch.set_alpha(.18);ax.scatter(i+rng.uniform(-.19,.19,len(vs)),vs,s=12,c=colors[i],alpha=.72,edgecolors='none',zorder=3)
    ax.set_xticks(range(8));ax.set_xticklabels(['Healthy','Adjacent','CP*','T2D*','PanIN','IPMN','PDAC','Metastasis'],rotation=30,ha='right',fontsize=8);ax.set_ylabel('Estimated proportion (%)',fontsize=8.5);ax.set_ylim(bottom=0);ax.set_axisbelow(True);ax.grid(axis='y',alpha=.16);ax.tick_params(axis='x',length=0)
ax=fig.add_subplot(gs[2,:]);title(ax,'C','Descriptive precursor–treatment-naïve PDAC contrasts')
y=np.arange(len(types));
for j,(ct,col,lab) in enumerate(zip(contrasts,[blue,teal],['PanIN (n=12) vs PDAC (n=15)','IPMN (n=21) vs PDAC (n=15)'])):
    v=e[e.contrast==ct].set_index('cell_type').loc[types].mean_delta_pp.values; yy=y+(-.18 if j==0 else .18);ax.barh(yy,v,height=.30,color=col,label=lab)
    for x,t in zip(v,yy):ax.text(x+.23,t,f'+{x:.1f}',va='center',fontsize=8,color=navy)
ax.set_yticks(y);ax.set_yticklabels(['CAF','Combined fibroblasts','Macrophage']);ax.invert_yaxis();ax.set_xlabel('Mean difference (PDAC minus precursor, percentage points)');ax.set_xlim(0,20.5);ax.set_axisbelow(True);ax.grid(axis='x',alpha=.17);ax.legend(loc='lower right',frameon=False,fontsize=8);ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
fig.text(.12,.024,'* CP and T2D: only three analysis units each. All comparisons are descriptive.\nPanel B includes all primary PDAC treatment statuses; panel C includes explicitly treatment-naïve PDAC only.',fontsize=8,color='#536674')
for ext in ['png','svg']:fig.savefig(out/f'Figure2_cell_composition_revised.{ext}',dpi=300,bbox_inches='tight',pad_inches=.12)
plt.close(fig)
# Supplemental source-cohort/state heatmap, showing actual percentages rather than standardized z scores.
cg=u.groupby(['state','source_cohort'])[cell].mean()*100; cn=u.groupby(['state','source_cohort']).size(); idx=sorted(cg.index,key=lambda x:(states.index(x[0]),x[1]));cg=cg.loc[idx];cn=cn.loc[idx];cs=cg.copy();cs.insert(0,'n_units',cn);cs.to_csv(out/'Figure2S_cohort_state_mean_percent.csv')
fig,ax=plt.subplots(figsize=(12,7.8));fig.subplots_adjust(left=.28,right=.94,bottom=.18,top=.93);im=ax.imshow(cg,aspect='auto',cmap=cmap,vmin=0,vmax=60);ax.set_xticks(range(14));ax.set_xticklabels(cl,rotation=40,ha='right',rotation_mode='anchor',fontsize=8.5);ax.set_yticks(range(len(idx)));ax.set_yticklabels([f'{c} | {labels[states.index(st)]} (n={cn.loc[(st,c)]})' for st,c in idx],fontsize=8);ax.tick_params(length=0);ax.set_title('Cohort-specific mean estimated composition',loc='left',fontsize=12)
for i in range(1,len(idx)):
    if idx[i][0]!=idx[i-1][0]:ax.axhline(i-.5,color='white',lw=1.8)
for sp in ax.spines.values():sp.set_visible(False)
cb=fig.colorbar(im,ax=ax,fraction=.025,pad=.025);cb.set_label('Mean estimated proportion (%)');fig.text(.28,.045,'Each row summarizes corrected patient- or sample-level analysis units; cohort definitions follow the revised analysis.',fontsize=8,color='#536674')
for ext in ['png','svg']:fig.savefig(out/f'Figure2S_cohort_composition.{ext}',dpi=300,bbox_inches='tight',pad_inches=.12)
plt.close(fig);print('Units by state:',n.to_dict());print(e[['contrast','cell_type','mean_delta_pp']].to_string(index=False));print('SUCCESS:',out)
