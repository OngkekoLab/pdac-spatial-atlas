#!/usr/bin/env python3
"""Figure 3 and expanded supplementary plots from archived paired PanIN contrasts.
Python >=3.8; run from PancSpatial or set --root/--out. No model fitting or new tests.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--root', type=Path, default=Path('PDAC_lab_handoff'))
p.add_argument('--out', type=Path)
a = p.parse_args()
r = a.root / '08_REVISION/results'
b = r / 'biological_integration_reproduced_v1/biological_integration_v1'
out = a.out or a.root / '08_REVISION/figures/Figure3_v2'
assert not out.exists() or not any(out.iterdir()), 'Choose a new --out directory'
out.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(b / 'cross_cohort_patient_contrasts.csv')
s = pd.read_csv(b / 'cross_cohort_summary.csv')
coverage = pd.read_csv(r / 'panin_compositional_robustness_v1/region_coverage.csv')
cohorts = ['Bell test', 'Elhossiny discovery']
labels = ['Bell', 'Elhossiny']
colors = ['#376b8e', '#397f78']
navy = '#23465c'
IDS = {'Bell_P01':'B1','Bell_P02':'B2','Bell_P03':'B3','Bell_P04':'B4','Donor_3':'E1','Donor_4':'E2','Donor_9':'E3','Donor_19':'E4'}
assert set(d.patient)==set(IDS), 'Unexpected individual IDs'
key=pd.read_csv(r/'panin_compositional_robustness_v1/patient_contrasts.csv')
assert set(key.patient)==set(IDS), 'Figure 4 patient mismatch'
pd.DataFrame(list(IDS.items()),columns=['patient','display_id']).to_csv(out/'Figure3_individual_ID_key.csv',index=False)
assert len(d) == 256 and not d.duplicated(['cohort','patient','scale','cell_type']).any()
assert set(d.cohort) == set(cohorts) and set(d.scale) == {'raw','relative'}
assert d.groupby(['cohort','scale','cell_type']).size().eq(4).all()
assert np.isfinite(d[['composition_delta','exposure_log2']]).all().all()
# Verify archived cohort summaries rather than silently substituting values.
long = d.melt(id_vars=['cohort','patient','scale','cell_type'], value_vars=['composition_delta','exposure_log2'], var_name='metric', value_name='value')
calc = long.groupby(['cohort','scale','cell_type','metric']).value.agg(n='size', median='median', negative=lambda x:(x<0).sum(), positive=lambda x:(x>0).sum()).reset_index()
check = calc.merge(s,on=['cohort','scale','cell_type','metric'],suffixes=('_calc','_archive'),validate='one_to_one')
assert len(check)==len(calc)==len(s)
for c in ['n','median','negative','positive']:
    assert np.allclose(check[c+'_calc'],check[c+'_archive'],rtol=1e-9,atol=1e-10), c
eligible = coverage[coverage.eligible_10.astype(str).str.lower().eq('true')].copy()
assert len(eligible)==8 and eligible.groupby('cohort').patient.nunique().reindex(cohorts).tolist()==[4,4]
assert set(zip(eligible.cohort,eligible.patient))==set(zip(d.cohort,d.patient))
assert (eligible[['n_normal_connected','n_panin_connected']]>=10).all().all()
coverage.to_csv(out/'Figure3A_region_coverage.csv',index=False)
# Plot units are explicit. Relative composition is a difference in percentage points.
long['display_id']=long.patient.map(IDS)
long['plot_value']=long.value
mask=(long.scale=='relative') & (long.metric=='composition_delta')
long.loc[mask,'plot_value']*=100
long['plot_unit']=np.where(long.metric=='exposure_log2','log2(PanIN / duct)',np.where(long.scale=='relative','percentage points','estimated abundance per spot'))
main=long[long.cell_type=='Combined_fibroblast'].copy()
main.to_csv(out/'Figure3_main_patient_contrasts.csv',index=False)
selected=['Combined_fibroblast','CAF','Fibroblast_PSC','Combined_myeloid','Macrophage']
long[long.cell_type.isin(selected)].to_csv(out/'Figure3S_patient_contrasts.csv',index=False)
# Include all 16 targets in source data, not just the selected illustration.
long.to_csv(out/'Figure3_all_patient_contrasts.csv',index=False)
summary=long.groupby(['cohort','scale','cell_type','metric','plot_unit']).plot_value.agg(n='size',median='median',negative=lambda x:(x<0).sum(),positive=lambda x:(x>0).sum()).reset_index()
summary.to_csv(out/'Figure3_cohort_summary.csv',index=False)

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','axes.titleweight':'bold','axes.labelcolor':'#263746','text.color':'#20313e','xtick.color':'#334554','ytick.color':'#334554'})
def save(fig, name):
    for ext in ['png','svg']:
        fig.savefig(out/(name+'.'+ext),dpi=300,bbox_inches='tight',pad_inches=.12,facecolor='white')
    plt.close(fig)

def panel_title(ax, letter, title):
    ax.set_title(title,loc='left',fontsize=11,pad=10)
    ax.text(-.12,1.04,letter,transform=ax.transAxes,fontsize=15,fontweight='bold',color=navy,ha='right',va='bottom')

def point_panel(ax, scale, metric, cell, letter, title, ylabel):
    panel_title(ax,letter,title)
    ax.axhline(0,color='#7e8b94',lw=.9,ls='--',zorder=1)
    for i,(cohort,col) in enumerate(zip(cohorts,colors)):
        sub=long[(long.cohort==cohort)&(long.scale==scale)&(long.metric==metric)&(long.cell_type==cell)].sort_values('display_id')
        v=sub.plot_value.to_numpy(); x=i+np.array([-.24,-.08,.08,.24])
        ax.scatter(x,v,s=43,color=col,edgecolors='white',linewidths=.65,zorder=4)
        ax.hlines(np.median(v),i-.30,i+.30,color=col,lw=2.6,zorder=3)
        for xx,yy,lab in zip(x,v,sub.display_id):
            ax.annotate(lab,(xx,yy),xytext=(0,6),textcoords='offset points',ha='center',va='bottom',fontsize=8,color=col,zorder=5,bbox=dict(facecolor='white',edgecolor='none',pad=.3,alpha=.9))
    ax.set_xticks([0,1]); ax.set_xticklabels(['Bell (n=4)','Elhossiny (n=4)'])
    ax.set_xlim(-.52,1.52); ax.set_ylabel(ylabel,fontsize=9)
    ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True);ax.tick_params(axis='x',length=0)
    ax.margins(y=.26)

fig=plt.figure(figsize=(11.5,9.2),facecolor='white')
gs=fig.add_gridspec(3,2,height_ratios=[1.15,1,1],left=.115,right=.96,top=.96,bottom=.095,hspace=.60,wspace=.38)
ax=fig.add_subplot(gs[0,:]);ax.set_axis_off();ax.set_xlim(0,1);ax.set_ylim(0,1)
ax.text(-.05,1.01,'A',fontsize=15,fontweight='bold',color=navy,ha='right',va='bottom')
ax.text(0,1.01,'Paired regional analysis in two cohorts',fontsize=11,fontweight='bold',va='bottom')
def box(x,y,w,h,header,body,color):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.012,rounding_size=.015',facecolor='#f5f8fa',edgecolor=color,linewidth=1.15))
    ax.text(x+.02,y+h-.065,header,fontsize=10,weight='bold',color=color,va='top')
    ax.text(x+.02,y+h-.16,body,fontsize=8.4,va='top',linespacing=1.4)
box(.025,.51,.375,.36,'Bell | 4 patients','Cancer-associated PanIN\nPathology-labeled PanIN and normal ducts',colors[0])
box(.025,.06,.375,.36,'Elhossiny | 4 donors','PanIN in non-cancer donors\nExpression-derived PanIN and duct domains',colors[1])
box(.49,.24,.49,.48,'Within-individual comparison','Source spots: mean estimated abundance or proportion\nNeighbor spots: mean estimated exposure\n≥10 connected source spots in each region',navy)
for y in [.69,.24]:
    ax.annotate('',xy=(.48,.48),xytext=(.42,y),arrowprops={'arrowstyle':'->','color':'#82929b','lw':1.15})
point_panel(fig.add_subplot(gs[1,0]),'raw','composition_delta','Combined_fibroblast','B','Estimated abundance','PanIN − duct\n(estimated abundance per spot)')
point_panel(fig.add_subplot(gs[1,1]),'relative','composition_delta','Combined_fibroblast','C','Relative representation','PanIN − duct\n(percentage points)')
point_panel(fig.add_subplot(gs[2,0]),'raw','exposure_log2','Combined_fibroblast','D','Neighborhood exposure (abundance)','log₂(PanIN / duct)')
point_panel(fig.add_subplot(gs[2,1]),'relative','exposure_log2','Combined_fibroblast','E','Neighborhood exposure (proportion)','log₂(PanIN / duct)')
fig.text(.115,.035,'Combined fibroblasts = CAF + fibroblast/PSC. Labels identify the same individuals as Figure 4; bars: cohort medians.\nSee Figure 4A for myeloid and endothelial direction counts. Neighborhood exposure includes source-region interiors.',fontsize=8,color='#536674',linespacing=1.4)
save(fig,'Figure3_paired_PanIN_fibroblasts')

# Supplement: retain the contextual comparison with myeloid populations and fibroblast components.
fig,axs=plt.subplots(2,2,figsize=(12.2,8.0));fig.subplots_adjust(left=.10,right=.98,bottom=.15,top=.88,hspace=.55,wspace=.32)
metrics=[('raw','composition_delta','Estimated abundance','PanIN − duct\n(estimated abundance per spot)'),('relative','composition_delta','Relative representation','PanIN − duct\n(percentage points)'),('raw','exposure_log2','Neighborhood exposure (abundance)','log₂(PanIN / duct)'),('relative','exposure_log2','Neighborhood exposure (proportion)','log₂(PanIN / duct)')]
cell_labels=['Combined\nfibroblasts','CAF','Fibroblast/\nPSC','Combined\nmyeloid','Macrophage']
for ax,(scale,metric,title,ylabel),letter in zip(axs.flat,metrics,'ABCD'):
    panel_title(ax,letter,title);ax.axhline(0,color='#7e8b94',lw=.9,ls='--')
    for i,cell in enumerate(selected):
        for j,(cohort,col) in enumerate(zip(cohorts,colors)):
            sub=long[(long.cohort==cohort)&(long.scale==scale)&(long.metric==metric)&(long.cell_type==cell)].sort_values('patient')
            v=sub.plot_value.to_numpy(); center=i+(-.18 if j==0 else .18)
            ax.scatter(center+np.array([-.075,-.025,.025,.075]),v,s=25,color=col,edgecolors='white',linewidths=.4,zorder=4)
            ax.hlines(np.median(v),center-.13,center+.13,color=col,lw=2.0,zorder=3)
    ax.set_xticks(range(len(selected)));ax.set_xticklabels(cell_labels,fontsize=8);ax.set_ylabel(ylabel,fontsize=8.4);ax.set_xlim(-.52,4.52);ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True);ax.tick_params(axis='x',length=0);ax.margins(y=.13)
fig.legend(handles=[Line2D([0],[0],marker='o',ls='none',color=c,label=l+' (n=4)') for c,l in zip(colors,labels)],loc='upper center',bbox_to_anchor=(.5,.97),ncol=2,frameon=False)
fig.text(.10,.035,'Each point is an individual paired contrast; horizontal bars indicate cohort medians. Combined myeloid = macrophage + monocyte.\nExploratory comparisons; no pooled inference. Estimated abundance is not absolute cell density.',fontsize=8,color='#536674',linespacing=1.4)
save(fig,'Figure3S_stromal_myeloid_contrasts')
print('Verified all',len(check),'archived cohort summary rows; eligible individuals:',eligible.groupby('cohort').patient.nunique().to_dict())
print(summary[summary.cell_type=='Combined_fibroblast'].to_string(index=False))
print('SUCCESS:',out)
