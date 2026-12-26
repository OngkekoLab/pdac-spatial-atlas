#!/usr/bin/env python3
"""Reproduce revised atlas overview from the corrected composition tables.
Run from PancSpatial or pass --root /path/to/PDAC_lab_handoff.
Requires pandas, numpy, matplotlib. No model fitting.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.patches import FancyBboxPatch

p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,default=Path('PDAC_lab_handoff'))
p.add_argument('--out',type=Path,default=None)
a=p.parse_args()
root=a.root
out=a.out or root/'08_REVISION/figures/Figure1'
out.mkdir(parents=True,exist_ok=True)
base=root/'08_REVISION/results/biological_integration_reproduced_v1'
s=pd.read_csv(base/'composition_revision_v1/corrected_section_composition.csv')
u=pd.read_csv(base/'composition_revision_v1/corrected_analysis_unit_composition.csv')
r=pd.read_csv(root/'08_REVISION/results/panin_compositional_robustness_v1/region_coverage.csv')
assert not s.duplicated(['dataset_id','sample_id']).any()
assert not u.duplicated('unit_id').any()
assert set(s.unit_id)==set(u.unit_id)
assert s.groupby('unit_id').size().sort_index().equals(u.set_index('unit_id').n_sections.sort_index())
order=['Healthy','Adjacent','CP','T2D','PanIN','IPMN','Primary_PDAC','Metastasis']
labels=['Healthy','Adjacent','CP','T2D','PanIN','IPMN','Primary\nPDAC','Metastasis']
longlabels=['Healthy normal','Adjacent normal','Chronic pancreatitis','Type 2 diabetes','PanIN','IPMN','Primary PDAC','Metastasis']
cohorts=['Elhossiny','GSE264331','GSE272362','GSE294669','GSE327056','GSE254829','GSE229877','GSE233293','syn61831984','GSE274103','GSE274557','GSE278687','GSE282302']
assert set(s.state)==set(order) and set(u.state)==set(order)
assert set(s.dataset_id)==set(cohorts)
mat=pd.crosstab(s.dataset_id,s.state).reindex(index=cohorts,columns=order,fill_value=0)
counts=pd.DataFrame({'sections':s.groupby('state').size(),'analysis_units':u.groupby('state').size(),'units_with_patient_id':u.groupby('state').known_patient.sum()}).reindex(order)
assert mat.values.sum()==counts.sections.sum()==len(s)
assert counts.analysis_units.sum()==len(u)
matched=r.loc[r.eligible_10.astype(str).str.lower().isin(['true','1'])].groupby('cohort').patient.nunique()
assert len(matched)==2
nb=int(matched.loc['Bell test']); ne=int(matched.loc['Elhossiny discovery'])
mat.to_csv(out/'Figure1B_cohort_state_counts.csv')
counts.to_csv(out/'Figure1C_state_counts.csv')
matched.to_csv(out/'Figure1D_paired_individual_counts.csv',header=['individuals'])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','axes.titleweight':'bold','axes.labelcolor':'#263746','text.color':'#20313e','xtick.color':'#334554','ytick.color':'#334554'})
navy='#23465c'; blue='#376b8e'; teal='#397f78'; faint='#eaf1f4'; line='#a8bac4'
fig=plt.figure(figsize=(12.5,9.1),facecolor='white')
gs=fig.add_gridspec(3,2,height_ratios=[1.15,3.05,1.65],width_ratios=[1.15,1],left=.085,right=.965,bottom=.065,top=.95,hspace=.52,wspace=.36)
axA=fig.add_subplot(gs[0,:]); axB=fig.add_subplot(gs[1,0]); axC=fig.add_subplot(gs[1,1]); axD=fig.add_subplot(gs[2,:])
def title(ax,letter,txt):
    ax.set_title(txt,loc='left',fontsize=11,pad=11)
    ax.text(-.055 if ax in (axA,axD) else -.10,1.065,letter,transform=ax.transAxes,fontsize=15,fontweight='bold',va='bottom',ha='right',color=navy)
def box(ax,x,y,w,h,head,detail,face=faint,edge=line):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.008,rounding_size=0.022',facecolor=face,edgecolor=edge,linewidth=.9,transform=ax.transAxes))
    ax.text(x+w/2,y+h*.67,head,transform=ax.transAxes,ha='center',va='center',fontweight='bold',fontsize=10,color=navy)
    ax.text(x+w/2,y+h*.30,detail,transform=ax.transAxes,ha='center',va='center',fontsize=8.5,linespacing=1.3)
def arrow(ax,x1,x2,y):
    ax.annotate('',xy=(x2,y),xytext=(x1,y),xycoords='axes fraction',arrowprops=dict(arrowstyle='-|>',color=navy,lw=1.1,shrinkA=0,shrinkB=0))
axA.axis('off');title(axA,'A','Cross-sectional spatial transcriptomic atlas and harmonized workflow')
box(axA,.005,.16,.22,.68,'Public spatial datasets',f'{s.dataset_id.nunique()} datasets · {len(s)} sections\nEight tissue / disease categories')
box(axA,.267,.16,.21,.68,'Preprocessing and QC','Raw counts and coordinates\nHarmonized sample metadata')
box(axA,.52,.16,.21,.68,'Cell2location','Shared PDAC reference\n14 populations · posterior means')
box(axA,.773,.16,.22,.68,'Integrated atlas',f'{len(u)} analysis units\nSection-to-unit aggregation')
for x,y in [(.232,.26),(.484,.513),(.737,.766)]:arrow(axA,x,y,.5)
axA.text(.5,.01,'Arrows indicate analytical workflow, not biological progression.',ha='center',va='top',transform=axA.transAxes,fontsize=8,color='#536674')
# B: square-ish cell matrix, annotated nonzero entries; no colorbar required because exact counts shown.
title(axB,'B','Sections by dataset and disease state')
masked=np.ma.masked_equal(mat.values,0)
cmap=LinearSegmentedColormap.from_list('atlas',['#e5edf1','#8db2c6','#234b69']);cmap.set_bad('#f5f6f7')
axB.imshow(masked,aspect='auto',cmap=cmap,norm=PowerNorm(gamma=.5,vmin=0,vmax=mat.values.max()))
axB.set_xticks(range(len(order)));axB.set_xticklabels(labels,rotation=40,ha='right',rotation_mode='anchor',fontsize=8)
axB.set_yticks(range(len(cohorts)));axB.set_yticklabels(cohorts,fontsize=8.5)
axB.set_xticks(np.arange(-.5,len(order),1),minor=True);axB.set_yticks(np.arange(-.5,len(cohorts),1),minor=True)
axB.grid(which='minor',color='white',linewidth=.8);axB.tick_params(which='both',length=0)
for i in range(len(cohorts)):
 for j in range(len(order)):
    v=int(mat.iloc[i,j]);
    if v:axB.text(j,i,str(v),ha='center',va='center',fontsize=8.4,fontweight='bold',color='white' if v>=38 else navy)
for sp in axB.spines.values():sp.set_visible(False)
# C: two directly comparable columns of counts without implying that units are unique patients.
title(axC,'C','Atlas representation and analysis units')
y=np.arange(len(order)); h=.33
axC.barh(y-h/2,counts.sections,height=h,color=blue,label='Sections')
axC.barh(y+h/2,counts.analysis_units,height=h,color=teal,label='Analysis units')
for i,(n,m) in enumerate(zip(counts.sections,counts.analysis_units)):
    axC.text(n+2,i-h/2,str(n),va='center',fontsize=8,color=navy)
    axC.text(m+2,i+h/2,str(m),va='center',fontsize=8,color='#28665f')
axC.set_yticks(y);axC.set_yticklabels(longlabels,fontsize=8.5);axC.invert_yaxis();axC.set_xlim(0,max(counts.sections)*1.13);axC.set_xlabel('Number');axC.set_axisbelow(True);axC.grid(axis='x',alpha=.2);axC.spines['left'].set_visible(False);axC.tick_params(axis='y',length=0)
axC.legend(loc='upper right',frameon=False,fontsize=8.5)
# D: explicitly distinguish separate lesion-region analysis and atlas summaries.
axD.axis('off');title(axD,'D','Complementary analytical frameworks')
box(axD,.01,.33,.46,.57,'Atlas-wide disease-state composition',f'{len(s)} sections → {len(u)} patient- or sample-level units\nDescriptive comparisons across disease states')
box(axD,.53,.33,.46,.57,'Within-individual PanIN analysis',f'Bell: {nb} patients   |   Elhossiny: {ne} donors\nPaired PanIN-associated and normal duct regions',face='#eaf4f1',edge='#a7c6bf')
axD.text(.24,.20,'Cohort structure and treatment status considered',ha='center',va='center',transform=axD.transAxes,fontsize=8.5,color='#536674')
axD.text(.76,.20,'Abundance, compositional sensitivity and expression scores',ha='center',va='center',transform=axD.transAxes,fontsize=8.5,color='#536674')
axD.text(.5,.035,'Lesion-region comparisons are exploratory; annotation methods differ across the two cohorts.',ha='center',va='center',transform=axD.transAxes,fontsize=8.2,color='#536674')
fig.savefig(out/'Figure1_atlas_overview_revised.png',dpi=300,bbox_inches='tight',pad_inches=.15)
fig.savefig(out/'Figure1_atlas_overview_revised.svg',bbox_inches='tight',pad_inches=.15)
plt.close(fig)
print(counts.to_string());print('Paired individuals:',matched.to_dict());print('SUCCESS:',out)
