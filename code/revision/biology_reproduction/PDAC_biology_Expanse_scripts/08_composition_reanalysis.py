#!/usr/bin/env python3
"""Composition revision. Run with --inputs directory containing the frozen CSVs and prior outputs."""
import argparse, itertools, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
def false_discovery_control(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    n = len(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    result = np.empty_like(p)
    result[order] = np.clip(q, 0, 1)
    return result

p=argparse.ArgumentParser(); p.add_argument('--inputs',type=Path,default=Path('/mnt/data')); p.add_argument('--out',type=Path,default=Path('/mnt/data/composition_revision_v1')); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
s=pd.read_csv(a.inputs/'atlas_sample_celltype_master.csv'); h=pd.read_csv(a.inputs/'atlas_sample_harmonization.csv'); old=pd.read_csv(a.inputs/'all_comparisons_descriptive_effects.csv'); patch=pd.read_csv(a.inputs/'bell_confirmed_patient_id_patch.csv')
k=['dataset_id','sample_id']; types=sorted(s.cell_type.unique()); assert len(types)==14 and len(s)==317*14 and not s.duplicated(k+['cell_type']).any() and h[k].drop_duplicates().shape[0]==len(h)
assert np.isfinite(s[['mean_proportion','mean_abundance']]).all().all() and (s[['mean_proportion','mean_abundance']]>=0).all().all(); assert np.allclose(s.groupby(k).mean_proportion.sum(),1,atol=1e-8)
m=s[k+['patient_id','condition']].drop_duplicates().merge(h[k+['canonical_atlas_group','normal_subtype','treatment_status','preservation_method','include_in_primary_atlas','sensitivity_analysis_flag']],on=k,validate='one_to_one'); assert len(m)==317 and m.include_in_primary_atlas.all()
wide=s.pivot(index=k,columns='cell_type',values='mean_proportion').reset_index().merge(m,on=k,validate='one_to_one'); wide['Combined_fibroblast']=wide.CAF+wide.Fibroblast_PSC; wide['Myeloid_combined']=wide.Macrophage+wide.Monocyte
alltypes=types+['Combined_fibroblast','Myeloid_combined']; missing={'','nan','none','na','unknown','not reported'}
def known(x): return pd.notna(x) and str(x).strip().lower() not in missing

def prepare(mode):
    w=wide.copy(); w['original_patient_id']=w.patient_id; w['patient_id_status']=np.where(w.patient_id.map(known),'recorded','unresolved'); w['source_cohort']=w.dataset_id
    if mode!='original':
        w.patient_id=w.patient_id.map(lambda x:str(x).strip() if known(x) else np.nan)
        w.loc[w.dataset_id.eq('GSE254829'),'source_cohort']='Bell_test'; ext=w.dataset_id.eq('GSE254829') & w.sample_id.isin([f'GSM{i}' for i in range(8058249,8058256)])
        w.loc[ext,'source_cohort']='Lyman_extended'; w.loc[w.dataset_id.eq('GSE294669'),'source_cohort']='Lyman_extended'
        for row in patch.itertuples():
            ix=w.dataset_id.eq(row.dataset_id)&w.sample_id.eq(row.sample_id); assert ix.sum()==1; w.loc[ix,'patient_id']=row.new_patient_id; w.loc[ix,'patient_id_status']='author_confirmed'
        ix=w.sample_id.eq('GSM8915498') & w.dataset_id.eq('GSE294669'); w.loc[ix,'patient_id']='patient_5'; w.loc[ix,'patient_id_status']='source_label_correction'
        if mode in ('candidate_linkage','candidate_no_panin01'):
            for sid,num in zip(range(8058249,8058256),[4,5,4,2,2,4,3]):
                ix=w.dataset_id.eq('GSE254829') & w.sample_id.eq(f'GSM{sid}'); w.loc[ix,'patient_id']=f'patient_{num}'; w.loc[ix,'patient_id_status']='candidate_unconfirmed'
        if mode in ('no_panin01','candidate_no_panin01'): w=w[~w.sample_id.eq('GSM8915490')].copy()
        if mode=='omit_lyman': w=w[~w.source_cohort.eq('Lyman_extended')].copy()
    w['known_patient']=w.patient_id.map(known); w['patient_key']=np.where(w.known_patient,w.source_cohort+'::PATIENT::'+w.patient_id.fillna('').astype(str),w.dataset_id+'::SAMPLE::'+w.sample_id)
    w['state']=w.canonical_atlas_group; w.loc[w.state.eq('Normal')&w.normal_subtype.eq('Healthy'),'state']='Healthy'; w.loc[w.state.eq('Normal')&w.normal_subtype.eq('Adjacent'),'state']='Adjacent'
    # Keep treatment distinct to avoid classifying mixed-status sections as naive. Original dataset has no mixed within-patient disease states.
    w['treatment']=w.treatment_status.fillna('Not reported').str.strip().str.lower(); w['treatment_group']=np.select([w.treatment.isin(['treatment-naive','treatment naive','treatment_naive']),w.treatment.eq('not reported')],['naive','unknown'],default='other')
    w['unit_id']=w.patient_key+'::'+w.state
    cols=['unit_id','patient_key','source_cohort','state']; u=w.groupby(cols,as_index=False).agg(**{c:(c,'mean') for c in alltypes},n_sections=('sample_id','size'),known_patient=('known_patient','all'),patient_status=('patient_id_status',lambda z:';'.join(sorted(set(z)))),treatment_group=('treatment_group',lambda z:';'.join(sorted(set(z)))),accessions=('dataset_id',lambda z:';'.join(sorted(set(z)))),samples=('sample_id',lambda z:';'.join(sorted(z))))
    assert np.allclose(u[types].sum(axis=1),1); assert not u.unit_id.duplicated().any()
    return w,u

contrasts={'healthy_vs_cp':('Healthy','CP'),'panin_vs_ipmn':('PanIN','IPMN'),'panin_vs_pdac_strict_naive':('PanIN','PDAC_naive'),'ipmn_vs_pdac_strict_naive':('IPMN','PDAC_naive'),'panin_vs_pdac_broad':('PanIN','PDAC_broad'),'ipmn_vs_pdac_broad':('IPMN','PDAC_broad')}
primary=list(contrasts)[:4]
def select(u,state):
    if state=='PDAC_naive': return u[u.state.eq('Primary_PDAC')&u.treatment_group.eq('naive')]
    if state=='PDAC_broad': return u[u.state.eq('Primary_PDAC')&u.treatment_group.isin(['naive','unknown'])]
    return u[u.state.eq(state)]

def effect(x,y,c): return 100*(y[c].mean()-x[c].mean())
rows=[]; within=[]; inventories=[]
for mode in ['original','confirmed','no_panin01','candidate_linkage','candidate_no_panin01','omit_lyman']:
    w,u=prepare(mode)
    if mode=='confirmed':
        w.to_csv(a.out/'corrected_section_composition.csv',index=False); u.to_csv(a.out/'corrected_analysis_unit_composition.csv',index=False)
    for comp,(g1,g2) in contrasts.items():
        x,y=select(u,g1),select(u,g2); shared=sorted(set(x.source_cohort)&set(y.source_cohort));
        for c in alltypes:
            rows.append(dict(scenario=mode,contrast=comp,cell_type=c,n_group1=len(x),n_group2=len(y),known_group1=int(x.known_patient.sum()),known_group2=int(y.known_patient.sum()),n_shared_source_cohorts=len(shared),shared_source_cohorts=';'.join(shared),mean_group1_pct=100*x[c].mean(),mean_group2_pct=100*y[c].mean(),mean_delta_pp=effect(x,y,c),median_delta_pp=100*(y[c].median()-x[c].median()),cohort_equal_weight_delta_pp=100*(y.groupby('source_cohort')[c].mean().mean()-x.groupby('source_cohort')[c].mean().mean()),primary_p_value=np.nan,primary_q_value=np.nan,inference_note='Descriptive only: no adequately replicated, verified within-source-cohort comparison for this contrast' if mode!='original' else 'Original reconstruction, descriptive'))
            for co in shared:
                xx=x[x.source_cohort.eq(co)]; yy=y[y.source_cohort.eq(co)]; common=set(xx.patient_key)&set(yy.patient_key); pair=yy.set_index('patient_key').loc[sorted(common),c]-xx.set_index('patient_key').loc[sorted(common),c] if common else pd.Series(dtype=float)
                within.append(dict(scenario=mode,contrast=comp,source_cohort=co,cell_type=c,n_group1=len(xx),n_group2=len(yy),known_group1=int(xx.known_patient.sum()),known_group2=int(yy.known_patient.sum()),mean_delta_pp=effect(xx,yy,c),n_matched=len(common),paired_mean_delta_pp=100*pair.mean(),note='Descriptive; candidate links not confirmed' if mode.startswith('candidate') else 'Descriptive; small groups or unresolved identity/diagnosis'))
        for label,z in [(g1,x),(g2,y)]:
            for co,t in z.groupby('source_cohort'): inventories.append(dict(scenario=mode,contrast=comp,group=label,source_cohort=co,n_units=len(t),n_recorded_or_confirmed=int(t.known_patient.sum()),n_candidate_units=int(t.patient_status.str.contains('candidate').sum()),n_sections=int(t.n_sections.sum()),n_unresolved=int((~t.known_patient).sum())))
r=pd.DataFrame(rows); wi=pd.DataFrame(within); inv=pd.DataFrame(inventories); r.to_csv(a.out/'all_composition_sensitivity_effects.csv',index=False); wi.to_csv(a.out/'within_cohort_composition_effects.csv',index=False); inv.to_csv(a.out/'comparison_inventory.csv',index=False)
base=r[(r.scenario=='confirmed')&r.contrast.isin(primary)&r.cell_type.isin(types)].copy(); assert len(base)==56
orig=r[(r.scenario=='original')&r.cell_type.isin(types)].merge(old,left_on=['contrast','cell_type'],right_on=['comparison_id','cell_type'],validate='one_to_one'); orig['abs_delta_error_pp']=(orig.mean_delta_pp-100*orig.mean_difference_group2_minus_group1).abs(); orig['counts_match']=(orig.n_group1_x==orig.n_group1_y)&(orig.n_group2_x==orig.n_group2_y); assert orig.counts_match.all() and orig.abs_delta_error_pp.max()<1e-9; orig[['contrast','cell_type','counts_match','abs_delta_error_pp']].to_csv(a.out/'original_reproduction_check.csv',index=False)
base.to_csv(a.out/'primary_56_composition_effects.csv',index=False)
# Secondary, independently identified patients in Elhossiny: exact label permutation, exploratory family of 14, percentile bootstrap CI conditional on cohort.
w,u=prepare('confirmed'); rng=np.random.default_rng(20261217); sec=[]
x=select(u,'Healthy').query("source_cohort=='Elhossiny'"); y=select(u,'PDAC_naive').query("source_cohort=='Elhossiny'"); assert x.known_patient.all() and y.known_patient.all() and not set(x.patient_key)&set(y.patient_key)
X=x[types].to_numpy(); Y=y[types].to_numpy(); Z=np.concatenate([X,Y]); n=len(Y); N=len(Z); comb=np.array(list(itertools.combinations(range(N),n))); sums=Z[comb].sum(axis=1); null=sums/n-(Z.sum(axis=0)-sums)/(N-n); obs=Y.mean(axis=0)-X.mean(axis=0); pv=(np.abs(null)>=np.abs(obs)-1e-12).mean(axis=0); q=false_discovery_control(pv); b=Y[rng.integers(len(Y),size=(10000,len(Y)))].mean(axis=1)-X[rng.integers(len(X),size=(10000,len(X)))].mean(axis=1); ci=np.quantile(b,[.025,.975],axis=0)
for i,c in enumerate(types): sec.append(dict(contrast='healthy_vs_treatment_naive_pdac',source_cohort='Elhossiny',cell_type=c,n_group1=len(X),n_group2=len(Y),mean_delta_pp=100*obs[i],ci_lower_pp=100*ci[0,i],ci_upper_pp=100*ci[1,i],p_exact_permutation=pv[i],q_bh_14=q[i],note='Exploratory secondary comparison; exchangeability within observational cohort assumed; percentile bootstrap conditional on cohort, not simultaneous CI'))
pd.DataFrame(sec).to_csv(a.out/'secondary_healthy_pdac_Elhossiny_inference.csv',index=False)
# Paired whole-section grade and tumor-adjacent normal composition; descriptive only.
pr=[]
for co,which in [('Bell_test','HG_minus_LG'),('Lyman_extended','tumor_minus_adjacent')]:
    z=w[w.source_cohort.eq(co)&w.known_patient];
    for pat,g in z.groupby('patient_key'):
        if which=='HG_minus_LG': xx=g[g.condition.eq('low_grade')]; yy=g[g.condition.eq('high_grade')]
        else: xx=g[g.state.eq('Adjacent')]; yy=g[g.state.eq('Primary_PDAC')]
        if len(xx) and len(yy):
            for c in alltypes: pr.append(dict(comparison=which,patient_key=pat,cell_type=c,mean_delta_pp=effect(xx,yy,c),n_group1_sections=len(xx),n_group2_sections=len(yy),note='Whole-section specimen labels; not lesion-specific' if which=='HG_minus_LG' else 'Tumor diagnosis unresolved for one source patient'))
pd.DataFrame(pr).to_csv(a.out/'paired_composition_descriptive.csv',index=False)
# Heatmap: all 56 effects; use symmetric scale and labels; no significance symbols.
order=['Acinar','Endocrine','Ductal_Normal','Ductal_Metaplastic','Malignant_Epithelial','CAF','Fibroblast_PSC','Endothelial','Macrophage','Monocyte','Dendritic','T_cell','B_cell','Plasma']; labels=['Healthy → CP','PanIN → IPMN','PanIN → PDAC','IPMN → PDAC']; mat=base.pivot(index='cell_type',columns='contrast',values='mean_delta_pp').loc[order,primary]; fig,ax=plt.subplots(figsize=(8.2,7.8)); lim=np.ceil(np.abs(mat.to_numpy()).max()/5)*5; im=ax.imshow(mat,cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),aspect='auto'); ax.set_xticks(range(4)); ax.set_xticklabels(labels,rotation=25,ha='right'); ax.set_yticks(range(14)); ax.set_yticklabels([x.replace('_',' ') for x in order]);
for i in range(14):
    for j in range(4):
        v=mat.iloc[i,j]; ax.text(j,i,f'{v:+.1f}',ha='center',va='center',color='white' if abs(v)>lim*.55 else 'black',fontsize=10)
ax.set_title('Pancreatic disease atlas: composition differences',pad=14,weight='bold'); cb=fig.colorbar(im,ax=ax,shrink=.72,pad=.04); cb.set_label('Mean difference (percentage points)'); fig.text(.12,.025,'PDAC: recorded treatment-naïve only. Patient-aggregated where known;\notherwise provisional section units. Descriptive cross-cohort contrasts; no significance claims.',fontsize=9); fig.subplots_adjust(left=.30,bottom=.20,right=.94,top=.91); fig.savefig(a.out/'composition_heatmap.png',dpi=300,bbox_inches='tight'); fig.savefig(a.out/'composition_heatmap.svg',bbox_inches='tight'); plt.close(fig)
print('original reproduction:',len(orig),orig.abs_delta_error_pp.max()); print('corrected units:',len(u)); print(base.pivot(index='cell_type',columns='contrast',values='mean_delta_pp').round(2).to_string()); print('secondary',pd.DataFrame(sec).sort_values('q_bh_14').round(4).to_string(index=False)); print('candidate sensitivity',r[r.cell_type.isin(['CAF','Macrophage','Acinar','Malignant_Epithelial','Combined_fibroblast','Myeloid_combined'])&r.contrast.isin(primary)].pivot_table(index=['contrast','cell_type'],columns='scenario',values='mean_delta_pp').round(2).to_string()); print('within broad',wi[(wi.scenario=='confirmed')&wi.contrast.str.contains('ipmn_vs_pdac_broad')].pivot(index='cell_type',columns='source_cohort',values='mean_delta_pp').round(2).to_string())
