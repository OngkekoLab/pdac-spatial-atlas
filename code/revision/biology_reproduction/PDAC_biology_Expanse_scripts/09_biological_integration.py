#!/usr/bin/env python3
"""Exploratory patient-level grade and domain contrasts. Run with --root directory of prior inputs."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix

p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args(); root=a.root; out=a.out; out.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(root/'matched_histology_abundance.csv.gz',low_memory=False); patch=pd.read_csv(root/'bell_confirmed_patient_id_patch.csv'); assert not d.duplicated(['dataset_id','sample_id','barcode']).any() and d.coordinate_agrees.all() and d.mapping_status.eq('pass').all()
patch=patch.set_index('sample_id').new_patient_id.to_dict(); ct=sorted(c[4:] for c in d if c.startswith('raw_')); types=ct+['Combined_myeloid','Combined_fibroblast']; rows=[]
for (ds,sid),g in d.groupby(['dataset_id','sample_id']):
 g=g.reset_index(drop=True); xy=g[['coord_x','coord_y']].to_numpy(); tree=cKDTree(xy); nn=np.median(tree.query(xy,k=2)[0][:,1]); eligible=g.eligible_histology.to_numpy(bool); lab=g.lesion_label.to_numpy(); masks={k:lab==k for k in ['normal_duct','panin_low','panin_high','panin_ungraded','pdac_histology']}; masks['PanIN']=np.isin(lab,['panin_low','panin_high','panin_ungraded'])
 for radius in [1.20,1.35,1.50]:
  pair=tree.query_pairs(nn*radius,output_type='ndarray')
  for graph,keep in [('eligible',eligible),('all_qc_except_artifacts',~g.artifact_excluded.to_numpy(bool))]:
   e=pair[keep[pair[:,0]]&keep[pair[:,1]]]; i,j=e.T; adj=csr_matrix((np.ones(len(e)*2),(np.r_[i,j],np.r_[j,i])),shape=(len(g),len(g))); deg=np.asarray(adj.sum(axis=1)).ravel(); connected=keep&(deg>0)
   for scale in ['raw','relative']:
    vals=g[[scale+'_'+c for c in ct]].copy(); vals.columns=ct; vals['Combined_myeloid']=vals.Macrophage+vals.Monocyte; vals['Combined_fibroblast']=vals.CAF+vals.Fibroblast_PSC; v=vals[types].to_numpy(); assert np.isfinite(v).all() and (v>=0).all(); exp=np.divide(adj@v,deg[:,None],out=np.full(v.shape,np.nan),where=deg[:,None]>0); base=v[connected].mean(axis=0)
    for label,m in masks.items():
     src=eligible&m; con=src&connected
     if not src.any() or not con.any(): continue
     comp=v[src].mean(axis=0); exposure=exp[con].mean(axis=0)
     for k,c in enumerate(types): rows.append(dict(dataset_id=ds,sample_id=sid,specimen=g.specimen.iloc[0],patient=patch.get(sid,''),radius=radius,graph=graph,scale=scale,cell_type=c,label=label,n_spots=int(src.sum()),n_connected=int(con.sum()),composition=comp[k],exposure=exposure[k],section_baseline=base[k]))
metrics=pd.DataFrame(rows); metrics.to_csv(out/'lesion_metrics.csv',index=False)
# Pair same-number LG/HG specimens, using only grade-confirmed source spots. Keep HG2 within-section comparison separate.
keys=['radius','graph','scale','cell_type']; grade=[]; cross=[]
def contrast(lo,hi,**base):
 return dict(**base,n_low=lo.n_connected,n_high=hi.n_connected,low_sample=lo.sample_id,high_sample=hi.sample_id,composition_delta=hi.composition-lo.composition,exposure_log2=np.log2(hi.exposure/lo.exposure),enrichment_log2=np.log2((hi.exposure/hi.section_baseline)/(lo.exposure/lo.section_baseline)))
for key,g in metrics[metrics.dataset_id.eq('GSE254829')].groupby(keys):
 b=dict(zip(keys,key))
 for patient,h in g.groupby('patient'):
  lo=h[h.label.eq('panin_low')&h.specimen.str.contains('-LG')]; hi=h[h.label.eq('panin_high')&h.specimen.str.contains('-HG')]
  if len(lo)==len(hi)==1: grade.append(contrast(lo.iloc[0],hi.iloc[0],**b,patient=patient,comparison='paired_grade_specimens'))
 for sid,h in g.groupby('sample_id'):
  lo=h[h.label.eq('panin_low')]; hi=h[h.label.eq('panin_high')]
  if len(lo)==len(hi)==1: grade.append(contrast(lo.iloc[0],hi.iloc[0],**b,patient=h.patient.iloc[0],comparison='within_section_grade'))
for key,g in metrics.groupby(['dataset_id','sample_id']+keys):
 lo=g[g.label.eq('normal_duct')]; hi=g[g.label.eq('PanIN')]
 if len(lo)==len(hi)==1: cross.append(contrast(lo.iloc[0],hi.iloc[0],**dict(zip(['dataset_id','sample_id']+keys,key)),patient=g.patient.iloc[0],comparison='PanIN_vs_normal_duct'))
grade=pd.DataFrame(grade); cross=pd.DataFrame(cross); grade.to_csv(out/'bell_grade_contrasts.csv',index=False); cross.to_csv(out/'histology_panin_vs_duct_contrasts.csv',index=False)
# Descriptive per-patient summaries: equal weighting of within-section contrasts. Elhossiny uses existing source-domain graph, not pooled with Bell.
primary=cross[(cross.radius==1.35)&cross.graph.eq('eligible')&(cross.n_low>=10)&(cross.n_high>=10)]
bell=primary[primary.dataset_id.eq('GSE254829')].groupby(['patient','scale','cell_type'],as_index=False)[['composition_delta','exposure_log2']].mean(); bell['cohort']='Bell test'; el=pd.read_csv(root/'Elhossiny_domain_analysis_v1/within_donor_contrasts.csv'); el=el[el.eligible_10].rename(columns={'person':'patient','neighborhood_log2_ratio':'exposure_log2'}); el['cohort']='Elhossiny discovery'; combine=pd.concat([bell,el[['patient','scale','cell_type','composition_delta','exposure_log2','cohort']]],ignore_index=True); combine.to_csv(out/'cross_cohort_patient_contrasts.csv',index=False)
sumrows=[]
for key,g in combine.groupby(['cohort','scale','cell_type']):
 for m in ['composition_delta','exposure_log2']:
  v=g[m]; sumrows.append(dict(zip(['cohort','scale','cell_type'],key),metric=m,n=len(v),median=v.median(),negative=int((v<0).sum()),positive=int((v>0).sum())))
pd.DataFrame(sumrows).to_csv(out/'cross_cohort_summary.csv',index=False)
# Match raw/relative section-level myeloid proportion AND enrichment/exposure for adjacent normal/tumor pairs. Diagnosis unresolved.
comp=pd.read_csv(root/'composition_revision_v1/corrected_section_composition.csv'); s=pd.read_csv(root/'abundance_scale_effects.csv'); s=s[(s.radius_multiplier==1.35)&s.metric.eq('epithelial_myeloid')&s.source_scale.eq(s.target_scale)]; master=pd.read_csv(root/'atlas_sample_celltype_master.csv'); master=master[master.cell_type.isin(['Macrophage','Monocyte'])].groupby(['dataset_id','sample_id'],as_index=False).mean_abundance.sum().rename(columns={'mean_abundance':'raw_myeloid'}); c=comp.merge(master,on=['dataset_id','sample_id'],validate='one_to_one').merge(s,on=['dataset_id','sample_id'],validate='one_to_many'); c=c[c.state.isin(['Adjacent','Primary_PDAC'])&c.source_cohort.eq('Lyman_extended')]; paired=[]
for (patient,scale),g in c.groupby(['patient_key','source_scale']):
 lo=g[g.state.eq('Adjacent')]; hi=g[g.state.eq('Primary_PDAC')];
 if len(lo)!=1 or len(hi)!=1:continue
 lo=lo.iloc[0]; hi=hi.iloc[0]; paired.append(dict(patient=patient,scale=scale,normal_sample=lo.sample_id,tumor_sample=hi.sample_id,relative_composition_delta_pp=100*(hi.Myeloid_combined-lo.Myeloid_combined),raw_composition_delta=hi.raw_myeloid-lo.raw_myeloid,exposure_log2=np.log2(hi.observed_exposure/lo.observed_exposure),background_log2=np.log2(hi.expected_exposure/lo.expected_exposure),enrichment_delta=hi.log2_enrichment-lo.log2_enrichment))
pd.DataFrame(paired).to_csv(out/'matched_tumor_normal_joint.csv',index=False)
