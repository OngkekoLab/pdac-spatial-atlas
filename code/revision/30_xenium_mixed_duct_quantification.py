#!/usr/bin/env python3
"""Descriptive fixed-ROI Xenium candidate counts, NOT tissue density or patient replication."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('PDAC_lab_handoff/08_REVISION/results')
REGIONS=['candidate_panin_associated','candidate_normal_like']
RULES=['core_marker_supported','core_cluster_only','core_no_mural_flag','expanded_marker_supported','author_highmean','broad_screen']
def require(x,msg):
    if not x: raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def boolean(s):
    v=s.astype(str).str.lower().map({'true':True,'false':False,'1':True,'0':False});require(v.notna().all(),'Invalid boolean: '+str(s.name));return v.astype(bool)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--annotation',type=Path,default=ROOT/'xenium_final_annotation_v1');p.add_argument('--roi',type=Path,default=ROOT/'xenium_roi_cellularity_qc_v1');p.add_argument('--vertices',type=Path,default=ROOT/'xenium_matched_roi_proposal_v1/provisional_roi_vertices.csv');p.add_argument('--outdir',type=Path,default=ROOT/'xenium_mixed_duct_quantification_v1');a=p.parse_args()
    require(not (a.outdir/'SUCCESS.json').exists(),'Completed output exists; use a different --outdir')
    manifest=json.loads((a.annotation/'SUCCESS.json').read_text()); require(manifest['primary']==RULES[0] and manifest['rules']==RULES,'Unexpected annotation rules'); src=a.annotation/'frozen_cell_fibroblast_candidates.csv.gz'; require(sha(src)==manifest['cell_output_sha256'],'Annotation file changed')
    qmanifest=json.loads((a.roi/'roi_cellularity_qc.json').read_text()); require(qmanifest['vertices_sha256']==sha(a.vertices),'ROI vertices changed since blinded QC')
    q=pd.read_csv(a.roi/'roi_cellularity_qc.csv').set_index('region'); require(q.index.is_unique and set(q.index)==set(REGIONS),'Unexpected ROIs'); require((q.raw_section=='PanIN1144').all() and np.allclose(q.geometric_area_mm2,.02,atol=1e-8,rtol=0) and q.verified_tissue_area_mm2.isna().all(),'Unexpected section/area status'); require(q.n_segmented_cells.reindex(REGIONS).tolist()==[43,27] and (q.n_empty==0).all(),'ROI coverage differs from blinded reviewed results')
    m=pd.read_csv(a.roi/'roi_cell_membership_blinded.csv.gz',dtype={'cell_id':str}); require(not m.cell_id.duplicated().any() and set(m.region)==set(REGIONS),'Invalid or overlapping ROI membership'); require(m.groupby('region').size().reindex(REGIONS).tolist()==[43,27],'ROI membership counts differ'); require((m.transcript_counts>0).all(),'Unexpected empty cells')
    from matplotlib.path import Path as MplPath
    v=pd.read_csv(a.vertices); require(set(v.region)==set(REGIONS) and set(v.raw_section)=={'PanIN1144'},'Unexpected polygon labels')
    d=pd.read_csv(src,dtype={'cell_id':str});d=d[d.raw_section=='PanIN1144'].copy();require(d.cell_id.is_unique and len(d)==141029,'Unexpected cell identities');require(np.isfinite(d[['x_centroid','y_centroid']].values).all(),'Invalid coordinates')
    for r in REGIONS:
        poly=v[v.region==r].sort_values('vertex_order')[['x_um','y_um']].to_numpy(); require(len(poly)==4,'Unexpected ROI vertices'); mask=MplPath(np.vstack([poly,poly[0]])).contains_points(d[['x_centroid','y_centroid']].values);require(set(d.loc[mask,'cell_id'])==set(m.loc[m.region==r,'cell_id']),'Recomputed ROI membership mismatch: '+r)
    joined=m.merge(d,on='cell_id',how='left',validate='one_to_one',suffixes=('_roi',''),indicator=True);require((joined._merge=='both').all() and len(joined)==70,'Incomplete annotation join');
    for c in ['x_centroid','y_centroid','transcript_counts']: require(np.allclose(joined[c],joined[c+'_roi'],atol=1e-7,rtol=0),'Metadata mismatch: '+c)
    for r in RULES: joined[r]=boolean(joined[r])
    rows=[]; contrasts=[]
    for r in RULES:
        counts={}
        for region in REGIONS:
            z=joined[joined.region==region];n=len(z);k=int(z[r].sum()); area=float(q.loc[region,'geometric_area_mm2']); rec=dict(rule=r,region=region,n_segmented=n,n_candidate=k,proportion=k/n,candidates_per_geometric_mm2=k/area,all_cells_per_geometric_mm2=n/area,geometric_area_mm2=area,verified_tissue_area_mm2=np.nan);rows.append(rec);counts[region]=rec
        a1,b=map(counts.get,REGIONS); contrasts.append(dict(rule=r,panin_candidate_count=a1['n_candidate'],normal_candidate_count=b['n_candidate'],difference_percentage_points=100*(a1['proportion']-b['proportion']),difference_per_geometric_mm2=a1['candidates_per_geometric_mm2']-b['candidates_per_geometric_mm2'],geometric_density_ratio=a1['candidates_per_geometric_mm2']/b['candidates_per_geometric_mm2'] if b['n_candidate'] else np.nan))
    out=pd.DataFrame(rows);diff=pd.DataFrame(contrasts);a.outdir.mkdir(parents=True,exist_ok=True);out.to_csv(a.outdir/'roi_candidate_counts.csv',index=False);diff.to_csv(a.outdir/'roi_candidate_contrasts.csv',index=False);joined.drop(columns='_merge').to_csv(a.outdir/'roi_cell_annotation_evidence.csv',index=False);pd.crosstab(joined.region,joined.cluster).to_csv(a.outdir/'roi_cluster_counts.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,5)); x=np.arange(len(RULES));
    for i,region in enumerate(REGIONS):
        z=out[out.region==region].set_index('rule').reindex(RULES);lab=region.replace('candidate_','').replace('_',' ');axes[0].bar(x+(i-.5)*.36,z.n_candidate,width=.36,label=lab);axes[1].bar(x+(i-.5)*.36,100*z.proportion,width=.36,label=lab)
    for ax,lab in zip(axes,['Candidate cell count','Candidate proportion (%)']):ax.set_xticks(x);ax.set_xticklabels([r.replace('_',' ') for r in RULES],rotation=35,ha='right',fontsize=8);ax.set_ylabel(lab);ax.legend(fontsize=8)
    fig.suptitle('Single duct | provisional region labels | descriptive only');fig.tight_layout();fig.savefig(a.outdir/'roi_candidate_comparison.png',dpi=180);plt.close(fig)
    report={'status':'DESCRIPTIVE_SINGLE_DUCT_GEOMETRIC_AREA_ONLY','n_ducts':1,'n_patients':1,'primary':RULES[0],'annotation_sha256':sha(src),'roi_membership_sha256':sha(a.roi/'roi_cell_membership_blinded.csv.gz'),'vertices_sha256':sha(a.vertices),'limitations':['Region labels provisional; tissue areas not verified.','Counts per geometric area are not measured tissue densities.','Candidate calls are marker-based and not validated cell identity.','No inferential tests; cells are not independent biological replicates.','All frozen rules reported regardless of direction.']};(a.outdir/'SUCCESS.json').write_text(json.dumps(report,indent=2)+'\n');print(out.to_string(index=False));print(diff.to_string(index=False));print('SUCCESS (descriptive):',a.outdir)
if __name__=='__main__':main()
