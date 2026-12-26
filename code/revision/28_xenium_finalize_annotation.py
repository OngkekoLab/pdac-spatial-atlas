#!/usr/bin/env python3
"""Freeze exploratory fibroblast candidate rules from Script 24's whole-section review.
No ROI input or regional outcomes read. Python 3.8 compatible.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('PDAC_lab_handoff/08_REVISION/results')
CORE={4,5,7,24}; EXPANDED=CORE|{2,15,17,26,28}
RULES=['core_marker_supported','core_cluster_only','core_no_mural_flag','expanded_marker_supported','author_highmean','broad_screen']
EXPECTED={'PanIN1132':72822,'PanIN1134':107006,'PanIN1144':141029}
def require(x,msg):
    if not x: raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def boolean(s):
    v=s.astype(str).str.lower().map({'true':True,'false':False,'1':True,'0':False})
    require(v.notna().all(),'Missing or invalid boolean: '+str(s.name)); return v.astype(bool)
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--input',type=Path,default=ROOT/'xenium_sct_annotation_v1'); p.add_argument('--outdir',type=Path,default=ROOT/'xenium_final_annotation_v1'); a=p.parse_args()
    require(not (a.outdir/'SUCCESS.json').exists(),'Completed output exists; use a different --outdir')
    files={x:a.input/x for x in ['cell_annotation_evidence.csv.gz','cluster_annotation_summary.csv','cluster_marker_evidence.csv','candidate_thresholds.csv','section_qc.csv','SUCCESS.txt']}
    require(all(f.is_file() for f in files.values()),'Missing Script 24 input(s): '+str([str(f) for f in files.values() if not f.is_file()]))
    cols=['raw_section','cell_id','unique_id','cluster','x_centroid','y_centroid','transcript_counts','author_score1','SCT_PTPRC','raw_PTPRC','broad_n_detected','epithelial_flag','endothelial_flag','mural_flag','broad_candidate','author_candidate_highmean','author_candidate_literal','raw_DCN','raw_LUM','raw_COL1A1','raw_COL1A2','raw_PDGFRA','raw_FAP','raw_MYH11','raw_KCNJ8','raw_ACTG2']
    d=pd.read_csv(files['cell_annotation_evidence.csv.gz'],usecols=cols,dtype={'cell_id':str,'unique_id':str,'raw_section':str}); require(not d[cols].isna().any().any(),'Missing annotation evidence'); require(not d.duplicated(['raw_section','cell_id']).any() and d.unique_id.is_unique,'Duplicate cells'); require((d.unique_id==d.raw_section+'__'+d.cell_id).all(),'Unique cell IDs inconsistent')
    require(d.groupby('raw_section').size().to_dict()==EXPECTED,'Unexpected section membership; this frozen rule is specific to the reviewed Script 24 run')
    require(set(d.cluster)==set(range(30)),'Unexpected clusters')
    for c in ['epithelial_flag','endothelial_flag','mural_flag','broad_candidate','author_candidate_highmean','author_candidate_literal']: d[c]=boolean(d[c])
    num=[c for c in cols if c not in ['raw_section','cell_id','unique_id','epithelial_flag','endothelial_flag','mural_flag','broad_candidate','author_candidate_highmean','author_candidate_literal']]
    require(np.isfinite(d[num].to_numpy(dtype=float)).all() and (d.transcript_counts>0).all(),'Invalid numeric evidence')
    s=pd.read_csv(files['cluster_annotation_summary.csv']).set_index('cluster').sort_index(); require(s.index.is_unique and set(s.index)==set(range(30)),'Invalid cluster summary')
    g=d.groupby('cluster'); require(np.array_equal(g.size().reindex(s.index),s.n_cells),'Cluster counts do not reproduce')
    for c in ['broad_candidate','author_candidate_highmean','author_candidate_literal','epithelial_flag','endothelial_flag','mural_flag']:
        require(np.allclose(g[c].mean().reindex(s.index),s[c+'_fraction'],atol=1e-10,rtol=0),'Cluster summary mismatch: '+c)
    m=pd.read_csv(files['cluster_marker_evidence.csv']); require(not m.duplicated(['cluster','gene']).any(),'Duplicate marker evidence')
    for c in [x for x in cols if x.startswith('raw_') and x!='raw_section']:
        q=m[m.gene==c[4:]].set_index('cluster').reindex(s.index); require(np.allclose(g[c].mean().reindex(s.index),q.mean_raw,atol=1e-9,rtol=0),'Marker means mismatch: '+c); require(np.allclose(d[c].gt(0).groupby(d.cluster).mean().reindex(s.index),q.fraction_detected,atol=1e-9,rtol=0),'Marker detection mismatch: '+c)
    th=pd.read_csv(files['candidate_thresholds.csv']).set_index('rule'); require(boolean(th.converged).all(),'Mixture not converged'); threshold=float(th.loc['highest_mean_component','threshold']); require(np.isclose(threshold,0.528964506298131,atol=1e-10,rtol=0),'Not the reviewed score fit')
    require((d.author_candidate_highmean==((d.author_score1>threshold)&(d.SCT_PTPRC==0))).all(),'High-mean rule mismatch')
    broad_genes=['raw_DCN','raw_LUM','raw_COL1A1','raw_COL1A2','raw_PDGFRA']; require(((d[broad_genes]>0).sum(axis=1)==d.broad_n_detected).all(),'Broad marker counts mismatch')
    broad=(d.broad_n_detected>=2)&(d.raw_PTPRC==0)&~d.epithelial_flag&~d.endothelial_flag
    require((broad==d.broad_candidate).all(),'Broad rule mismatch')
    d['core_cluster_only']=d.cluster.isin(CORE); d['core_marker_supported']=d.core_cluster_only&broad; d['core_no_mural_flag']=d.core_marker_supported&~d.mural_flag; d['expanded_marker_supported']=d.cluster.isin(EXPANDED)&broad; d['author_highmean']=d.author_candidate_highmean; d['broad_screen']=broad
    a.outdir.mkdir(parents=True,exist_ok=True)
    rows=[]
    for section,sub in d.groupby('raw_section'):
        for r in RULES: rows.append(dict(raw_section=section,rule=r,n_cells=len(sub),n_candidates=int(sub[r].sum()),fraction=float(sub[r].mean())))
    summary=pd.DataFrame(rows); summary.to_csv(a.outdir/'section_fibroblast_candidate_summary.csv',index=False)
    a_summary=d.groupby('cluster')[RULES].agg(['sum','mean']); a_summary.to_csv(a.outdir/'cluster_fibroblast_candidate_summary.csv')
    d.to_csv(a.outdir/'frozen_cell_fibroblast_candidates.csv.gz',index=False,compression='gzip')
    for section,sub in d.groupby('raw_section'):
        fig,axes=plt.subplots(1,3,figsize=(13,5),sharex=True,sharey=True)
        for ax,r in zip(axes,['core_marker_supported','expanded_marker_supported','author_highmean']):
            ax.scatter(sub.x_centroid,sub.y_centroid,s=.25,c='0.8',rasterized=True); q=sub[sub[r]]; ax.scatter(q.x_centroid,q.y_centroid,s=.5,c='#287D75',rasterized=True); ax.set_title(r.replace('_',' ')+'\n'+str(len(q))+' candidates'); ax.set_aspect('equal'); ax.set_xlabel('x (um)')
        axes[0].invert_yaxis(); axes[0].set_ylabel('y (um)'); fig.suptitle(section+' | exploratory candidates, no ROI outcomes'); fig.tight_layout(); fig.savefig(a.outdir/(section+'_frozen_candidates.png'),dpi=140); plt.close(fig)
    manifest={'status':'EXPLORATORY_CANDIDATE_RULES_FROZEN_NO_ROI_READ','primary':'core_marker_supported','rules':RULES,'core_clusters':sorted(CORE),'expanded_clusters':sorted(EXPANDED),'input_sha256':{k:sha(v) for k,v in files.items()},'cell_output_sha256':sha(a.outdir/'frozen_cell_fibroblast_candidates.csv.gz'),'limitations':['Core candidates are not validated fibroblast identities; conservative rule can miss true fibroblasts and PTPRC dropout does not exclude all immune cells.','Expanded clusters are uncertain; high-mean score and broad screen are alternate definitions, not independent measurements.','No ROI results used for rule selection.']}
    (a.outdir/'SUCCESS.json').write_text(json.dumps(manifest,indent=2)+'\n'); print(summary.to_string(index=False)); print('SUCCESS:',a.outdir)
if __name__=='__main__':main()
