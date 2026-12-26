#!/usr/bin/env python3
"""Diagnostics A/B: tissue geometry, comparison targets and epithelial source sensitivity.
Section-level descriptive metrics only. Requires script 04 in the same directory.
Uses the 178-section V4 baseline; no original files modified.
"""
import argparse
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

spec=importlib.util.spec_from_file_location('a04',Path(__file__).with_name('04_atlas_abundance_sensitivity.py'))
a04=importlib.util.module_from_spec(spec);spec.loader.exec_module(a04)
CT=a04.CELL_TYPES
RAD=1.35
SOURCES={'all_ductal_epithelial':['Ductal_Normal','Ductal_Metaplastic','Malignant_Epithelial'], 'exclude_normal_ductal':['Ductal_Metaplastic','Malignant_Epithelial']}
TARGETS={'epithelial_myeloid':['Macrophage','Monocyte'],'epithelial_CAF':['CAF'],'epithelial_endocrine':['Endocrine'],'epithelial_endothelial':['Endothelial'],'epithelial_B_cell':['B_cell'],'epithelial_plasma':['Plasma']}
GKEY=['dataset_id','sample_id','radius_multiplier']
GVAL=['n_matched_spots','median_nn_distance','radius','n_edges','mean_degree','median_degree','pct_isolated']

def moran(v,adj):
    z=v-v.mean(); den=z@z; w=adj.sum()
    return float(len(v)/w*(z@(adj@z))/den) if den>0 and w>0 else np.nan

def analyze(raw,xy,ds,sid):
    if not np.isfinite(raw.to_numpy()).all() or (raw.to_numpy()<0).any() or (raw.sum(axis=1)<=0).any(): raise ValueError('Invalid abundances')
    rel=raw.div(raw.sum(axis=1),axis=0)
    adj,deg,nn,radius=a04.build_graph(xy,RAD)
    base=dict(dataset_id=ds,sample_id=sid,radius_multiplier=RAD)
    qc=dict(**base,n_matched_spots=len(raw),median_nn_distance=nn,radius=radius,n_edges=adj.nnz//2,mean_degree=deg.mean(),median_degree=np.median(deg),pct_isolated=np.mean(deg==0))
    geometry=[];effects=[]
    for name,cols in SOURCES.items():
        e=rel[cols].sum(axis=1).to_numpy()
        # Use fixed absolute relative-abundance thresholds, not outcome-selected thresholds.
        for th in [.25,.50]:
            mask=e>=th
            if mask.any():
                n,labels=connected_components(adj[mask][:,mask],directed=False)
                sizes=np.bincount(labels)
                mean=float(sizes.mean());largest=int(sizes.max())
            else:
                n=0;mean=0.;largest=0
            geometry.append(dict(**base,source_definition=name,patch_threshold=th,n_spots=len(e),mean_epithelial_fraction=e.mean(),moran_I=moran(e,adj),n_epithelial_high_spots=int(mask.sum()),epithelial_high_fraction=mask.mean(),n_patches=n,mean_patch_spots=mean,largest_patch_spots=largest,has_patch=bool(mask.any())))
        for scale,mat in [('relative',rel),('raw',raw)]:
            # addition order matches the original pipeline for reproducibility
            src=mat[cols[0]].to_numpy().copy()
            for c in cols[1:]: src+=mat[c].to_numpy()
            for metric,tcols in TARGETS.items():
                tgt=mat[tcols[0]].to_numpy().copy()
                for c in tcols[1:]: tgt+=mat[c].to_numpy()
                obs,exp,ratio,log=a04.spatial_metric(src,tgt,adj,deg)
                effects.append(dict(**base,source_definition=name,scale=scale,metric=metric,n_spots=len(raw),observed_exposure=obs,expected_exposure=exp,enrichment_ratio=ratio,log2_enrichment=log,mean_target_abundance=tgt.mean(),target_moran_I=moran(tgt,adj)))
    return geometry,effects,qc

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('PDAC_lab_handoff'));p.add_argument('--out',type=Path);args=p.parse_args();root=args.root.resolve()
    v4=root/'07_ANALYSIS/06_SPATIAL_NEIGHBORHOODS/results/full_spatial_input_recovery_v4'
    out=args.out or root/'08_REVISION/results/geometry_target_diagnostics_v1'
    if out.exists(): raise FileExistsError(f'Existing output protected: {out}')
    inv=pd.read_csv(v4/'spatial_input_provenance.csv',dtype=str)
    old=pd.read_csv(v4/'full_spatial_neighborhood_effects.csv');old=old[np.isclose(old.radius_multiplier,RAD)]
    oldqc=pd.read_csv(v4/'full_spatial_graph_qc.csv');oldqc=oldqc[np.isclose(oldqc.radius_multiplier,RAD)]
    if len(inv)!=178 or inv.duplicated(GKEY[:2]).any() or len(old)!=356 or len(oldqc)!=178: raise ValueError('Unexpected baseline dimensions')
    geometry=[];effects=[];qc=[]
    for r in inv.itertuples(index=False):
        ds,sid=r.dataset_id,r.sample_id
        q=oldqc[(oldqc.dataset_id==ds)&(oldqc.sample_id==sid)]
        if len(q)!=1: raise ValueError(f'Invalid baseline row {ds}/{sid}')
        a=pd.read_csv(r.abundance_path,usecols=['spot_id']+[a04.PREFIX+c for c in CT]).rename(columns={a04.PREFIX+c:c for c in CT})
        a['barcode']=a.spot_id.astype(str).map(a04.normalize_barcode)
        vals=a[CT].to_numpy(float)
        if a.barcode.duplicated().any() or not np.isfinite(vals).all() or (vals<0).any(): raise ValueError(f'Invalid abundances {ds}/{sid}')
        a=a.loc[a[CT].sum(axis=1)>0].copy()
        c=a04.load_coordinates(q.coordinate_path.iloc[0]);c['barcode']=c.barcode.astype(str).map(a04.normalize_barcode)
        g=a.merge(c,on='barcode',validate='one_to_one')
        if len(g)<50 or len(g)/len(a)<.8 or len(g)!=q.n_matched_spots.iloc[0]: raise ValueError(f'Changed spot matching {ds}/{sid}')
        ge,ef,gr=analyze(g[CT].astype(float),g[['x','y']].to_numpy(float),ds,sid)
        geometry.extend(ge);effects.extend(ef);qc.append(gr)
        print(f'{ds}/{sid}: {len(g)} spots',flush=True)
    ef=pd.DataFrame(effects);ge=pd.DataFrame(geometry);qc=pd.DataFrame(qc)
    if len(ef)!=178*2*2*6 or len(ge)!=178*2*2: raise RuntimeError('Wrong output dimensions')
    base=ef[(ef.source_definition=='all_ductal_epithelial')&(ef.scale=='relative')&ef.metric.isin(['epithelial_CAF','epithelial_myeloid'])]
    repro=a04.compare(old,base,a04.KEY,a04.VALUES);grepro=a04.compare(oldqc,qc,GKEY,GVAL)
    out.mkdir(parents=True,exist_ok=False)
    repro.to_csv(out/'relative_reproduction_check.csv',index=False);grepro.to_csv(out/'graph_reproduction_check.csv',index=False)
    if not repro.reproduced.all() or not grepro.reproduced.all(): raise RuntimeError('Baseline reproduction failed; do not interpret new results')
    ge.to_csv(out/'epithelial_geometry_by_section.csv',index=False);ef.to_csv(out/'target_enrichment_by_section.csv',index=False)
    summary=ef.groupby(['dataset_id','source_definition','scale','metric']).log2_enrichment.agg(['size','count','median']).reset_index()
    summary.to_csv(out/'target_enrichment_dataset_summary.csv',index=False)
    print(f'Validated {len(repro)} baseline effect rows, {len(grepro)} graph rows; {len(ge)} geometry rows and {len(ef)} target rows. Saved {out}')
if __name__=='__main__': main()
