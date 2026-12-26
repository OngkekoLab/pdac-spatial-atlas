#!/usr/bin/env python3
"""Descriptive section-level partial rank associations; not a causal correction or spatial null.
Requires 04_atlas_abundance_sensitivity.py alongside this script.
"""
import argparse
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

spec = importlib.util.spec_from_file_location('abundance04', Path(__file__).with_name('04_atlas_abundance_sensitivity.py'))
a04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a04)
CELL_TYPES = a04.CELL_TYPES
SOURCE = ['Ductal_Normal','Ductal_Metaplastic','Malignant_Epithelial']
TARGETS = {'epithelial_CAF':['CAF'],'epithelial_myeloid':['Macrophage','Monocyte']}
KEY = ['dataset_id','sample_id','metric','radius_multiplier']
GKEY = ['dataset_id','sample_id','radius_multiplier']
RAD = 1.35

def partial_rank(x, y, controls):
    """Rank both variables and controls; residualize both using the same design."""
    x, y = rankdata(x), rankdata(y)
    x, y = x-x.mean(), y-y.mean()
    if controls:
        z = np.column_stack([rankdata(v) for v in controls])
        z -= z.mean(axis=0)
        sd = z.std(axis=0)
        z = z[:, sd>0] / sd[sd>0]
    else:
        z = np.empty((len(x),0))
    if z.shape[1]:
        u,s,_ = np.linalg.svd(z,full_matrices=False)
        keep = s > max(z.shape)*np.finfo(float).eps*s[0]
        basis = u[:,keep]
        xr, yr = x-basis@(basis.T@x), y-basis@(basis.T@y)
        rank = int(keep.sum())
    else:
        xr,yr,rank = x,y,0
    denom = np.linalg.norm(xr)*np.linalg.norm(yr)
    rho = float(xr@yr/denom) if denom>1e-12 and min(np.linalg.norm(xr),np.linalg.norm(yr))>1e-8 else np.nan
    return rho,rank

def analyze(raw, xy, ds, sid):
    if not np.isfinite(raw.to_numpy()).all() or (raw.to_numpy()<0).any() or (raw.sum(axis=1)<=0).any():
        raise ValueError(f'Invalid abundance: {ds}/{sid}')
    adj,deg,nn,radius = a04.build_graph(xy,RAD)
    valid = deg>0
    def nbr(v):
        out = np.zeros(len(v)); out[valid] = (adj[valid]@v)/deg[valid]; return out
    total = raw.sum(axis=1).to_numpy(); rel = raw.div(total,axis=0)
    e = raw[SOURCE].sum(axis=1).to_numpy(); er = rel[SOURCE].sum(axis=1).to_numpy()
    base = dict(dataset_id=ds,sample_id=sid,radius_multiplier=RAD)
    qc = dict(**base,n_matched_spots=len(raw),median_nn_distance=nn,radius=radius,n_edges=adj.nnz//2,mean_degree=deg.mean(),median_degree=np.median(deg),pct_isolated=np.mean(~valid))
    rows,check = [],[]
    for metric, names in TARGETS.items():
        t = raw[names].sum(axis=1).to_numpy(); tr = rel[names].sum(axis=1).to_numpy()
        # Exclude BOTH focal populations from background to avoid directly conditioning on their sum.
        bg = raw[[c for c in CELL_TYPES if c not in SOURCE+names]].sum(axis=1).to_numpy()
        models = [
            ('relative_unadjusted', er, nbr(tr), []),
            ('raw_unadjusted', e, nbr(t), []),
            ('raw_background_adjusted', e, nbr(t), [bg,nbr(bg),deg]),
            ('raw_total_adjusted_sensitivity', e, nbr(t), [total,nbr(total),deg]),
            ('raw_background_architecture_adjusted', e, nbr(t), [bg,nbr(bg),deg,nbr(er)]),
        ]
        for model,x,y,c in models:
            rho,rank = partial_rank(x[valid],y[valid],[v[valid] for v in c])
            rows.append(dict(**base,metric=metric,model=model,n_connected_spots=int(valid.sum()),n_control_rank=rank,partial_spearman_rho=rho))
        # Reproduce the original relative enrichment separately from the NEW association metric.
        obs,exp,ratio,log = a04.spatial_metric(er,tr,adj,deg)
        check.append(dict(**base,metric=metric,n_spots=len(raw),observed_exposure=obs,expected_exposure=exp,enrichment_ratio=ratio,log2_enrichment=log))
    return rows,qc,check

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('PDAC_lab_handoff'))
    p.add_argument('--out',type=Path,default=None)
    args=p.parse_args(); root=args.root.resolve()
    v4=root/'07_ANALYSIS/06_SPATIAL_NEIGHBORHOODS/results/full_spatial_input_recovery_v4'
    out=args.out or root/'08_REVISION/results/atlas_cellularity_sensitivity_v1'
    if out.exists(): raise FileExistsError(f'Existing output protected: {out}')
    inv=pd.read_csv(v4/'spatial_input_provenance.csv',dtype=str)
    old=pd.read_csv(v4/'full_spatial_neighborhood_effects.csv'); old=old[np.isclose(old.radius_multiplier,RAD)]
    oldqc=pd.read_csv(v4/'full_spatial_graph_qc.csv'); oldqc=oldqc[np.isclose(oldqc.radius_multiplier,RAD)]
    if len(inv)!=178 or inv.duplicated(GKEY[:2]).any() or len(old)!=356 or len(oldqc)!=178: raise ValueError('Unexpected baseline sizes')
    rows,qrows,checks=[],[],[]
    for r in inv.itertuples(index=False):
        ds,sid=r.dataset_id,r.sample_id
        q=oldqc[(oldqc.dataset_id==ds)&(oldqc.sample_id==sid)]
        if len(q)!=1: raise ValueError(f'Invalid QC row {ds}/{sid}')
        a=pd.read_csv(r.abundance_path,usecols=['spot_id']+[a04.PREFIX+c for c in CELL_TYPES]).rename(columns={a04.PREFIX+c:c for c in CELL_TYPES})
        a['barcode']=a.spot_id.astype(str).map(a04.normalize_barcode)
        vals=a[CELL_TYPES].to_numpy(float)
        if a.barcode.duplicated().any() or not np.isfinite(vals).all() or (vals<0).any(): raise ValueError(f'Invalid input {ds}/{sid}')
        a=a.loc[a[CELL_TYPES].sum(axis=1)>0].copy()
        c=a04.load_coordinates(q.coordinate_path.iloc[0]); c['barcode']=c.barcode.astype(str).map(a04.normalize_barcode)
        g=a.merge(c,on='barcode',validate='one_to_one')
        if len(g)<50 or len(g)/len(a)<.8 or len(g)!=q.n_matched_spots.iloc[0]: raise ValueError(f'Changed matching {ds}/{sid}')
        e,gr,ch=analyze(g[CELL_TYPES].astype(float),g[['x','y']].to_numpy(float),ds,sid)
        rows.extend(e);qrows.append(gr);checks.extend(ch)
        print(f'{ds}/{sid}: {len(g)} spots',flush=True)
    effects=pd.DataFrame(rows); qc=pd.DataFrame(qrows)
    repro=a04.compare(old,pd.DataFrame(checks),KEY,a04.VALUES)
    grepro=a04.compare(oldqc,qc,GKEY,['n_matched_spots','median_nn_distance','radius','n_edges','mean_degree','median_degree','pct_isolated'])
    out.mkdir(parents=True,exist_ok=False)
    repro.to_csv(out/'relative_reproduction_check.csv',index=False);grepro.to_csv(out/'graph_reproduction_check.csv',index=False)
    if not repro.reproduced.all() or not grepro.reproduced.all(): raise RuntimeError('Baseline check failed; stop interpretation')
    if len(effects)!=178*2*5 or effects.duplicated(KEY+['model']).any(): raise RuntimeError('Unexpected output dimensions')
    effects.to_csv(out/'cellularity_associations_by_section.csv',index=False)
    summary=effects.groupby(['dataset_id','metric','model']).agg(n_sections=('sample_id','size'),n_evaluable=('partial_spearman_rho','count'),median_rho=('partial_spearman_rho','median'),n_positive=('partial_spearman_rho',lambda x:(x>0).sum())).reset_index()
    summary.to_csv(out/'cellularity_dataset_summary.csv',index=False)
    print(effects.groupby(['metric','model']).partial_spearman_rho.agg(['count','median']).to_string());print(f'Validated {len(repro)} effect rows and {len(grepro)} graph rows. Saved {out}')
if __name__=='__main__': main()
