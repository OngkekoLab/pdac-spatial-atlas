#!/usr/bin/env python3
"""Exploratory singleton Moran spectral null for validated V4 spatial graphs.
Pilot: Bell and Lyman sections, primary radius only. No disease-level inference.
Requires 04_atlas_abundance_sensitivity.py in same directory.
Surrogates preserve mean, variance and global binary-graph Moran I; they do not
preserve marginal abundance distribution, nonnegativity, or local stationarity.
The tested statistic is the linear enrichment ratio minus one (not log of surrogates).
"""
import argparse, hashlib, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.sparse.csgraph import connected_components

spec=importlib.util.spec_from_file_location('a04',Path(__file__).with_name('04_atlas_abundance_sensitivity.py'))
a04=importlib.util.module_from_spec(spec);spec.loader.exec_module(a04)
SRC=['Ductal_Normal','Ductal_Metaplastic','Malignant_Epithelial']
TARGETS={'epithelial_CAF':['CAF'],'epithelial_myeloid':['Macrophage','Monocyte']}
RAD=1.35

def eigenbasis(A):
    # Householder transform maps first coordinate onto constant vector.
    # Diagonalize A on the orthogonal complement of the constant vector.
    n=A.shape[0]; v=np.full(n,-1/np.sqrt(n)); v[0]+=1; v/=np.linalg.norm(v)
    B=A.toarray().astype(float); av=B@v
    B-=2*np.outer(v,av); B-=2*np.outer(av,v); B+=4*(v@av)*np.outer(v,v)
    lam,U=eigh(B[1:,1:],check_finite=False,driver='evd'); del B
    Q=np.vstack((np.zeros((1,n-1)),U)); Q-=2*np.outer(v,v@Q)
    return lam,Q

def moran(A,z):
    z=np.asarray(z,float); z=z-z.mean(axis=0)
    return A.shape[0]/float(A.sum())*np.sum(z*(A@z),axis=0)/np.sum(z*z,axis=0)

def lag_stats(A,d,z):
    z=np.asarray(z,float); z=z-z.mean(axis=0)
    cur=z.copy(); den=np.sum(z*z,axis=0); out=[]
    for k in range(1,4):
        cur=(A@cur)/d[:,None] if cur.ndim==2 else (A@cur)/d
        out.append(np.sum(z*cur,axis=0)/den)
    return out

def trend_r2(xy,z):
    x=xy-xy.mean(axis=0); q=np.linalg.pinv(x)@z
    return float(np.sum((x@q)**2)/np.sum(z*z))

def section(raw,xy,ds,sid,n_rep=999,n_diag=32,seed=20261216):
    A,d,nn,radius=a04.build_graph(xy,RAD); valid=d>0
    A=A[valid][:,valid].tocsr(); d=d[valid]; xy=xy[valid]; raw=raw.loc[valid].reset_index(drop=True)
    n=len(d); nc,labels=connected_components(A,directed=False); largest=np.bincount(labels).max()/n
    if n<50: raise ValueError('too few connected spots')
    lam,Q=eigenbasis(A)
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f'{seed}:{ds}:{sid}'.encode()).digest()[:8],'little'))
    signs=(rng.integers(0,2,size=(n_rep,n-1),dtype=np.int8)*2-1).astype(float)
    rows=[]; diags=[]; checks=[]
    for scale,mat in [('relative',raw.div(raw.sum(axis=1),axis=0)),('raw',raw)]:
        e=mat[SRC].sum(axis=1).to_numpy(); w=np.asarray(A@(e/d)).ravel()/e.sum()
        for metric,cols in TARGETS.items():
            t=mat[cols].sum(axis=1).to_numpy(); mu=t.mean(); z=t-mu
            if mu<=0 or np.linalg.norm(z)<=1e-12: raise ValueError('constant or invalid target')
            co=Q.T@z; wc=Q.T@w/mu
            obs=float(w@z/mu); null=signs@(co*wc)
            # Symmetric sign null, two-sided Monte Carlo tail area.
            p=(1+np.sum(np.abs(null)>=abs(obs)))/(n_rep+1)
            sd=float(null.std(ddof=1)); nmean=float(null.mean())
            recon=Q@co; err=float(np.max(np.abs(recon-z)))
            if not np.allclose(recon,z,rtol=1e-8,atol=1e-9): raise RuntimeError('spectral reconstruction failed')
            sur=Q@(co[:,None]*signs[:n_diag].T)
            I=float(moran(A,z)); Is=moran(A,sur); Ierr=float(np.max(np.abs(Is-I)))
            if Ierr>1e-8: raise RuntimeError('Moran I preservation failed')
            variance_error=float(np.max(np.abs(np.sum(sur*sur,axis=0)/np.sum(z*z)-1)))
            mean_error=float(np.max(np.abs(sur.mean(axis=0))))
            if variance_error>1e-8 or mean_error>1e-8*max(1,float(np.std(z))): raise RuntimeError('moment preservation failed')
            base=dict(dataset_id=ds,sample_id=sid,metric=metric,scale=scale,radius_multiplier=RAD)
            rows.append(dict(**base,n_connected_spots=n,n_surrogates=n_rep,observed_ratio_minus_one=obs,observed_log2_enrichment=float(np.log2(1+obs)),null_mean=nmean,null_sd=sd,null_q025=float(np.quantile(null,.025)),null_q975=float(np.quantile(null,.975)),null_centered_effect=obs-nmean,null_z=(obs-nmean)/sd if sd>0 else np.nan,nominal_mc_p=p))
            lobs=lag_stats(A,d,z); lsim=lag_stats(A,d,sur)
            diag=dict(**base,n_diagnostic_surrogates=n_diag,n_components=nc,largest_component_fraction=largest,target_linear_trend_r2=trend_r2(xy,z),moran_I=I,max_moran_error=Ierr,max_relative_variance_error=variance_error,max_centered_mean_error=mean_error,max_reconstruction_error=err,surrogate_fraction_negative=float(np.mean(sur+mu<0)),surrogate_fraction_above_one=float(np.mean(sur+mu>1)) if scale=='relative' else np.nan)
            for k,(o,s) in enumerate(zip(lobs,lsim),1):
                diag.update({f'walk{k}_observed':float(o),f'walk{k}_null_median':float(np.median(s)),f'walk{k}_null_q025':float(np.quantile(s,.025)),f'walk{k}_null_q975':float(np.quantile(s,.975))})
            diags.append(diag)
    return rows,diags

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('PDAC_lab_handoff'));p.add_argument('--out',type=Path);p.add_argument('--n-rep',type=int,default=999);p.add_argument('--n-diag',type=int,default=32);p.add_argument('--seed',type=int,default=20261216);args=p.parse_args()
    if args.n_rep<99 or not 8<=args.n_diag<=args.n_rep: raise ValueError('invalid replicate settings')
    root=args.root.resolve();v4=root/'07_ANALYSIS/06_SPATIAL_NEIGHBORHOODS/results/full_spatial_input_recovery_v4'; out=args.out or root/'08_REVISION/results/spatial_moran_null_pilot_v1'
    if out.exists(): raise FileExistsError(f'Existing output protected: {out}')
    inv=pd.read_csv(v4/'spatial_input_provenance.csv',dtype=str); old=pd.read_csv(v4/'full_spatial_neighborhood_effects.csv');qc=pd.read_csv(v4/'full_spatial_graph_qc.csv'); scales=pd.read_csv(root/'08_REVISION/results/atlas_abundance_sensitivity_v1/abundance_scale_effects.csv')
    dsset=['GSE254829','GSE294669']; inv=inv[inv.dataset_id.isin(dsset)];old=old[old.dataset_id.isin(dsset)&np.isclose(old.radius_multiplier,RAD)];qc=qc[qc.dataset_id.isin(dsset)&np.isclose(qc.radius_multiplier,RAD)]
    if len(inv)!=26 or inv.duplicated(['dataset_id','sample_id']).any() or len(old)!=52 or len(qc)!=26: raise RuntimeError('Unexpected pilot baseline')
    rows=[]; diags=[]; gr=[]
    for r in inv.itertuples(index=False):
        ds,sid=r.dataset_id,r.sample_id;q=qc[(qc.dataset_id==ds)&(qc.sample_id==sid)]
        if len(q)!=1: raise RuntimeError('Missing or duplicate graph QC')
        a=pd.read_csv(r.abundance_path,usecols=['spot_id']+[a04.PREFIX+c for c in a04.CELL_TYPES]).rename(columns={a04.PREFIX+c:c for c in a04.CELL_TYPES});a['barcode']=a.spot_id.astype(str).map(a04.normalize_barcode)
        vals=a[a04.CELL_TYPES].to_numpy(float)
        if a.barcode.duplicated().any() or not np.isfinite(vals).all() or (vals<0).any(): raise ValueError(f'Invalid abundance {ds}/{sid}')
        a=a.loc[a[a04.CELL_TYPES].sum(axis=1)>0].copy();c=a04.load_coordinates(q.coordinate_path.iloc[0]);c['barcode']=c.barcode.astype(str).map(a04.normalize_barcode);g=a.merge(c,on='barcode',validate='one_to_one')
        if len(g)<50 or len(g)/len(a)<.8 or len(g)!=q.n_matched_spots.iloc[0]: raise RuntimeError(f'Changed spot matching {ds}/{sid}')
        raw=g[a04.CELL_TYPES].astype(float);xy=g[['x','y']].to_numpy(float);A,d,nn,rad=a04.build_graph(xy,RAD)
        gr.append(dict(dataset_id=ds,sample_id=sid,radius_multiplier=RAD,n_matched_spots=len(g),median_nn_distance=nn,radius=rad,n_edges=A.nnz//2,mean_degree=d.mean(),median_degree=np.median(d),pct_isolated=np.mean(d==0)))
        e,di=section(raw,xy,ds,sid,args.n_rep,args.n_diag,args.seed);rows.extend(e);diags.extend(di);print(f'{ds}/{sid}: {len(g)} spots',flush=True)
    eff=pd.DataFrame(rows);diag=pd.DataFrame(diags);keys=['dataset_id','sample_id','metric','scale','radius_multiplier']
    expected=scales[scales.dataset_id.isin(dsset)&np.isclose(scales.radius_multiplier,RAD)&scales.source_scale.eq(scales.target_scale)].rename(columns={'source_scale':'scale','log2_enrichment':'baseline_log2'})
    check=eff[keys+['observed_log2_enrichment']].merge(expected[keys+['baseline_log2']],on=keys,how='outer',validate='one_to_one',indicator=True);check['reproduced']=check._merge.eq('both')&np.isclose(check.observed_log2_enrichment,check.baseline_log2,rtol=1e-9,atol=1e-10)
    graph=a04.compare(qc,pd.DataFrame(gr),a04.GKEY,['n_matched_spots','median_nn_distance','radius','n_edges','mean_degree','median_degree','pct_isolated'])
    out.mkdir(parents=True,exist_ok=False);check.to_csv(out/'observed_reproduction_check.csv',index=False);graph.to_csv(out/'graph_reproduction_check.csv',index=False)
    if len(check)!=104 or not check.reproduced.all() or not graph.reproduced.all(): raise RuntimeError('Baseline reproduction failed')
    eff.to_csv(out/'moran_null_effects.csv',index=False);diag.to_csv(out/'moran_null_diagnostics.csv',index=False)
    print(f'Validated {len(check)} observed effects and {len(graph)} graphs. Saved {out}')
if __name__=='__main__':main()
