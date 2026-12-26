#!/usr/bin/env python3
"""Exploratory paired PanIN vs duct composition robustness; Python 3.8 compatible.
Run from PancSpatial. Uses the same source masks, graphs and eligibility as biology V1.
No frozen files are modified. Outputs are descriptive; no absolute density inference.
"""
import argparse
from pathlib import Path
import tarfile
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TYPES=['Acinar','B_cell','CAF','Dendritic','Ductal_Metaplastic','Ductal_Normal','Endocrine','Endothelial','Fibroblast_PSC','Macrophage','Malignant_Epithelial','Monocyte','Plasma','T_cell']
DUCT=['Ductal_Normal','Ductal_Metaplastic','Malignant_Epithelial']
NON_EPI=[c for c in TYPES if c not in DUCT+['Acinar','Endocrine']]
GROUPS={c:[c] for c in TYPES}
GROUPS.update(Combined_myeloid=['Macrophage','Monocyte'],Combined_fibroblast=['CAF','Fibroblast_PSC'])
TARGETS=['Combined_myeloid','Combined_fibroblast','Macrophage','CAF','Endothelial']
AMALG=[c for c in TYPES if c not in ['Macrophage','Monocyte','CAF','Fibroblast_PSC']]+['Combined_myeloid','Combined_fibroblast']

def checked(x):
    v=x[TYPES].to_numpy(float)
    if not (np.isfinite(v).all() and (v>=0).all() and (v.sum(1)>0).all()): raise ValueError('Invalid abundance matrix')
    return x[TYPES].astype(float)

def metrics(x):
    x=checked(x); tot=x.sum(axis=1); rel=x.div(tot,axis=0)
    # Positive posterior means expected. Stop for zeros rather than silently select pseudocounts.
    if (x<=0).any().any(): raise ValueError('Zero abundance encountered; decide zero replacement before interpreting CLR or log ratios')
    g=pd.DataFrame({k:x[v].sum(axis=1) for k,v in GROUPS.items()})
    metrics={}
    for c in GROUPS:
        metrics[('relative',c)]=g[c]/tot
        metrics[('raw',c)]=g[c]
        if set(GROUPS[c]).issubset(NON_EPI): metrics[('non_epithelial_fraction',c)]=g[c]/x[NON_EPI].sum(axis=1)
        if set(GROUPS[c]).isdisjoint(DUCT): metrics[('non_ductal_fraction',c)]=g[c]/x[[k for k in TYPES if k not in DUCT]].sum(axis=1)
    clr=np.log2(x).sub(np.log2(x).mean(axis=1),axis=0)
    for c in TYPES: metrics[('clr14_log2',c)]=clr[c]
    clra=np.log2(g[AMALG]).sub(np.log2(g[AMALG]).mean(axis=1),axis=0)
    for c in AMALG: metrics[('clr12_amalgamated_log2',c)]=clra[c]
    for a,b in [('Combined_myeloid','Combined_fibroblast'),('Combined_myeloid','Endothelial'),('Combined_fibroblast','Endothelial')]:
        metrics[('spot_log2_ratio',a+':'+b)]=np.log2(g[a]/g[b])
    metrics[('qc','total_inferred_abundance')]=tot
    metrics[('qc','ductal_epithelial_fraction')]=rel[DUCT].sum(axis=1)
    metrics[('qc','all_epithelial_fraction')]=rel[DUCT+['Acinar','Endocrine']].sum(axis=1)
    metrics[('qc','non_epithelial_inferred_abundance')]=x[NON_EPI].sum(axis=1)
    return pd.DataFrame(metrics,index=x.index)

def connected(xy,keep,radius):
    tree=cKDTree(xy); edges=tree.query_pairs(radius,output_type='ndarray'); edges=edges[keep[edges[:,0]]&keep[edges[:,1]]]; deg=np.bincount(edges.ravel(),minlength=len(xy)); return keep&(deg>0)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--project',type=Path,default=Path.cwd()); p.add_argument('--input-dir',type=Path); p.add_argument('--out',type=Path); p.add_argument('--baseline',type=Path); a=p.parse_args()
    root=a.project/'PDAC_lab_handoff'; rev=root/'08_REVISION'; frozen=root/'06_ATLAS_INTEGRATION/frozen/PDAC_ATLAS_V1'
    files={'matched_histology_abundance.csv.gz':rev/'results/histology_concordance_v1/matched_histology_abundance.csv.gz','Elhossiny_spot_annotations.csv.gz':rev/'inputs/Elhossiny/Elhossiny_spot_annotations.csv.gz','Elhossiny_all_abundance_means.tar.gz':a.project/'Elhossiny_all_abundance_means.tar.gz','atlas_sample_celltype_master.csv':frozen/'atlas_sample_celltype_master.csv','bell_confirmed_patient_id_patch.csv':rev/'scripts/biology_reproduction/PDAC_biology_Expanse_scripts/bell_confirmed_patient_id_patch.csv'}
    if a.input_dir: files={k:a.input_dir/k for k in files}
    baseline=a.baseline or rev/'results/biological_integration_reproduced_v1/biological_integration_v1/cross_cohort_patient_contrasts.csv'
    out=a.out or rev/'results/panin_compositional_robustness_v1'
    for path in list(files.values())+[baseline]:
        if not path.is_file(): p.error('Missing input: '+str(path))
    if out.exists(): p.error('Output already exists; choose --out with a new name')
    patch=pd.read_csv(files['bell_confirmed_patient_id_patch.csv']); patch=patch.set_index('sample_id').new_patient_id.to_dict()
    rows=[]; coverage=[]; inputqc=[]
    def section(cohort,patient,sid,x,normal,panin,con,extra=None):
        n1=int((normal&con).sum()); n2=int((panin&con).sum())
        coverage.append(dict(cohort=cohort,patient=patient,sample_id=sid,n_normal=int(normal.sum()),n_panin=int(panin.sum()),n_normal_connected=n1,n_panin_connected=n2,eligible_10=n1>=10 and n2>=10))
        if not (normal.any() and panin.any()): return
        z=metrics(x)
        if extra is not None:
            for name,v in extra.items(): z[('qc',name)]=v
        for (metric,target) in z.columns:
            lo=z.loc[normal,(metric,target)].mean(); hi=z.loc[panin,(metric,target)].mean()
            rows.append(dict(cohort=cohort,patient=patient,sample_id=sid,metric=metric,target=target,normal=lo,panin=hi,delta=hi-lo,n_normal_connected=n1,n_panin_connected=n2))
    d=pd.read_csv(files['matched_histology_abundance.csv.gz'],low_memory=False); d=d[d.dataset_id.eq('GSE254829')]
    if set(d.sample_id)!=set(patch): raise ValueError('Unexpected Bell section inventory')
    if d.duplicated(['sample_id','barcode']).any() or not d.coordinate_agrees.all() or not d.mapping_status.eq('pass').all(): raise ValueError('Bell mapping QC failed')
    for sid,g in d.groupby('sample_id'):
        g=g.reset_index(drop=True); xy=g[['coord_x','coord_y']].to_numpy(); keep=g.eligible_histology.to_numpy(bool); r=1.35*np.median(cKDTree(xy).query(xy,k=2)[0][:,1]); con=connected(xy,keep,r)
        x=g[['raw_'+c for c in TYPES]].copy(); x.columns=TYPES
        section('Bell test',patch[sid],sid,x,keep&g.lesion_label.eq('normal_duct').to_numpy(),keep&g.lesion_label.isin(['panin_low','panin_high','panin_ungraded']).to_numpy(),con)
    master=pd.read_csv(files['atlas_sample_celltype_master.csv']); master=master[master.dataset_id.eq('Elhossiny')]
    meta=pd.read_csv(files['Elhossiny_spot_annotations.csv.gz']); pat=r'([ACGT]+-\d+)$'; meta['barcode']=meta.original_spot_id.str.extract(pat)[0]
    if meta.barcode.isna().any() or meta.duplicated(['sample_Id','barcode']).any(): raise ValueError('Invalid domain barcodes')
    seen=set()
    with tarfile.open(files['Elhossiny_all_abundance_means.tar.gz']) as t:
        for m in t.getmembers():
            if not m.isfile() or not m.name.endswith('_abundance_mean.csv'): continue
            sid=Path(m.name).parent.name
            if sid in seen: raise ValueError('Duplicate sample '+sid)
            seen.add(sid); x=pd.read_csv(t.extractfile(m)); prefix='meanscell_abundance_w_sf_'; x.columns=[c[len(prefix):] if c.startswith(prefix) else c for c in x.columns]; x['barcode']=x.spot_id.str.extract(pat)[0]
            if x.barcode.isna().any() or x.barcode.duplicated().any(): raise ValueError('Invalid abundance barcodes '+sid)
            v=checked(x); orig=master[master.sample_id.eq(sid)].set_index('cell_type').loc[TYPES]; err=max(abs(v.mean()-orig.mean_abundance).max(),abs(v.div(v.sum(axis=1),axis=0).mean()-orig.mean_proportion).max()); valid=bool(x.spot_id.str.startswith(sid+'__').all() and len(x)==int(orig.n_spots.iloc[0]) and err<1e-8)
            mm=meta[meta.sample_Id.eq(sid)]; j=x.merge(mm,on='barcode',validate='one_to_one') if valid else pd.DataFrame(); inputqc.append(dict(sample_id=sid,valid=valid,summary_error=err,n_annotations=len(mm),n_matched=len(j)))
            if not valid or mm.empty: continue
            if len(j)!=len(mm): raise ValueError('Incomplete annotation match '+sid)
            if not j.tissue.eq('Healthy').all(): continue
            xy=j[['array_col','array_row']].to_numpy()*np.array([1,np.sqrt(3)]); con=connected(xy,np.ones(len(j),dtype=bool),2.01)
            section('Elhossiny discovery',j.patient_or_donor_Id.iloc[0],sid,j[TYPES],j.SpatialDomain.eq('Ducts').to_numpy(),j.SpatialDomain.eq('PanIN/GLTumor').to_numpy(),con,{k:j[k].to_numpy() for k in ['nCount_Spatial','nFeature_Spatial','percent.mt']})
    if seen!=set(master.sample_id): raise ValueError('Incomplete Elhossiny abundance inventory')
    s=pd.DataFrame(rows); cov=pd.DataFrame(coverage); use=s[(s.n_normal_connected>=10)&(s.n_panin_connected>=10)].copy()
    keys=['cohort','patient','metric','target']; patient=use.groupby(keys,as_index=False)[['normal','panin','delta']].mean()
    # Verify exact primary estimand against prior run, both raw and relative, all 16 targets.
    prev=pd.read_csv(baseline).rename(columns={'scale':'metric','cell_type':'target','composition_delta':'previous_delta'})
    ck=patient[patient.metric.isin(['raw','relative'])].merge(prev[keys+['previous_delta']],on=keys,how='outer',indicator=True,validate='one_to_one'); ck['abs_error']=(ck.delta-ck.previous_delta).abs(); ck['pass']=ck['_merge'].eq('both')&(ck.abs_error<1e-8)
    if not ck['pass'].all(): raise ValueError('Baseline mismatch: '+ck.loc[~ck['pass'],keys+['delta','previous_delta']].to_string(index=False))
    def summarize(g):
        return pd.Series(dict(n=len(g),median_delta=g.delta.median(),mean_delta=g.delta.mean(),negative=int((g.delta<0).sum()),positive=int((g.delta>0).sum()),zero=int((g.delta==0).sum())))
    summary=patient.groupby(['cohort','metric','target']).apply(summarize).reset_index()
    out.mkdir(parents=True); cov.to_csv(out/'region_coverage.csv',index=False); pd.DataFrame(inputqc).to_csv(out/'elhossiny_input_qc.csv',index=False); s.to_csv(out/'section_contrasts.csv',index=False); patient.to_csv(out/'patient_contrasts.csv',index=False); summary.to_csv(out/'cohort_summary.csv',index=False); ck.to_csv(out/'baseline_reproduction_check.csv',index=False)
    # Threshold sensitivity: 5, 10, 20, using same section-level estimand; no selection on outcomes.
    th=[]
    for n in [5,10,20]:
        u=s[(s.n_normal_connected>=n)&(s.n_panin_connected>=n)].groupby(keys,as_index=False).delta.mean(); q=u.groupby(['cohort','metric','target']).apply(summarize).reset_index(); q['min_connected_spots']=n; th.append(q)
    pd.concat(th,ignore_index=True).to_csv(out/'threshold_sensitivity.csv',index=False)
    # Separate panels for metrics with different units.
    panels=[('relative','All-cell fraction (pp)',TARGETS,100),('non_epithelial_fraction','Non-epithelial fraction (pp)',TARGETS,100),('clr12_amalgamated_log2','Amalgamated CLR (log2)',TARGETS,1),('spot_log2_ratio','Non-epithelial pairwise log2 ratios',['Combined_myeloid:Combined_fibroblast','Combined_myeloid:Endothelial','Combined_fibroblast:Endothelial'],1)]
    fig,axs=plt.subplots(2,2,figsize=(11,7.5)); colors={'Bell test':'#32628b','Elhossiny discovery':'#b87835'}; labels={'Combined_myeloid':'Myeloid','Combined_fibroblast':'Fibroblasts','Macrophage':'Macrophages','CAF':'CAF','Endothelial':'Endothelial'}
    for ax,(metric,title,targets,factor) in zip(axs.ravel(),panels):
        for i,target in enumerate(targets):
            for offset,(cohort,color) in zip([-.15,.15],colors.items()):
                v=patient[(patient.metric==metric)&(patient.target==target)&(patient.cohort==cohort)].delta.to_numpy()*factor
                if len(v):
                    ax.scatter(v,i+offset+np.linspace(-.065,.065,len(v)),c=color,s=24,alpha=.85); ax.plot([np.median(v)]*2,[i+offset-.12,i+offset+.12],c=color,lw=2.5)
        ax.axvline(0,color='0.5',lw=.8,ls='--'); ax.set_yticks(range(len(targets))); ax.set_yticklabels([labels.get(k,k.replace('Combined_myeloid','Myeloid').replace('Combined_fibroblast','Fibroblasts').replace(':',' / ')) for k in targets]); ax.invert_yaxis(); ax.set_title(title,loc='left',fontsize=11); ax.set_xlabel('PanIN minus matched duct'); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([0],[0],marker='o',linestyle='',color=c,label=k) for k,c in colors.items()],loc='upper center',ncol=2,frameon=False); fig.tight_layout(rect=[0,0,1,.94]); fig.savefig(out/'composition_robustness.png',dpi=300); fig.savefig(out/'composition_robustness.svg'); plt.close(fig)
    (out/'README.txt').write_text('Exploratory paired lesion contrast. Same masks and >=10 connected spots per category as biology V1. Mean spot-level transforms within region, equal-weight section contrasts within person. CLR14 uses all 14 states; CLR12 amalgamates macrophage+monocyte and CAF+PSC before CLR; no double counting. Non-epithelial excludes acinar, endocrine and three ductal/malignant states; non-ductal excludes only three ductal/malignant states. Pairwise ratios use mean spot-level log2 ratios. No pseudocounts (abort on zero). Raw values are model estimates, not densities. Bell UMI/gene counts absent in current joined input; Elhossiny available. QC is descriptive, not matched or adjusted. Cohort/annotation method confounded; no pooled inference. Threshold sensitivity 5/10/20; primary 10.\n')
    print('Baseline reproduction: {}/{} passed'.format(int(ck['pass'].sum()),len(ck))); print(cov.to_string(index=False)); print(summary[(summary.target.isin(TARGETS))&summary.metric.isin(['relative','non_epithelial_fraction','clr12_amalgamated_log2'])].to_string(index=False)); print(summary[summary.metric.eq('spot_log2_ratio')].to_string(index=False)); print('SUCCESS:',out)
if __name__=='__main__': main()
