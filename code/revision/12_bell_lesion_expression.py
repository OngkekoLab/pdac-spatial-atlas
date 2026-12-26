#!/usr/bin/env python3
"""Bell paired lesion transcriptomic programs, marker concordance and QC.
Python 3.8 compatible. Run from PancSpatial. Descriptive, not spot-level inference.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PANELS={
 'inflammatory_program':['IL6','CXCL1','CXCL2','CXCL12','CCL2','DPT'],
 'contractile_program':['ACTA2','TAGLN','MYL9','TPM2','POSTN','MMP11'],
 'antigen_presentation_program':['CD74','HLA-DRA','HLA-DPA1','HLA-DPB1'],
 'fibroblast_identity':['DCN','LUM','COL1A1','COL1A2','PDGFRA'],
 'myeloid_identity':['CD68','CSF1R','C1QA','C1QB','LST1'],
 'myeloid_inflammatory_program':['IL1B','TNF','CXCL8','S100A8','S100A9'],
 'myeloid_scavenger_program':['CD163','MRC1','MSR1','C1QC'],
 'acinar_identity':['PRSS1','CPA1','CPB1'],
 'ductal_identity':['KRT19','KRT8','KRT18','EPCAM'],
 'malignant_associated_epithelial':['S100P','CEACAM5','CEACAM6'],
 'endothelial_identity':['PECAM1','VWF','EMCN'],
}
MARKERS={'fibroblast_identity':['CAF','Fibroblast_PSC'],'myeloid_identity':['Macrophage','Monocyte'],'acinar_identity':['Acinar'],'ductal_identity':['Ductal_Normal','Ductal_Metaplastic','Malignant_Epithelial'],'malignant_associated_epithelial':['Malignant_Epithelial'],'endothelial_identity':['Endothelial']}
PROGRAMS=list(PANELS)[:7]

def barcodes(s):
    z=pd.Series(np.asarray(s,dtype=str)).str.extract(r'([ACGT]+-\d+)$')[0]
    if z.isna().any() or z.duplicated().any(): raise ValueError('Missing or duplicated canonical barcode')
    return pd.Index(z)

def count_matrix(a):
    # Prefer explicit counts; otherwise require integer nonnegative values in X or raw.X.
    candidates=[]
    for k in ['counts','raw_counts']:
        if k in a.layers: candidates.append(('layers/'+k,a.layers[k],a.var))
    candidates.append(('X',a.X,a.var))
    if a.raw is not None: candidates.append(('raw.X',a.raw.X,a.raw.var))
    for label,x,var in candidates:
        v=x.data if sparse.issparse(x) else np.asarray(x)
        if np.isfinite(v).all() and (v>=0).all() and np.allclose(v,np.rint(v),rtol=0,atol=1e-6) and np.asarray(x.sum(axis=1)).ravel().min()>0:
            return label,x,var
    raise ValueError('No nonnegative integer count matrix with positive library sizes; inspect provenance')

def symbols(var):
    # Use gene-symbol metadata only when it maps more panel genes than the index.
    wanted=set(sum(PANELS.values(),[])); options=[('var_names',var.index)]
    for k in ['gene_symbols','gene_symbol','gene_name','gene_names','feature_name','feature_names','symbol']:
        if k in var: options.append((k,var[k]))
    label,v=max(options,key=lambda kv:len(wanted.intersection(set(map(str,kv[1])))))
    return label,pd.Index(map(str,v))

def delta_model(y,region,depth,detected,frac):
    # Only a descriptive within-section coefficient; no spot-level p values.
    y=np.asarray(y,float); r=np.asarray(region,float)
    c=np.column_stack([np.log1p(depth),np.log1p(detected),frac])
    c=c[:,c.std(axis=0)>1e-10]; c=(c-c.mean(axis=0))/c.std(axis=0) if c.shape[1] else c
    D=np.column_stack([np.ones(len(y)),r,c]); rank=np.linalg.matrix_rank(D)
    if rank<D.shape[1] or len(y)<=D.shape[1]+2: return np.nan
    return float(np.linalg.lstsq(D,y,rcond=None)[0][1])

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--project',type=Path,default=Path.cwd()); p.add_argument('--out',type=Path); a=p.parse_args()
    import anndata as ad
    root=a.project/'PDAC_lab_handoff'; rev=root/'08_REVISION'; work=root/'04_DATASET_WORKSPACES/GSE254829/data/processed/GSE254829'
    hist=rev/'results/histology_concordance_v1/matched_histology_abundance.csv.gz'; coverage=rev/'results/panin_compositional_robustness_v1/region_coverage.csv'
    out=a.out or rev/'results/bell_lesion_expression_v1'
    if out.exists(): p.error('Output exists; use --out for a new directory')
    for path in [hist,coverage]:
        if not path.is_file(): p.error('Missing '+str(path))
    cov=pd.read_csv(coverage); cov=cov[cov.cohort.eq('Bell test')].copy(); eligible=cov[cov.eligible_10.astype(str).str.lower().eq('true')]; patients=eligible.set_index('sample_id').patient.to_dict()
    if len(eligible)!=4 or eligible.patient.nunique()!=4: raise ValueError('Expected four baseline eligible Bell sections/patients; inspect region_coverage.csv')
    h=pd.read_csv(hist,low_memory=False); h=h[h.dataset_id.eq('GSE254829')].copy()
    if h.duplicated(['sample_id','barcode']).any() or not h.coordinate_agrees.all() or not h.mapping_status.eq('pass').all(): raise ValueError('Histology match QC failed')
    # Read once, keep only selected gene columns + count QC; common panel across all 7 sections.
    data={}; audits=[]; geneqc=[]; allgenes=set(sum(PANELS.values(),[]))
    for sid,g in h.groupby('sample_id'):
        path=work/(sid+'_processed.h5ad'); print('Reading',path,flush=True); obj=ad.read_h5ad(str(path)); source,x,var=count_matrix(obj); colsource,sy=symbols(var)
        bc=barcodes(obj.obs_names); ix=bc.get_indexer(g.barcode)
        if (ix<0).any(): raise ValueError('Missing matched barcodes: '+sid)
        if len(bc)!=len(g): print('Note: expression has additional spots:',sid,len(bc)-len(g),flush=True)
        names=sorted(allgenes.intersection(set(sy))); ambiguous=[n for n in names if (sy==n).sum()!=1]
        names=[n for n in names if n not in ambiguous]; loc=sy.get_indexer_for(names) if sy.is_unique else np.array([np.flatnonzero(sy==n)[0] for n in names]); z=x[ix,:]; small=z[:,loc]; small=small.toarray() if sparse.issparse(small) else np.asarray(small)
        depth=np.asarray(z.sum(axis=1)).ravel(); detected=np.asarray((z>0).sum(axis=1)).ravel(); gg=g.reset_index(drop=True).copy(); gg['library_counts_retained_genes']=depth; gg['detected_retained_genes']=detected
        f=pd.DataFrame(small,columns=names); data[sid]=(gg,f)
        audits.append(dict(sample_id=sid,source_file=str(path),count_source=source,symbol_source=colsource,n_expression_spots=len(bc),n_matched=len(g),n_genes=len(sy),n_panel_genes=len(names),ambiguous_symbols=';'.join(ambiguous)))
        for gene in sorted(allgenes): geneqc.append(dict(sample_id=sid,gene=gene,present=gene in names,detected_fraction=float((f[gene]>0).mean()) if gene in names else np.nan))
        del obj,x,z,small
    common=set.intersection(*(set(f.columns) for _,f in data.values())); used={k:[n for n in v if n in common] for k,v in PANELS.items()}; panelqc=[]
    for k,v in PANELS.items(): panelqc.append(dict(panel=k,requested=';'.join(v),used=';'.join(used[k]),n_requested=len(v),n_used=len(used[k]),eligible=len(used[k])>=max(3,int(np.ceil(.6*len(v))))))
    panels={r['panel']:used[r['panel']] for r in panelqc if r['eligible']}
    if not panels: raise ValueError('No adequately covered common gene panels')
    rows=[]; qc=[]; cor=[]; genedeltas=[]
    for sid,(g,f) in data.items():
        keep=g.eligible_histology.to_numpy(bool); norm=g.lesion_label.eq('normal_duct').to_numpy()&keep; pan=g.lesion_label.isin(['panin_low','panin_high','panin_ungraded']).to_numpy()&keep
        dep=g.library_counts_retained_genes.to_numpy(); det=g.detected_retained_genes.to_numpy(); log=np.log1p(f.div(dep,axis=0)*10000); scores=pd.DataFrame({k:log[v].mean(axis=1) for k,v in panels.items()})
        for k,types in MARKERS.items():
            if k not in scores: continue
            for scale in ['raw','relative']:
                x=g[[scale+'_'+t for t in types]].sum(axis=1); y=scores[k]; rho=spearmanr(x[keep],y[keep]).correlation if x[keep].nunique()>1 and y[keep].nunique()>1 else np.nan
                cor.append(dict(sample_id=sid,panel=k,abundance_scale=scale,n_spots=int(keep.sum()),spearman_rho=rho))
        if sid not in patients: continue
        baseline=eligible[eligible.sample_id.eq(sid)].iloc[0]
        if norm.sum()!=baseline.n_normal or pan.sum()!=baseline.n_panin: raise ValueError('Region mask differs from baseline: '+sid)
        use=norm|pan; frac=g[['relative_CAF','relative_Fibroblast_PSC']].sum(axis=1).to_numpy(); my=g[['relative_Macrophage','relative_Monocyte']].sum(axis=1).to_numpy(); epi=g[['relative_Ductal_Normal','relative_Ductal_Metaplastic','relative_Malignant_Epithelial']].sum(axis=1).to_numpy()
        for label,mask in [('duct',norm),('PanIN',pan)]:
            for metric,v in [('counts_retained_genes',dep),('detected_retained_genes',det),('fibroblast_fraction',frac),('myeloid_fraction',my),('ductal_epithelial_fraction',epi)]:
                qc.append(dict(patient=patients[sid],sample_id=sid,region=label,metric=metric,n_spots=int(mask.sum()),mean=np.mean(v[mask]),median=np.median(v[mask]),q25=np.quantile(v[mask],.25),q75=np.quantile(v[mask],.75)))
        # Same fixed source regions; count-normalized expression per spot + pooled-count sensitivity.
        for k,genes in panels.items():
            y=scores[k].to_numpy(); groupfrac=my if k.startswith('myeloid') else frac
            if k in ['acinar_identity','ductal_identity','malignant_associated_epithelial','endothelial_identity']: groupfrac=g[['relative_'+t for t in MARKERS[k]]].sum(axis=1).to_numpy()
            pooled=lambda mask: float(np.log1p(10000*f.loc[mask,genes].sum(axis=0)/dep[mask].sum()).mean())
            lo,hi=float(y[norm].mean()),float(y[pan].mean()); qlo,qhi=pooled(norm),pooled(pan)
            lower=max(np.quantile(groupfrac[norm],.05),np.quantile(groupfrac[pan],.05)); upper=min(np.quantile(groupfrac[norm],.95),np.quantile(groupfrac[pan],.95)); overlap=(groupfrac>=lower)&(groupfrac<=upper); nn=int((norm&overlap).sum()); npan=int((pan&overlap).sum()); od=float(y[pan&overlap].mean()-y[norm&overlap].mean()) if nn>=10 and npan>=10 else np.nan
            rows.append(dict(patient=patients[sid],sample_id=sid,panel=k,n_genes=len(genes),n_duct=int(norm.sum()),n_panin=int(pan.sum()),duct_score=lo,panin_score=hi,delta=hi-lo,pseudobulk_duct=qlo,pseudobulk_panin=qhi,pseudobulk_delta=qhi-qlo,adjusted_delta=delta_model(y[use],pan[use],dep[use],det[use],groupfrac[use]),overlap_n_duct=nn,overlap_n_panin=npan,overlap_delta=od))
            for gene in genes: genedeltas.append(dict(patient=patients[sid],sample_id=sid,panel=k,gene=gene,delta=log.loc[pan,gene].mean()-log.loc[norm,gene].mean(),detect_duct=(f.loc[norm,gene]>0).mean(),detect_panin=(f.loc[pan,gene]>0).mean()))
    out.mkdir(parents=True); res=pd.DataFrame(rows); res.to_csv(out/'paired_program_scores.csv',index=False); pd.DataFrame(qc).to_csv(out/'region_qc.csv',index=False); pd.DataFrame(cor).to_csv(out/'marker_concordance.csv',index=False); pd.DataFrame(geneqc).to_csv(out/'gene_coverage.csv',index=False); pd.DataFrame(panelqc).to_csv(out/'panel_coverage.csv',index=False); pd.DataFrame(audits).to_csv(out/'expression_input_qc.csv',index=False); pd.DataFrame(genedeltas).to_csv(out/'paired_gene_effects.csv',index=False)
    summary=res.groupby('panel').agg(n=('patient','nunique'),median_delta=('delta','median'),n_positive=('delta',lambda x:int((x>0).sum())),median_adjusted=('adjusted_delta','median'),n_adjusted=('adjusted_delta','count'),median_pseudobulk=('pseudobulk_delta','median'),n_overlap=('overlap_delta','count'),median_overlap=('overlap_delta','median')).reset_index(); summary.to_csv(out/'program_summary.csv',index=False)
    show=[k for k in PROGRAMS if k in panels]; fig,axs=plt.subplots(1,2,figsize=(11,5),sharey=True)
    for ax,col,title in zip(axs,['delta','adjusted_delta'],['Unadjusted','Depth, detection and abundance adjusted']):
        for i,k in enumerate(show):
            v=res.loc[res.panel.eq(k),col].dropna().to_numpy(); ax.scatter(v,i+np.linspace(-.11,.11,len(v)),color='#32628b',s=25); 
            if len(v): ax.plot([np.median(v)]*2,[i-.18,i+.18],color='#32628b',lw=3)
        ax.axvline(0,color='0.5',ls='--',lw=.8); ax.set_title(title); ax.set_xlabel('PanIN minus duct (log1p CP10K score)'); ax.set_yticks(range(len(show))); ax.set_yticklabels([k.replace('_',' ') for k in show]); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    axs[0].invert_yaxis(); fig.tight_layout();
    for ext in ['png','svg','pdf']: fig.savefig(out/('bell_lesion_programs.'+ext),dpi=300)
    plt.close(fig)
    (out/'README.txt').write_text('Four baseline Bell patients; same annotated spot masks as previous composition, connected-spot threshold used for section eligibility only. Common unambiguous genes across all seven expression matrices; >=60% and >=3 genes per panel. Natural log1p CP10K within retained matrix genes. Integer check is not proof of original raw counts; inspect input provenance. QC counts/genes refer to retained matrix, not necessarily full library. Pooled count score is a descriptive sensitivity. Adjusted coefficient is descriptive within-section OLS with log1p counts, log1p detected genes and corresponding inferred fraction (fibroblast for stromal programs, myeloid for myeloid programs). Adjustment may condition on a mediator and cannot identify cell-intrinsic expression. Common support uses overlap of 5th–95th percentile inferred fractions and >=10 spots per region. No spot-level P values. Marker scores use the same RNA data as deconvolution and are supportive only. Programs are not exclusive cell-state labels. No absolute density inference. Gene panels fixed before reading expression. References: Elyada et al Cancer Discov 2019 doi:10.1158/2159-8290.CD-19-0094; Bell et al Cell Syst 2024 doi:10.1016/j.cels.2024.07.001.\n')
    print(summary.to_string(index=False)); print('SUCCESS:',out)
if __name__=='__main__': main()
