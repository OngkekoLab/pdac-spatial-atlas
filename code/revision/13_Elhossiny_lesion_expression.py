#!/usr/bin/env python3
"""Elhossiny paired lesion transcriptomic programs, marker concordance and QC.
Python 3.8 compatible. Run from PancSpatial. Descriptive, not spot-level inference.
"""
import argparse
import tarfile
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
    root=a.project/'PDAC_lab_handoff'; rev=root/'08_REVISION'; inp=rev/'inputs/Elhossiny'; bell=rev/'results/bell_lesion_expression_v1'; out=a.out or rev/'results/elhossiny_lesion_expression_v1'
    if out.exists(): p.error('Output exists; use --out for a new directory')
    cov=pd.read_csv(rev/'results/panin_compositional_robustness_v1/region_coverage.csv'); eligible=cov[cov.cohort.eq('Elhossiny discovery')&cov.eligible_10.astype(str).str.lower().eq('true')]; patients=eligible.set_index('sample_id').patient.to_dict()
    if len(eligible)!=4 or eligible.patient.nunique()!=4: raise ValueError('Expected four baseline donors')
    panelqc=pd.read_csv(bell/'panel_coverage.csv'); panelqc=panelqc[panelqc.eligible.astype(str).str.lower().eq('true')].copy()
    fixed={r.panel:r.used.split(';') for r in panelqc.itertuples()}
    e=pd.read_csv(inp/'expression_panel_counts_v1.csv.gz'); meta=pd.read_csv(inp/'Elhossiny_spot_annotations.csv.gz'); meta=meta[meta.sample_Id.isin(patients)].copy()
    if e.original_spot_id.duplicated().any() or meta.original_spot_id.duplicated().any() or set(e.original_spot_id)!=set(meta.original_spot_id): raise ValueError('Expression and annotation spot IDs do not match exactly')
    meta=meta.merge(e,on='original_spot_id',validate='one_to_one'); meta['barcode']=meta.original_spot_id.str.extract(r'([ACGT]+-\d+)$')[0]
    if meta.barcode.isna().any() or meta.duplicated(['sample_Id','barcode']).any() or not meta.tissue.eq('Healthy').all(): raise ValueError('Annotation QC failed')
    types=['Acinar','B_cell','CAF','Dendritic','Ductal_Metaplastic','Ductal_Normal','Endocrine','Endothelial','Fibroblast_PSC','Macrophage','Malignant_Epithelial','Monocyte','Plasma','T_cell']
    master=pd.read_csv(root/'06_ATLAS_INTEGRATION/frozen/PDAC_ATLAS_V1/atlas_sample_celltype_master.csv'); master=master[master.dataset_id.eq('Elhossiny')]
    data={}; audits=[]; geneqc=[]; allgenes=set(sum(fixed.values(),[])); found=sorted(allgenes.intersection(e.columns)); missing=sorted(allgenes-set(found))
    # Only panels with exactly the same genes as Bell are compared, no post hoc substitution.
    panels={k:v for k,v in fixed.items() if set(v).issubset(found)}
    if 'fibroblast_identity' not in panels: raise ValueError('Primary fibroblast panel not fully present: '+str(missing))
    panelqc=panelqc.copy(); panelqc['eligible']=panelqc.panel.isin(panels); panelqc['missing_in_Elhossiny']=panelqc.used.map(lambda s:';'.join(g for g in s.split(';') if g not in found)); panelqc=panelqc.to_dict('records')
    with tarfile.open(a.project/'Elhossiny_all_abundance_means.tar.gz') as t:
        for m in t.getmembers():
            if not m.isfile() or not m.name.endswith('_abundance_mean.csv'): continue
            sid=Path(m.name).parent.name
            if sid not in patients: continue
            if sid in data: raise ValueError('Duplicate donor '+sid)
            x=pd.read_csv(t.extractfile(m)); x.columns=[c.replace('meanscell_abundance_w_sf_','') for c in x.columns]; x['barcode']=x.spot_id.str.extract(r'([ACGT]+-\d+)$')[0]
            v=x[types].astype(float); orig=master[master.sample_id.eq(sid)].set_index('cell_type').loc[types]; rel=v.div(v.sum(axis=1),axis=0)
            err=max(abs(v.mean()-orig.mean_abundance).max(),abs(rel.mean()-orig.mean_proportion).max())
            if not np.isfinite(v.to_numpy()).all() or (v<0).any().any() or (v.sum(axis=1)<=0).any() or not x.spot_id.str.startswith(sid+'__').all() or len(x)!=int(orig.n_spots.iloc[0]) or err>=1e-8 or x.barcode.isna().any() or x.barcode.duplicated().any(): raise ValueError('Abundance validation failed '+sid)
            x=pd.concat([x[['barcode']],v.add_prefix('raw_'),rel.add_prefix('relative_')],axis=1)
            g=meta[meta.sample_Id.eq(sid)].merge(x,on='barcode',validate='one_to_one').reset_index(drop=True)
            if len(g)!=int(meta.sample_Id.eq(sid).sum()): raise ValueError('Incomplete abundance match '+sid)
            g['eligible_histology']=True; g['lesion_label']=g.SpatialDomain.map({'Ducts':'normal_duct','PanIN/GLTumor':'panin_ungraded'}).fillna('other')
            f=g[found].copy(); vals=f.to_numpy(float); dep=g.library_counts_retained_genes.to_numpy(float); det=g.detected_retained_genes.to_numpy(float)
            if not np.isfinite(vals).all() or (vals<0).any() or not np.allclose(vals,np.rint(vals),rtol=0,atol=1e-6) or not np.isfinite(dep).all() or (dep<=0).any() or not np.isfinite(det).all() or (det<=0).any() or (vals.sum(1)>dep).any(): raise ValueError('Invalid counts '+sid)
            data[sid]=(g,f); audits.append(dict(sample_id=sid,n_matched=len(g),abundance_summary_error=err,metadata_count_agreement=float((g.nCount_Spatial==dep).mean()),metadata_gene_agreement=float((g.nFeature_Spatial==det).mean()),n_panel_genes=len(found),missing_genes=';'.join(missing)))
            for gene in sorted(allgenes): geneqc.append(dict(sample_id=sid,gene=gene,present=gene in found,detected_fraction=float((f[gene]>0).mean()) if gene in found else np.nan))
    if set(data)!=set(patients): raise ValueError('Missing eligible donor')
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
    bellres=pd.read_csv(bell/'paired_program_scores.csv');
    for ax,col,title in zip(axs,['delta','adjusted_delta'],['Unadjusted','Depth, detection and abundance adjusted']):
        for i,k in enumerate(show):
            for offset,tab,color in [(-.13,bellres,'#32628b'),(.13,res,'#b87835')]:
                v=tab.loc[tab.panel.eq(k),col].dropna().to_numpy(); ax.scatter(v,i+offset+np.linspace(-.05,.05,len(v)),color=color,s=25)
                if len(v): ax.plot([np.median(v)]*2,[i+offset-.10,i+offset+.10],color=color,lw=3)
        ax.axvline(0,color='0.5',ls='--',lw=.8); ax.set_title(title); ax.set_xlabel('PanIN minus duct (log1p CP10K score)'); ax.set_yticks(range(len(show))); ax.set_yticklabels([k.replace('_',' ') for k in show]); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([0],[0],marker='o',ls='',color='#32628b',label='Bell'),Line2D([0],[0],marker='o',ls='',color='#b87835',label='Elhossiny')],loc='upper center',ncol=2,frameon=False)
    axs[0].invert_yaxis(); fig.tight_layout(rect=[0,0,1,.92]);
    for ext in ['png','svg','pdf']: fig.savefig(out/('cross_cohort_lesion_programs.'+ext),dpi=300)
    plt.close(fig)
    combined=pd.concat([bellres[bellres.panel.isin(panels)].assign(cohort='Bell'),res.assign(cohort='Elhossiny')],ignore_index=True)
    combined.to_csv(out/'cross_cohort_program_scores.csv',index=False)
    (out/'README.txt').write_text('Same four baseline Elhossiny donors, exact source domain masks, same gene panels as Bell when fully present. Domain labels are transcriptomically informed, not independent histology. Scores use natural log1p CP10K; Bell denominators use retained processed genes, Elhossiny denominators use original Spatial assay counts. Compare directions within cohorts, not absolute magnitudes between cohorts. Adjusted scores are descriptive and do not identify cell-intrinsic expression. No spot-level P values. Marker concordance is same-RNA supportive validation, not independent cell density. No new panels or donor selection.\n')
    print(summary.to_string(index=False)); print('SUCCESS:',out)
if __name__=='__main__': main()
