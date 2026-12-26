#!/usr/bin/env python3
"""PanIN1132 Xenium pilot: matrix/metadata QC and exploratory marker maps.
No final cell labels, lesion labels, tissue density, or outcome comparisons.
Run from PancSpatial. Uses original MEX gene counts; excludes control features.
"""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy import sparse
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PANELS = {
    'authors_panCAF': ['FAP','LUM','DCN','COL1A1'],
    'broad_fibroblast': ['DCN','LUM','COL1A1','COL1A2','PDGFRA'],
    'activated_fibroblast': ['FAP','POSTN','ACTA2','TAGLN'],
    'epithelial': ['EPCAM','KRT7','KRT8','KRT19','CDH1'],
    'immune': ['PTPRC','CD3D','CD79A','LYZ'],
    'endothelial': ['PECAM1','VWF','KDR','CLEC14A'],
    'mural': ['MYH11','KCNJ8','PDGFRB','ACTG2'],
    'panin_associated': ['MUC5AC','TFF1','TFF2','CEACAM6','S100P'],
    'myeloid': ['CD68','CD14','FCGR3A','C1QA','C1QC'],
}
ROOT = Path('PDAC_lab_handoff/08_REVISION')

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def flat(x):
    return np.asarray(x).ravel()

def quantiles(x):
    return {k: float(v) for k,v in zip(['min','p05','median','p95','max'],np.quantile(x,[0,.05,.5,.95,1]))}

def spatial(ax, df, values, title, cmap='viridis', binary=False):
    x,y = df.x_centroid.to_numpy(), df.y_centroid.to_numpy()
    ax.scatter(x,y,s=.22,c='#cccccc',linewidths=0,rasterized=True)
    vals = np.asarray(values)
    mask = vals > 0
    if binary:
        ax.scatter(x[mask],y[mask],s=.55,c='#a93455',linewidths=0,rasterized=True)
    elif mask.any():
        vmax = max(float(np.quantile(vals[mask],.98)), 1e-8)
        order = np.flatnonzero(mask)[np.argsort(vals[mask])]
        im=ax.scatter(x[order],y[order],s=.55,c=vals[order],cmap=cmap,vmin=0,vmax=vmax,linewidths=0,rasterized=True)
        ax.figure.colorbar(im,ax=ax,shrink=.72,pad=.02)
    ax.set_title(title,fontsize=10); ax.set_aspect('equal'); ax.invert_yaxis()
    ax.set_xlabel('x (µm)'); ax.set_ylabel('y (µm)')
    ax.tick_params(labelsize=7)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'inputs/Xenium/extracted/PanIN1132')
    p.add_argument('--outdir',type=Path,default=ROOT/'results/xenium_pilot_qc_v1')
    a=p.parse_args(); src,out=a.input,a.outdir
    mex=src/'cell_feature_matrix'
    paths=[src/'cells.csv.gz',mex/'features.tsv.gz',mex/'barcodes.tsv.gz',mex/'matrix.mtx.gz',src/'experiment.xenium',src/'metrics_summary.csv']
    for f in paths: require(f.is_file(),'Missing input: '+str(f))
    cells=pd.read_csv(paths[0],dtype={'cell_id':str})
    ft=pd.read_csv(paths[1],sep='\t',header=None,dtype=str,keep_default_na=False)
    bc=pd.read_csv(paths[2],sep='\t',header=None,dtype=str,keep_default_na=False)[0]
    require(ft.shape[1]>=3,'Missing feature types in MEX features.tsv.gz')
    ft=ft.iloc[:,:3].copy(); ft.columns=['feature_id','gene','feature_type']
    require(not bc.duplicated().any() and (bc!='').all(),'Duplicate/empty matrix barcodes')
    req=['cell_id','x_centroid','y_centroid','transcript_counts','cell_area','nucleus_area']
    require(set(req).issubset(cells.columns),'Missing cells.csv.gz columns')
    require(not cells.cell_id.isna().any() and not cells.cell_id.duplicated().any(),'Missing/duplicate cell IDs')
    require(set(bc)==set(cells.cell_id),'Matrix/metadata cell IDs differ')
    cells=cells.set_index('cell_id').loc[bc].reset_index()
    for c in req[1:]:
        cells[c]=pd.to_numeric(cells[c],errors='raise')
        require(np.isfinite(cells[c]).all(),'Invalid values: '+c)
    require((cells.transcript_counts>=0).all(),'Negative transcript counts')
    with gzip.open(paths[3],'rb') as f: X=mmread(f).tocsr()
    require(X.shape==(len(ft),len(bc)),'MEX shape does not match feature/barcode files')
    require(np.isfinite(X.data).all() and (X.data>=0).all() and np.all(X.data==np.floor(X.data)),'Invalid expression counts')
    X.sum_duplicates(); X.eliminate_zeros()
    gene_mask=ft.feature_type.eq('Gene Expression').to_numpy()
    genes=ft.loc[gene_mask,'gene'].tolist()
    require(len(genes)>0 and len(genes)==len(set(genes)),'No gene features or duplicate symbols')
    X=X[gene_mask,:].T.tocsr()
    totals=flat(X.sum(axis=1)); detected=X.getnnz(axis=1)
    cells['matrix_gene_counts']=totals; cells['matrix_detected_genes']=detected
    cells['nonempty_gene_counts']=totals>0
    cells['valid_segmentation_area']=(cells.cell_area>0)&(cells.nucleus_area>0)&(cells.nucleus_area<=cells.cell_area)
    cells['gene_count_minus_metadata']=totals-cells.transcript_counts.to_numpy()
    exp=json.loads(paths[4].read_text()); metrics=pd.read_csv(paths[5])
    qc={'section':src.name,'input':str(src),'matrix_cells':int(len(cells)),
        'gene_features':int(len(genes)),'all_features':int(len(ft)),
        'unique_cell_id_match':True,'nonempty_cells':int((totals>0).sum()),
        'empty_cells':int((totals==0).sum()),'metadata_gene_count_exact_matches':int((cells.gene_count_minus_metadata==0).sum()),
        'max_absolute_gene_count_difference':float(abs(cells.gene_count_minus_metadata).max()),
        'invalid_segmentation_area_cells':int((~cells.valid_segmentation_area).sum()),
        'pixel_size_um':exp.get('pixel_size'),'experiment_reported_cells':exp.get('num_cells'),
        'matrix_counts_all_cells':quantiles(totals),'detected_genes_all_cells':quantiles(detected),
        'cell_area_um2':quantiles(cells.cell_area),'nucleus_area_um2':quantiles(cells.nucleus_area),
        'median_counts_nonempty':float(np.median(totals[totals>0])) if (totals>0).any() else None,
        'median_genes_nonempty':float(np.median(detected[totals>0])) if (totals>0).any() else None}
    require((totals>0).any(),'All cells empty')
    if exp.get('num_cells') is not None:
        require(int(exp['num_cells'])==len(cells),'Experiment cell count does not match matrix')
    out.mkdir(parents=True,exist_ok=True)
    metrics.to_csv(out/'original_metrics_summary.csv',index=False)
    ft.to_csv(out/'feature_inventory.csv',index=False)
    if (src/'analysis.h5').exists():
        inventory=[]
        with h5py.File(src/'analysis.h5','r') as h:
            def visit(name,obj):
                if isinstance(obj,h5py.Dataset): inventory.append({'path':name,'shape':str(obj.shape),'dtype':str(obj.dtype)})
            h.visititems(visit)
        pd.DataFrame(inventory,columns=['path','shape','dtype']).to_csv(out/'analysis_h5_inventory.csv',index=False)
    idx={g:i for i,g in enumerate(genes)}; all_markers=sorted(set(sum(PANELS.values(),[])))
    raw={g:flat(X[:,idx[g]].toarray()) for g in all_markers if g in idx}
    denom=np.maximum(totals,1)
    avail=[]; marker_summary=[]
    for g in all_markers:
        if g not in raw: continue
        cells['raw_'+g]=raw[g]
        marker_summary.append({'gene':g,'positive_cells':int((raw[g]>0).sum()),
           'percent_nonempty_positive':float(100*(raw[g]>0).sum()/(totals>0).sum()),
           'total_transcripts':int(raw[g].sum())})
    for name,requested in PANELS.items():
        present=[g for g in requested if g in raw]; missing=[g for g in requested if g not in raw]
        avail.append({'panel':name,'requested':';'.join(requested),'present':';'.join(present),'missing':';'.join(missing),'n_present':len(present)})
        if not present: continue
        mat=np.column_stack([raw[g] for g in present]); counts=mat.sum(axis=1)
        cells[name+'_detected']=np.sum(mat>0,axis=1)
        cells[name+'_raw_sum']=counts
        # Mean log1p counts per 10,000 panel-gene transcripts; NOT Seurat AddModuleScore.
        cells[name+'_mean_log1p_cp10k']=np.log1p(mat*10000.0/denom[:,None]).mean(axis=1)
    essential=PANELS['authors_panCAF']+PANELS['broad_fibroblast']+['PTPRC','EPCAM','KRT7','KRT8','PECAM1','VWF']
    require(all(g in raw for g in essential),'Required pilot markers missing; see panel inventory')
    # Fixed illustrative coexpression screens, not validated cell labels.
    # PTPRC zero does not establish nonimmune identity; other lineage signals may overlap.
    active=cells.nonempty_gene_counts.to_numpy()
    author_screen=active&(cells.authors_panCAF_detected.to_numpy()>=2)&(raw['PTPRC']==0)
    broad_screen=active&(cells.broad_fibroblast_detected.to_numpy()>=2)&(raw['PTPRC']==0)
    epi=(cells.epithelial_detected.to_numpy()>=2)
    endo=(cells.endothelial_detected.to_numpy()>=2)
    mural=(cells.mural_detected.to_numpy()>=2)
    cells['screen_author_panel_2plus_PTPRCzero']=author_screen
    cells['screen_broad_2plus_PTPRCzero']=broad_screen
    cells['flag_epithelial_2plus']=epi; cells['flag_endothelial_2plus']=endo; cells['flag_mural_2plus']=mural
    cells['screen_broad_no_epi_endo_coexpression']=broad_screen&~epi&~endo
    screens=[]
    for col in ['screen_author_panel_2plus_PTPRCzero','screen_broad_2plus_PTPRCzero','screen_broad_no_epi_endo_coexpression']:
        b=cells[col].to_numpy(); screens.append({'screen':col,'n_cells':int(b.sum()),'percent_nonempty':float(100*b.sum()/active.sum()),
        'epithelial_flag_overlap':int((b&epi).sum()),'endothelial_flag_overlap':int((b&endo).sum()),'mural_flag_overlap':int((b&mural).sum())})
    pd.DataFrame(avail).to_csv(out/'marker_panel_coverage.csv',index=False)
    pd.DataFrame(marker_summary).to_csv(out/'marker_detection_summary.csv',index=False)
    pd.DataFrame(screens).to_csv(out/'candidate_screen_summary.csv',index=False)
    cells.to_csv(out/'pilot_cell_qc_and_marker_evidence.csv.gz',index=False,compression='gzip')
    (out/'pilot_qc.json').write_text(json.dumps(qc,indent=2)+'\n')
    fig,axs=plt.subplots(2,3,figsize=(15,9),constrained_layout=True)
    for ax,col,title in zip(axs.ravel(),['matrix_gene_counts','matrix_detected_genes','cell_area','authors_panCAF_mean_log1p_cp10k','broad_fibroblast_mean_log1p_cp10k','panin_associated_mean_log1p_cp10k'],['Gene transcripts per cell','Detected genes per cell','Cell area (µm²)','Author panCAF marker score (pilot)','Broad fibroblast marker score','PanIN-associated marker score (not lesion labels)']):
        spatial(ax,cells,cells[col],title)
    fig.savefig(out/'pilot_qc_spatial_maps.png',dpi=180); plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(15,9),constrained_layout=True)
    for ax,col,title in zip(axs.ravel(),['screen_author_panel_2plus_PTPRCzero','screen_broad_2plus_PTPRCzero','screen_broad_no_epi_endo_coexpression','flag_epithelial_2plus','flag_endothelial_2plus','flag_mural_2plus'],['Author-panel coexpression screen','Broad fibroblast coexpression screen','Broad screen without epithelial/endothelial flags','Epithelial marker flag','Endothelial marker flag','Mural marker flag']):
        spatial(ax,cells,cells[col],title,binary=True)
    fig.savefig(out/'pilot_candidate_spatial_maps.png',dpi=180); plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(15,9),constrained_layout=True)
    for ax,g in zip(axs.ravel(),['DCN','LUM','COL1A1','PDGFRA','FAP','PTPRC']): spatial(ax,cells,raw[g],g+' raw transcripts')
    fig.savefig(out/'pilot_individual_marker_maps.png',dpi=180); plt.close(fig)
    (out/'README.txt').write_text('Pilot only. Counts exclude control features. All cells retained in table; nonempty flag follows original authors. Marker scores are mean log1p CP10k, not SCT module scores. Fixed coexpression screens are exploratory, nonexclusive, not definitive cell labels. Mural flags are reported, not automatically excluded. No lesion labels or density calculated. Coordinates are in micrometers; y-axis inverted for image-like display. Image registration and tissue polygons must be independently verified before measuring tissue area.\n')
    print(json.dumps(qc,indent=2)); print(pd.DataFrame(avail).to_string(index=False)); print(pd.DataFrame(screens).to_string(index=False))
    if qc['metadata_gene_count_exact_matches']!=len(cells): print('WARNING: gene counts differ from metadata for some cells; investigate before annotation.')
    print('SUCCESS:',out.resolve())

if __name__=='__main__': main()
