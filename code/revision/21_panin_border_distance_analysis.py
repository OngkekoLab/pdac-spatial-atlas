#!/usr/bin/env python3
"""Fixed-design exploratory annotation-mask exterior-distance analysis (Python 3.8+).
Uses the original eight eligible individuals, a harmonized one-hop graph, and disjoint
exterior bands at graph distances 1, 2, and 3. No model fitting or density inference.
Run from PancSpatial. All inputs are read-only; output must be a new directory.
"""
import argparse, hashlib, json, tarfile
from collections import deque
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

TYPES=['Acinar','B_cell','CAF','Dendritic','Ductal_Metaplastic','Ductal_Normal','Endocrine','Endothelial','Fibroblast_PSC','Macrophage','Malignant_Epithelial','Monocyte','Plasma','T_cell']
NON_EPI=[x for x in TYPES if x not in ['Acinar','Endocrine','Ductal_Metaplastic','Ductal_Normal','Malignant_Epithelial']]
GROUPS={'Combined_fibroblast':['CAF','Fibroblast_PSC'],'Combined_myeloid':['Macrophage','Monocyte']}
COHORTS=['Bell test','Elhossiny discovery']
COLORS=['#35688B','#328477']
BANDS=(1,2,3); MIN_SPOTS=10; RADIUS_MULT=1.35

def require(ok,msg):
    if not ok: raise ValueError(msg)

def checked(x):
    v=x[TYPES].to_numpy(float)
    require(np.isfinite(v).all() and (v>=0).all() and (v.sum(1)>0).all(),'Invalid abundance matrix')
    return x[TYPES].astype(float)

def make_graph(xy,keep):
    # The nearest-neighbor scale is calculated before dropping ineligible vertices.
    # Do not bridge missing tissue with a kNN graph; keep only short physical edges.
    xy=np.asarray(xy,float); keep=np.asarray(keep,bool)
    require(np.isfinite(xy).all() and len(xy)>1,'Invalid coordinates')
    nn=cKDTree(xy).query(xy,k=2)[0][:,1]
    require((nn>0).all(),'Duplicate coordinates')
    step=float(np.median(nn)); radius=RADIUS_MULT*step
    edges=cKDTree(xy).query_pairs(radius,output_type='ndarray')
    edges=edges[keep[edges[:,0]] & keep[edges[:,1]]]
    nbr=[[] for _ in range(len(xy))]
    for i,j in edges: nbr[i].append(int(j)); nbr[j].append(int(i))
    deg=np.array([len(n) for n in nbr]); con=keep&(deg>0)
    info=dict(median_nn=step,radius=radius,n_vertices=len(xy),n_eligible=int(keep.sum()),n_connected=int(con.sum()),n_edges=len(edges),max_degree=int(deg.max()),n_degree_gt6=int((deg>6).sum()),median_connected_degree=float(np.median(deg[con])) if con.any() else np.nan)
    # A standard Visium hex grid has at most six immediate neighbors. Reject
    # accidental scale/coordinate mismatches instead of silently using them.
    require(info['max_degree']<=6,'Unexpected >6 neighbors in one-hop Visium graph: '+str(info))
    return nbr,con,info

def distances(nbr,mask):
    # Multi-source shortest-path distance, truncated at 3 hops. -1 means not
    # reachable in <=3 steps. The interior (all source spots) has distance 0.
    d=np.full(len(nbr),-1,dtype=int); seeds=np.flatnonzero(mask); d[seeds]=0; q=deque(seeds.tolist())
    while q:
        i=q.popleft()
        if d[i]>=max(BANDS): continue
        for j in nbr[i]:
            if d[j]<0: d[j]=d[i]+1; q.append(j)
    return d

def band_masks(keep,normal,panin,dn,dp,k):
    outside=keep&~normal&~panin
    n0=outside&(dn==k); p0=outside&(dp==k)
    # Strict separation: remove any spot within 3 graph hops of BOTH source
    # masks, regardless of which is closer. This makes all six bands disjoint.
    n=n0&(dp<0); p=p0&(dn<0)
    require(not (n&p).any(),'Overlapping comparison bands')
    return n,p,n0,p0

def metrics(x):
    v=checked(x); tot=v.sum(axis=1); non=v[NON_EPI].sum(axis=1)
    require((non>0).all(),'Zero non-epithelial denominator')
    out={}
    for target,cols in GROUPS.items():
        u=v[cols].sum(axis=1)
        out[('raw',target)]=u.to_numpy(); out[('relative',target)]=(u/tot).to_numpy(); out[('non_epithelial_fraction',target)]=(u/non).to_numpy()
    return out

def exposure(v,mask,nbr):
    # Reproduce the *style* of Figure 3D/E: equal weight per connected source,
    # averaging all its neighbors (including source interiors). This is not
    # an exterior-only estimand. We report it separately to audit graph choice.
    means=[float(np.mean(v[nbr[i]])) for i in np.flatnonzero(mask) if nbr[i]]
    return float(np.mean(means)) if means else np.nan

def mean(v,mask): return float(np.mean(v[mask])) if mask.any() else np.nan

def ratio(p,n): return float(np.log2(p/n)) if n>0 and p>0 else np.nan

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for c in iter(lambda:f.read(1024*1024),b''): h.update(c)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--project',type=Path,default=Path.cwd()); p.add_argument('--input-dir',type=Path,help='Alternative folder containing the five named raw inputs'); p.add_argument('--abundance',type=Path,help='Corrected Elhossiny abundance tar.gz (must include corrected Donor 20)'); p.add_argument('--robustness',type=Path); p.add_argument('--out',type=Path); a=p.parse_args()
    root=a.project/'PDAC_lab_handoff'; rev=root/'08_REVISION'; res=rev/'results'; frozen=root/'06_ATLAS_INTEGRATION/frozen/PDAC_ATLAS_V1'
    files={'matched_histology_abundance.csv.gz':res/'histology_concordance_v1/matched_histology_abundance.csv.gz','Elhossiny_spot_annotations.csv.gz':rev/'inputs/Elhossiny/Elhossiny_spot_annotations.csv.gz','Elhossiny_all_abundance_means.tar.gz':a.project/'Elhossiny_all_abundance_means.tar.gz','atlas_sample_celltype_master.csv':frozen/'atlas_sample_celltype_master.csv','bell_confirmed_patient_id_patch.csv':rev/'scripts/biology_reproduction/PDAC_biology_Expanse_scripts/bell_confirmed_patient_id_patch.csv'}
    if a.input_dir: files={k:a.input_dir/k for k in files}
    if a.abundance: files['Elhossiny_all_abundance_means.tar.gz']=a.abundance
    rob=a.robustness or res/'panin_compositional_robustness_v1'; coverage_path=rob/'region_coverage.csv'; base_path=res/'biological_integration_reproduced_v1/biological_integration_v1/cross_cohort_patient_contrasts.csv'
    out=a.out or res/'panin_border_distance_v1'; require(not out.exists(),'Output exists; choose a new --out')
    for f in list(files.values())+[coverage_path,base_path]: require(f.is_file(),'Missing input: '+str(f))
    cov=pd.read_csv(coverage_path); eligible=cov[cov.eligible_10].copy(); require(len(eligible)==8 and eligible.groupby('cohort').patient.nunique().to_dict()==dict.fromkeys(COHORTS,4),'Expected exactly the original eight eligible sections/individuals')
    require(not eligible.duplicated(['cohort','patient']).any(),'Expected one eligible section per individual')
    expected=eligible.set_index(['cohort','sample_id']); seen_sections=set(); rows=[]; bqc=[]; gqc=[]; harmon=[]; membership=[]; inputqc=[]
    def section(cohort,patient,sid,x,xy,keep,normal,panin,barcode):
        key=(cohort,sid); require(key in expected.index,'Unexpected section '+str(key)); e=expected.loc[key]; require(patient==e.patient,'Patient identity mismatch '+sid)
        require(not (normal&panin).any(),'Overlapping source masks')
        nbr,con,info=make_graph(xy,keep)
        counts=(int(normal.sum()),int(panin.sum()),int((normal&con).sum()),int((panin&con).sum()))
        old=tuple(int(e[k]) for k in ['n_normal','n_panin','n_normal_connected','n_panin_connected'])
        require(counts[:2]==old[:2],'Original mask counts do not reproduce: '+sid+str((counts,old)))
        require(min(counts[2:])>=MIN_SPOTS,'Original eligible individual lacks connected sources in harmonized graph: '+sid)
        ident=dict(cohort=cohort,patient=patient,sample_id=sid)
        gqc.append(dict(ident,**info,normal_source_spots=counts[0],panin_source_spots=counts[1],normal_connected=counts[2],panin_connected=counts[3],archived_normal_connected=old[2],archived_panin_connected=old[3]))
        dn=distances(nbr,normal); dp=distances(nbr,panin); seen_sections.add(key)
        val=metrics(x)
        for (scale,target),v in val.items():
            n=exposure(v,normal,nbr); z=exposure(v,panin,nbr)
            harmon.append(dict(ident,scale=scale,cell_type=target,normal=n,panin=z,delta=z-n,exposure_log2=ratio(z,n)))
        used=np.zeros(len(x),bool)
        for k in BANDS:
            n,z,n0,z0=band_masks(keep,normal,panin,dn,dp,k)
            require(not (used&(n|z)).any(),'Band overlap across distances'); used|=n|z
            nn=int(n.sum()); npan=int(z.sum()); ok=nn>=MIN_SPOTS and npan>=MIN_SPOTS
            counts_band=dict(n_normal=nn,n_panin=npan,normal_before_overlap_exclusion=int(n0.sum()),panin_before_overlap_exclusion=int(z0.sum()),normal_removed_overlap=int(n0.sum())-nn,panin_removed_overlap=int(z0.sum())-npan,eligible=ok)
            bqc.append(dict(ident,band=k,**counts_band))
            for side,mask in [('normal_duct',n),('panin',z)]:
                for i in np.flatnonzero(mask): membership.append(dict(ident,barcode=barcode[i],region=side,band=k))
            for (scale,target),v in val.items():
                low=mean(v,n); high=mean(v,z)
                rows.append(dict(ident,band=k,scale=scale,cell_type=target,normal=low,panin=high,delta=high-low,log2_ratio=ratio(high,low),**counts_band))
    patch=pd.read_csv(files['bell_confirmed_patient_id_patch.csv']).set_index('sample_id').new_patient_id.to_dict()
    d=pd.read_csv(files['matched_histology_abundance.csv.gz'],low_memory=False); d=d[d.dataset_id.eq('GSE254829')]
    require(set(d.sample_id)==set(patch),'Unexpected Bell section inventory'); require(not d.duplicated(['sample_id','barcode']).any() and d.coordinate_agrees.all() and d.mapping_status.eq('pass').all(),'Bell mapping QC failed')
    for sid,g in d.groupby('sample_id'):
        if ('Bell test',sid) not in expected.index: continue
        g=g.reset_index(drop=True); keep=g.eligible_histology.to_numpy(bool); x=g[['raw_'+c for c in TYPES]].copy(); x.columns=TYPES
        section('Bell test',patch[sid],sid,x,g[['coord_x','coord_y']].to_numpy(),keep,keep&g.lesion_label.eq('normal_duct').to_numpy(),keep&g.lesion_label.isin(['panin_low','panin_high','panin_ungraded']).to_numpy(),g.barcode.to_numpy())
    master=pd.read_csv(files['atlas_sample_celltype_master.csv']); master=master[master.dataset_id.eq('Elhossiny')]; meta=pd.read_csv(files['Elhossiny_spot_annotations.csv.gz']); pat=r'([ACGT]+-\d+)$'; meta['barcode']=meta.original_spot_id.str.extract(pat)[0]
    require(not meta.barcode.isna().any() and not meta.duplicated(['sample_Id','barcode']).any(),'Invalid Elhossiny annotation barcodes'); seen=set()
    with tarfile.open(files['Elhossiny_all_abundance_means.tar.gz']) as t:
        for m in t.getmembers():
            if not m.isfile() or not m.name.endswith('_abundance_mean.csv'): continue
            sid=Path(m.name).parent.name; require(sid not in seen,'Duplicate sample '+sid); seen.add(sid); x=pd.read_csv(t.extractfile(m)); prefix='meanscell_abundance_w_sf_'; x.columns=[c[len(prefix):] if c.startswith(prefix) else c for c in x.columns]; x['barcode']=x.spot_id.str.extract(pat)[0]
            require(not x.barcode.isna().any() and not x.barcode.duplicated().any(),'Invalid abundance barcodes '+sid)
            v=checked(x); orig=master[master.sample_id.eq(sid)].set_index('cell_type').loc[TYPES]; err=max(abs(v.mean()-orig.mean_abundance).max(),abs(v.div(v.sum(axis=1),axis=0).mean()-orig.mean_proportion).max()); valid=bool(x.spot_id.str.startswith(sid+'__').all() and len(x)==int(orig.n_spots.iloc[0]) and err<1e-8)
            require(valid,'Abundance identity/frozen-summary check failed for '+sid+'; supply corrected archive via --abundance')
            mm=meta[meta.sample_Id.eq(sid)]; j=x.merge(mm,on='barcode',validate='one_to_one'); require(len(j)==len(mm),'Incomplete annotation match '+sid)
            inputqc.append(dict(sample_id=sid,valid=valid,summary_error=err,n_annotations=len(mm),n_matched=len(j)))
            if ('Elhossiny discovery',sid) not in expected.index: continue
            require(j.tissue.eq('Healthy').all() and j.patient_or_donor_Id.nunique()==1,'Invalid donor metadata '+sid)
            # Standard Visium staggered lattice: array_col step=2, row step=1
            # and col step=1 diagonally. Transform to isotropic coordinates.
            xy=j[['array_col','array_row']].to_numpy(float)*np.array([1,np.sqrt(3)])
            section('Elhossiny discovery',j.patient_or_donor_Id.iloc[0],sid,j[TYPES],xy,np.ones(len(j),bool),j.SpatialDomain.eq('Ducts').to_numpy(),j.SpatialDomain.eq('PanIN/GLTumor').to_numpy(),j.barcode.to_numpy())
    require(seen==set(master.sample_id),'Incomplete Elhossiny abundance inventory'); require(seen_sections==set(expected.index),'Missing eligible sections')
    tab=pd.DataFrame(rows); q=pd.DataFrame(bqc); h=pd.DataFrame(harmon); require(len(tab)==8*3*3*2 and len(q)==24,'Unexpected result inventory')
    # Retain every band even when ineligible. Summaries use only eligible bands.
    summary=[]
    for keys,g in tab.groupby(['cohort','band','scale','cell_type']):
        v=g[g.eligible]; z=v.log2_ratio.dropna(); delta=v.delta.dropna(); summary.append(dict(zip(['cohort','band','scale','cell_type'],keys),n_original=len(g),n_eligible=len(v),n_ratio=len(z),median_log2_ratio=z.median(),min_log2_ratio=z.min(),max_log2_ratio=z.max(),negative_ratio=int((z<0).sum()),positive_ratio=int((z>0).sum()),n_delta=len(delta),median_delta=delta.median(),min_delta=delta.min(),max_delta=delta.max(),negative_delta=int((delta<0).sum())))
    summ=pd.DataFrame(summary)
    # Additional fixed-membership view across all three distances; no change in
    # eligibility or inferential test if a cohort has no complete cases.
    fixed=q.groupby(['cohort','patient']).eligible.all().rename('all_three_eligible').reset_index(); complete=tab.merge(fixed,on=['cohort','patient'],validate='many_to_one'); fixed_rows=[]
    for keys,g in complete.groupby(['cohort','band','scale','cell_type']):
        z=g.loc[g.all_three_eligible,'log2_ratio'].dropna(); fixed_rows.append(dict(zip(['cohort','band','scale','cell_type'],keys),n_complete=len(z),median_log2_ratio=z.median(),negative=int((z<0).sum())))
    old=pd.read_csv(base_path); old=old[old.cell_type.isin(GROUPS)&old.scale.isin(['raw','relative'])][['cohort','patient','scale','cell_type','exposure_log2']].rename(columns={'exposure_log2':'original_exposure_log2'})
    hc=h[h.scale.isin(['raw','relative'])].merge(old,on=['cohort','patient','scale','cell_type'],how='outer',indicator=True,validate='one_to_one'); require(len(hc)==32 and hc._merge.eq('both').all(),'Archived exposure comparison inventory mismatch'); hc['harmonized_minus_original']=hc.exposure_log2-hc.original_exposure_log2
    out.mkdir(parents=True); tab.to_csv(out/'exterior_patient_contrasts.csv',index=False); q.to_csv(out/'exterior_band_coverage.csv',index=False); summ.to_csv(out/'exterior_cohort_summary.csv',index=False); pd.DataFrame(fixed_rows).to_csv(out/'exterior_fixed_membership_summary.csv',index=False); fixed.to_csv(out/'fixed_membership.csv',index=False); pd.DataFrame(gqc).to_csv(out/'harmonized_graph_qc.csv',index=False); h.to_csv(out/'harmonized_original_style_exposure.csv',index=False); hc.to_csv(out/'original_vs_harmonized_exposure.csv',index=False); pd.DataFrame(inputqc).to_csv(out/'elhossiny_input_qc.csv',index=False); pd.DataFrame(membership).to_csv(out/'exterior_spot_membership.csv.gz',index=False,compression='gzip');
    pd.DataFrame([dict(input=k,path=str(f),sha256=sha(f)) for k,f in list(files.items())+[('archived_region_coverage',coverage_path),('archived_exposure',base_path)]]).to_csv(out/'input_manifest.csv',index=False)
    # Both cohorts shown separately; counts at every band. Raw log ratios are
    # the designated exploratory outcome; alternate scales use pp differences.
    fig,axs=plt.subplots(2,3,figsize=(11,6.4),sharex=True)
    for i,target in enumerate(GROUPS):
        for j,(scale,col,mult,title) in enumerate([('raw','log2_ratio',1,'Raw abundance: log2 ratio'),('relative','delta',100,'Relative proportion: pp'),('non_epithelial_fraction','delta',100,'Non-epithelial proportion: pp')]):
            ax=axs[i,j]; z=tab[(tab.cell_type==target)&(tab.scale==scale)&tab.eligible]; counts=[]
            for k in BANDS:
                ns=[]
                for c,co in enumerate(COHORTS):
                    v=z.loc[z.cohort.eq(co)&z.band.eq(k),col].dropna().to_numpy()*mult; xx=k+(-.17 if c==0 else .17); ns.append(len(v));
                    if len(v): ax.scatter(xx+np.linspace(-.075,.075,len(v)),v,s=24,color=COLORS[c],alpha=.9); ax.plot([xx-.12,xx+.12],[np.median(v)]*2,color=COLORS[c],lw=2.6)
                counts.append('%d (%d/%d)'%(k,ns[0],ns[1]))
            ax.axhline(0,color='.5',ls='--',lw=.8); ax.set_xticks(BANDS); ax.set_xticklabels(counts); ax.tick_params(labelbottom=True); ax.set_title(('Fibroblasts' if i==0 else 'Myeloid')+'\n'+title,fontsize=10,fontweight='bold',loc='left');
            for side in ['top','right']: ax.spines[side].set_visible(False)
    fig.legend(handles=[Line2D([0],[0],marker='o',ls='',color=c,label=k) for k,c in zip(COHORTS,COLORS)],loc='upper center',ncol=2,frameon=False); fig.text(.5,.015,'Exterior graph step (eligible Bell / Elhossiny individuals); points = paired individuals; bars = cohort medians.',ha='center',fontsize=9); fig.tight_layout(rect=[0,.055,1,.93])
    for ext in ['png','svg']: fig.savefig(out/('exterior_distance_analysis.'+ext),dpi=300)
    plt.close(fig)
    (out/'README.txt').write_text('Post hoc, fixed-design exploratory exterior analysis; no cell density measurement. Same eight previously eligible individuals, not a new cohort. Source masks use original histological annotations (Bell) or expression-derived domains (Elhossiny); graph distances are not precise epithelial boundary distances. Common undirected radius 1.35 x median nearest neighbor distance before excluding ineligible vertices; no self edges or edges across missing spots; Elhossiny lattice mapped to isotropic coordinates. Exterior graph steps 1, 2, 3 are disjoint and exclude both source interiors and all spots within 3 steps of both masks. Eligibility is >=10 unique exterior spots on each side per band; no threshold changed after inspection. Primary descriptive outcome is log2 ratio of mean unnormalized combined fibroblast abundance in each exterior band. Other scales and myeloid are context. Log ratios undefined for nonpositive means, no pseudocount. Relative values and non-epithelial fractions are mean spot-level proportions. Summaries per cohort only, retain every missing or ineligible band; complete-case view uses only people with all three bands eligible. Original-style exposure is a separate equal-source-weight neighborhood measure including internal neighbors, compared with archived values to check harmonization. Coordinate scale and mask annotation differences remain; no inference of mechanism or measured density. No significance tests of new outcomes.\n')
    print('Graph QC:'); print(pd.DataFrame(gqc).to_string(index=False)); print('\nExterior coverage:'); print(q.to_string(index=False)); print('\nRaw fibroblast exterior results:'); print(summ[(summ.scale=='raw')&(summ.cell_type=='Combined_fibroblast')].to_string(index=False)); print('\nOriginal vs harmonized max absolute change:',hc.harmonized_minus_original.abs().max()); print('SUCCESS:',out)
if __name__=='__main__': main()
