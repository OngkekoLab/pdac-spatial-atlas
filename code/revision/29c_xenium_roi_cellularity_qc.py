#!/usr/bin/env python3
"""Blinded geometric ROI coverage QC; no fibroblast or epithelial expression read.
Geometric area is not verified tissue area. Do not use to optimize ROI selection.
Run from PancSpatial. Python 3.8 compatible.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath

ROOT=Path('PDAC_lab_handoff/08_REVISION')
REGIONS=['candidate_panin_associated','candidate_normal_like']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'inputs/Xenium/extracted/PanIN1144')
    p.add_argument('--vertices',type=Path,default=ROOT/'results/xenium_matched_roi_proposal_v1/provisional_roi_vertices.csv')
    p.add_argument('--outdir',type=Path,default=ROOT/'results/xenium_roi_cellularity_qc_v1')
    a=p.parse_args(); v=pd.read_csv(a.vertices)
    if set(v.region)!=set(REGIONS) or set(v.raw_section)!= {'PanIN1144'} or a.input.name!='PanIN1144': raise ValueError('Wrong ROI/sample identity')
    cols=['cell_id','x_centroid','y_centroid','transcript_counts','cell_area','nucleus_area']
    src=a.input/'cells.csv.gz'; c=pd.read_csv(src,usecols=cols,dtype={'cell_id':str})
    if c.cell_id.isna().any() or c.cell_id.duplicated().any(): raise ValueError('Invalid cell IDs')
    if not np.isfinite(c[cols[1:]].values).all() or (c[['cell_area','nucleus_area']]<=0).any().any() or (c.transcript_counts<0).any(): raise ValueError('Invalid cell metadata')
    xy=c[['x_centroid','y_centroid']].values; rows=[]; memberships=[]; masks=[]; polys=[]
    for region in REGIONS:
        q=v[v.region==region].sort_values('vertex_order')
        poly=q[['x_um','y_um']].values
        if len(poly)!=4 or not np.isfinite(poly).all() or q.vertex_order.duplicated().any(): raise ValueError('Expected four unique ordered vertices')
        area=abs(np.dot(poly[:,0],np.roll(poly[:,1],-1))-np.dot(poly[:,1],np.roll(poly[:,0],-1)))/2
        if not np.isclose(area,20000.,atol=.05): raise ValueError('Unexpected geometric area')
        mask=MplPath(np.vstack([poly,poly[0]])).contains_points(xy)
        d=c.loc[mask].copy(); n=len(d); nonempty=int((d.transcript_counts>0).sum())
        rows.append(dict(raw_section=a.input.name,region=region,geometric_area_mm2=area/1e6,verified_tissue_area_mm2=np.nan,n_segmented_cells=n,n_nonempty=nonempty,n_empty=n-nonempty,segmented_cells_per_geometric_mm2=n/(area/1e6),nonempty_cells_per_geometric_mm2=nonempty/(area/1e6),median_transcripts_per_segmented_cell=d.transcript_counts.median(),median_cell_area_um2=d.cell_area.median(),median_nucleus_area_um2=d.nucleus_area.median(),status='GEOMETRIC_QC_ONLY_TISSUE_AREA_UNVERIFIED'))
        d['region']=region; memberships.append(d); masks.append(mask); polys.append(poly)
    if (masks[0]&masks[1]).any(): raise ValueError('ROI cell memberships overlap')
    a.outdir.mkdir(parents=True,exist_ok=True)
    summary=pd.DataFrame(rows); summary.to_csv(a.outdir/'roi_cellularity_qc.csv',index=False)
    pd.concat(memberships,ignore_index=True).to_csv(a.outdir/'roi_cell_membership_blinded.csv.gz',index=False,compression='gzip')
    fig,ax=plt.subplots(figsize=(9,7)); nearby=(xy[:,0]>=3950)&(xy[:,0]<=4800)&(xy[:,1]>=2700)&(xy[:,1]<=3350)
    ax.scatter(*xy[nearby].T,s=3,c='0.75',label='Other segmented centroids',rasterized=True)
    for region,mask,poly,color in zip(REGIONS,masks,polys,['#d97732','#2584a6']):
        ax.scatter(*xy[mask].T,s=8,c=color,label=region.replace('_',' '),rasterized=True)
        ax.plot(*np.vstack([poly,poly[0]]).T,c=color,lw=2)
    ax.set(xlim=(3950,4800),ylim=(3350,2700),xlabel='Native x (um)',ylabel='Native y (um)',title='Fixed ROI cellularity QC (no cell-type labels)'); ax.set_aspect('equal');ax.legend(loc='lower left',fontsize=8);fig.tight_layout();fig.savefig(a.outdir/'roi_cellularity_map.png',dpi=180);plt.close(fig)
    report={'status':'QC_ONLY_NO_TISSUE_AREA_VALIDATION','raw_section':a.input.name,'vertices_sha256':hashlib.sha256(a.vertices.read_bytes()).hexdigest(),'cell_metadata_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'limitations':['Counts are of segmented cells, not independent H&E nuclear counts.','Geometric denominators do not establish tissue area; blank regions can include acellular tissue or non-tissue.','Do not revise regions according to observed cellularity or downstream fibroblast outcomes.','Region identities are provisional; one duct is descriptive.']}
    (a.outdir/'roi_cellularity_qc.json').write_text(json.dumps(report,indent=2)+'\n'); print(summary.to_string(index=False));print('SUCCESS (blinded QC):',a.outdir.resolve())
if __name__=='__main__':main()
