#!/usr/bin/env python3
"""Compare author panin09 crop in both candidate raw sections; no fibroblast outcome.
Run from PancSpatial. Image overlay uses nominal physical scale, not verified registration.
"""
import argparse, json, gzip, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import mmread
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import tifffile
ROOT=Path('PDAC_lab_handoff/08_REVISION')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'inputs/Xenium/extracted')
    p.add_argument('--inventory',type=Path,default=ROOT/'results/xenium_region_recovery_v1/author_crop_inventory.csv')
    p.add_argument('--outdir',type=Path,default=ROOT/'results/xenium_mixed_duct_diagnostics_v1')
    a=p.parse_args(); a.outdir.mkdir(parents=True,exist_ok=True)
    r=pd.read_csv(a.inventory).query("crop == 'panin09'")
    if len(r)!=1: raise ValueError('Expected exactly one panin09 crop')
    x0,x1,y0,y1=r.iloc[0][['plot_xmin','plot_xmax','plot_ymin','plot_ymax']].astype(float)
    rows=[]
    for s in ['PanIN1134','PanIN1144']:
        d=a.input/s; m=d/'cell_feature_matrix'
        c=pd.read_csv(d/'cells.csv.gz',usecols=['cell_id','x_centroid','y_centroid','transcript_counts'],dtype={'cell_id':str})
        f=pd.read_csv(m/'features.tsv.gz',sep='\t',header=None,dtype=str)
        b=pd.read_csv(m/'barcodes.tsv.gz',sep='\t',header=None,dtype=str)[0]
        if not c.cell_id.is_unique or not b.is_unique or set(b)!=set(c.cell_id): raise ValueError('Cell ID mismatch '+s)
        c=c.set_index('cell_id').loc[b]; x=c.x_centroid.to_numpy(); y=c.y_centroid.to_numpy()
        if not np.isfinite(np.c_[x,y]).all(): raise ValueError('Nonfinite coordinates '+s)
        with gzip.open(m/'matrix.mtx.gz','rb') as h: X=mmread(h).tocsr()
        if X.shape!=(len(f),len(b)): raise ValueError('Matrix dimension mismatch '+s)
        X.sum_duplicates(); X.eliminate_zeros()
        genes=f.iloc[:,1]; isgene=f.iloc[:,2].eq('Gene Expression')
        ep=isgene & genes.isin(['EPCAM','KRT7','KRT8','CDH1'])
        pn=isgene & genes.isin(['MUC5AC','TFF1','TFF2','CEACAM6'])
        if ep.sum()!=4 or pn.sum()!=4: raise ValueError('Missing/duplicate epithelial markers '+s)
        e=np.asarray((X[ep.to_numpy(),:]>0).sum(axis=0)).ravel()>=2
        score=np.asarray(X[pn.to_numpy(),:].sum(axis=0)).ravel(); del X
        pix=float(json.loads((d/'experiment.xenium').read_text())['pixel_size'])
        with tifffile.TiffFile(d/'morphology_focus.ome.tif') as t:
            ser=t.series[0]
            if ser.axes!='YX': raise ValueError('Unexpected image axes '+s)
            h,w=ser.shape
            if t.ome_metadata:
                pxml=ET.fromstring(t.ome_metadata).find('.//{*}Pixels')
                if pxml is not None:
                    for k in ['PhysicalSizeX','PhysicalSizeY']:
                        if k in pxml.attrib and not np.isclose(float(pxml.attrib[k]),pix): raise ValueError('Physical scale mismatch '+s)
            lev=next((l for l in ser.levels if l.axes=='YX' and np.prod(l.shape)<=5000000),None)
            if lev is None: raise ValueError('No suitable small image pyramid level '+s)
            img=lev.asarray()
        W,H=w*pix,h*pix
        inbounds=(x>=0)&(x<=W)&(y>=0)&(y<=H)
        lo,hi=np.percentile(img,[1,99.5]); hi=max(hi,lo+1)
        fig,ax=plt.subplots(2,3,figsize=(15,10),constrained_layout=True)
        for i,(orient,rect) in enumerate([('direct_xy',(x0,x1,y0,y1)),('swapped_xy',(y0,y1,x0,x1))]):
            l,r,t,bottom=rect; mask=(x>=l)&(x<=r)&(y>=t)&(y<=bottom)
            rows.append(dict(raw_section=s,orientation=orient,xmin_um=l,xmax_um=r,ymin_um=t,ymax_um=bottom,n_cells=int(mask.sum()),n_epithelial_flag=int((mask&e).sum()),fraction_centroids_in_image=float(inbounds.mean()),status='UNVERIFIED_NOT_PATHOLOGY'))
            for j in [0,1]:
                axy=ax[i,j]; axy.imshow(img,cmap='gray',extent=(0,W,H,0),vmin=lo,vmax=hi,interpolation='nearest')
                axy.add_patch(Rectangle((l,t),r-l,bottom-t,fill=False,edgecolor='orange',linewidth=1.3))
                if j==1: axy.scatter(x[mask&e],y[mask&e],s=1,c='#44d4ff',alpha=.65,linewidths=0)
                if j==0: axy.set(xlim=(0,W),ylim=(H,0),title=orient+' / nominal morphology')
                else: axy.set(xlim=(l,r),ylim=(bottom,t),title='Crop + epithelial flag (cyan)')
            axy=ax[i,2]; axy.scatter(x[mask],y[mask],s=2,c='#cccccc',linewidths=0)
            sel=mask&(score>0); axy.scatter(x[sel],y[sel],s=3,c=score[sel],cmap='viridis',vmin=0,vmax=max(1,float(np.quantile(score[sel],.98))) if sel.any() else 1,linewidths=0)
            axy.set(xlim=(l,r),ylim=(bottom,t),title='PanIN-associated transcripts (not diagnosis)')
            for axy in ax[i]: axy.set_aspect('equal'); axy.set_xlabel('x (µm)'); axy.set_ylabel('y (µm)')
        fig.suptitle(s+' / candidate panin09 crop — registration and region labels UNVERIFIED')
        fig.savefig(a.outdir/(s+'_panin09_diagnostics.png'),dpi=150); plt.close(fig)
    df=pd.DataFrame(rows); df.to_csv(a.outdir/'panin09_candidate_coverage.csv',index=False)
    print(df.to_string(index=False)); print('SUCCESS:',a.outdir.resolve())
if __name__=='__main__': main()
