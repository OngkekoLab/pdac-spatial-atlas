#!/usr/bin/env python3
"""Diagnostic recovery of Bell Xenium ROI rectangles, NOT pathology labels.
Run from PancSpatial. No fibroblast outcome is inspected or quantified.
"""
import argparse
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path('PDAC_lab_handoff/08_REVISION')
XEN = ROOT / 'inputs/Xenium'

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def recover(path):
    text = path.read_text()
    # Restrict parsing to the actual coordinate list, not later usages.
    match = re.search(r'epithelial_coords\s*<-\s*list\s*\((.*?)\n\s*\)', text, re.S)
    require(match is not None, 'Cannot find epithelial_coords list')
    pairs = re.findall(r'"([xy])_([^\"]+)"\s*=\s*c\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)', match.group(1))
    def strings(name):
        m = re.search(r'\b'+name+r'\s*<-\s*c\((.*?)\)', text, re.S)
        require(m is not None, 'Missing '+name)
        return re.findall(r'"([^\"]+)"', m.group(1))
    names, fovs = strings('panin_crop_names'), strings('panin_crop_fov')
    require(len(pairs)==20 and len(names)==len(fovs)==10 and len(set(names))==10, 'Unexpected ROI list; review source')
    rows=[]
    for i,(name,fov) in enumerate(zip(names,fovs)):
        x,y=pairs[2*i:2*i+2]
        require(x[0]=='x' and y[0]=='y' and x[1]==y[1], 'Unpaired coordinate axes')
        x0,x1,y0,y1=map(float,[x[2],x[3],y[2],y[3]])
        require(x1>x0 and y1>y0, 'Invalid limits')
        rows.append(dict(crop=name, fov=fov, coordinate_name=x[1], plot_xmin=x0,plot_xmax=x1,plot_ymin=y0,plot_ymax=y1))
    return pd.DataFrame(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rmd', type=Path, default=XEN/'PanIN_carcinogeneisis_spatial_analysis/scripts/xenium_analysis/02_Pattern_Projection.Rmd')
    p.add_argument('--cells', type=Path, default=XEN/'extracted/PanIN1132/cells.csv.gz')
    p.add_argument('--pilot', type=Path, default=ROOT/'results/xenium_pilot_qc_v1/pilot_cell_qc_and_marker_evidence.csv.gz')
    p.add_argument('--morphology', type=Path, default=XEN/'extracted/PanIN1132/morphology_focus.ome.tif')
    p.add_argument('--outdir', type=Path, default=ROOT/'results/xenium_region_recovery_v1')
    a=p.parse_args()
    for path in [a.rmd,a.cells,a.pilot]: require(path.is_file(), 'Missing '+str(path))
    roi=recover(a.rmd)
    # Only coordinates and epithelial evidence are used. Do not inspect fibroblast scores.
    cols=['cell_id','x_centroid','y_centroid']
    df=pd.read_csv(a.cells,usecols=cols,dtype={'cell_id':str})
    pilot=pd.read_csv(a.pilot,usecols=['cell_id','flag_epithelial_2plus'],dtype={'cell_id':str})
    require(df.cell_id.is_unique and pilot.cell_id.is_unique and set(df.cell_id)==set(pilot.cell_id),'Cell ID mismatch')
    require(np.isfinite(df[['x_centroid','y_centroid']].values).all(),'Nonfinite centroids')
    df=df.merge(pilot,on='cell_id',validate='one_to_one')
    require(df.flag_epithelial_2plus.isin([True,False,0,1]).all(),'Invalid epithelial flag')
    x,y=df.x_centroid.values,df.y_centroid.values
    ep=df.flag_epithelial_2plus.astype(bool).values
    out=a.outdir; out.mkdir(parents=True,exist_ok=True)
    roi.to_csv(out/'author_crop_inventory.csv',index=False)
    rows=[]
    fig,axs=plt.subplots(2,2,figsize=(13,12),constrained_layout=True)
    for i,(hyp,subset) in enumerate([('coordinate_name',roi[roi.coordinate_name.str.startswith('1132_')]),('fov_comment',roi[roi.fov.eq('fov.3')])]):
        require(len(subset)>0,'Missing hypothesis crops')
        for j,orient in enumerate(['direct_xy','swapped_xy']):
            ax=axs[i,j]
            ax.scatter(x,y,s=.25,c='#c6c6c6',linewidths=0,rasterized=True)
            ax.scatter(x[ep],y[ep],s=.5,c='#344e8a',linewidths=0,rasterized=True)
            for r in subset.itertuples(index=False):
                x0,x1,y0,y1=r.plot_xmin,r.plot_xmax,r.plot_ymin,r.plot_ymax
                if orient=='swapped_xy': x0,x1,y0,y1=y0,y1,x0,x1
                m=(x>=x0)&(x<=x1)&(y>=y0)&(y<=y1)
                rows.append(dict(hypothesis=hyp,orientation=orient,crop=r.crop,fov=r.fov,coordinate_name=r.coordinate_name,xmin_um=x0,xmax_um=x1,ymin_um=y0,ymax_um=y1,n_centroids=int(m.sum()),n_epithelial_flag=int((m&ep).sum()),status='UNVERIFIED_CROP_NOT_PATHOLOGY'))
                ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='#d04b35',linewidth=1.5))
                ax.text(x0,y0,r.crop,fontsize=8,color='#9b2514',bbox=dict(facecolor='white',alpha=.85,edgecolor='none',pad=1))
            ax.set(xlabel='Xenium x (um)',ylabel='Xenium y (um)',title=hyp+' / '+orient)
            ax.set_aspect('equal'); ax.invert_yaxis()
    fig.suptitle('PanIN1132: unverified author crop assignments\nBlue = epithelial marker flag; gray = other segmented cells',fontsize=14)
    fig.savefig(out/'pilot_crop_assignment_diagnostics.png',dpi=160); plt.close(fig)
    summary=pd.DataFrame(rows); summary.to_csv(out/'pilot_crop_coverage_diagnostics.csv',index=False)
    # Inspect TIFF metadata without decompressing full-resolution fluorescence data.
    info={'path':str(a.morphology),'exists':a.morphology.is_file(),'registered_to_cells_verified':False}
    if a.morphology.is_file():
        try:
            import tifffile
            with tifffile.TiffFile(a.morphology) as t:
                info['series']=[{'shape':list(s.shape),'axes':s.axes,'levels':[list(l.shape) for l in s.levels]} for s in t.series]
                if t.ome_metadata:
                    import xml.etree.ElementTree as ET
                    pix=ET.fromstring(t.ome_metadata).find('.//{*}Pixels')
                    if pix is not None: info['ome_pixels_attributes']=dict(pix.attrib)
                s=t.series[0]
                # Only decode a small 2D pyramid level, not a huge full-size image.
                lev=next((l for l in reversed(s.levels) if l.axes=='YX' and np.prod(l.shape)<=16000000),None)
                if lev is not None:
                    img=lev.asarray(); lo,hi=np.percentile(img,[1,99.5]); fig,ax=plt.subplots(figsize=(8,8)); ax.imshow(img,cmap='gray',vmin=lo,vmax=max(hi,lo+1)); ax.set_title('Nuclear fluorescence preview (image pixels, not registered)'); ax.set_axis_off(); fig.savefig(out/'morphology_preview_unregistered.png',dpi=150); plt.close(fig)
                    info['preview_shape']=list(img.shape)
                else: info['preview_note']='No small 2D pyramid level; full image not decoded.'
        except Exception as e: info['inspection_error']=str(e)
    (out/'morphology_inventory.json').write_text(json.dumps(info,indent=2)+'\n')
    (out/'README.txt').write_text('Diagnostic only. Author plot rectangles are NOT histologic masks. Coordinate-name and FOV-comment hypotheses are shown with direct and swapped axes; neither is assumed true. These are not an exhaustive registration search. No candidate selected by marker or fibroblast outcome. No normal/PanIN region assignment, tissue area, or density. Verify original FOV cell membership and coordinate transform independently, then obtain pathology-supported tissue polygons.\n')
    print(roi.to_string(index=False)); print(summary.to_string(index=False)); print(json.dumps(info,indent=2)); print('SUCCESS:',out.resolve())
if __name__=='__main__': main()
