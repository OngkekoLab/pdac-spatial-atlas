#!/usr/bin/env python3
"""Provisional landmark registration of published Bell Fig 6H to PanIN1144.
No fibroblast outcomes or transferred pathology labels. Reference pixels are in
an enlarged crop of a low-resolution screenshot; landmark locations are manual
and approximate, not independent ground truth. Run from PancSpatial.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import tifffile
from scipy.ndimage import map_coordinates

ROOT = Path('PDAC_lab_handoff/08_REVISION')

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def fit(src, dst):
    # Normalize for numerical conditioning; return direct affine coefficients.
    design = np.column_stack((src, np.ones(len(src))))
    require(np.linalg.matrix_rank(design) == 3, 'Landmarks are collinear')
    return np.linalg.lstsq(design, dst, rcond=None)[0]

def transform(points, coef):
    return np.column_stack((points, np.ones(len(points)))) @ coef

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'inputs/Xenium/extracted/PanIN1144')
    p.add_argument('--reference',type=Path,default=ROOT/'inputs/Xenium/registration_27/bell_fig6h_reference.png')
    p.add_argument('--landmarks',type=Path,default=ROOT/'inputs/Xenium/registration_27/mixed_duct_landmarks.csv')
    p.add_argument('--outdir',type=Path,default=ROOT/'results/xenium_mixed_duct_registration_v1')
    a=p.parse_args()
    require(a.input.name=='PanIN1144','The supplied seed landmarks refer only to raw PanIN1144')
    a.outdir.mkdir(parents=True,exist_ok=True)
    ref=np.array(Image.open(a.reference).convert('RGB'))
    require(ref.shape[:2]==(480,960),'Reference must be the supplied 960x480 pixel image')
    L=pd.read_csv(a.landmarks)
    cols=['figure_x_px','figure_y_px','xenium_x_um','xenium_y_um']
    require(len(L)>=6 and L.landmark_id.is_unique and np.isfinite(L[cols].values).all(),'Need >=6 unique finite landmarks')
    src=L[cols[:2]].to_numpy(float); dst=L[cols[2:]].to_numpy(float)
    require(((src>=0)&(src<np.array([960,480]))).all(),'Reference landmark out of bounds')
    coef=fit(src,dst); pred=transform(src,coef)
    linear=coef[:2]; require(abs(np.linalg.det(linear))>1e-8,'Singular affine transform')
    # Nominal geometry after counterclockwise rotation: u corresponds to y; v to -x.
    require(linear[0,1]>0 and linear[1,0]<0,'Affine orientation inconsistent with rotated candidate')
    loo=[]
    for i in range(len(L)):
        k=np.arange(len(L))!=i
        loo.append(float(np.linalg.norm(transform(src[i:i+1],fit(src[k],dst[k]))[0]-dst[i])))
    err=np.linalg.norm(pred-dst,axis=1)
    L['fitted_x_um']=pred[:,0]; L['fitted_y_um']=pred[:,1]; L['residual_um']=err; L['leave_one_out_error_um']=loo
    L.to_csv(a.outdir/'landmark_alignment_qc.csv',index=False)
    # Read pyramidal morphology without decompressing the full-resolution slide.
    pix=float(json.loads((a.input/'experiment.xenium').read_text())['pixel_size'])
    require(np.isfinite(pix) and pix>0,'Invalid pixel size')
    with tifffile.TiffFile(a.input/'morphology_focus.ome.tif') as t:
        ser=t.series[0]; require(ser.axes=='YX','Expected single-channel YX morphology')
        h,w=ser.shape; lev=next((l for l in ser.levels if l.axes=='YX' and np.prod(l.shape)<=25_000_000),None)
        require(lev is not None,'No suitable small TIFF pyramid level')
        img=lev.asarray()
        if t.ome_metadata:
            import xml.etree.ElementTree as ET
            pp=ET.fromstring(t.ome_metadata).find('.//{*}Pixels')
            if pp is not None:
                for key in ('PhysicalSizeX','PhysicalSizeY'):
                    if key in pp.attrib: require(np.isclose(float(pp.attrib[key]),pix),'OME scale differs from experiment pixel size')
    W,H=w*pix,h*pix; require(W>=4800 and H>=3800,'Image does not contain candidate crop')
    sx,sy=W/img.shape[1],H/img.shape[0]
    # Extend crop slightly to reveal possible clipping by publication image.
    bounds=(3900.,4900.,2100.,3900.)
    l,r,t,b=bounds
    c0,c1=max(0,int(np.floor(l/sx))),min(img.shape[1],int(np.ceil(r/sx)))
    r0,r1=max(0,int(np.floor(t/sy))),min(img.shape[0],int(np.ceil(b/sy)))
    crop=img[r0:r1,c0:c1]; extent=(c0*sx,c1*sx,r1*sy,r0*sy)
    lo,hi=np.percentile(crop,[1,99.5]); hi=max(hi,lo+1)
    # Pixel centers in native coordinates; invert fitted affine to sample published image.
    yy,xx=np.meshgrid((np.arange(r0,r1)+.5)*sy,(np.arange(c0,c1)+.5)*sx,indexing='ij')
    uv=(np.stack((xx,yy),axis=-1)-coef[2])@np.linalg.inv(linear)
    inside=(uv[...,0]>=0)&(uv[...,0]<ref.shape[1]-1)&(uv[...,1]>=0)&(uv[...,1]<ref.shape[0]-1)
    warped=np.stack([map_coordinates(ref[...,j].astype(float)/255.,[uv[...,1],uv[...,0]],order=1,mode='constant',cval=0.) for j in range(3)],axis=-1)
    cells=pd.read_csv(a.input/'cells.csv.gz',usecols=['cell_id','x_centroid','y_centroid','transcript_counts'],dtype={'cell_id':str})
    require(cells.cell_id.is_unique and np.isfinite(cells[['x_centroid','y_centroid']].values).all(),'Bad cell coordinates or IDs')
    mask=cells.x_centroid.between(l,r)&cells.y_centroid.between(t,b)
    sub=cells.loc[mask].copy(); require(len(sub)>0,'No centroids in candidate crop')
    coords=sub[['x_centroid','y_centroid']].to_numpy(float); puv=(coords-coef[2])@np.linalg.inv(linear)
    sub['figure_x_px']=puv[:,0]; sub['figure_y_px']=puv[:,1]
    sub['inside_reference_rectangle']=(puv[:,0]>=0)&(puv[:,0]<ref.shape[1])&(puv[:,1]>=0)&(puv[:,1]<ref.shape[0])
    sub['registration_status']='PROVISIONAL_NO_CELL_LABEL_TRANSFER'
    sub.to_csv(a.outdir/'candidate_cells_projected_to_figure.csv.gz',index=False,compression='gzip')
    # Nuclear boundaries: local check of nominal morphology-coordinate overlay only.
    # Do not plot expression or use fibroblast markers to optimize registration.
    boundary=a.input/'nucleus_boundaries.csv.gz'; seg=None
    if boundary.exists():
        seg=pd.read_csv(boundary,usecols=['cell_id','vertex_x','vertex_y'],dtype={'cell_id':str})
        ids=sub.cell_id.to_numpy(); rng=np.random.default_rng(123)
        ids=rng.choice(ids,size=min(350,len(ids)),replace=False)
        seg=seg[seg.cell_id.isin(ids)]
    fig,ax=plt.subplots(2,2,figsize=(13,12),constrained_layout=True)
    q=ax[0,0]; q.imshow(ref); q.scatter(src[:,0],src[:,1],s=35,facecolors='none',edgecolors='white')
    for i,z in enumerate(src): q.annotate(str(L.landmark_id.iloc[i]),z,color='white',fontsize=8,xytext=(5,4),textcoords='offset points')
    q.set(title='Published Fig. 6H (enlarged screenshot)',xlabel='Reference x (px)',ylabel='Reference y (px)')
    for q in (ax[0,1],ax[1,0],ax[1,1]):
        q.imshow(crop,cmap='gray',extent=extent,vmin=lo,vmax=hi,interpolation='nearest')
        q.set(xlim=(l,r),ylim=(b,t),xlabel='Native x (µm)',ylabel='Native y (µm)'); q.set_aspect('equal')
    q=ax[0,1]; q.scatter(dst[:,0],dst[:,1],s=30,facecolors='none',edgecolors='cyan',label='Seed anatomy'); q.scatter(pred[:,0],pred[:,1],marker='+',c='orange',label='Fitted')
    for i,z in enumerate(dst):
        q.plot([z[0],pred[i,0]],[z[1],pred[i,1]],color='orange',lw=.8); q.annotate(str(L.landmark_id.iloc[i]),z,color='cyan',fontsize=8,xytext=(4,4),textcoords='offset points')
    q.set_title('Landmark fit on native morphology'); q.legend(loc='upper right',fontsize=8)
    q=ax[1,0]; q.imshow(warped,extent=extent,alpha=.55*inside,interpolation='nearest'); q.set_title('Provisional overlay — no label transfer')
    q=ax[1,1]; q.scatter(coords[:,0],coords[:,1],s=.45,c='cyan',alpha=.30,linewidths=0)
    if seg is not None:
        for _,g in seg.groupby('cell_id',sort=False):
            v=g[['vertex_x','vertex_y']].to_numpy(); v=np.vstack((v,v[0])); q.plot(v[:,0],v[:,1],c='orange',lw=.45,alpha=.75)
    q.set_title('Native centroids and sampled nuclear boundaries')
    fig.suptitle('PanIN1144 / panin09 — provisional anatomy registration',fontsize=15)
    fig.savefig(a.outdir/'mixed_duct_registration_diagnostics.png',dpi=180); plt.close(fig)
    report={'status':'PROVISIONAL_REVIEW_REQUIRED_NO_CELL_LABEL_TRANSFER','raw_section':a.input.name,'reference_sha256':hashlib.sha256(a.reference.read_bytes()).hexdigest(),'landmark_sha256':hashlib.sha256(a.landmarks.read_bytes()).hexdigest(),'n_landmarks':len(L),'affine_figure_xy1_to_xenium_xy':coef.tolist(),'landmark_rmse_um':float(np.sqrt(np.mean(err**2))),'max_residual_um':float(max(err)),'loo_median_error_um':float(np.median(loo)),'loo_max_error_um':float(max(loo)),'native_pixel_size_um':pix,'pyramid_pixel_size_um':[sx,sy],'n_crop_cells':len(sub),'n_projected_inside_reference':int(sub.inside_reference_rectangle.sum()),'n_sampled_nuclear_boundaries':int(seg.cell_id.nunique()) if seg is not None else 0,'limitations':['Landmarks were manually approximated from a screenshot and diagnostic plot; residuals are not independent accuracy estimates.','Published figure is low resolution and shows plotted cell labels, not registered H&E.','No cell labels, tissue area, or density comparisons are produced.','Nominal DAPI registration requires visual review of nuclear outlines.']}
    (a.outdir/'registration_qc.json').write_text(json.dumps(report,indent=2)+'\n')
    print(L.to_string(index=False)); print(json.dumps(report,indent=2)); print('SUCCESS (provisional):',a.outdir.resolve())

if __name__=='__main__': main()
