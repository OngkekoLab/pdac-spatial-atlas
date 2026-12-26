#!/usr/bin/env python3
"""Native-coordinate ROI review for the candidate Bell Fig. 6H mixed duct.
No fibroblast expression, calls, outcome calculations, or transferred labels.
Run from PancSpatial. The candidate window is a review aid, not an ROI.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.collections import LineCollection
import tifffile

ROOT = Path('PDAC_lab_handoff/08_REVISION')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'inputs/Xenium/extracted/PanIN1144')
    p.add_argument('--registration',type=Path,default=ROOT/'results/xenium_mixed_duct_registration_v1/registration_qc.json')
    p.add_argument('--outdir',type=Path,default=ROOT/'results/xenium_native_roi_review_v1')
    a=p.parse_args()
    q=json.loads(a.registration.read_text()); assert q['raw_section']==a.input.name=='PanIN1144', 'Unexpected section'
    pix=float(json.loads((a.input/'experiment.xenium').read_text())['pixel_size']); assert np.isfinite(pix) and pix>0
    with tifffile.TiffFile(a.input/'morphology_focus.ome.tif') as t:
        s=t.series[0]; assert s.axes=='YX', 'Expected YX image'; h,w=s.shape
        lev=next((v for v in s.levels if v.axes=='YX' and np.prod(v.shape)<=25_000_000),None)
        if lev is None: raise ValueError('No pyramid level below 25 million pixels; avoid loading full image')
        img=lev.asarray()
    sx,sy=w*pix/img.shape[1],h*pix/img.shape[0]
    assert w*pix>=4900 and h*pix>=3900, 'Unexpected image extent'
    cells=pd.read_csv(a.input/'cells.csv.gz',usecols=['cell_id','x_centroid','y_centroid'],dtype={'cell_id':str})
    assert cells.cell_id.is_unique and np.isfinite(cells[['x_centroid','y_centroid']]).all().all()
    windows={'overview':(3900,4900,2100,3900),'central_walls':(4050,4700,2700,3350)}
    a.outdir.mkdir(parents=True,exist_ok=True)
    counts={}
    for name,(l,r,top,bot) in windows.items():
        sub=cells[cells.x_centroid.between(l,r)&cells.y_centroid.between(top,bot)]
        if len(sub)==0: raise ValueError('No cells in '+name)
        counts[name]=len(sub)
        ix0,ix1=int(np.floor(l/sx)),int(np.ceil(r/sx)); iy0,iy1=int(np.floor(top/sy)),int(np.ceil(bot/sy))
        im=img[iy0:iy1,ix0:ix1]; extent=(ix0*sx,ix1*sx,iy1*sy,iy0*sy)
        lo,hi=np.percentile(im,[1,99.5]); hi=max(hi,lo+1)
        fig,axs=plt.subplots(1,2,figsize=(14,10 if name=='overview' else 7.5),constrained_layout=True)
        for ax in axs:
            ax.imshow(im,cmap='gray',extent=extent,vmin=lo,vmax=hi,interpolation='nearest')
            ax.set(xlim=(l,r),ylim=(bot,top),xlabel='Native Xenium x (µm)',ylabel='Native Xenium y (µm)'); ax.set_aspect('equal')
            ax.xaxis.set_major_locator(MultipleLocator(100)); ax.yaxis.set_major_locator(MultipleLocator(100))
            ax.xaxis.set_minor_locator(MultipleLocator(25)); ax.yaxis.set_minor_locator(MultipleLocator(25))
            ax.grid(which='major',alpha=.35,color='white',linewidth=.5); ax.grid(which='minor',alpha=.15,color='white',linewidth=.3)
        axs[0].set_title('Nuclear morphology — review tissue and lumen')
        axs[1].scatter(sub.x_centroid,sub.y_centroid,s=1.0,c='cyan',alpha=.45,linewidths=0)
        # Plot native nuclear contours in the central zoom. No expression-based identities.
        b=a.input/'nucleus_boundaries.csv.gz'
        if name=='central_walls' and b.is_file():
            parts=[]; ids=set(sub.cell_id)
            for chunk in pd.read_csv(b,usecols=['cell_id','vertex_x','vertex_y'],dtype={'cell_id':str},chunksize=250000):
                z=chunk[chunk.cell_id.isin(ids)]
                if len(z): parts.append(z)
            if parts:
                seg=pd.concat(parts,ignore_index=True); lines=[]
                for _,g in seg.groupby('cell_id',sort=False):
                    xy=g[['vertex_x','vertex_y']].to_numpy(float)
                    if len(xy)>2 and np.isfinite(xy).all(): lines.append(np.vstack([xy,xy[0]]))
                axs[1].add_collection(LineCollection(lines,colors='orange',linewidths=.35,alpha=.6))
        axs[1].set_title('Native cell centroids / nuclear outlines')
        fig.suptitle('PanIN1144 | '+name+' | anatomical review only — no region labels or fibroblast outcomes')
        fig.savefig(a.outdir/(name+'_native_review.png'),dpi=200); plt.close(fig)
    report={'status':'REVIEW_ONLY_NO_REGION_ASSIGNMENT','raw_section':a.input.name,'pyramid_pixel_size_um':[sx,sy],'review_windows_um':windows,'centroids_in_windows':counts,'registration_landmark_rmse_um':q.get('landmark_rmse_um'),'registration_loo_max_um':q.get('loo_max_error_um'),'note':'Review window is not an ROI. DAPI does not establish histological diagnosis or tissue area. Region polygons and valid tissue areas must be independently reviewed before outcomes.'}
    (a.outdir/'native_roi_review.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2)); print('SUCCESS:',a.outdir.resolve())
if __name__=='__main__': main()
