#!/usr/bin/env python3
"""Propose two equal-area tissue-side strips in Bell Fig. 6H candidate duct.
Anatomical review only. Never reads expression or fibroblast labels. Native um.
Manual straight-line approximations from 29a review; not pathology annotations.
Run from PancSpatial. Outputs do not authorize density analysis without review.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.ticker import MultipleLocator
import tifffile

ROOT=Path('PDAC_lab_handoff/08_REVISION')
# Fixed on morphology/registered published epithelial labels, without outcome access.
# Tangents point towards increasing native y. Straight lines approximate luminal lining.
WALLS=[('candidate_panin_associated', (4225.,3000.), (-24.,200.), -1, '#ff8c56'),
       ('candidate_normal_like', (4540.,3000.), (70.,200.), 1, '#46c8ed')]
LENGTH=200.; INNER=25.; OUTER=125.

def strip(center, tangent, side):
    c=np.asarray(center,dtype=float); t=np.asarray(tangent,dtype=float); t/=np.linalg.norm(t)
    n=side*np.array([t[1],-t[0]])
    a,b=c-LENGTH/2*t,c+LENGTH/2*t
    poly=np.array([a+INNER*n,b+INNER*n,b+OUTER*n,a+OUTER*n])
    area=abs(np.dot(poly[:,0],np.roll(poly[:,1],-1))-np.dot(poly[:,1],np.roll(poly[:,0],-1)))/2
    if not np.isclose(area,LENGTH*(OUTER-INNER),atol=1e-6): raise ValueError('Unexpected strip area')
    return np.array([a,b]),poly,area

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'inputs/Xenium/extracted/PanIN1144')
    p.add_argument('--registration',type=Path,default=ROOT/'results/xenium_mixed_duct_registration_v1/registration_qc.json')
    p.add_argument('--outdir',type=Path,default=ROOT/'results/xenium_matched_roi_proposal_v1')
    a=p.parse_args()
    q=json.loads(a.registration.read_text()); assert q['raw_section']==a.input.name=='PanIN1144','Wrong raw section'
    pix=float(json.loads((a.input/'experiment.xenium').read_text())['pixel_size']); assert np.isfinite(pix) and pix>0
    with tifffile.TiffFile(a.input/'morphology_focus.ome.tif') as f:
        s=f.series[0]; assert s.axes=='YX'; h,w=s.shape
        lev=next((v for v in s.levels if v.axes=='YX' and np.prod(v.shape)<=25_000_000),None)
        if lev is None: raise ValueError('No safe pyramid level')
        img=lev.asarray()
    sx,sy=w*pix/img.shape[1],h*pix/img.shape[0]
    l,r,top,bot=3950.,4800.,2700.,3350.
    assert w*pix>=r and h*pix>=bot,'Unexpected image extent'
    ix0,ix1=int(np.floor(l/sx)),int(np.ceil(r/sx)); iy0,iy1=int(np.floor(top/sy)),int(np.ceil(bot/sy))
    im=img[iy0:iy1,ix0:ix1]; extent=(ix0*sx,ix1*sx,iy1*sy,iy0*sy)
    lo,hi=np.percentile(im,[1,99.5]); hi=max(hi,lo+1)
    fig,axs=plt.subplots(1,2,figsize=(15,7),constrained_layout=True)
    for ax in axs:
        ax.imshow(im,cmap='gray',extent=extent,vmin=lo,vmax=hi,interpolation='nearest')
        ax.set(xlim=(l,r),ylim=(bot,top),xlabel='Native Xenium x (µm)',ylabel='Native Xenium y (µm)'); ax.set_aspect('equal')
        ax.xaxis.set_major_locator(MultipleLocator(100)); ax.yaxis.set_major_locator(MultipleLocator(100)); ax.xaxis.set_minor_locator(MultipleLocator(25)); ax.yaxis.set_minor_locator(MultipleLocator(25)); ax.grid(which='major',alpha=.25,color='white',lw=.4)
    axs[0].set_title('Native morphology, no labels'); axs[1].set_title('Proposed equal-area strips — review only')
    vertices=[]; info=[]; features=[]
    for name,center,tangent,side,color in WALLS:
        line,poly,area=strip(center,tangent,side)
        for j,(x,y) in enumerate(poly): vertices.append(dict(raw_section=a.input.name,region=name,vertex_order=j,x_um=x,y_um=y,status='PROVISIONAL_NOT_APPROVED'))
        axs[1].plot(*line.T,color=color,linewidth=2.2,linestyle='--')
        axs[1].add_patch(Polygon(poly,closed=True,edgecolor=color,facecolor=color,alpha=.33,lw=2))
        axs[1].plot(*np.vstack([poly,poly[0]]).T,color=color,lw=1.8,label=name.replace('_',' '))
        info.append(dict(region=name,wall_length_um=LENGTH,inner_offset_um=INNER,outer_offset_um=OUTER,geometric_area_um2=area,geometric_area_mm2=area/1e6,valid_tissue_area_mm2=None,status='PROVISIONAL_NOT_APPROVED'))
        features.append({'type':'Feature','properties':{'region':name,'units':'um','status':'PROVISIONAL_NOT_APPROVED'},'geometry':{'type':'Polygon','coordinates':[np.vstack([poly,poly[0]]).tolist()]}})
    axs[1].legend(loc='lower center',fontsize=8,framealpha=.9)
    fig.suptitle('PanIN1144 / panin09 — approximate luminal-wall anchors; no fibroblast data')
    a.outdir.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.outdir/'matched_roi_proposal.png',dpi=200); plt.close(fig)
    pd.DataFrame(vertices).to_csv(a.outdir/'provisional_roi_vertices.csv',index=False)
    pd.DataFrame(info).to_csv(a.outdir/'provisional_roi_geometry.csv',index=False)
    (a.outdir/'provisional_roi_polygons.geojson').write_text(json.dumps({'type':'FeatureCollection','features':features},indent=2)+'\n')
    report={'status':'PROVISIONAL_REVIEW_REQUIRED_NO_OUTCOMES','raw_section':a.input.name,'registration_sha256':hashlib.sha256(a.registration.read_bytes()).hexdigest(),'registration_loo_max_error_um':q.get('loo_max_error_um'),'roi_geometry':info,'limitations':['Manual straight-line approximations based on native DAPI images and published epithelial labels; neither histological diagnosis nor epithelial basement membrane independently established.','Offsets are perpendicular to approximate luminal-wall anchors, not exact histological border distances.','Polygon area is geometric area only. Confirm tissue coverage and exclude lumen, tears, artifacts and non-tissue before any tissue density calculation.','One duct is an illustrative case, not independent patient replication.','No expression, cell identity, cell counts or fibroblast outcomes read or computed.']}
    (a.outdir/'roi_proposal_qc.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2)); print('SUCCESS (proposal only):',a.outdir.resolve())
if __name__=='__main__': main()
