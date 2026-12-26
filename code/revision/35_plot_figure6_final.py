#!/usr/bin/env python3
"""Plot an illustrative single-duct Xenium comparison from frozen scripts 28–30.
No reclassification, ROI selection, tissue-area inference or statistical testing.
Run from PancSpatial. Python 3.8 compatible.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.path import Path as MplPath
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import tifffile

ROOT=Path('PDAC_lab_handoff/08_REVISION')
REGIONS=['candidate_panin_associated','candidate_normal_like']
RULES=['core_marker_supported','core_cluster_only','core_no_mural_flag','expanded_marker_supported','author_highmean','broad_screen']
LABELS=['Core + markers (primary)','Core clusters','Core, no mural flag','Expanded + markers','High-mean CAF score','Broad screen']
COLORS=['#C66A30','#167AA4']

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def boolean(x):
    y=x.astype(str).str.lower().map({'true':True,'false':False,'1':True,'0':False})
    require(y.notna().all(),'Invalid candidate flags: '+str(x.name));return y.astype(bool)

def image_read(path,pix):
    with tifffile.TiffFile(path) as f:
        s=f.series[0];require(s.axes=='YX','Expected a single YX morphology plane')
        h,w=s.shape
        lev=next((v for v in s.levels if v.axes=='YX' and np.prod(v.shape)<=25000000),None)
        require(lev is not None,'No safe TIFF pyramid level')
        im=lev.asarray()
    return im,w*pix/im.shape[1],h*pix/im.shape[0]

def panel_image(ax,img,sx,sy,bounds,polys,scale=200):
    l,r,t,b=bounds
    require(l>=0 and t>=0 and r<=img.shape[1]*sx and b<=img.shape[0]*sy,'Crop outside image')
    x0,x1=int(np.floor(l/sx)),int(np.ceil(r/sx));y0,y1=int(np.floor(t/sy)),int(np.ceil(b/sy))
    crop=img[y0:y1,x0:x1];lo,hi=np.percentile(crop,[1,99.5]);hi=max(hi,lo+1)
    ax.imshow(crop,cmap='gray',extent=(x0*sx,x1*sx,y1*sy,y0*sy),vmin=lo,vmax=hi,interpolation='nearest',rasterized=True)
    for reg,c in zip(REGIONS,COLORS): ax.add_patch(Polygon(polys[reg],closed=True,edgecolor=c,facecolor='none',lw=2))
    ax.set(xlim=(l,r),ylim=(b,t),aspect='equal',xlabel='Native x (µm)',ylabel='Native y (µm)')
    ax.xaxis.set_major_locator(MultipleLocator(200));ax.yaxis.set_major_locator(MultipleLocator(200))
    xx=l+0.06*(r-l);yy=b-0.055*(b-t)
    ax.plot([xx,xx+scale],[yy,yy],color='white',lw=3,solid_capstyle='butt')
    ax.text(xx+scale/2,yy-0.013*(b-t),str(scale)+' µm',color='white',ha='center',va='bottom',fontsize=8)

def tag(ax,l): ax.text(-.13,1.06,l,transform=ax.transAxes,fontsize=15,fontweight='bold',va='top')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'inputs/Xenium/extracted/PanIN1144')
    p.add_argument('--quantification',type=Path,default=ROOT/'results/xenium_mixed_duct_quantification_v1')
    p.add_argument('--vertices',type=Path,default=ROOT/'results/xenium_matched_roi_proposal_v1/provisional_roi_vertices.csv')
    p.add_argument('--registration',type=Path,default=ROOT/'results/xenium_mixed_duct_registration_v1/registration_qc.json')
    p.add_argument('--annotation',type=Path,default=ROOT/'results/xenium_final_annotation_v1/frozen_cell_fibroblast_candidates.csv.gz')
    p.add_argument('--membership',type=Path,default=ROOT/'results/xenium_roi_cellularity_qc_v1/roi_cell_membership_blinded.csv.gz')
    p.add_argument('--outdir',type=Path,default=ROOT/'results/Figure6_Xenium_v2')
    a=p.parse_args();require(not a.outdir.exists() or not any(a.outdir.iterdir()),'Output exists; specify another --outdir')
    paths={'quant_manifest':a.quantification/'SUCCESS.json','counts':a.quantification/'roi_candidate_counts.csv','contrasts':a.quantification/'roi_candidate_contrasts.csv','cells':a.quantification/'roi_cell_annotation_evidence.csv','vertices':a.vertices,'registration':a.registration,'annotation':a.annotation,'membership':a.membership,'image':a.input/'morphology_focus.ome.tif','experiment':a.input/'experiment.xenium'}
    for k,v in paths.items():require(v.is_file(),'Missing '+k+': '+str(v))
    hashes={k:sha(v) for k,v in paths.items()}
    m=json.loads(paths['quant_manifest'].read_text());r=json.loads(a.registration.read_text())
    require(m['status']=='DESCRIPTIVE_SINGLE_DUCT_GEOMETRIC_AREA_ONLY' and m['primary']==RULES[0] and m['n_ducts']==1 and m['n_patients']==1,'Unexpected quantification design')
    require(r['raw_section']==a.input.name=='PanIN1144','Unexpected raw section')
    for k,mk in [('vertices','vertices_sha256'),('annotation','annotation_sha256'),('membership','roi_membership_sha256')]:require(hashes[k]==m[mk],'Frozen input changed: '+k)
    v=pd.read_csv(a.vertices);require(set(v.region)==set(REGIONS) and set(v.raw_section)=={'PanIN1144'},'Unexpected ROI labels')
    polys={reg:v[v.region==reg].sort_values('vertex_order')[['x_um','y_um']].to_numpy() for reg in REGIONS}
    for reg,poly in polys.items():
        require(poly.shape==(4,2) and np.isfinite(poly).all(),'Invalid polygon: '+reg)
        area=abs(np.dot(poly[:,0],np.roll(poly[:,1],-1))-np.dot(poly[:,1],np.roll(poly[:,0],-1)))/2
        require(np.isclose(area,20000,atol=1e-4,rtol=0),'Unexpected polygon area')
    d=pd.read_csv(paths['cells'],dtype={'cell_id':str});q=pd.read_csv(paths['counts']);c=pd.read_csv(paths['contrasts']).set_index('rule')
    require(len(d)==70 and d.cell_id.is_unique and set(d.region)==set(REGIONS),'Unexpected joined ROI cells')
    require(len(q)==12 and not q.duplicated(['rule','region']).any() and set(q.rule)==set(RULES) and set(q.region)==set(REGIONS),'Unexpected rule table')
    require(c.index.is_unique and set(c.index)==set(RULES),'Unexpected contrast table')
    require(q.verified_tissue_area_mm2.isna().all() and np.allclose(q.geometric_area_mm2,.02,atol=1e-8,rtol=0),'Area status changed')
    require(np.isfinite(d[['x_centroid','y_centroid']].values).all(),'Invalid cell coordinates')
    for rule in RULES:d[rule]=boolean(d[rule])
    blind=pd.read_csv(a.membership,dtype={'cell_id':str})
    require(not blind.cell_id.duplicated().any() and set(zip(blind.cell_id,blind.region))==set(zip(d.cell_id,d.region)),'Blinded membership mismatch')
    frozen=pd.read_csv(a.annotation,usecols=['raw_section','cell_id','x_centroid','y_centroid']+RULES,dtype={'cell_id':str})
    frozen=frozen[frozen.raw_section=='PanIN1144'];require(len(frozen)==141029 and frozen.cell_id.is_unique,'Unexpected section membership')
    for rule in RULES:frozen[rule]=boolean(frozen[rule])
    join=d.merge(frozen,on='cell_id',validate='one_to_one',suffixes=('','_frozen'));require(len(join)==70,'Missing frozen cells')
    for rule in RULES:require((join[rule]==join[rule+'_frozen']).all(),'Frozen candidate mismatch: '+rule)
    for coord in ['x_centroid','y_centroid']:require(np.allclose(join[coord],join[coord+'_frozen'],atol=1e-7,rtol=0),'Frozen coordinate mismatch')
    for reg,n in zip(REGIONS,[43,27]):
        z=d[d.region==reg];require(len(z)==n,'Unexpected ROI cell number')
        poly=polys[reg];mask=MplPath(np.vstack([poly,poly[0]])).contains_points(frozen[['x_centroid','y_centroid']].values)
        require(set(frozen.loc[mask,'cell_id'])==set(z.cell_id),'Polygon membership differs')
        for rule in RULES:
            row=q[(q.region==reg)&(q.rule==rule)].iloc[0];k=int(z[rule].sum())
            require(row.n_segmented==n and row.n_candidate==k and np.isclose(row.proportion,k/n) and np.isclose(row.candidates_per_geometric_mm2,k/.02) and np.isclose(row.all_cells_per_geometric_mm2,n/.02),'Count table differs from frozen cells')
    for rule in RULES:
        z=q[q.rule==rule].set_index('region').loc[REGIONS];pa,no=z.iloc[0],z.iloc[1];row=c.loc[rule]
        require(row.panin_candidate_count==pa.n_candidate and row.normal_candidate_count==no.n_candidate and np.isclose(row.difference_percentage_points,100*(pa.proportion-no.proportion)) and np.isclose(row.difference_per_geometric_mm2,pa.candidates_per_geometric_mm2-no.candidates_per_geometric_mm2),'Contrast mismatch: '+rule)
        require(np.isclose(row.geometric_density_ratio,pa.n_candidate/no.n_candidate) if no.n_candidate else pd.isna(row.geometric_density_ratio),'Ratio mismatch: '+rule)
    pix=float(json.loads(paths['experiment'].read_text())['pixel_size']);require(np.isfinite(pix) and pix>0,'Invalid pixel size')
    img,sx,sy=image_read(paths['image'],pix)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','savefig.facecolor':'white'})
    fig=plt.figure(figsize=(12,10.2));gs=fig.add_gridspec(2,2,height_ratios=[1.13,1],width_ratios=[.90,1.28],left=.095,right=.98,top=.90,bottom=.20,wspace=.42,hspace=.42)
    ax=fig.add_subplot(gs[0,0]);panel_image(ax,img,sx,sy,(3900,4900,2100,3900),polys);ax.set_title('Candidate mixed duct',fontsize=10);ax.text(-.27,1.06,'A',transform=ax.transAxes,fontsize=15,fontweight='bold',va='top')
    ax=fig.add_subplot(gs[0,1]);panel_image(ax,img,sx,sy,(3950,4800,2700,3350),polys,100);tag(ax,'B');ax.set_title('Fixed sampling strips and candidate cells',fontsize=10)
    for reg,col in zip(REGIONS,COLORS):
        z=d[d.region==reg];n=z[~z[RULES[0]]];f=z[z[RULES[0]]]
        ax.scatter(n.x_centroid,n.y_centroid,s=12,facecolors='none',edgecolors='white',linewidths=.65,zorder=3)
        ax.scatter(f.x_centroid,f.y_centroid,s=39,c=col,edgecolors='white',linewidths=.7,zorder=4)
    ax.legend(handles=[Line2D([],[],color=COLORS[0],lw=2,label='Candidate PanIN-associated'),Line2D([],[],color=COLORS[1],lw=2,label='Candidate normal-like'),Line2D([],[],marker='o',color='none',markerfacecolor='#666666',markeredgecolor='white',label='Core fibroblast candidate'),Line2D([],[],marker='o',color='none',markerfacecolor='none',markeredgecolor='white',label='Other ROI cell')],loc='upper center',bbox_to_anchor=(.5,-.18),ncol=2,fontsize=7,frameon=False,labelcolor='black')
    # Make the legend's open symbol visible against the white page.
    for lh in ax.get_legend().get_lines():
        if lh.get_marker()=='o':lh.set_markeredgecolor('#555555')
    ax=fig.add_subplot(gs[1,0]);tag(ax,'C');z=q[q.rule==RULES[0]].set_index('region').loc[REGIONS];yy=np.array([1,0]);ax.barh(yy,100*z.proportion,color=COLORS,height=.44);ax.set(yticks=yy,yticklabels=['PanIN-associated','Normal-like'],xlabel='Candidate fibroblasts (% of segmented cells)',xlim=(0,max(34,float(100*z.proportion.max()+12))),ylim=(-.9,1.65));ax.set_title('Primary conservative classification',fontsize=10);ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
    for i,(_,row) in enumerate(z.iterrows()):ax.text(100*row.proportion+.65,yy[i],'{:.1f}% ({}/{})'.format(100*row.proportion,int(row.n_candidate),int(row.n_segmented)),va='center',fontsize=9)
    ax.text(0,-.23,'Equal geometric area: 0.02 mm² each\nCandidate cells: {} vs {}\nAll segmented cells: {} vs {}'.format(*[int(x) for x in z.n_candidate],*[int(x) for x in z.n_segmented]),transform=ax.transAxes,va='top',fontsize=9)
    sub=gs[1,1].subgridspec(1,2,wspace=.17,width_ratios=[1,1]);a1=fig.add_subplot(sub[0,0]);a2=fig.add_subplot(sub[0,1],sharey=a1);tag(a1,'D');y=np.arange(len(RULES))[::-1];cc=c.loc[RULES];
    for axis,vals,label in [(a1,cc.difference_percentage_points,'Difference (percentage points)'),(a2,cc.panin_candidate_count-cc.normal_candidate_count,'Difference (candidate cells)')]:
        axis.axvline(0,color='#666666',lw=.9,ls='--');axis.hlines(y,0,vals,color='#A6A6A6',lw=1.1);axis.scatter(vals,y,c=['#202020']+['#777777']*5,s=[48]+[27]*5,zorder=3);axis.set(xlabel=label,ylim=(-.65,5.65));axis.grid(axis='x',alpha=.16);axis.set_axisbelow(True)
        pad=max(abs(np.asarray(vals)))*.18+1;axis.set_xlim(min(0,min(vals))-pad,max(0,max(vals))+pad)
        if axis is a2: axis.xaxis.set_major_locator(MultipleLocator(2))
    a1.set_yticks(y);a1.set_yticklabels(LABELS,fontsize=8);a1.tick_params(axis='y',length=0);a2.tick_params(axis='y',left=False,labelleft=False);a1.set_title('Proportion',fontsize=10);a2.set_title('Candidate count',fontsize=10)
    fig.suptitle('Xenium: illustrative within-duct comparison',fontsize=16,fontweight='bold',y=.975);fig.text(.5,.943,'PanIN1144 (GSM8273023) | one duct, one patient | provisional region identities',ha='center',fontsize=10)
    fig.text(.095,.025,'Region identities inferred from published anatomy; no independent histological confirmation. Tissue area is unverified.\nDifferences = PanIN-associated minus normal-like. All six rules use the same 70 cells; no independent patient replication.',fontsize=8.5,va='bottom')
    a.outdir.mkdir(parents=True,exist_ok=True);fig.savefig(a.outdir/'Figure6_Xenium_mixed_duct.png',dpi=300,bbox_inches='tight');fig.savefig(a.outdir/'Figure6_Xenium_mixed_duct.svg',dpi=300,bbox_inches='tight');plt.close(fig)
    q.to_csv(a.outdir/'Figure6_source_counts.csv',index=False);c['difference_candidate_count']=c.panin_candidate_count-c.normal_candidate_count;c.loc[RULES].to_csv(a.outdir/'Figure6_source_contrasts.csv');v.to_csv(a.outdir/'Figure6_source_roi_vertices.csv',index=False)
    (a.outdir/'SUCCESS.json').write_text(json.dumps({'status':'DESCRIPTIVE_FIGURE_ONLY','panel_d_measure':'raw_candidate_count_difference','input_sha256':hashes,'primary':RULES[0],'n_cells':70,'n_ducts':1,'n_patients':1,'tissue_area_verified':False,'no_new_classification_or_roi_selection':True,'registration_rmse_um':r.get('landmark_rmse_um'),'registration_loo_max_error_um':r.get('loo_max_error_um')},indent=2)+'\n')
    print('Verified frozen membership and all six annotation rules.');print(q.to_string(index=False));print('SUCCESS:',a.outdir.resolve())
if __name__=='__main__':main()
