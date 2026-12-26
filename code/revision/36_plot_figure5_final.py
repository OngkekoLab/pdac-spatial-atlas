#!/usr/bin/env python3
"""Figure 5 from archived histology and expression results. Python 3.8+.
No model refitting or inferential testing. Run from PancSpatial.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BLUE='#376b8e'; TEAL='#397f78'; GOLD='#b17a42'; INK='#20313e'
COLORS={'Bell':BLUE,'Elhossiny':TEAL,'Lyman':GOLD}
IDS={'Bell_P01':'B1','Bell_P02':'B2','Bell_P03':'B3','Bell_P04':'B4','Donor_3':'E1','Donor_4':'E2','Donor_9':'E3','Donor_19':'E4'}
HIST=[('acini','Acinar'),('islets','Endocrine'),('normal_epithelium','Ductal normal'),('panin','Ductal metaplastic'),('pdac','Malignant epithelial')]
MARK=[('fibroblast_identity','Fibroblast'),('myeloid_identity','Myeloid'),('acinar_identity','Acinar'),('endothelial_identity','Endothelial'),('ductal_identity','Ductal')]
PROG=[('fibroblast_identity','Fibroblast identity'),('myeloid_identity','Myeloid identity'),('inflammatory_program','Inflammatory'),('contractile_program','Contractile'),('antigen_presentation_program','Antigen presentation'),('myeloid_inflammatory_program','Myeloid inflammatory'),('myeloid_scavenger_program','Myeloid scavenger'),('acinar_identity','Acinar identity'),('endothelial_identity','Endothelial identity'),('ductal_identity','Ductal identity')]

def compare(a,b,keys,cols):
    t=a.merge(b,on=keys,how='outer',validate='one_to_one',indicator=True,suffixes=('_a','_b'))
    if not t['_merge'].eq('both').all(): raise ValueError('Summary keys differ: '+str(keys))
    for c in cols:
        if not np.allclose(t[c+'_a'],t[c+'_b'],rtol=1e-9,atol=1e-10,equal_nan=True): raise ValueError('Summary mismatch '+c)
    return len(t)

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path,default=Path('PDAC_lab_handoff'));ap.add_argument('--out',type=Path);a=ap.parse_args()
    r=a.root/'08_REVISION/results'; out=a.out or a.root/'08_REVISION/figures/Figure5_v2';assert not out.exists() or not any(out.iterdir()), 'Choose a new --out directory';out.mkdir(parents=True,exist_ok=True)
    h=pd.read_csv(r/'histology_concordance_v1/histology_concordance_by_section.csv'); hs=pd.read_csv(r/'histology_concordance_v1/histology_concordance_descriptive_summary.csv'); h=h[h.status.eq('ok')].copy()
    hk=['dataset_id','histology_category','cell2location_population','correspondence','abundance_scale']
    hc=h.groupby(hk).spearman_rho.agg(n_sections='count',median_rho='median',min_rho='min',max_rho='max').reset_index()
    nh=compare(hc,hs,hk,['n_sections','median_rho','min_rho','max_rho']);h['cohort']=h.dataset_id.map({'GSE254829':'Bell','GSE294669':'Lyman'})
    if h.cohort.isna().any() or h.duplicated(hk+['sample_id']).any():raise ValueError('Unexpected histology rows')
    scores=[];markers=[];coverage=[];summaries=[]; ns=0
    for c,folder in [('Bell','bell_lesion_expression_v1'),('Elhossiny','elhossiny_lesion_expression_v1')]:
        p=r/folder; d=pd.read_csv(p/'paired_program_scores.csv'); s=pd.read_csv(p/'program_summary.csv'); m=pd.read_csv(p/'marker_concordance.csv'); v=pd.read_csv(p/'panel_coverage.csv')
        if d.duplicated(['patient','panel']).any() or not np.allclose(d.panin_score-d.duct_score,d.delta,atol=1e-10):raise ValueError('Invalid paired score differences')
        if m.duplicated(['sample_id','panel','abundance_scale']).any():raise ValueError('Duplicate marker rows')
        calc=d.groupby('panel').agg(n=('patient','nunique'),median_delta=('delta','median'),n_positive=('delta',lambda x:(x>0).sum()),median_adjusted=('adjusted_delta','median'),n_adjusted=('adjusted_delta','count'),median_pseudobulk=('pseudobulk_delta','median'),n_overlap=('overlap_delta','count'),median_overlap=('overlap_delta','median')).reset_index()
        ns+=compare(calc,s,['panel'],[x for x in calc.columns if x!='panel'])
        for df,arr in [(d,scores),(s,summaries),(m,markers),(v,coverage)]:df['cohort']=c;arr.append(df)
    d=pd.concat(scores,ignore_index=True);m=pd.concat(markers,ignore_index=True);v=pd.concat(coverage,ignore_index=True,sort=False);s=pd.concat(summaries,ignore_index=True)
    assert set(d.patient)==set(IDS), 'Unexpected patient identities'
    d['display_id']=d.patient.map(IDS)
    # Same panels as the archived cross-cohort table; verify shared values.
    cross=pd.read_csv(r/'elhossiny_lesion_expression_v1/cross_cohort_program_scores.csv'); ck=['cohort','patient','sample_id','panel']; shared=d.merge(cross[ck],on=ck,validate='one_to_one')
    nc=compare(shared,cross,ck,['delta','adjusted_delta','pseudobulk_delta','overlap_delta'])
    for df,name in [(h,'histology_section_correlations'),(hs,'histology_summary'),(m,'marker_section_correlations'),(d,'paired_program_scores'),(s,'program_summary'),(v,'panel_coverage')]:df.to_csv(out/('Figure5_'+name+'.csv'),index=False)
    ms=m.groupby(['cohort','panel','abundance_scale']).spearman_rho.agg(n_sections='count',median_rho='median',min_rho='min',max_rho='max').reset_index();ms.to_csv(out/'Figure5_marker_summary.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','axes.titleweight':'bold','axes.labelcolor':INK,'text.color':INK,'xtick.color':'#334554','ytick.color':'#334554'})
    def save(fig,name):
        for ext in ['png','svg']:fig.savefig(out/(name+'.'+ext),dpi=300,bbox_inches='tight',pad_inches=.12,facecolor='white')
        plt.close(fig)
    def plot(ax,data,key,rows,value,cohorts,title,xlabel,counts=False,lim=None,patient_labels=False):
        ax.set_title(title,loc='left',fontsize=11,pad=10);ax.axvline(0,color='#829099',ls='--',lw=.8,zorder=1)
        for i,(k,lbl) in enumerate(rows):
            for j,c in enumerate(cohorts):
                g=data[(data[key]==k)&(data.cohort==c)].sort_values('sample_id');x=g[value].dropna().to_numpy(); y=i+(-.17 if j==0 else .17);col=COLORS[c]
                if not len(x):
                    if counts:ax.text(.99,y,'—',ha='right',va='center',color=col,fontsize=7,transform=ax.get_yaxis_transform())
                    continue
                if patient_labels:
                    g=g[g[value].notna()].sort_values('display_id'); x=g[value].to_numpy(); y=i+(-.235 if j==0 else .235)
                    ys=y+np.linspace(-.17,.17,len(x))
                    ax.scatter(x,ys,s=25,c=col,edgecolors='white',linewidths=.5,zorder=3)
                    for xx,yy,lab in zip(x,ys,g.display_id):
                        ax.annotate(lab,(xx,yy),xytext=(4,0),textcoords='offset points',ha='left',va='center',fontsize=7,color=col,bbox=dict(facecolor='white',edgecolor='none',pad=.2,alpha=.9),zorder=5)
                else:
                    ax.scatter(x,y+np.linspace(-.065,.065,len(x)),s=25,c=col,edgecolors='white',linewidths=.5,zorder=3)
                ax.vlines(np.median(x),y-.105,y+.105,color=col,lw=2.5,zorder=4)
                if counts:ax.text(.99,y,str(len(x)),ha='right',va='center',color=col,fontsize=7,transform=ax.get_yaxis_transform())
        ax.set_yticks(range(len(rows)));ax.set_yticklabels([x[1] for x in rows]);ax.set_ylim(len(rows)-.5,-.5);ax.tick_params(axis='y',length=0);ax.set_xlabel(xlabel);ax.grid(axis='x',alpha=.16);ax.set_axisbelow(True)
        if lim:ax.set_xlim(*lim)
    def legend(fig,cohorts,y):
        fig.legend(handles=[Line2D([0],[0],marker='o',ls='none',color=COLORS[c],label=c) for c in cohorts]+[Line2D([0],[0],marker='|',markersize=11,markeredgewidth=2,ls='none',color='#555555',label='Cohort median')],loc='upper center',bbox_to_anchor=(.5,y),ncol=len(cohorts)+1,frameon=False)
    fig,axs=plt.subplots(2,2,figsize=(12.8,10.2));fig.subplots_adjust(left=.17,right=.96,top=.88,bottom=.12,wspace=.58,hspace=.50)
    legend(fig,['Bell','Lyman','Elhossiny'],.97)
    plot(axs[0,0],h[h.abundance_scale.eq('relative')],'histology_category',HIST,'spearman_rho',['Bell','Lyman'],'A   Histology–abundance concordance','Spearman correlation (ρ)',True,(-.25,1.10))
    plot(axs[0,1],m[m.abundance_scale.eq('relative')],'panel',MARK,'spearman_rho',['Bell','Elhossiny'],'B   Marker–abundance concordance','Spearman correlation (ρ)',True,(-.25,1.10))
    rows=PROG[:4]
    vals=d[d.panel.isin([k for k,l in rows])][['delta','adjusted_delta']].to_numpy(); low=min(-.1,np.nanmin(vals)); high=max(.1,np.nanmax(vals)); lim=(low-.08*(high-low),high+.19*(high-low))
    plot(axs[1,0],d,'panel',rows,'delta',['Bell','Elhossiny'],'C   Unadjusted regional expression','PanIN − duct (log1p CP10K score)',False,lim,True)
    plot(axs[1,1],d,'panel',rows,'adjusted_delta',['Bell','Elhossiny'],'D   Covariate-adjusted regional expression','PanIN coefficient (log1p CP10K score)',False,lim,True)
    fig.text(.5,.035,'A–B: points = sections; right-hand numbers = evaluable sections. C–D: labels identify the same individuals as Figures 3–4 (4 per cohort).\nExpression scores and deconvolution share RNA inputs; neither measures cell density independently.',ha='center',fontsize=8,color='#455762')
    save(fig,'Figure5_histology_expression_corroboration')
    fig,axs=plt.subplots(1,2,figsize=(12,6.6));fig.subplots_adjust(left=.18,right=.97,top=.86,bottom=.15,wspace=.65);legend(fig,['Bell','Elhossiny'],.97)
    plot(axs[0],d,'panel',PROG,'delta',['Bell','Elhossiny'],'A   All available program scores','PanIN − duct (log1p CP10K score)',True)
    plot(axs[1],d,'panel',PROG,'adjusted_delta',['Bell','Elhossiny'],'B   All adjusted program scores','PanIN coefficient (log1p CP10K score)',True)
    # Reserve room for right-column n annotations.
    for ax in axs:
        lo,hi=ax.get_xlim();ax.set_xlim(lo,hi+.15*(hi-lo))
    fig.text(.5,.045,'Right-hand numbers = evaluable individuals; dash = unavailable panel.\nAntigen presentation and ductal identity were not evaluable in Elhossiny with the archived matched panels.',ha='center',fontsize=8,color='#455762')
    save(fig,'Figure5S_all_expression_programs')
    (out/'README.txt').write_text('Source: archived results only. '+str(nh)+' histology summary rows, '+str(ns)+' expression summary rows, '+str(nc)+' cross-cohort program rows verified. Histological correlations use annotated area/coverage and estimated abundance; not cell density. Relative marker correlations use same transcriptomic inputs as deconvolution. Histology and marker points represent sections, not independent patients. Expression scores are mean natural log1p CP10K across panel genes. Bell uses retained matrix genes for normalization; Elhossiny uses original Spatial counts. Adjusted within-section OLS includes log1p depth, log1p detected genes and corresponding inferred fraction. Descriptive only, possible mediator adjustment. Compare directions, not cross-cohort magnitude. No Xenium results included.\n')
    print('Verified histology summaries:',nh,'expression summaries:',ns,'cross-cohort score rows:',nc);print('SUCCESS:',out)

if __name__=='__main__':main()
