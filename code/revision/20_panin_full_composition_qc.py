#!/usr/bin/env python3
"""Report existing paired lesion results, QC and exploratory sign tests. Python 3.8+.
Run from PancSpatial; no model fitting or modification of archived results.
"""
import argparse, math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

COHORTS=['Bell test','Elhossiny discovery']
COLORS=['#35688B','#328477']
TARGETS=['Combined_fibroblast','Combined_myeloid','Endothelial','B_cell','T_cell','Dendritic','Plasma']
LABELS=['Fibroblasts','Myeloid','Endothelial','B cells','T cells','Dendritic cells','Plasma cells']
KEY=['cohort','patient','metric','target']

def summarize(d,keys):
    return d.groupby(keys,as_index=False).agg(n=('delta','size'),median=('delta','median'),minimum=('delta','min'),maximum=('delta','max'),negative=('delta',lambda v:int((v<0).sum())),positive=('delta',lambda v:int((v>0).sum())),zero=('delta',lambda v:int((v==0).sum())))

def signrow(name,d):
    neg=int((d.delta<0).sum()); pos=int((d.delta>0).sum()); n=neg+pos
    p=min(1.,2*sum(math.comb(n,i) for i in range(min(neg,pos)+1))/2**n) if n else np.nan
    row=dict(endpoint=name,n=n,negative=neg,positive=pos,zero=len(d)-n,nominal_exact_two_sided_p=p)
    for cohort in COHORTS:
        v=d.loc[d.cohort.eq(cohort),'delta']; row[cohort+'_negative']=int((v<0).sum()); row[cohort+'_positive']=int((v>0).sum())
    return row

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--project',type=Path,default=Path.cwd()); p.add_argument('--robustness',type=Path); p.add_argument('--out',type=Path); a=p.parse_args()
    rev=a.project/'PDAC_lab_handoff/08_REVISION'; r=rev/'results'; rob=a.robustness or r/'panin_compositional_robustness_v1'; out=a.out or r/'panin_full_composition_qc_v1'
    if out.exists(): p.error('Output exists; use --out with a new directory')
    d=pd.read_csv(rob/'patient_contrasts.csv'); s=pd.read_csv(rob/'section_contrasts.csv'); cov=pd.read_csv(rob/'region_coverage.csv'); base=pd.read_csv(r/'biological_integration_reproduced_v1/biological_integration_v1/cross_cohort_patient_contrasts.csv')
    assert not d.duplicated(KEY).any() and np.isfinite(d[['normal','panin','delta']]).all().all()
    np.testing.assert_allclose(d.panin-d.normal,d.delta,atol=1e-10,rtol=0)
    use=s[(s.n_normal_connected>=10)&(s.n_panin_connected>=10)].groupby(KEY,as_index=False)[['normal','panin','delta']].mean()
    c=d.merge(use,on=KEY,how='outer',suffixes=('','_recomputed'),indicator=True,validate='one_to_one'); assert c._merge.eq('both').all()
    for k in ['normal','panin','delta']: np.testing.assert_allclose(c[k],c[k+'_recomputed'],atol=1e-10,rtol=0)
    b=base.rename(columns={'scale':'metric','cell_type':'target','composition_delta':'baseline_delta'})
    c=d[d.metric.isin(['raw','relative'])].merge(b[KEY+['baseline_delta']],on=KEY,how='outer',indicator=True,validate='one_to_one'); assert c._merge.eq('both').all() and len(c)==256
    np.testing.assert_allclose(c.delta,c.baseline_delta,atol=1e-8,rtol=0)
    full=d[d.metric.eq('non_epithelial_fraction')&d.target.isin(TARGETS)].copy(); assert len(full)==56
    for k in ['normal','panin']: np.testing.assert_allclose(full.groupby(['cohort','patient'])[k].sum(),1,atol=1e-8)
    for k in ['normal','panin','delta']: full[k+'_pp']=100*full[k]
    summ=summarize(full.assign(delta=full.delta_pp),['cohort','target'])
    raw=d[d.metric.eq('raw')&d.target.isin(TARGETS)].copy(); rawsum=summarize(raw,['cohort','target'])
    qcs=[]
    for cohort,subdir in zip(COHORTS,['bell_lesion_expression_v1','elhossiny_lesion_expression_v1']):
        q=pd.read_csv(r/subdir/'region_qc.csv'); q['cohort']=cohort; qcs.append(q)
    qc=pd.concat(qcs,ignore_index=True)
    eligible=cov[cov.eligible_10].copy(); assert len(eligible)==8 and eligible.groupby('cohort').patient.nunique().to_dict()==dict.fromkeys(COHORTS,4)
    qc=qc.merge(eligible[['cohort','patient','sample_id']],on=['cohort','patient','sample_id'],validate='many_to_one')
    # Keep original measurement labels: retained-gene counts are not necessarily full-library counts.
    w=qc.pivot(index=['cohort','patient','sample_id'],columns=['region','metric'],values='median'); w.columns=['median_'+str(x)+'_'+str(y) for x,y in w.columns]; w=w.reset_index()
    region=eligible.merge(w,on=['cohort','patient','sample_id'],how='left',validate='one_to_one',indicator=True); assert region._merge.eq('both').all(); region=region.drop(columns='_merge')
    sel=s.merge(eligible[['cohort','patient','sample_id']],on=['cohort','patient','sample_id'],validate='many_to_one'); sel=sel[(sel.metric.eq('qc')&sel.target.isin(['ductal_epithelial_fraction','all_epithelial_fraction','total_inferred_abundance','non_epithelial_inferred_abundance']))|(sel.target.isin(TARGETS)&sel.metric.isin(['raw','relative','non_epithelial_fraction','non_ductal_fraction']))]
    v=sel.pivot(index=['cohort','patient','sample_id'],columns=['metric','target'],values=['normal','panin','delta']); v.columns=['__'.join(x) for x in v.columns]; region=region.merge(v.reset_index(),on=['cohort','patient','sample_id'],validate='one_to_one')
    signs=[]
    for metric in ['raw','relative','non_ductal_fraction','non_epithelial_fraction','clr12_amalgamated_log2']:
        signs.append(signrow('fibroblast_'+metric,d[d.metric.eq(metric)&d.target.eq('Combined_fibroblast')]))
    for scale in ['raw','relative']:
        z=base[base.scale.eq(scale)&base.cell_type.eq('Combined_fibroblast')].rename(columns={'exposure_log2':'delta'}); signs.append(signrow('fibroblast_original_neighborhood_'+scale,z))
    out.mkdir(parents=True); full.to_csv(out/'non_epithelial_paired_values.csv',index=False); summ.to_csv(out/'non_epithelial_summary_pp.csv',index=False); raw.to_csv(out/'non_epithelial_raw_values.csv',index=False); rawsum.to_csv(out/'non_epithelial_raw_summary.csv',index=False); d.to_csv(out/'all_paired_values.csv',index=False); cov.to_csv(out/'all_region_coverage.csv',index=False); qc.to_csv(out/'expression_region_qc_long.csv',index=False); region.to_csv(out/'eligible_region_qc_and_paired_values.csv',index=False); pd.DataFrame(signs).to_csv(out/'exploratory_sign_tests.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(11,5.2),sharey=True)
    for ax,tab,col,title in zip(axs,[full,raw],['delta_pp','delta'],['A  Within non-epithelial compartment (pp)','B  Unnormalized abundance difference']):
        for i,t in enumerate(TARGETS):
            for j,co in enumerate(COHORTS):
                vv=tab.loc[tab.target.eq(t)&tab.cohort.eq(co),col].to_numpy(); y=i+(-.16 if j==0 else .16); ax.scatter(vv,y+np.linspace(-.07,.07,len(vv)),s=27,color=COLORS[j]); ax.plot([np.median(vv)]*2,[y-.12,y+.12],color=COLORS[j],lw=2.6)
        ax.axvline(0,color='.5',ls='--',lw=.8); ax.set_yticks(range(len(TARGETS))); ax.set_yticklabels(LABELS); ax.set_title(title,loc='left',fontsize=10,fontweight='bold'); ax.set_xlabel('PanIN minus normal duct')
        for side in ['top','right']: ax.spines[side].set_visible(False)
    axs[0].invert_yaxis(); fig.legend(handles=[Line2D([0],[0],marker='o',ls='',color=c,label=k) for k,c in zip(COHORTS,COLORS)],loc='upper center',ncol=2,frameon=False); fig.tight_layout(rect=[0,.02,1,.91]);
    for ext in ['png','svg']: fig.savefig(out/('full_non_epithelial_composition.'+ext),dpi=300)
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(8,4.5),sharey=True)
    for ax,co,color in zip(axs,COHORTS,COLORS):
        z=full[full.target.eq('Combined_fibroblast')&full.cohort.eq(co)]
        for _,row in z.iterrows(): ax.plot([0,1],[row.normal_pp,row.panin_pp],marker='o',color=color,alpha=.85,label=row.patient)
        ax.set_xticks([0,1]); ax.set_xticklabels(['Normal duct','PanIN']); ax.set_title(co); ax.legend(fontsize=7,frameon=False)
    axs[0].set_ylabel('Fibroblasts within non-epithelial pool (%)'); fig.tight_layout()
    for ext in ['png','svg']: fig.savefig(out/('paired_fibroblast_values.'+ext),dpi=300)
    plt.close(fig)
    (out/'README.txt').write_text('Existing within-individual exploratory results; no new endpoints selected by significance. Non-epithelial components are disjoint (CAF+PSC; macrophage+monocyte; endothelial, B, T, dendritic and plasma). Mean of spot-level proportions, not proportion of pooled counts. Raw estimates are not densities. QC uses original expression panel metric labels and does not justify excluding discordant individuals. Exact two-sided sign tests condition on nonzero differences; under independent fair signs within both cohorts, summed negative counts have a binomial null. P values nominal, not adjusted for post hoc endpoint selection or multiplicity. No pooled effect sizes. Region coverage reflects the supplied robustness run; use the corrected Donor 20 run if available.\n')
    print('Verified 256 archived raw/relative contrasts and all supplied patient means.'); print(summ.to_string(index=False)); print(pd.DataFrame(signs).to_string(index=False)); print('SUCCESS:',out)
if __name__=='__main__': main()
