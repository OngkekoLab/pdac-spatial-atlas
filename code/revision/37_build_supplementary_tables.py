#!/usr/bin/env python3
"""Build manuscript supplementary CSVs from frozen atlas and figure source tables.
No model fitting. Use --input-dir containing the archived input CSVs and figure directories.
Conversation-recovered settings below are explicitly labeled; retain original config/logs when available.
"""
import argparse,csv,collections,hashlib,itertools,json,math,statistics,zipfile
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--input-dir',type=Path,default=Path('/mnt/data'));p.add_argument('--out',type=Path,default=Path('/mnt/data/PDAC_supplementary_tables'));args=p.parse_args();root=args.input_dir;out=args.out;out.mkdir(exist_ok=True,parents=True)
def read(path):
    with (root/path).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(name, rows):
    assert rows,name
    with (out/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def keyed(rows,fn):
    d={fn(x):x for x in rows};assert len(d)==len(rows);return d
key=lambda x:(x['dataset_id'],x['sample_id'])
meta=keyed(read('atlas_metadata_master.csv'),key)
harm=keyed(read('atlas_sample_harmonization.csv'),key)
sections=keyed(read('composition_revision_v1/corrected_section_composition.csv'),key)
units=keyed(read('composition_revision_v1/corrected_analysis_unit_composition.csv'),lambda x:x['unit_id'])
assert len(meta)==len(harm)==len(sections)==317 and set(meta)==set(harm)==set(sections) and len(units)==187
fig2=keyed(read('Figure2_v2_final/Figure2B_unit_proportions.csv'),lambda x:x['unit_id'])
assert set(units)==set(fig2)
for k,v in units.items():
    assert v['state']==fig2[k]['state'] and v['known_patient']==fig2[k]['known_patient']
    for col in ['Acinar','Combined_fibroblast','Macrophage','Malignant_Epithelial']: assert abs(float(v[col])-float(fig2[k][col]))<1e-12
assert set(x['unit_id'] for x in sections.values())==set(units)
assert collections.Counter(x['state'] for x in units.values())==dict(Healthy=17,Adjacent=6,CP=3,T2D=3,PanIN=12,IPMN=21,Primary_PDAC=100,Metastasis=25)
assert collections.Counter(x['state'] for x in sections.values())==dict(Healthy=23,Adjacent=6,CP=3,T2D=8,PanIN=15,IPMN=26,Primary_PDAC=184,Metastasis=52)
assert sum(x['known_patient']=='True' for x in units.values())==159
assert sum(x['state']=='Primary_PDAC' and x['treatment_group']=='naive' for x in units.values())==15
s1=[]
for k,x in sorted(sections.items()):
    m=meta[k];h=harm[k]
    s1.append(dict(dataset_id=k[0],sample_id=k[1],patient_id=x['patient_id'],patient_id_status=x['patient_id_status'],original_patient_id=x['original_patient_id'],analysis_unit_type='patient' if x['known_patient']=='True' else 'sample',analysis_unit_id=x['unit_id'],analysis_cohort=x['source_cohort'],disease_state=x['state'],source_condition=x['condition'],source_disease_stage=m['disease_stage'],treatment_status_recorded=x['treatment_status'],analysis_treatment_group=x['treatment_group'],treatment_protocol=m['treatment_protocol'],tissue_site=m['tissue_site'],platform=m['platform'],preservation_metadata=x['preservation_method'],retained_spots=int(m['n_spots_integration']),included=x['include_in_primary_atlas'],sensitivity_flag=x['sensitivity_analysis_flag'],integration_QC_flags=h['integration_qc_flags'],harmonization_notes=h['harmonization_notes']))
write('S1_sections.csv',s1)
s1u=[]
for k,x in sorted(units.items()):
    s1u.append(dict(analysis_unit_id=k,analysis_cohort=x['source_cohort'],disease_state=x['state'],analysis_unit_type='patient' if x['known_patient']=='True' else 'sample',patient_id_status=x['patient_status'],treatment_group=x['treatment_group'],n_sections=int(x['n_sections']),dataset_accessions=x['accessions'],sample_ids=x['samples']))
assert sum(x['n_sections'] for x in s1u)==317
write('S1_analysis_units.csv',s1u)
state_order=['Healthy','Adjacent','CP','T2D','PanIN','IPMN','Primary_PDAC','Metastasis']; cohort=[]
for ds in sorted({k[0] for k in sections}):
    z=[x for k,x in sections.items() if k[0]==ds];uids={x['unit_id'] for x in z};cohort.append(dict(dataset_id=ds,sections=len(z),analysis_units=len(uids),patient_units=sum(units[u]['known_patient']=='True' for u in uids),sample_units=sum(units[u]['known_patient']!='True' for u in uids),**{s+'_sections':sum(x['state']==s for x in z) for s in state_order}))
write('S1_cohort_summary.csv',cohort)
# Parameters: match by exact key; correct six accession labels only where sample accession is unique in final atlas.
by_sid=collections.defaultdict(list)
for k in meta:by_sid[k[1]].append(k)
fields=['platform','reference_version','reference_cell_types','n_cells_per_location','detection_alpha','max_epochs','posterior_samples'];numeric=set(fields[2:])
rec={}; corrections=set(); overlap=0
for filename in ['team_deconvolution_parameter_audit.csv','cell2location_parameter_audit(1).csv']:
    seen=set()
    for row in read(filename):
        k=key(row);original=k
        if k not in meta:
            candidates=by_sid[k[1]];assert len(candidates)==1 and k[0]=='GSE282302' and candidates[0][0]=='GSE294669';k=candidates[0];corrections.add(k)
        assert k not in seen;seen.add(k)
        vals={f:int(float(row[f])) if f in numeric else row[f] for f in fields}
        if k in rec:
            overlap+=1;assert all(vals[f]==rec[k][f] for f in fields),(k,vals,rec[k]);rec[k]['source']+='; '+filename
        else:rec[k]={**vals,'mapping_genes':'','source':filename,'status':'section_audit_record','original_dataset_label':original[0]}
        if row.get('mapping_genes'): rec[k]['mapping_genes']=int(row['mapping_genes'])
        if original!=k:rec[k]['status']='accession_reconciled_audit_record';rec[k]['original_dataset_label']=original[0]
assert overlap==153 and len(corrections)==6
# Original sample-summary lines supplied by user Dec 25, 2026.
for sid,ng in [('GSM8058245',10923),('GSM8058247',10989)]:
    k=('GSE254829',sid);assert k not in rec;rec[k]=dict(platform='Visium',reference_version='PDAC_reference_v1',reference_cell_types=14,n_cells_per_location=30,detection_alpha=20,max_epochs=2000,posterior_samples=1000,mapping_genes=ng,source='Original sample deconvolution summary pasted 2026-12-25',status='section_summary_record',original_dataset_label=k[0])
assert len(rec)==309
qc=keyed(read('Supplementary_Table_processing_cell2location_FINAL.csv'),lambda x:x['Dataset'])
missing=sorted(set(meta)-set(rec));assert len(missing)==8
assert {k[1] for k in missing if k[0]=='GSE282302'}=={'GSM8641105','GSM8641106'}
for k in missing:
    if k[0]=='GSE254829': n=30;ep=2000;status='dataset_configuration_only';source='Supplementary_Table_processing_cell2location_FINAL.csv; dataset-level Bell run_info pasted 2026-12-25'
    else:n=18;ep=30000;status='section_configuration_only';source='Sample-specific configuration pasted in prior conversation 2026-12-22; no completed section summary'
    rec[k]=dict(platform='Visium',reference_version='PDAC_reference_v1',reference_cell_types=14,n_cells_per_location=n,detection_alpha=20,max_epochs=ep,posterior_samples=1000,mapping_genes='',source=source,status=status,original_dataset_label=k[0])
s2=[]
for k in sorted(meta):
    m=meta[k];q=qc[k[0]];r=rec[k]
    val=lambda f,d:int(float(m[f])) if m[f] else int(d)
    mt='Unavailable' if q['Max mitochondrial %']=='Unavailable' else val('max_pct_mt',q['Max mitochondrial %'])
    note='Dataset default thresholds unless sample-level overrides recorded.'
    if k[1]=='GSM8058254':note='Sample-specific override: 300 counts / 200 genes.'
    elif k[1]=='IU_PDA_HM6':note='Sample-specific override: 450 counts.'
    elif mt=='Unavailable':note=q['QC exceptions / notes']
    s2.append(dict(dataset_id=k[0],sample_id=k[1],platform=r['platform'],min_counts=val('min_counts',q['Min counts / spot']),min_genes=val('min_genes',q['Min genes / spot']),max_mito_percent=mt,min_spots_per_gene=val('min_spots_per_gene',q['Min spots / gene']),QC_note=note,reference_version=r['reference_version'],reference_cell_types=r['reference_cell_types'],n_cells_per_location=r['n_cells_per_location'],detection_alpha=r['detection_alpha'],max_epochs=r['max_epochs'],posterior_samples=r['posterior_samples'],mapping_genes=r['mapping_genes'],parameter_evidence=r['status'],parameter_source=r['source'],original_dataset_label=r['original_dataset_label']))
write('S2_section_parameters.csv',s2)
s2d=[]
for ds in sorted(qc):
    z=[r for r in s2 if r['dataset_id']==ds];q=qc[ds];counts=collections.Counter(r['max_epochs'] for r in z);ncounts=collections.Counter(r['n_cells_per_location'] for r in z);ng=[r['mapping_genes'] for r in z if r['mapping_genes']!=''];s2d.append(dict(dataset_id=ds,n_sections=len(z),default_min_counts=int(q['Min counts / spot']),default_min_genes=int(q['Min genes / spot']),default_max_mito_percent=q['Max mitochondrial %'],default_min_spots_per_gene=int(q['Min spots / gene']),QC_exceptions=q['QC exceptions / notes'],cells_per_location_counts='; '.join(f'{k}: {v}' for k,v in sorted(ncounts.items())),max_epoch_counts='; '.join(f'{k}: {v}' for k,v in sorted(counts.items())),detection_alpha=20,posterior_samples=1000,n_section_audit_or_summary=len(z)-sum('configuration_only' in r['parameter_evidence'] for r in z),n_configuration_only=sum('configuration_only' in r['parameter_evidence'] for r in z),n_mapping_genes_recorded=len(ng),min_mapping_genes=min(ng) if ng else '',max_mapping_genes=max(ng) if ng else ''))
write('S2_dataset_parameters.csv',s2d)
# Recovered reference records, separate from frozen matrix QC.
refpath=root/'PDAC_reference_v1_signatures (1).csv'; genespath=root/'PDAC_reference_v1_training_genes (1).txt'
with refpath.open() as f:
    rr=csv.reader(f);header=next(rr); rows=list(rr)
genes=[line.strip() for line in genespath.read_text().splitlines() if line.strip()]
assert len(rows)==len(genes)==12036 and [r[0] for r in rows]==genes and len(set(genes))==12036 and len(header)==15
vals=np.array([[float(t) for t in r[1:]] for r in rows]);assert np.isfinite(vals).all() and (vals>=0).all()
sha=hashlib.sha256(refpath.read_bytes()).hexdigest();assert sha=='6c565a44cae9a7c37b02ee27fc9816f8a49e3507266785d74e264838af8077b2'
refc={'Malignant_Epithelial':6221,'Endothelial':5863,'Ductal_Normal':5027,'CAF':4958,'Fibroblast_PSC':4478,'Macrophage':4048,'T_cell':2371,'Acinar':1620,'B_cell':1226,'Endocrine':729,'Ductal_Metaplastic':588,'Dendritic':234,'Monocyte':203,'Plasma':80}
assert sum(refc.values())==37646 and set(refc)=={x.removeprefix("means_per_cluster_mu_fg_") for x in header[1:]}
write('S2_reference_census.csv',[dict(cell_type=k,training_cells=v,evidence='Recovered 2026-09-01 reference completion conversation; original census file unavailable') for k,v in refc.items()])
ref=[('Final signature genes',12036,'Verified frozen CSV'),('Final reference cell types',14,'Verified frozen CSV'),('Training gene order','Exact match','Verified training gene list'),('Signature SHA-256',sha,'Verified frozen CSV'),('Training cells',37646,'Recovered user training/export record 2026-09-01'),('Reference batches',61,'Recovered user training/export record 2026-09-01'),('Source inputs','scOh; raw Peng; healthy Segerstolpe endocrine','Recovered user reference-build record 2026-09-01'),('Candidate genes',16314,'Recovered user gene-filter record 2026-09-01'),('Passed expression filter',12082,'Recovered user gene-filter record 2026-09-01'),('Source-biased genes removed',46,'Recovered user gene-filter record 2026-09-01'),('Final reference regression max epochs',250,'Earlier assistant summary of completed 2026-09-01 run; original log unavailable'),('Batch size',2500,'Earlier assistant summary of completed 2026-09-01 run; original log unavailable'),('Learning rate',0.002,'Earlier assistant summary of completed 2026-09-01 run; original log unavailable'),('Train size',1,'Earlier assistant summary of completed 2026-09-01 run; original log unavailable'),('Reference regression posterior samples',1000,'Recovered user posterior export record 2026-09-01'),('Batch variable','reference_batch','Reference build workflow; final setup record unavailable'),('Final model history','Unavailable','Original training log not recovered'),('Exact filtering thresholds / final label map','Unavailable','Original final construction records not recovered')]
write('S2_reference_provenance.csv',[dict(item=a,value=b,evidence=c) for a,b,c in ref])
# Exploratory statistics. Use independent individuals, not spots or cells. Exact two-sided sign test; no multiplicity correction.
def sign(x):
    nneg=sum(v<0 for v in x);npos=sum(v>0 for v in x);n=nneg+npos;z=len(x)-n
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(nneg,npos)+1))/2**n) if n else ''
    return nneg,npos,z,n,p
def med_summary(x):
    # Enumerate all n^n ordered resamples: exact empirical bootstrap distribution, no RNG.
    n=len(x);assert n==4
    bs=[statistics.median(sample) for sample in itertools.product(x,repeat=n)]
    lo,hi=np.percentile(bs,[2.5,97.5]);return dict(n=n,median=statistics.median(x),minimum=min(x),maximum=max(x),bootstrap_95_low=float(lo),bootstrap_95_high=float(hi),bootstrap_resamples=len(bs))
f3=read('Figure3_v2_final/Figure3_main_patient_contrasts.csv');f4=read('Figure4_v2_verified/Figure4BCD_patient_contrasts.csv');f4all=read('Figure4_v2_verified/Figure4_all_patient_contrasts.csv')
cohortname=lambda x:'Bell' if x=='Bell test' else 'Elhossiny' if x=='Elhossiny discovery' else x
panels3={('raw','composition_delta'):'3B',('relative','composition_delta'):'3C',('raw','exposure_log2'):'3D',('relative','exposure_log2'):'3E'}
panels4={'non_ductal_fraction':'4B','non_epithelial_fraction':'4C','clr12_amalgamated_log2':'4D'}
source=[]
for r in f3:source.append(dict(figure_panel=panels3[r['scale'],r['metric']],cohort=cohortname(r['cohort']),patient_id=r['patient'],display_id=r['display_id'],population=r['cell_type'],metric=r['scale']+'_'+r['metric'],unit=r['plot_unit'],contrast=float(r['plot_value'])))
for r in f4:source.append(dict(figure_panel=panels4[r['metric']],cohort=cohortname(r['cohort']),patient_id=r['patient'],display_id=r['display_id'],population=r['target'],metric=r['metric'],unit=r['plot_unit'],contrast=float(r['plot_value'])))
assert len(source)==104
write('Stats_Fig3_Fig4_patient_values.csv',source)
g=collections.defaultdict(list)
for r in source:g[(r['figure_panel'],r['cohort'],r['population'],r['metric'],r['unit'])].append(r['contrast'])
med=[]
for (pa,co,pop,metric,unit),x in sorted(g.items()):med.append(dict(panel=pa,cohort=co,population=pop,metric=metric,unit=unit,**med_summary(x)))
assert len(med)==26
write('Stats_cohort_medians.csv',med)
# Figure 4A: five representations x three targets, both cohorts + pooled counts.
metrics=['relative','raw','non_ductal_fraction','non_epithelial_fraction','clr12_amalgamated_log2'];targets=['Combined_fibroblast','Combined_myeloid','Endothelial']
direction=[]
for met in metrics:
    for target in targets:
        z=[r for r in f4all if r['metric']==met and r['target']==target];assert len(z)==8 and len({r['patient'] for r in z})==8
        for co in ['Bell','Elhossiny','Pooled directions']:
            x=[float(r['delta']) for r in z if co=='Pooled directions' or cohortname(r['cohort'])==co];assert len(x)==(8 if co=='Pooled directions' else 4);neg,pos,zero,n,p=sign(x);direction.append(dict(metric=met,population=target,cohort=co,n_individuals=len(x),lower=neg,higher=pos,ties=zero,n_nonzero=n,nominal_two_sided_sign_p=p))
write('Stats_Fig4A_sign_tests.csv',direction)
old=keyed(read('Figure4_v2_verified/Figure4A_direction_counts.csv'),lambda r:(r['metric'],r['target']))
for r in direction:
    if r['cohort']=='Pooled directions':
        o=old[r['metric'],r['population']];assert (r['lower'],r['higher'],r['ties'])==tuple(int(o[k]) for k in ['negative','positive','zero'])
# Complete directional census: all archived biological abundance representations; omit technical QC rows and log-ratio sensitivity from this table (still retained in source data).
allg=collections.defaultdict(list)
for r in f4all:
    if r['metric'] in metrics+['clr14_log2']:
        for c in [cohortname(r['cohort']),'Pooled directions']:allg[(r['metric'],r['target'],c)].append(float(r['delta']))
allrows=[]
for (met,pop,co),x in sorted(allg.items()):
    neg,pos,zero,n,_=sign(x);allrows.append(dict(metric=met,population=pop,cohort=co,n_individuals=len(x),lower=neg,higher=pos,ties=zero))
write('Stats_all_population_directions.csv',allrows)
write('Stats_full_regional_contrasts.csv',f4all)
# Reference and parameter records are evidence-aware, not substitute for source logs.
notes=[('S1','Final corrected composition tables are the source of analysis unit IDs, disease categories, and patient mapping; old metadata was not used to assign biological state. The 187 units are 159 patient–disease-state units and 28 unresolved sample-level units, not 187 unique individuals.'),('S1','Preservation and treatment fields are as recorded/harmonized in the source files; Mixed is not a section-specific tissue preservation assignment. Analysis treatment group is from the final composition analysis.'),('S1','Seven Bell sections have author-confirmed patient mapping; one GSE294669 sample has source-label correction. Original patient labels retained.'),('S2','309 sections have audit or original section summary records (including six unique-accession dataset-label reconciliations). Eight have configuration-only evidence: six Bell dataset defaults and two GSE282302 section configurations recovered from prior conversation. No claim of independently verified training completion or convergence for configuration-only rows.'),('S2','Mapping-gene counts blank where not available; do not impute. QC thresholds from archived dataset table plus recorded sample-level overrides. GSE274103 mitochondrial metric unavailable.'),('S2','GSM8915497 (GSE294669) excluded upstream after QC, not one of 317 included sections. See original exclusion/QC documentation.'),('S2','Reference census and regression details are recovered conversation records, not newly verified training files; archive original records if located. Signature matrix and gene list independently checked.'),('Stats','Exploratory endpoints chosen after examining data. Two-sided exact binomial sign test against equal probability of positive/negative contrasts, ties excluded. Nominal P values, no multiplicity adjustment; pooled directions assume distinct individuals and are descriptive calibration, not confirmatory inference.'),('Stats','Within-cohort median intervals use all 4^4=256 ordered individual-level bootstrap resamples, percentile endpoints (2.5th and 97.5th percentiles). Very small n=4; intervals are descriptive empirical-resampling summaries, not reliable calibrated confidence intervals. Observed min and max also reported. No pooled magnitude estimates.'),('Stats','All population direction counts include six biological representations (including CLR14); no significance tests on the larger set to avoid expanding post hoc multiplicity. Technical QC and reference-ratio metrics retained in full regional contrasts.'),('Stats','Xenium not tested: 70 cells within a single duct are not independent patient-level replicates. No new cell-level inferential tests.'),('Stats','All contrasts are PanIN minus paired normal duct, except neighborhood exposure is log2(PanIN/duct). Relative differences displayed in percentage points in figure-level source table; raw source regional contrasts use fractions for proportions.')]
write('README_table_notes.csv',[dict(section=a,note=b) for a,b in notes])
summary=dict(sections=len(s1),units=len(s1u),patient_units=159,sample_units=28,audit_overlap=overlap,accession_reconciliations=len(corrections),parameter_records=309,config_only=8,missing_mapping_genes=sum(r['mapping_genes']=='' for r in s2),epoch_counts=dict(collections.Counter(r['max_epochs'] for r in s2)),n_cells_counts=dict(collections.Counter(r['n_cells_per_location'] for r in s2)),figure4_sign_tests=len(direction),median_summaries=len(med),full_directions=len(allrows),signature_sha256=sha)
(out/'VERIFICATION.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
