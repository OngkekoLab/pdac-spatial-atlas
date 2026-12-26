#!/usr/bin/env python3
"""Descriptive within-section histology concordance; no spot-level hypothesis tests."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, default=Path.cwd() / 'PDAC_lab_handoff')
parser.add_argument('--baseline', default='full_spatial_input_recovery_v4')
parser.add_argument('--annotations', type=Path, default=Path(__file__).resolve().parent / 'histology_source_annotations.csv.gz')
parser.add_argument('--out', type=Path, default=None)
args = parser.parse_args()
ROOT = args.root.resolve()
BASE = ROOT / '07_ANALYSIS/06_SPATIAL_NEIGHBORHOODS/results' / args.baseline
OUT = args.out or ROOT / '08_REVISION/results/histology_concordance_v1'
if OUT.exists():
    raise FileExistsError(f'Choose a new --out directory; existing results protected: {OUT}')

CELL_TYPES = ['Acinar','B_cell','CAF','Dendritic','Ductal_Metaplastic','Ductal_Normal','Endocrine','Endothelial','Fibroblast_PSC','Macrophage','Malignant_Epithelial','Monocyte','Plasma','T_cell']
PREFIX = 'meanscell_abundance_w_sf_'
KEYS = ['dataset_id','sample_id']
PAIRS = [('acini','Acinar','direct'),('islets','Endocrine','direct'),('normal_epithelium','Ductal_Normal','approximate'),('panin','Ductal_Metaplastic','exploratory'),('pdac','Malignant_Epithelial','approximate')]


def normalize_barcode(s):
    # Same normalization used by the validated spatial pipeline.
    return s.astype(str).str.split('__').str[-1]


def coords(path):
    x = pd.read_csv(path)
    if {'barcode','pxl_row_in_fullres','pxl_col_in_fullres'}.issubset(x.columns):
        x = x.rename(columns={'pxl_col_in_fullres':'coord_x','pxl_row_in_fullres':'coord_y'})
        if 'in_tissue' not in x: x['in_tissue'] = 1
    else:
        x = pd.read_csv(path, header=None).iloc[:,:6]
        x.columns = ['barcode','in_tissue','array_row','array_col','coord_y','coord_x']
        x = x.loc[x.barcode.astype(str).str.lower() != 'barcode'].copy()
    x = x.loc[pd.to_numeric(x.in_tissue, errors='coerce').eq(1), ['barcode','coord_x','coord_y']].copy()
    x['barcode'] = normalize_barcode(x.barcode)
    for c in ['coord_x','coord_y']: x[c] = pd.to_numeric(x[c], errors='raise')
    if x.barcode.duplicated().any() or not np.isfinite(x[['coord_x','coord_y']]).all().all():
        raise ValueError(f'Invalid coordinates {path}')
    return x


ann = pd.read_csv(args.annotations, low_memory=False)
if ann.duplicated(KEYS+['barcode']).any(): raise ValueError('Duplicate annotation keys')
provenance = pd.read_csv(BASE/'spatial_input_provenance.csv')
qc = pd.read_csv(BASE/'full_spatial_graph_qc.csv')
qc = qc.loc[np.isclose(qc.radius_multiplier,1.35)].copy()
if provenance.duplicated(KEYS).any() or qc.duplicated(KEYS).any(): raise ValueError('Duplicate baseline keys')
# The V4 recovery script must have completed its reproduction check.
check_file = BASE/'v3_reproduction_check.csv'
if args.baseline.endswith('_v4'):
    reproduction = pd.read_csv(check_file)
    if len(reproduction)!=1056 or not reproduction.reproduced.eq(True).all() or len(qc)!=178:
        raise RuntimeError('V4 has not passed its reproduction/coverage checks')
inputs = provenance.merge(qc[KEYS+['coordinate_path','n_matched_spots']],on=KEYS,how='inner',validate='one_to_one').set_index(KEYS)
summary=[]; corr=[]; merged_tables=[]
for key, a in ann.groupby(KEYS, sort=True):
    ds,sid=key
    specimen=a.specimen.iloc[0]
    base={'dataset_id':ds,'sample_id':sid,'specimen':specimen,'source_annotation_rows':len(a)}
    if key not in inputs.index:
        summary.append({**base,'status':'not_in_validated_spatial_baseline'});continue
    r=inputs.loc[key]
    b=pd.read_csv(r.abundance_path, usecols=['spot_id']+[PREFIX+c for c in CELL_TYPES])
    b=b.rename(columns={PREFIX+c:'raw_'+c for c in CELL_TYPES});b['barcode']=normalize_barcode(b.spot_id)
    raw=['raw_'+c for c in CELL_TYPES]
    v=b[raw].to_numpy(float)
    if b.barcode.duplicated().any() or not np.isfinite(v).all() or (v<0).any(): raise ValueError(f'Invalid abundance {key}')
    total=v.sum(axis=1);b=b.loc[total>0].copy();total=total[total>0]
    for c in CELL_TYPES:b['relative_'+c]=b['raw_'+c]/total
    b=b.merge(coords(r.coordinate_path),on='barcode',how='inner',validate='one_to_one')
    if len(b)!=int(r.n_matched_spots):raise RuntimeError(f'Baseline spot count not reproduced for {key}: {len(b)} vs {r.n_matched_spots}')
    m=b.merge(a,on='barcode',how='left',validate='one_to_one',indicator=True)
    matched=m['_merge'].eq('both'); n=int(matched.sum())
    xy=m.loc[matched,['x','y']].to_numpy(float); xy2=m.loc[matched,['coord_x','coord_y']].to_numpy(float)
    xy_ok=np.isclose(xy,xy2,rtol=0,atol=1e-6).all(axis=1)
    m['coordinate_agrees']=False;m.loc[matched,'coordinate_agrees']=xy_ok
    tissue_ok=m.in_tissue_source.eq(1) | (ds=='GSE254829')
    m['eligible_histology']=matched & m.coordinate_agrees & tissue_ok & ~m.artifact_excluded.eq(True) & m.nontissue.lt(70)
    eligible=m.loc[m.eligible_histology].copy()
    coverage=n/len(b) if len(b) else 0
    # Match cutoff is a provisional diagnostic, not a disease inclusion rule.
    status='pass' if coverage>=.8 and xy_ok.all() and tissue_ok[matched].all() else 'review_mapping'
    rec={**base,'status':status,'n_baseline_spots':len(b),'n_annotation_matches':n,'annotation_match_fraction':coverage,'n_coordinate_disagreements':int((~xy_ok).sum()),'n_source_tissue_disagreements':int((~tissue_ok[matched]).sum()),'n_artifact_excluded':int((matched & m.artifact_excluded.eq(True)).sum()),'n_dominant_nontissue':int((matched & m.nontissue.ge(70)).sum()),'n_eligible_histology':len(eligible)}
    for label in ['normal_duct','panin_low','panin_high','panin_ungraded','pdac_histology']:
        rec['n_'+label]=int(eligible.lesion_label.eq(label).sum())
    rec['n_panin_total']=sum(rec['n_'+l] for l in ['panin_low','panin_high','panin_ungraded'])
    summary.append(rec)
    m['mapping_status']=status; m['dataset_id']=ds;m['sample_id']=sid;m['specimen']=specimen
    merged_tables.append(m.drop(columns='_merge'))
    if status!='pass':continue
    for coda,cell,relationship in PAIRS:
        for scale in ['raw','relative']:
            d=eligible[[coda,scale+'_'+cell]].dropna(); npos=int(d[coda].gt(0).sum()); rho=np.nan
            # Pre-set descriptive feasibility criteria; no spot-level P values.
            why='ok'
            if len(d)<50 or npos<10:why='insufficient_coverage_or_positive_spots'
            elif d.iloc[:,0].nunique()<2 or d.iloc[:,1].nunique()<2:why='constant_input'
            else:rho=float(spearmanr(d.iloc[:,0],d.iloc[:,1]).statistic)
            corr.append({**base,'histology_category':coda,'cell2location_population':cell,'correspondence':relationship,'abundance_scale':scale,'n_spots':len(d),'n_histology_positive':npos,'spearman_rho':rho,'status':why})

s=pd.DataFrame(summary); c=pd.DataFrame(corr)
OUT.mkdir(parents=True,exist_ok=False)
s.to_csv(OUT/'histology_match_and_lesion_counts.csv',index=False)
c.to_csv(OUT/'histology_concordance_by_section.csv',index=False)
if merged_tables:pd.concat(merged_tables,ignore_index=True).to_csv(OUT/'matched_histology_abundance.csv.gz',index=False,compression='gzip')
if not c.empty:
    valid=c[c.status.eq('ok')]
    if not valid.empty:
        group=['dataset_id','histology_category','cell2location_population','correspondence','abundance_scale']
        stats=valid.groupby(group).spearman_rho.agg(n_sections='count',median_rho='median',min_rho='min',max_rho='max').reset_index()
        stats.to_csv(OUT/'histology_concordance_descriptive_summary.csv',index=False)
print(s.to_string(index=False))
print('\nMapping status counts:\n',s.status.value_counts().to_string())
print('\nSaved:',OUT)
if s.status.eq('review_mapping').any():print('WARNING: investigate flagged mappings before lesion analysis.')
