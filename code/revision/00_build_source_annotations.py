#!/usr/bin/env python3
"""Rebuild the harmonized source annotation table from the original public files."""
from pathlib import Path
import argparse
import pandas as pd, numpy as np, tarfile, io
parser=argparse.ArgumentParser()
parser.add_argument('--source-dir', type=Path, required=True, help='Directory containing original Bell CODA table, manifest, correction archives and Lyman spreadsheet archive')
parser.add_argument('--out-dir', type=Path, required=True)
args=parser.parse_args(); p=args.source_dir; out=args.out_dir; out.mkdir(parents=True,exist_ok=True)
if (out/'histology_source_annotations.csv.gz').exists(): raise FileExistsError('Annotation output exists; use a new output directory')
# Build normalized source annotation file, retain original values and evidence type.
cols=['islets','normal epithelium','smooth muscle','fat','acini','collagen','nontissue','panin','pdac']
rename={x:x.replace(' ','_') for x in cols}
manifest=pd.read_csv(p/'GSE254829_sample_manifest.csv'); bell_map={Path(r.path).name:r.sample_id for r in manifest.itertuples()}
lyman=dict(zip([f'GSM{i}' for i in range(8915488,8915501)],'CP01 NRL01 PANIN01 PDAC01 NRL02 PDAC02 CP03 NRL03 PDAC03 PDAC04 CP05A NRL05 PDAC05'.split()))
excl={}; corrections={}
for fn,store in [('GSE254829_excluded_spots.tar.gz',excl),('GSE254829_grade_assignment_correction.tar.gz',corrections)]:
 with tarfile.open(p/fn) as t:
  for m in t.getmembers():
   if not m.isfile(): continue
   seg=Path(m.name).stem.split('_')[0]; store.setdefault(seg,set()).update(pd.read_csv(t.extractfile(m)).Barcode.astype(str))
rows=[]
bell=pd.read_csv(p/'GSE254829_codatable_may202024.csv.gz')
for seg,b in bell.groupby('sample'):
 d=b[cols[:-1]].copy(); d['pdac']=np.nan; d=d.rename(columns=rename)
 d['dataset_id']='GSE254829';d['sample_id']=bell_map[seg];d['specimen']=seg
 d['source_barcode']=b['Unnamed: 0']; d['barcode']=b['Unnamed: 0'].str.extract(r'^([ACGT]{16}-\d+)(?:_\d+)*$')[0];d['x']=b.pixel_col;d['y']=b.pixel_row;d['in_tissue_source']=np.nan
 d['manual_grade']=b.paningrade; d['artifact_excluded']=False;d['grade_correction']=False
 d['annotation_source']='Bell CODA table; manual epithelial grade';d['lesion_label']=b.paningrade.map({'normal':'normal_duct','low_grade':'panin_low','high_grade':'panin_high'}).fillna('unclassified')
 rows.append(d)
with tarfile.open(p/'GSE294669_CODA_annotations.tar.gz') as t:
 for m in t.getmembers():
  if not m.isfile():continue
  sid=Path(m.name).parent.name;seg=lyman[sid];b=pd.read_excel(io.BytesIO(t.extractfile(m).read())).rename(columns={'PanIN':'panin'})
  d=b[cols].rename(columns=rename).copy(); d['dataset_id']='GSE294669';d['sample_id']=sid;d['specimen']=seg;d['source_barcode']=b['Unnamed: 0'];d['barcode']=b['Unnamed: 0'];d['x']=b['Unnamed: 5'];d['y']=b['Unnamed: 4'];d['in_tissue_source']=b['Unnamed: 1'];d['manual_grade']='not_available';d['artifact_excluded']=d.barcode.isin(excl.get(seg,set()));d['grade_correction']=d.barcode.isin(corrections.get(seg,set()));d['annotation_source']='Lyman CODA spreadsheet; >=70% dominant class + available corrections'
  dominant=b[cols].idxmax(axis=1).where(b[cols].max(axis=1)>=70,'unclassified');d['lesion_label']=dominant.map({'normal epithelium':'normal_duct','panin':'panin_ungraded','pdac':'pdac_histology'}).fillna('unclassified')
  if seg=='CP01':d.loc[d.grade_correction,'lesion_label']='normal_duct'
  rows.append(d)
ann=pd.concat(rows,ignore_index=True)
assert not ann.barcode.isna().any() and not ann.duplicated(['dataset_id','sample_id','barcode']).any()
ann.to_csv(out/'histology_source_annotations.csv.gz',index=False,compression='gzip')
print(ann.shape,ann.groupby('dataset_id').size());print(ann.groupby('dataset_id').sample_id.nunique())
