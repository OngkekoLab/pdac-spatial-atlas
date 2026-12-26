#!/usr/bin/env python3
"""Atlas-wide normalization sensitivity, preserving validated V4 graph and sample set.
Descriptive section-level estimates only; no disease-level inference.
Uses V4 recorded input paths, not a fresh directory scan.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix

CELL_TYPES = ['Acinar','B_cell','CAF','Dendritic','Ductal_Metaplastic','Ductal_Normal','Endocrine','Endothelial','Fibroblast_PSC','Macrophage','Malignant_Epithelial','Monocyte','Plasma','T_cell']
PREFIX = 'meanscell_abundance_w_sf_'
KEY = ['dataset_id','sample_id','metric','radius_multiplier']
GKEY = ['dataset_id','sample_id','radius_multiplier']
VALUES = ['n_spots','observed_exposure','expected_exposure','enrichment_ratio','log2_enrichment']
RADII = [1.20,1.35,1.50]

def normalize_barcode(x):
    """
    abundance spot IDs are often:
        SAMPLE__BARCODE
        ROI__BARCODE

    Coordinate tables generally contain only BARCODE.
    """
    x = str(x)

    if "__" in x:
        x = x.split("__")[-1]

    return x

def load_coordinates(path):

    path = Path(path)

    # --------------------------------------------
    # First try headered table
    # --------------------------------------------

    try:
        x = pd.read_csv(path)

        cols = set(
            map(str, x.columns)
        )

        # Standard modern Visium
        if {
            "barcode",
            "pxl_row_in_fullres",
            "pxl_col_in_fullres",
        }.issubset(cols):

            out = pd.DataFrame({
                "barcode":
                    x["barcode"].astype(str),

                "x":
                    pd.to_numeric(
                        x["pxl_col_in_fullres"],
                        errors="coerce",
                    ),

                "y":
                    pd.to_numeric(
                        x["pxl_row_in_fullres"],
                        errors="coerce",
                    ),
            })

            if "in_tissue" in x.columns:
                out["in_tissue"] = (
                    pd.to_numeric(
                        x["in_tissue"],
                        errors="coerce",
                    )
                )
            else:
                out["in_tissue"] = 1

            out = out[
                out["in_tissue"] == 1
            ].copy()

            out = out.dropna(
                subset=["x", "y"]
            )

            return out

        # GSE272362 custom coordinates
        if {
            "barcode",
            "imagecol",
            "imagerow",
        }.issubset(cols):

            out = pd.DataFrame({
                "barcode":
                    x["barcode"].astype(str),

                "x":
                    pd.to_numeric(
                        x["imagecol"],
                        errors="coerce",
                    ),

                "y":
                    pd.to_numeric(
                        x["imagerow"],
                        errors="coerce",
                    ),

                "in_tissue":
                    1,
            })

            out = out.dropna(
                subset=["x", "y"]
            )

            return out

    except Exception:
        pass


    # --------------------------------------------
    # Classic headerless Space Ranger table
    # --------------------------------------------

    x = pd.read_csv(
        path,
        header=None,
    )

    if x.shape[1] < 6:
        raise ValueError(
            f"Unsupported coordinate format "
            f"({x.shape[1]} columns)"
        )

    x = x.iloc[:, :6].copy()

    x.columns = [
        "barcode",
        "in_tissue",
        "array_row",
        "array_col",
        "pxl_row",
        "pxl_col",
    ]

    # Detect accidental header row
    header_mask = (
        x["barcode"]
        .astype(str)
        .str.lower()
        .eq("barcode")
    )

    x = x.loc[
        ~header_mask
    ].copy()

    x["in_tissue"] = (
        pd.to_numeric(
            x["in_tissue"],
            errors="coerce",
        )
    )

    x["x"] = (
        pd.to_numeric(
            x["pxl_col"],
            errors="coerce",
        )
    )

    x["y"] = (
        pd.to_numeric(
            x["pxl_row"],
            errors="coerce",
        )
    )

    x = x[
        x["in_tissue"] == 1
    ].copy()

    x = x.dropna(
        subset=["x", "y"]
    )

    return x[
        [
            "barcode",
            "x",
            "y",
            "in_tissue",
        ]
    ]

def build_graph(
    coords,
    radius_multiplier,
):

    tree = cKDTree(
        coords
    )

    distances, _ = tree.query(
        coords,
        k=2,
    )

    nearest = (
        distances[:, 1]
    )

    nearest = nearest[
        np.isfinite(nearest)
        &
        (nearest > 0)
    ]

    if len(nearest) == 0:
        raise ValueError(
            "Could not calculate "
            "nearest-neighbor distance."
        )

    median_nn = float(
        np.median(nearest)
    )

    radius = (
        median_nn
        * radius_multiplier
    )

    pairs = list(
        tree.query_pairs(
            radius
        )
    )

    if len(pairs) == 0:
        raise ValueError(
            "No graph edges."
        )

    rows = []
    cols = []

    for i, j in pairs:
        rows.extend(
            [i, j]
        )
        cols.extend(
            [j, i]
        )

    adjacency = csr_matrix(
        (
            np.ones(
                len(rows),
                dtype=float,
            ),
            (
                rows,
                cols,
            ),
        ),
        shape=(
            len(coords),
            len(coords),
        ),
    )

    degree = np.asarray(
        adjacency.sum(axis=1)
    ).ravel()

    return (
        adjacency,
        degree,
        median_nn,
        radius,
    )

def neighborhood_exposure(
    source,
    target,
    adjacency,
    degree,
):

    valid = (
        degree > 0
    )

    neighbor_target = np.zeros(
        len(target),
        dtype=float,
    )

    neighbor_target[valid] = (
        adjacency[valid]
        @ target
    ) / degree[valid]

    weights = (
        source.copy()
    )

    weights[~valid] = 0

    denom = weights.sum()

    if denom <= 0:
        return np.nan

    return float(
        np.dot(
            weights,
            neighbor_target,
        )
        / denom
    )

def spatial_metric(
    source,
    target,
    adjacency,
    degree,
):

    observed = (
        neighborhood_exposure(
            source,
            target,
            adjacency,
            degree,
        )
    )

    valid = (
        degree > 0
    )

    # Expected target abundance under
    # random within-sample spatial mixing.
    expected = float(
        np.mean(
            target[valid]
        )
    )

    if (
        np.isfinite(expected)
        and expected > 0
    ):
        ratio = (
            observed / expected
        )
    else:
        ratio = np.nan

    if (
        np.isfinite(ratio)
        and ratio > 0
    ):
        log2_ratio = float(
            np.log2(ratio)
        )
    else:
        log2_ratio = np.nan

    return (
        observed,
        expected,
        ratio,
        log2_ratio,
    )

def scales(raw, rel, xy, ds, sid):
    """Four factorial combinations, identical spots and graph for each."""
    rows, qc = [], []
    source = ['Ductal_Normal','Ductal_Metaplastic','Malignant_Epithelial']
    targets = {'epithelial_CAF':['CAF'], 'epithelial_myeloid':['Macrophage','Monocyte']}
    mats = {'raw':raw,'relative':rel}
    total = raw.sum(axis=1).to_numpy()
    for rad in RADII:
        adj, degree, nn, radius = build_graph(xy,rad)
        base = dict(dataset_id=ds,sample_id=sid,radius_multiplier=rad)
        qc.append(dict(**base,n_matched_spots=len(raw),median_nn_distance=nn,radius=radius,n_edges=adj.nnz//2,mean_degree=degree.mean(),median_degree=np.median(degree),pct_isolated=np.mean(degree==0)))
        for src_scale, sm in mats.items():
            src=sm[source[0]].to_numpy()+sm[source[1]].to_numpy()+sm[source[2]].to_numpy()
            for tgt_scale, tm in mats.items():
                for metric, names in targets.items():
                    target=tm[names[0]].to_numpy().copy()
                    if len(names)>1: target+=tm[names[1]].to_numpy()
                    obs,exp,ratio,log=spatial_metric(src,target,adj,degree)
                    rows.append(dict(**base,metric=metric,source_scale=src_scale,target_scale=tgt_scale,n_spots=len(raw),observed_exposure=obs,expected_exposure=exp,enrichment_ratio=ratio,log2_enrichment=log,median_total_posterior_abundance=float(np.median(total)),mean_total_posterior_abundance=float(total.mean())))
    return rows,qc

def compare(old,new,keys,cols):
    if old.duplicated(keys).any() or new.duplicated(keys).any(): raise ValueError('Duplicate comparison keys')
    m=old[keys+cols].merge(new[keys+cols],on=keys,how='outer',suffixes=('_v4','_new'),validate='one_to_one',indicator=True)
    m['reproduced']=m['_merge'].eq('both')
    for c in cols:
        m[c+'_matches']=np.isclose(m[c+'_v4'],m[c+'_new'],rtol=1e-9,atol=1e-10,equal_nan=False)
        m['reproduced'] &= m[c+'_matches']
    return m

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('PDAC_lab_handoff'))
    p.add_argument('--out',type=Path,default=None)
    args=p.parse_args(); root=args.root.resolve()
    v4=root/'07_ANALYSIS/06_SPATIAL_NEIGHBORHOODS/results/full_spatial_input_recovery_v4'
    out=args.out or root/'08_REVISION/results/atlas_abundance_sensitivity_v1'
    if out.exists(): raise FileExistsError(f'Existing output protected: {out}; use --out for a fresh run')
    inv=pd.read_csv(v4/'spatial_input_provenance.csv',dtype=str)
    old=pd.read_csv(v4/'full_spatial_neighborhood_effects.csv')
    oldqc=pd.read_csv(v4/'full_spatial_graph_qc.csv')
    if len(inv)!=178 or inv.duplicated(GKEY[:2]).any() or len(old)!=1068 or old.duplicated(KEY).any() or len(oldqc)!=534 or oldqc.duplicated(GKEY).any(): raise ValueError('Unexpected V4 baseline dimensions or duplicate keys')
    expected=set(map(tuple,inv[GKEY[:2]].to_numpy()))
    if expected!=set(map(tuple,old[GKEY[:2]].to_numpy())) or expected!=set(map(tuple,oldqc[GKEY[:2]].to_numpy())): raise ValueError('V4 inventories disagree')
    rows=[]; qrows=[]
    for r in inv.itertuples(index=False):
        ds,sid=r.dataset_id,r.sample_id
        q=oldqc[(oldqc.dataset_id==ds)&(oldqc.sample_id==sid)]
        paths=q.coordinate_path.unique()
        if len(paths)!=1: raise ValueError(f'Ambiguous coordinate path: {ds}/{sid}')
        a=pd.read_csv(r.abundance_path,usecols=['spot_id']+[PREFIX+c for c in CELL_TYPES]); a=a.rename(columns={PREFIX+c:c for c in CELL_TYPES})
        a['barcode']=a.spot_id.astype(str).map(normalize_barcode)
        vals=a[CELL_TYPES].to_numpy(float)
        if a.barcode.duplicated().any() or not np.isfinite(vals).all() or (vals<0).any(): raise ValueError(f'Invalid posterior means/barcodes {ds}/{sid}')
        a=a.loc[a[CELL_TYPES].sum(axis=1)>0].copy()
        coords=load_coordinates(paths[0]); coords['barcode']=coords.barcode.astype(str).map(normalize_barcode)
        if coords.barcode.duplicated().any(): raise ValueError(f'Duplicate coordinates by barcode {ds}/{sid}')
        g=a.merge(coords,on='barcode',how='inner',validate='one_to_one')
        if len(g)<50 or len(g)/len(a)<.8 or not (q.n_matched_spots==len(g)).all(): raise ValueError(f'Changed matching {ds}/{sid}')
        raw=g[CELL_TYPES].astype(float); rel=raw.div(raw.sum(axis=1),axis=0); xy=g[['x','y']].to_numpy(float)
        if not np.isfinite(xy).all(): raise ValueError(f'Invalid coordinates {ds}/{sid}')
        e,gr=scales(raw,rel,xy,ds,sid); rows.extend(e); qrows.extend(gr)
        print(f'{ds}/{sid}: {len(g)} matched spots',flush=True)
    effects=pd.DataFrame(rows); qc=pd.DataFrame(qrows)
    if len(effects)!=4272 or not np.isfinite(effects['log2_enrichment']).all(): raise ValueError('Unexpected output count or nonfinite enrichment')
    rr=effects[(effects.source_scale=='relative')&(effects.target_scale=='relative')]
    repro=compare(old,rr,KEY,VALUES); grepro=compare(oldqc,qc,GKEY,['n_matched_spots','median_nn_distance','radius','n_edges','mean_degree','median_degree','pct_isolated'])
    out.mkdir(parents=True,exist_ok=False)
    repro.to_csv(out/'v4_relative_reproduction_check.csv',index=False); grepro.to_csv(out/'v4_graph_reproduction_check.csv',index=False)
    if not repro.reproduced.all() or not grepro.reproduced.all(): raise RuntimeError('V4 reproduction failed; inspect audit files, do not interpret new effects')
    effects.to_csv(out/'abundance_scale_effects.csv',index=False)
    wide=effects.pivot(index=KEY,columns=['source_scale','target_scale'],values='log2_enrichment'); wide.columns=[f'{s}_source__{t}_target' for s,t in wide.columns]; wide=wide.reset_index()
    base='relative_source__relative_target'; raw='raw_source__raw_target'
    wide['raw_minus_relative']=wide[raw]-wide[base]
    wide['same_direction_raw_relative']=np.sign(wide[raw])==np.sign(wide[base])
    wide['source_only_change']=wide['raw_source__relative_target']-wide[base]
    wide['target_only_change']=wide['relative_source__raw_target']-wide[base]
    wide.to_csv(out/'abundance_scale_comparison.csv',index=False)
    primary=wide[np.isclose(wide.radius_multiplier,1.35)].copy(); primary.to_csv(out/'primary_abundance_scale_comparison.csv',index=False)
    summary=primary.groupby(['dataset_id','metric']).agg(n_sections=('sample_id','size'),median_relative=(base,'median'),median_raw=(raw,'median'),median_raw_minus_relative=('raw_minus_relative','median'),fraction_same_direction=('same_direction_raw_relative','mean')).reset_index()
    summary.to_csv(out/'abundance_scale_dataset_summary.csv',index=False)
    print(summary.to_string(index=False)); print(f'Validated {len(repro)} V4 effect rows and {len(grepro)} graph rows; {len(effects)} sensitivity rows; saved {out}')

if __name__=='__main__': main()
