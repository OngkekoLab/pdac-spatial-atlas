#!/usr/bin/env python3
"""Elhossiny domain analysis; no modification of source inputs."""
import argparse, tarfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--abundance",required=True)
    ap.add_argument("--annotations",required=True)
    ap.add_argument("--master",required=True)
    ap.add_argument("--out",required=True)
    args=ap.parse_args()
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    master=pd.read_csv(args.master)
    master=master[master.dataset_id.eq("Elhossiny")]
    meta=pd.read_csv(args.annotations)
    pat=r"([ACGT]+-\d+)$"
    meta["barcode"]=meta.original_spot_id.str.extract(pat)[0]
    assert meta.barcode.notna().all() and not meta.duplicated(["sample_Id","barcode"]).any()
    assert not meta.duplicated(["sample_Id","array_row","array_col"]).any()
    types=sorted(master.cell_type.unique())
    assert len(types)==14
    names=types+["Combined_myeloid","Combined_fibroblast"]
    qc=[]; graphs=[]; results=[]; seen=set()
    with tarfile.open(args.abundance) as tar:
        for member in tar.getmembers():
            if not member.isfile() or not member.name.endswith("_abundance_mean.csv"): continue
            sid=Path(member.name).parent.name
            assert sid not in seen, sid
            seen.add(sid)
            x=pd.read_csv(tar.extractfile(member))
            x.columns=[c[len("meanscell_abundance_w_sf_"):] if c.startswith("meanscell_abundance_w_sf_") else c for c in x.columns]
            x["barcode"]=x.spot_id.str.extract(pat)[0]
            assert x.barcode.notna().all() and not x.barcode.duplicated().any(), sid
            raw=x[types].to_numpy()
            assert np.isfinite(raw).all() and (raw>=0).all() and (raw.sum(1)>0).all(), sid
            rel=raw/raw.sum(1)[:,None]
            orig=master[master.sample_id.eq(sid)].set_index("cell_type").loc[types]
            n_orig=int(orig.n_spots.iloc[0])
            raw_err=float(np.max(abs(raw.mean(0)-orig.mean_abundance)))
            rel_err=float(np.max(abs(rel.mean(0)-orig.mean_proportion)))
            id_pass=bool(x.spot_id.str.startswith(sid+"__").all())
            valid=id_pass and len(x)==n_orig and raw_err<1e-8 and rel_err<1e-8
            mm=meta[meta.sample_Id.eq(sid)]
            # Do not join invalid files even if barcodes happen to overlap.
            j=x.merge(mm,on="barcode",validate="one_to_one") if valid else x.iloc[:0]
            qc.append(dict(sample_id=sid,abundance_n=len(x),original_n=n_orig,annotation_n=len(mm),
                           matched_n=len(j),fraction_abundance=len(j)/len(x),
                           fraction_annotation=len(j)/len(mm) if len(mm) else np.nan,
                           max_raw_diff=raw_err,max_rel_diff=rel_err,spot_prefix_pass=id_pass,
                           abundance_validation_pass=valid,
                           status="invalid_abundance" if not valid else "no_annotations" if mm.empty else
                           "pass" if len(j)==len(mm) else "incomplete_annotation_match"))
            if j.empty: continue
            xy=j[["array_col","array_row"]].to_numpy()*np.array([1,np.sqrt(3)])
            # Standard Visium hex lattice: horizontal offset 2 or diagonal (+/-1,+/-1).
            pairs=cKDTree(xy).query_pairs(2.01,output_type="ndarray")
            G=csr_matrix((np.ones(2*len(pairs)),(np.r_[pairs[:,0],pairs[:,1]],np.r_[pairs[:,1],pairs[:,0]])),shape=(len(j),len(j)))
            deg=np.asarray(G.sum(1)).ravel()
            assert deg.max()<=6, sid
            graphs.append(dict(sample_id=sid,n=len(j),median_degree=np.median(deg),isolated=int((deg==0).sum())))
            raw=j[types].to_numpy()
            for scale,mat in [("raw",raw),("relative",raw/raw.sum(1)[:,None])]:
                mat=np.column_stack([mat,mat[:,types.index("Macrophage")]+mat[:,types.index("Monocyte")],
                                          mat[:,types.index("CAF")]+mat[:,types.index("Fibroblast_PSC")]])
                nb=(G@mat)/np.maximum(deg,1)[:,None]
                for lab in ["Ducts","PanIN/GLTumor","PDTumor"]:
                    sel=j.SpatialDomain.eq(lab).to_numpy()
                    connected=sel&(deg>0)
                    if not sel.any(): continue
                    for k,typ in enumerate(names):
                        results.append(dict(sample_id=sid,person=j.patient_or_donor_Id.iloc[0],tissue=j.tissue.iloc[0],
                            domain=lab,scale=scale,cell_type=typ,n_spots=int(sel.sum()),n_connected=int(connected.sum()),
                            composition=mat[sel,k].mean(),neighborhood=nb[connected,k].mean() if connected.any() else np.nan))
    assert seen==set(master.sample_id), (seen^set(master.sample_id))
    qc=pd.DataFrame(qc); qc.to_csv(out/"input_validation.csv",index=False)
    pd.DataFrame(graphs).to_csv(out/"graph_qc.csv",index=False)
    d=pd.DataFrame(results); d.to_csv(out/"domain_metrics_by_section.csv",index=False)
    donor=d[d.tissue.eq("Healthy")]
    w=donor.pivot(index=["sample_id","person","scale","cell_type"],columns="domain",values=["composition","neighborhood","n_connected","n_spots"])
    r=pd.DataFrame(index=w.index)
    for lab,short in [("Ducts","duct"),("PanIN/GLTumor","panin")]:
        r["n_"+short]=w["n_connected",lab]
        r["n_"+short+"_spots"]=w["n_spots",lab]
    r["composition_delta"]=w["composition","PanIN/GLTumor"]-w["composition","Ducts"]
    r["neighborhood_log2_ratio"]=np.log2(w["neighborhood","PanIN/GLTumor"]/w["neighborhood","Ducts"])
    r=r.reset_index()
    # Exploratory inclusion rule inherited from earlier lesion analysis: >=10 connected source spots in each domain.
    r["eligible_10"]=(r.n_duct>=10)&(r.n_panin>=10)
    r.to_csv(out/"within_donor_contrasts.csv",index=False)
    eligible=r[r.eligible_10]
    assert not eligible.duplicated(["person","scale","cell_type"]).any(), "Repeated donor sections need aggregation"
    summary=eligible.groupby(["scale","cell_type"]).agg(n=("person","nunique"),
        median_composition_delta=("composition_delta","median"),
        median_neighborhood_log2_ratio=("neighborhood_log2_ratio","median"),
        n_composition_negative=("composition_delta",lambda z:(z<0).sum()),
        n_neighborhood_negative=("neighborhood_log2_ratio",lambda z:(z<0).sum())).reset_index()
    summary.to_csv(out/"within_donor_summary.csv",index=False)
    print(qc.to_string(index=False))
    print(summary.to_string(index=False))
if __name__=="__main__":
    main()
