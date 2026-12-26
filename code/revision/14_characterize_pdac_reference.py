#!/usr/bin/env python3
"""Describe the frozen reference signatures; no model fitting or input changes.
Run from PancSpatial, or specify --reference and --outdir.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Illustrative canonical panels, not markers independently discovered or validated here.
# Ductal and fibroblast subtype markers overlap by design.
PANELS = {'Acinar': ['PRSS1', 'CPA1', 'AMY2A', 'CTRB1'], 'Ductal_Normal': ['KRT7', 'KRT19', 'CFTR', 'MUC1'], 'Ductal_Metaplastic': ['KRT19', 'MUC5AC', 'TFF1', 'TFF2'], 'Malignant_Epithelial': ['S100P', 'CEACAM5', 'CEACAM6', 'KRT17'], 'Endocrine': ['INS', 'GCG', 'SST', 'CHGA'], 'CAF': ['FAP', 'POSTN', 'COL1A1', 'ACTA2'], 'Fibroblast_PSC': ['DCN', 'LUM', 'PDGFRA', 'COL1A2'], 'Endothelial': ['PECAM1', 'VWF', 'EMCN', 'KDR'], 'Macrophage': ['CD68', 'CSF1R', 'C1QA', 'C1QB'], 'Monocyte': ['FCN1', 'S100A8', 'S100A9', 'CD14'], 'Dendritic': ['CD1C', 'FCER1A', 'CLEC10A', 'ITGAX'], 'B_cell': ['MS4A1', 'CD79A', 'CD19', 'CD22'], 'Plasma': ['MZB1', 'JCHAIN', 'SDC1', 'IGHG1'], 'T_cell': ['CD3D', 'CD3E', 'TRAC', 'CD2']}
PREFIX = "means_per_cluster_mu_fg_"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("PDAC_lab_handoff/PDAC_GitHub_release/reference/PDAC_reference_v1_signatures.csv"))
    parser.add_argument("--outdir", type=Path, default=Path("PDAC_lab_handoff/08_REVISION/results/reference_characterization_v1"))
    args = parser.parse_args()
    src, out = args.reference, args.outdir
    df = pd.read_csv(src)
    if "gene_symbol" not in df or df.gene_symbol.isna().any() or df.gene_symbol.duplicated().any():
        raise ValueError("Missing or duplicate gene symbols")
    if any(not c.startswith(PREFIX) for c in df.columns if c != "gene_symbol"):
        raise ValueError("Unexpected signature column")
    sig = df.set_index("gene_symbol").rename(columns=lambda c: c[len(PREFIX):])
    if not sig.columns.is_unique or set(sig.columns) != set(PANELS):
        raise ValueError("Unexpected reference population set")
    sig = sig.loc[:, list(PANELS)].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(sig.values).all() or (sig.values < 0).any():
        raise ValueError("Invalid signature values")
    out.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    qc = {"source": str(src), "sha256": sha, "genes": len(sig), "populations": sig.shape[1],
          "duplicate_genes": 0, "nonfinite_entries": 0, "negative_entries": 0,
          "minimum": float(sig.values.min()), "maximum": float(sig.values.max()),
          "note": "Fitted expression signatures, not source cell counts or independent validation."}
    (out / "reference_qc.json").write_text(json.dumps(qc, indent=2) + "\n")
    rows, plot_rows, labels, centers, group_labels, boundaries = [], [], [], [], [], []
    for group, genes in PANELS.items():
        start = len(plot_rows)
        for gene in genes:
            if gene not in sig.index:
                rows.append({"panel":group, "gene":gene, "present":False})
                continue
            v = sig.loc[gene]
            peak = float(v.max())
            rank = int((v > v[group]).sum() + 1)
            rows.append(dict(panel=group, gene=gene, present=True, highest_population=v.idxmax(),
                             intended_signature=float(v[group]), intended_rank=rank,
                             intended_relative_to_max=float(v[group]/peak) if peak else np.nan,
                             **v.to_dict()))
            plot_rows.append(v.values / peak if peak else np.full(len(v), np.nan))
            labels.append(gene)
        if len(plot_rows)>start:
            centers.append((start+len(plot_rows)-1)/2)
            group_labels.append(group.replace("_"," "))
            boundaries.append(len(plot_rows)-0.5)
    markers = pd.DataFrame(rows)
    markers.to_csv(out/"canonical_marker_signatures.csv", index=False)
    summary = []
    for group in PANELS:
        sub = markers.loc[markers.panel == group]
        present = sub.loc[sub.present]
        summary.append(dict(population=group, requested=len(sub), present=len(present),
                            missing=";".join(sub.loc[~sub.present,"gene"]),
                            intended_rank_1=int((present.intended_rank==1).sum()),
                            median_intended_relative_to_max=present.intended_relative_to_max.median()))
    pd.DataFrame(summary).to_csv(out/"marker_panel_summary.csv", index=False)
    # Global profile similarity is descriptive only, not a measure of deconvolution accuracy.
    np.log1p(sig).corr().to_csv(out/"signature_log1p_pearson.csv")
    a = np.asarray(plot_rows)
    fig, ax = plt.subplots(figsize=(10.5, 12.5))
    im = ax.imshow(a, aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks(range(len(PANELS)))
    ax.set_xticklabels([k.replace("_"," ") for k in PANELS], rotation=55, ha="left", fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.tick_params(axis="both", length=0)
    for y in boundaries[:-1]:
        ax.axhline(y, color="white", lw=0.9)
    for y, label in zip(centers, group_labels):
        ax.text(-0.17, y, label, ha="right", va="center", fontsize=8,
                transform=ax.get_yaxis_transform())
    fig.subplots_adjust(left=.25, right=.92, top=.84, bottom=.085)
    cax = fig.add_axes([.35,.037,.42,.012])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Signature value / maximum across populations for that gene", fontsize=9)
    fig.suptitle("PDAC_reference_v1 | canonical marker signatures", fontsize=15, y=.98)
    fig.text(.5,.945,"Illustrative marker panels; shared lineage markers are expected", ha="center", fontsize=10)
    for ext in ["png","svg"]:
        fig.savefig(out/("reference_marker_heatmap."+ext), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(qc, indent=2))
    print(pd.DataFrame(summary).to_string(index=False))
    print("SUCCESS:", out.resolve())

if __name__ == "__main__":
    main()
