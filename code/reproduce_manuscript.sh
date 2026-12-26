#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
CODE="$ROOT/code/revision"
DATA="$ROOT/source_data"
RESULTS="$DATA/08_REVISION/results"
OUT=""
XENIUM=""
while (( $# )); do
    case "$1" in
        --outdir) OUT="${2:?Missing --outdir argument}"; shift 2 ;;
        --xenium-dir) XENIUM="${2:?Missing --xenium-dir argument}"; shift 2 ;;
        -h|--help) echo "Usage: bash code/reproduce_manuscript.sh [--outdir NEW_DIR] [--xenium-dir /path/to/PanIN1144]"; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
if [[ -n "$OUT" ]]; then
    mkdir -p -- "$OUT"
    if [[ -n "$(ls -A -- "$OUT")" ]]; then echo "Output directory must be empty: $OUT" >&2; exit 2; fi
    OUT="$(cd -- "$OUT" && pwd -P)"
else
    OUT="$(mktemp -d "${TMPDIR:-/tmp}/pdac-manuscript.XXXXXX")"
fi
if [[ -n "$XENIUM" ]]; then
    XENIUM="$(cd -- "$XENIUM" && pwd -P)"
    [[ "$(basename -- "$XENIUM")" == "PanIN1144" && -f "$XENIUM/morphology_focus.ome.tif" && -f "$XENIUM/experiment.xenium" ]] || {
        echo "Expected original PanIN1144 directory with morphology_focus.ome.tif and experiment.xenium" >&2; exit 2;
    }
fi
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MPLBACKEND=Agg
PY="${PYTHON:-python}"
"$PY" - "$ROOT" "$OUT" "$XENIUM" <<'PY'
import csv, hashlib, json, platform, sys
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
if sys.version_info < (3, 9):
    sys.exit("Python >=3.9 required for Script 37.")
root, out = map(Path, sys.argv[1:3])
packages = ["numpy","pandas","matplotlib"]
if sys.argv[3]:
    packages.extend(["tifffile","imagecodecs"])
versions = {}
for name in packages:
    try: versions[name] = version(name)
    except PackageNotFoundError: sys.exit("Missing package: " + name)
sig = root/"reference/PDAC_reference_v1_signatures.csv"
expected = "6c565a44cae9a7c37b02ee27fc9816f8a49e3507266785d74e264838af8077b2"
assert hashlib.sha256(sig.read_bytes()).hexdigest() == expected, "Frozen signature hash mismatch"
with sig.open(newline="") as f:
    r = csv.reader(f); header = next(r); genes = [row[0] for row in r]
assert len(header)==15 and len(genes)==12036 and len(set(genes))==12036
assert genes == (root/"reference/PDAC_reference_v1_training_genes.txt").read_text().splitlines()
(out/"software_versions.json").write_text(json.dumps({"python":platform.python_version(),"packages":versions},indent=2)+"\n")
print("PASS: frozen reference")
PY
echo "Reproduction outputs: $OUT"
"$PY" "$CODE/15_plot_figure1_revised.py" --root "$DATA" --out "$OUT/Figure1"
"$PY" "$CODE/33_plot_figure2_final.py" --root "$DATA" --out "$OUT/Figure2"
"$PY" "$CODE/34_plot_figure3_final.py" --root "$DATA" --out "$OUT/Figure3"
"$PY" "$CODE/32_plot_figure4_revised.py" --root "$DATA" --out "$OUT/Figure4"
"$PY" "$CODE/36_plot_figure5_final.py" --root "$DATA" --out "$OUT/Figure5"
if [[ -n "$XENIUM" ]]; then
    "$PY" "$CODE/35_plot_figure6_final.py" \
        --input "$XENIUM" \
        --quantification "$RESULTS/xenium_mixed_duct_quantification_v1" \
        --vertices "$RESULTS/xenium_matched_roi_proposal_v1/provisional_roi_vertices.csv" \
        --registration "$RESULTS/xenium_mixed_duct_registration_v1/registration_qc.json" \
        --annotation "$RESULTS/xenium_final_annotation_v1/frozen_cell_fibroblast_candidates.csv.gz" \
        --membership "$RESULTS/xenium_roi_cellularity_qc_v1/roi_cell_membership_blinded.csv.gz" \
        --outdir "$OUT/Figure6"
else
    echo "Figure 6 skipped: specify --xenium-dir to include it"
fi
STATS="$OUT/supplementary_inputs"
mkdir -- "$STATS"
cp -- "$DATA/supplementary_inputs/"*.csv "$STATS/"
ln -s -- "$RESULTS/biological_integration_reproduced_v1/composition_revision_v1" "$STATS/composition_revision_v1"
ln -s -- "$OUT/Figure2" "$STATS/Figure2_v2_final"
ln -s -- "$OUT/Figure3" "$STATS/Figure3_v2_final"
ln -s -- "$OUT/Figure4" "$STATS/Figure4_v2_verified"
ln -s -- "$ROOT/reference/PDAC_reference_v1_signatures.csv" "$STATS/PDAC_reference_v1_signatures (1).csv"
ln -s -- "$ROOT/reference/PDAC_reference_v1_training_genes.txt" "$STATS/PDAC_reference_v1_training_genes (1).txt"
"$PY" "$CODE/37_build_supplementary_tables.py" --input-dir "$STATS" --out "$OUT/supplementary_tables"
"$PY" - "$OUT/supplementary_tables" "$ROOT/supplementary_tables/csv" <<'PY'
import json, sys
from pathlib import Path
import pandas as pd
new, old = map(Path,sys.argv[1:])
files = sorted(old.glob("*.csv"))
assert len(files)==13, "Unexpected archived CSV count"
for f in files:
    pd.testing.assert_frame_equal(pd.read_csv(new/f.name),pd.read_csv(f),check_dtype=False,check_exact=False,rtol=1e-10,atol=1e-12)
    print("PASS:", f.name)
assert json.loads((new/"VERIFICATION.json").read_text())==json.loads((old/"VERIFICATION.json").read_text())
print("SUCCESS: Supplementary CSVs reproduced")
PY
echo "SUCCESS: requested manuscript reproduction completed in $OUT"
