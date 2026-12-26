#!/usr/bin/env python3
"""Run all three source analyses and regenerate figures from existing inputs.
Default paths match the Expanse PancSpatial handoff. No frozen files are changed.
"""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=Path.cwd(),help='PancSpatial directory')
    p.add_argument('--input-dir',type=Path,help='Alternative flat directory with input files (for local use)')
    p.add_argument('--out',type=Path,help='New output directory (must not already exist)')
    p.add_argument('--abundance',type=Path,help='Override Elhossiny abundance tar.gz path')
    a=p.parse_args(); project=a.project.resolve(); root=project/'PDAC_lab_handoff'; rev=root/'08_REVISION'; frozen=root/'06_ATLAS_INTEGRATION/frozen/PDAC_ATLAS_V1'
    paths={
      'atlas_sample_celltype_master.csv':frozen/'atlas_sample_celltype_master.csv',
      'atlas_sample_harmonization.csv':frozen/'atlas_sample_harmonization.csv',
      'all_comparisons_descriptive_effects.csv':root/'07_ANALYSIS/05A_COMPOSITION/results/all_comparisons_descriptive_effects.csv',
      'matched_histology_abundance.csv.gz':rev/'results/histology_concordance_v1/matched_histology_abundance.csv.gz',
      'abundance_scale_effects.csv':rev/'results/atlas_abundance_sensitivity_v1/abundance_scale_effects.csv',
      'Elhossiny_spot_annotations.csv.gz':rev/'inputs/Elhossiny/Elhossiny_spot_annotations.csv.gz',
      'Elhossiny_all_abundance_means.tar.gz':project/'Elhossiny_all_abundance_means.tar.gz',
    }
    if a.input_dir: paths={k:a.input_dir.resolve()/k for k in paths}
    if a.abundance: paths['Elhossiny_all_abundance_means.tar.gz']=a.abundance.resolve()
    paths['bell_confirmed_patient_id_patch.csv']=HERE/'bell_confirmed_patient_id_patch.csv'
    missing=[str(v) for v in paths.values() if not v.is_file()]
    if missing: p.error('Missing input files:\n'+'\n'.join(missing))
    out=(a.out or rev/'results/biological_integration_reproduced_v1').resolve()
    if out.exists(): p.error(f'Output already exists: {out}. Choose a new --out path.')
    # Fail before computation if dependencies are missing.
    import numpy, pandas, scipy, matplotlib
    out.mkdir(parents=True)
    def run(script,*args):
        cmd=[sys.executable,str(HERE/script),*map(str,args)]
        print('\nRUN:', ' '.join(cmd),flush=True)
        subprocess.run(cmd,check=True)
    with tempfile.TemporaryDirectory(prefix='pdac_inputs_',dir=out) as tmp:
        stage=Path(tmp)
        for k,v in paths.items(): (stage/k).symlink_to(v.resolve())
        (out/'input_manifest.tsv').write_text('input\tpath\n'+''.join(f'{k}\t{v.resolve()}\n' for k,v in paths.items()))
        comp=out/'composition_revision_v1'; el=out/'Elhossiny_domain_analysis_v1'; bio=out/'biological_integration_v1'
        run('08_composition_reanalysis.py','--inputs',stage,'--out',comp)
        run('08_Elhossiny_domain_analysis.py','--abundance',stage/'Elhossiny_all_abundance_means.tar.gz','--annotations',stage/'Elhossiny_spot_annotations.csv.gz','--master',stage/'atlas_sample_celltype_master.csv','--out',el)
        (stage/'composition_revision_v1').symlink_to(comp,target_is_directory=True)
        (stage/'Elhossiny_domain_analysis_v1').symlink_to(el,target_is_directory=True)
        run('09_biological_integration.py','--root',stage,'--out',bio)
        run('10_plot_biological_integration.py','--results',bio,'--out',out/'figures')
    print('\nSUCCESS:',out,flush=True)
if __name__=='__main__': main()
