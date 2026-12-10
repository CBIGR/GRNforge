"""
Optional per-dataset settings for stages 2-4.

Without GRNFORGE_CONFIG the scripts use their built-in paths (the bundled test dataset). To run another dataset
without editing the scripts, write a JSON file with the keys to override and point GRNFORGE_CONFIG at it:

    GRNFORGE_CONFIG=/path/to/dataset.json python scripts/GRNforge/grn_prediction/baseGRN.py

Keys (all optional; relative paths are relative to the working directory, which must be the repository root):
    stage 2:   tf_motif_mapping_file, peak_footprint_file, TSS_annotated_peaks, TFBS_peak_annotation, TF_list
    stage 2-4: base_grn            the base-GRN pickle (written by stage 2, read by stages 3 and 4)
    stage 3-4: expression_h5ad, geneactivity_h5ad, stage3_results (folder holding the run folders), run_name
    stage 3:   cliques, resume     (true: skip chunks whose output is complete, to continue an interrupted run)
    stage 4:   annotation_h5ad, networks_folder (where the per-mode network pickles go), signature_folder,
               aucell_workers, binarize_workers
Keep the file next to the run's outputs, so it records how they were made.
"""
import json
import os

KNOWN_KEYS = {
    'tf_motif_mapping_file', 'peak_footprint_file', 'TSS_annotated_peaks', 'TFBS_peak_annotation', 'TF_list',
    'base_grn', 'expression_h5ad', 'geneactivity_h5ad', 'stage3_results', 'run_name', 'cliques', 'resume',
    'annotation_h5ad', 'networks_folder', 'signature_folder', 'aucell_workers', 'binarize_workers',
}


def load_run_config():
    """The settings in the JSON file named by GRNFORGE_CONFIG, or {} when it is not set."""
    path = os.environ.get('GRNFORGE_CONFIG')
    if not path:
        return {}
    with open(path) as handle:
        config = json.load(handle)
    unknown = sorted(set(config) - KNOWN_KEYS)
    if unknown:
        raise ValueError(f'{path}: unknown settings {unknown} (known: {sorted(KNOWN_KEYS)})')
    print(f'Settings from {path}:')
    for key in sorted(config):
        print(f'  {key} = {config[key]}')
    return config
