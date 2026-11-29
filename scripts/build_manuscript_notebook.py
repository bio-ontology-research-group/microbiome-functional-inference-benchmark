#!/usr/bin/env python3
"""Build the version-controlled manuscript reproduction notebook."""

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks" / "03_manuscript_reproduction.ipynb"


def markdown(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


notebook = nbf.v4.new_notebook()
notebook["metadata"]["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}
notebook["metadata"]["language_info"] = {"name": "python", "version": "3"}
notebook["cells"] = [
    markdown(
        """
# Reproduce the manuscript benchmark

This notebook is the reader-facing guide to the complete manuscript workflow.
It uses the same reusable package and scripts as the command-line workflow; no
metric is reimplemented in notebook cells.

The analysis compares paired WGS KO profiles with PICRUSt2, Tax4Fun2, PanFP,
and MetGEMs across 64 study scopes. Fourteen prespecified biological contrasts
are used for direct effect-recovery analyses.
"""
    ),
    markdown(
        """
## 1. Locate and validate the processed dataset

Pass a local directory with `FUNCTIONAL_INFERENCE_DATA`, or leave it unset to
download the dataset from Hugging Face. The release contains processed
sample-by-KO matrices only; this workflow does not process raw reads.
"""
    ),
    code(
        """
import os
from pathlib import Path
import pandas as pd

from picrust_benchmark_metrics import resolve_dataset_root, validate_dataset_root

repository = Path.cwd()
if not (repository / "pyproject.toml").exists():
    repository = repository.parent

dataset_root = resolve_dataset_root(os.environ.get("FUNCTIONAL_INFERENCE_DATA"))
release = validate_dataset_root(dataset_root)
pd.Series({
    "release_version": release.get("release_version"),
    "study_scopes": release["study_scopes"],
    "paired_samples": release["paired_samples"],
    "methods": ", ".join(release["methods"]),
})
"""
    ),
    markdown(
        """
## 2. Inspect the frozen manuscript contract

The manuscript manifest is versioned independently from the matrix release so
that group labels and matched pairs are explicit and reviewable.
"""
    ),
    code(
        """
contrasts = pd.read_csv(
    repository / "manuscript/manifests/biological_contrasts.tsv", sep="\t"
)
contrasts[[
    "reporting_order", "contrast_id", "design", "group_a", "group_b",
    "group_a_units", "group_b_units", "selected_samples",
]]
"""
    ),
    markdown(
        """
## 3. Calculate manuscript tables

This is the computationally intensive stage. It constructs the profile and
effect evaluation surfaces, runs the decomposition and reference analyses,
calculates effect calibration/direction/error summaries, and performs the
prespecified permutation and paired-bootstrap analyses.
"""
    ),
    code(
        """
import subprocess
import sys

subprocess.run(
    [
        sys.executable,
        str(repository / "scripts/run_manuscript_analysis.py"),
        "--dataset-root", str(dataset_root),
    ],
    cwd=repository,
    check=True,
)
"""
    ),
    markdown(
        """
## 4. Render and validate figures and tables

Rendering reads the numerical TSV files and never recalculates metrics. The
validation script checks the population, surfaces, method set, contrast count,
binning rules, statistical families, and expected output files.
"""
    ),
    code(
        """
for script in ["render_manuscript_figures.py", "validate_manuscript_outputs.py"]:
    subprocess.run(
        [sys.executable, str(repository / "scripts" / script)],
        cwd=repository,
        check=True,
    )
"""
    ),
    markdown(
        """
## 5. Inspect the principal numerical summaries

The table-to-figure mapping is documented in `manuscript/OUTPUT_MAP.md`.
"""
    ),
    code(
        """
results = repository / "manuscript/results"
display(pd.read_csv(results / "profile_agreement_by_study.tsv", sep="\t").head())
display(pd.read_csv(results / "effect_calibration_metrics.tsv", sep="\t").head())
display(pd.read_csv(results / "direction_agreement_by_contrast.tsv", sep="\t").head())
display(pd.read_csv(results / "metric_decoupling_extended_paired_differences.tsv", sep="\t"))
"""
    ),
    markdown(
        """
## Method provenance

Profile-correlation and differential-KO precedents are credited to
PICRUSt/PICRUSt2, Sun et al., and Matchado et al. The shared-KO decomposition,
constant-profile diagnostics, BH-defined directional analyses, and effect
calibration/error summaries are project extensions. See `docs/REFERENCES.md`
and `docs/MANUSCRIPT_ANALYSIS_CONTRACT.md` for exact definitions.
"""
    ),
]

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(notebook, OUTPUT)
print(OUTPUT)
