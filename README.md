# Microbiome functional-inference benchmark

This repository accompanies a multi-ecosystem benchmark of methods that infer
microbial community KEGG Ortholog (KO) profiles from amplicon data. The study
asks which component of paired WGS–prediction profile agreement carries
information about biological-effect recovery. It separates the KO structure
shared across samples from sample-by-KO variation, tests constant-profile
references, and evaluates four established inference methods with direct
rank-effect magnitude and directional-recovery diagnostics.

The repository provides:

- a tested Python metric library under `src/picrust_benchmark_metrics/`;
- a versioned 14-contrast manuscript analysis contract under `manuscript/`;
- scripts that regenerate the manuscript's processed-matrix tables and figures
  from the released data;
- a notebook that documents the complete reproduction workflow; and
- historical paper-metric notebooks retained as attribution-focused examples.

No model training, raw-read processing, cluster access, or private
infrastructure is required.

## Data

The processed paired WGS and inferred KO matrices are distributed separately:

**[Functional-inference benchmark dataset on Hugging Face](https://huggingface.co/datasets/bio-ontology-research-group/functional-inference-benchmark)**

The release contains 64 study scopes, 2,288 paired samples, and matrices for
WGS, PICRUSt2, Tax4Fun2, PanFP, and MetGEMs. It does not contain raw reads,
assemblies, or model-training data.

The current manuscript uses 14 biological contrasts. Dataset release
`1.0.0-rc2` predates the addition of the Sun Human TY contrast in its
descriptive manifest, although the required matrices and samples are present.
For this reason the versioned manifest in `manuscript/manifests/` is the
analysis authority. The loader emits a warning for this known mismatch;
`--strict-release` converts it into an error for release audits.

## Installation

```bash
git clone https://github.com/bio-ontology-research-group/microbiome-functional-inference-benchmark.git
cd microbiome-functional-inference-benchmark
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[manuscript,dev]"
```

Python 3.9 or later is supported.

## Reproduce the manuscript

### Automatic dataset download

```bash
python scripts/run_manuscript_analysis.py
python scripts/render_manuscript_figures.py
python scripts/validate_manuscript_outputs.py
```

The first command downloads the processed dataset through
`huggingface_hub` when it is not already cached.

### Existing local dataset

```bash
python scripts/run_manuscript_analysis.py --dataset-root /path/to/dataset
python scripts/render_manuscript_figures.py
python scripts/validate_manuscript_outputs.py
```

Alternatively, set `FUNCTIONAL_INFERENCE_DATA=/path/to/dataset`. Generated
tables are written to `manuscript/results/` and `manuscript/tables/`; figures
are written to `manuscript/figures/`. These generated directories are ignored
by Git except for their README files.

The complete workflow is also described in
`notebooks/03_manuscript_reproduction.ipynb`. The notebook invokes the same
scripts and reusable functions; it does not contain a second implementation of
the metrics.

The released matrices do not contain the upstream read-level inputs used for
the supplementary annotated-count split-half check or the feature-retention
audit. Their completed provenance tables remain described in the manuscript,
but they are intentionally outside this processed-matrix reproduction command.

## Manuscript output map

| Manuscript output | Analysis table(s) | Rendering entry point |
| --- | --- | --- |
| Figure 1: profile-method critical difference | `profile_method_cd_*.tsv` | `plot_profile_method_cd` |
| Figure 2: shared KO structure and profile agreement | `profile_component_variance.tsv`, `profile_agreement_by_study.tsv` | `plot_figure2` |
| Figure 3: constant-profile references | `reference_comparison_*.tsv` | `plot_figure3` |
| Figure 4: effect calibration summary and examples | `effect_calibration_bins.tsv`, `effect_calibration_metrics.tsv` | `plot_effect_summary_examples` |
| Table 1: effect-recovery summary | calibration, direction, and KO-error tables | `write_tables` |
| Figure 5: ordinary versus residualized agreement | `metric_decoupling_extended_*.tsv` | `plot_selected_extended_association_comparison` |
| Figure 6: habitat and effect-magnitude context | `habitat_context.tsv`, `effect_magnitude_context.tsv` | `plot_figure6` |
| Supplementary profile, sensitivity, calibration, direction, KEGG, NSTI, and KO-coverage outputs | documented in `manuscript/OUTPUT_MAP.md` | `scripts/render_manuscript_figures.py` |

The full file-level map, including supplementary tables, is in
[`manuscript/OUTPUT_MAP.md`](manuscript/OUTPUT_MAP.md).

## Repository layout

```text
src/picrust_benchmark_metrics/   reusable metrics and data access
scripts/                         manuscript analysis, rendering, validation
manuscript/manifests/            frozen study/contrast selections
manuscript/resources/            small cited KO/category/NSTI resources
notebooks/                       executable usage and reproduction guides
tests/                           unit and release-contract tests
```

## Metric attribution

Published profile-correlation and differential-KO precedents are credited to
PICRUSt/PICRUSt2, Sun et al., and Matchado et al. Project extensions—such as
BH-defined directional recovery, rank-effect calibration, decomposition, and
constant-profile diagnostics—are labeled separately. See
[`docs/REFERENCES.md`](docs/REFERENCES.md),
[`docs/METRICS_LIBRARY.md`](docs/METRICS_LIBRARY.md), and the analysis contract
for definitions and ownership.

## Tests

```bash
pytest
```

Tests cover library calculations, data-release validation, the 14-contrast
manifest, and numerical invariants of generated manuscript results.

## License

Code is released under the repository license. The processed dataset has its
own license and source-attribution files; third-party source terms continue to
apply.
