# Scripts

Reader-facing manuscript workflow:

- `run_manuscript_analysis.py` calculates every canonical numerical table from
  the released processed matrices and versioned manuscript manifests.
- `render_manuscript_figures.py` renders figures and LaTeX tables from those
  numerical tables. It does not recalculate metrics.
- `validate_manuscript_outputs.py` checks scientific and file-level invariants.
- `build_manuscript_notebook.py` regenerates the public notebook source.

Historical helper scripts used by the two compact reference notebooks are
retained for those notebooks only. They are not required for the current
manuscript reproduction workflow.
