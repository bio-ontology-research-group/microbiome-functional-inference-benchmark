# Notebooks

## Manuscript reproduction

`03_manuscript_reproduction.ipynb` is the primary public workflow. It:

1. resolves and validates the processed Hugging Face dataset;
2. displays the versioned 14-contrast manuscript contract;
3. runs the canonical table calculation;
4. renders manuscript figures and LaTeX tables; and
5. validates numerical and output invariants.

The notebook calls functions under `src/` and scripts under `scripts/`; metric
logic is not duplicated in notebook cells.

Run from the repository root:

```bash
python -m jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=7200 \
  notebooks/03_manuscript_reproduction.ipynb
```

Set `FUNCTIONAL_INFERENCE_DATA=/path/to/dataset` to use an existing local copy.

## Reference metric reproductions

The two earlier notebooks reproduce metric families from the benchmark
literature on compact bundled fixtures:

- `01_established_profile_and_group_recovery.ipynb`
- `02_exploratory_effect_ranking_and_deciles.ipynb`

They are retained for metric attribution and teaching. They are not the entry
point for reproducing the current 64-study, four-method manuscript analysis.
