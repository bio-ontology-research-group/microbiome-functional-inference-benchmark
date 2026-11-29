# Historical research scope

This repository began as a consolidation of metrics used to evaluate
amplicon-based functional inference. The reusable library and teaching
notebooks retain three metric families:

1. PICRUSt2-style sample-profile agreement and KO coverage.
2. Matchado- and Sun-derived biological-group recovery metrics, with their
   original sources credited in the metric guide.
3. Project extensions for effect calibration, directional recovery, and
   prediction-ranked outcome composition.

The publication workflow evaluates already-computed WGS and predicted KO
profiles. It does not train models, process raw reads, or require cluster
infrastructure. Its authoritative analysis specification is
[`MANUSCRIPT_ANALYSIS_CONTRACT.md`](MANUSCRIPT_ANALYSIS_CONTRACT.md).

The frozen manuscript cohort contains 64 paired-profile studies. Fourteen
biological contrasts are defined in
`manuscript/manifests/biological_contrasts.tsv`; analyses that require group
labels are restricted to those contrasts.
