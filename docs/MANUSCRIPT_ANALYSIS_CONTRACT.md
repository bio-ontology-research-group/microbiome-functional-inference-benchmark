# Canonical manuscript analysis contract

This contract separates the frozen paper-reproduction notebooks from the
analysis used for the manuscript. Reproduction notebooks retain the choices
made by PICRUSt2, Sun, and Matchado. Manuscript figures and tables are generated
only by the canonical pipeline described here.

## Analysis populations

- Profile analyses use all 64 biological cohorts and 2,288 paired samples.
- Biological-effect analyses use exactly the 14 accepted contrasts recorded in
  `briefings_in_bioinformatics_manuscript/publication_manifests/biological_contrasts.tsv`.
- Unavailable candidate contrasts are retained only in provenance audits and
  never enter manuscript result tables, figures, or denominators.
- All 14 contrasts remain in the primary analysis. A supplementary sensitivity
  omits Blueberry and Brooks forward, the two established contrasts in which
  one biological group contains fewer than 10 independent units. The 10-unit
  value is a reviewer-requested sensitivity threshold, not an eligibility rule.

## KO surfaces

### Study-observed profile surface

For study `s`, start from the 6,220-KO evaluation set defined by Douglas et al.
They formed this set by retaining KOs theoretically available from every
approach in their comparison: PICRUSt2, PICRUSt1, HUMAnN2, Piphillin, PanFP and
Tax4Fun2. Retain KOs with non-zero total WGS abundance in that study.
Prediction matrices are reindexed to this surface and absent columns are
zero-filled. Figures 1--3 use this surface.

### WGS-defined contrast surface

For contrast `c`, normalize each complete source matrix by sample before KO
selection. Within the fixed profile universe, retain KOs detected in at least
5% of the selected WGS samples. Prediction matrices are reindexed to the
resulting WGS-defined surface and absent prediction KOs are zero-filled.
Prediction methods do not determine KO eligibility.

### WGS-significant directional surface

Within each accepted contrast, apply Benjamini--Hochberg correction to the WGS
KO-test family on the WGS-defined contrast surface. Directional analyses use
KOs with WGS `q <= 0.05` and define direction from the WGS effect sign.
Magnitude calibration uses the complete WGS-defined contrast surface.
Direction agreement is reported only for contrasts containing at least 50
WGS-significant KOs. All 13 primary contrasts satisfy this support rule.

### Category-supported directional surface

KEGG analyses intersect the WGS-significant directional surface with the KEGG
mapping. KEGG's many-to-many assignments are retained. A
category--contrast cell is included only when it contains at least 10 distinct
relevant KOs.

## Aggregation

- Sample-wise profile metrics are calculated per sample.
- Study summaries are calculated within study; manuscript-wide profile
  summaries weight the 64 studies equally.
- Environment summaries first summarize samples within study--environment
  blocks and then weight contributing studies equally.
- Biological-effect and context metrics are calculated within contrast and
  then summarize the 14 contrasts equally.

## Figure 1 comparisons

All defined sample-wise Spearman correlations are retained. Before the
environment panels are tested, the four inference methods are ranked across
the 64 complete study blocks using each study's median sample-wise Spearman
correlation. A Friedman test and Nemenyi post-hoc comparison define the
study-level critical-difference summary. PICRUSt2, the method with the lowest
mean rank, is used as the common reference for the Figure 1 comparisons.
Within each environment, every displayed comparator is compared with PICRUSt2
using paired-sample Wilcoxon tests. Benjamini--Hochberg correction is applied
across the complete family of 60 displayed comparisons, and symbols are based
on the adjusted q-values.

## Effect magnitude and direction

- Unpaired contrasts use Mann--Whitney U effects,
  `2U/(n_A*n_B)-1`.
- Paired contrasts use the matched-pairs rank-biserial effect.
- Magnitude calibration orders KOs by predicted effect and divides them into
  ten deterministic equal-count prediction-quantile bins.
- The sole manuscript calibration model is the KO-count-weighted regression
  across the ten bin means:
  `mean WGS effect = intercept + slope * mean predicted effect`.
- Effect-ECE is the KO-count-weighted absolute identity gap across those ten
  bins.
- Directional response curves use ten fixed-width predicted-effect intervals
  spanning `[-1, 1]`. These are signed fixed-width effect intervals, not
  prediction-quantile bins.
- The unbinned KO-level slope is not a manuscript metric.

The historical effect-ECE name refers only to the KO-count-weighted absolute
gap between the ten conditional bin means. It is therefore a **binned
conditional-mean calibration diagnostic**, not an error over individual KOs.
The supplemental KO-level error audit reports mean absolute error (MAE), the
zero-effect baseline `mean(abs(WGS effect))`, and
`MAE skill = 1 - model MAE / zero-effect MAE`. Skill is undefined when the
zero-effect MAE is exactly zero.

For the reported binned calibration slope, the supplemental component audit
uses the same ten bin means and KO-count weights. It reports the weighted
Pearson association and the dispersion ratio
`SD(WGS bin means) / SD(predicted bin means)`, and verifies numerically that
`slope = weighted Pearson r * dispersion ratio`. Equal-weight KO-level
association and dispersion summaries are retained under explicitly unbinned
names and never substituted for the manuscript slope.

As a scale sensitivity, sample-relative profiles are re-closed on each
WGS-defined contrast surface, transformed by CLR with pseudocount `1e-6`, and
summarized as group-A minus group-B mean CLR abundance per KO. Paired contrasts
use the mean of within-pair A-minus-B CLR differences. These CLR differences
are supplemental; rank-biserial effects remain primary.

With WGS effect on the vertical axis and predicted effect on the horizontal
axis, the slope combines the weighted association and the WGS-to-predicted
dispersion ratio. A subunit slope can therefore arise from weak correspondence
between the bin means, a dispersion ratio below one, or both; it is not read as
a stand-alone measure of prediction spread.

The habitat trust map uses KO-level MAE skill rather than calibration slope as
its magnitude panel. Skill is calculated within each contrast--method block
before contrasts are weighted equally within an EMPO habitat. The zero line is
the paired no-effect prediction, positive values have lower individual-KO
error, negative values have greater error, and one denotes exact effect
recovery.

## Reference profiles

- **Global reference:** the equal-study mean of target-excluded donor-study WGS
  means, repeated for every target-study sample.
- **Environment reference:** exact-environment donor samples are summarized
  within donor study, donor studies are weighted equally, environment vectors
  are combined according to the target study's environment composition, and
  the resulting single vector is repeated for every target-study sample.
- **Cross-study PICRUSt2 reference:** the equal-study mean of target-excluded
  donor-study PICRUSt2 mean profiles, repeated for every target-study sample.
- **Fixed three-sample study prior:** exactly three target-study WGS samples
  are selected once per repeat, their mean is repeated for all remaining
  samples, and the three construction samples are excluded from evaluation.
  The primary summary uses 100 reproducible repeats and reports the spread
  across complete benchmark repetitions.

All four references are constant within the target study and therefore have
zero predicted within-study biological effect. Every reference is compared
with PICRUSt2 on exactly the studies where that reference is available. The
one-to-10% fixed-prior sensitivity analysis is supplementary.

The PICRUSt2 profile-agreement summary is audited separately for the seven
validation studies named in the released Douglas et al. Figure 2 script and
for the expanded 64-study population. Pooled-sample and equal-study summaries
are both reported so that scope and aggregation are not conflated.

## Direct profile-versus-effect association test

For each of the 56 accepted contrast--method blocks, ordinary and residualized
sample-wise profile agreement are summarized by their median Spearman
correlation. Associations with KO effect-size Spearman, binned calibration
slope, WGS-significant direction agreement, effect-ECE, and absolute binned
calibration intercept are calculated after ranking both variables and removing
the prediction-method-specific mean rank.

The methodological comparison is tested directly as
`delta r = r(residualized agreement, effect metric) - r(ordinary agreement,
effect metric)`. Each of 5,000 bootstrap replicates resamples the 12 source
studies once and recalculates both associations from the same replicate before
taking their difference. For lower-is-better error outcomes (effect-ECE and
absolute intercept), an oriented difference reverses the sign so that a
positive value always favors residualized agreement. The literal signed
difference is retained alongside the oriented result. Two-sided null-centred
paired-bootstrap p-values are BH-adjusted across the five effect outcomes.

The established group-label-free comparator is KO-wise across-sample
agreement. For every contrast--method block, Spearman correlation is
calculated across the selected samples separately for each KO on the same
study-observed profile surface, and the defined KO correlations are summarized
by their median. A second direct comparison replaces ordinary profile
agreement with this KO-wise summary. Residualized and KO-wise associations are
recalculated within the same 5,000 source-study bootstrap replicate before
computing `delta r = r(residualized, effect metric) - r(KO-wise, effect
metric)`. These five tests form a separate BH family.

An extended supplemental audit reruns the same method-adjusted rank comparison
for KO-level MAE/MAE skill, the separate binned slope components, and coherent
CLR-effect sensitivity outcomes. All declared outcomes share the same 5,000
source-study bootstrap replicates. Within a replicate, the ordinary,
residualized, and KO-wise associations are calculated from the same resampled
studies before either paired difference is taken. Lower-is-better error
outcomes are sign-oriented only after the literal association difference has
been retained.

## Biological-effect baselines

The zero-effect baseline assigns predicted effect zero to every KO. KO-level
MAE, MAE skill, and direction agreement are defined. Rank-effect association
and calibration slope are undefined because the prediction is constant.
Binned conditional-mean calibration is also left undefined because lexical
tie-breaking would create an arbitrary ranking of identical predictions.

The label-permutation baseline keeps WGS effects and WGS BH significance fixed
and randomizes only the prediction-side biological labels. Unpaired contrasts
use 1,000 deterministic permutations with the observed group sizes fixed.
Paired contrasts use 1,000 deterministic independent within-pair side swaps.
Permutation distributions and per-block summaries are persisted with their
seeds and design-preservation audit. These per-block empirical comparisons are
descriptive and are not silently promoted into a manuscript-wide testing
family.

## NSTI

NSTI is PICRUSt2-specific. Associations use all 14 accepted contrasts and are
descriptive. Main figures report Spearman rho and the number of contrasts, do
not define thresholds, and do not make causal claims. Unadjusted descriptive
p-values may appear only in a detailed supplementary audit and are never used
to label associations significant or nonsignificant.

## Reproducibility rule

Canonical scripts must persist every analysis table used by a manuscript
figure. Notebooks may read and visualize canonical tables but must not repair,
replace, or silently recalculate manuscript metrics in memory.
