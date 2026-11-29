#!/usr/bin/env python3
"""Validate the manuscript analysis contract and generated public artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests


REPOSITORY = Path(__file__).resolve().parents[1]
MANUSCRIPT = REPOSITORY / "manuscript"
RESULTS = MANUSCRIPT / "results"
FIGURES = MANUSCRIPT / "figures"
TABLES = MANUSCRIPT / "tables"
CONTRAST_MANIFEST = MANUSCRIPT / "manifests" / "biological_contrasts.tsv"

METHODS = {"PICRUSt2", "Tax4Fun2", "PanFP", "MetGEMs"}
MAIN_FIGURES = [f"figure_{number:02d}_{suffix}.pdf" for number, suffix in [
    (1, "profile_method_cd"),
    (2, "shared_ko_structure"),
    (3, "constant_profile_references"),
    (4, "effect_magnitude_examples"),
    (5, "directional_classification_examples"),
    (6, "context_trust_map"),
    (7, "functional_context"),
    (8, "effect_magnitude_nsti_context"),
]] + [
    "figure_05_residualized_association_gain.pdf",
]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def read(name: str) -> pd.DataFrame:
    path = RESULTS / name
    require(path.exists() and path.stat().st_size > 0, f"missing canonical table: {path}")
    return pd.read_csv(path, sep="\t")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    run = json.loads((RESULTS / "RUN_COMPLETE.json").read_text())
    require(run["n_profile_studies"] == 64, "profile population is not 64 studies")
    require(run["n_profile_samples"] == 2288, "profile population is not 2,288 samples")
    require(run["profile_master_kos"] == 6220, "master KO universe changed")
    require(run["n_accepted_contrasts"] == 14, "accepted contrast count changed")
    require(run["unbinned_slope_used"] is False, "unbinned slope entered canonical run")

    profile_surface = read("profile_surface_by_study.tsv")
    components = read("profile_component_variance.tsv")
    profile_agreement = read("profile_agreement_by_study.tsv")
    decomposition_sensitivity = read("decomposition_sample_size_sensitivity.tsv")
    scores = read("profile_sample_scores.tsv.gz")
    comparisons = read("figure1_paired_wilcoxon_bh.tsv")
    profile_cd_rank = read("profile_method_cd_rank.tsv")
    profile_cd_test = read("profile_method_cd_test.tsv")
    profile_cd_nemenyi = read("profile_method_cd_nemenyi.tsv")
    prior = read("fixed_prior_sensitivity.tsv.gz")
    prior_repeats = read("fixed_prior_100_repeat_summary.tsv.gz")
    reference_availability = read("reference_availability.tsv")
    reference_pairs = read("reference_comparison_by_study.tsv")
    reference_summary = read("reference_comparison_summary.tsv")
    picrust2_scope_audit = read("picrust2_published_scope_audit.tsv")
    effects = read("ko_effects.tsv.gz")
    surfaces = read("accepted_contrast_surfaces.tsv")
    assignments = read("effect_bin_assignments.tsv.gz")
    bins = read("effect_calibration_bins.tsv")
    metrics = read("effect_calibration_metrics.tsv")
    direction_points = read("directional_response_points.tsv")
    direction = read("direction_agreement_by_contrast.tsv")
    prediction_coverage = read("prediction_ko_coverage_by_contrast.tsv")
    predicted_calibration_bins = read("effect_calibration_bins_predicted_kos.tsv")
    predicted_calibration = read("effect_calibration_predicted_kos.tsv")
    predicted_direction = read("direction_agreement_predicted_kos_by_contrast.tsv")
    predicted_habitat = read("predicted_ko_habitat_context.tsv")
    predicted_magnitude = read("predicted_ko_effect_magnitude_context.tsv")
    decoupling = read("metric_decoupling_blocks.tsv")
    decoupling_associations = read("metric_decoupling_associations.tsv")
    decoupling_supplement = read("metric_decoupling_supplement_associations.tsv")
    effect_correlation_association = read("effect_correlation_profile_association.tsv")
    paired_decoupling = read("metric_decoupling_paired_differences.tsv")
    residual_vs_ko_wise = read("metric_decoupling_residual_vs_ko_wise.tsv")
    level1 = read("kegg_level1_by_contrast.tsv")
    level2 = read("kegg_level2_by_contrast.tsv")
    context = read("contrast_context.tsv")
    habitat = read("habitat_context.tsv")
    rank_error = read("ko_effect_absolute_error.tsv")
    nsti = read("nsti_effect_recovery.tsv")
    nsti_associations = read("nsti_associations.tsv")
    small_group_audit = read("small_group_contrast_audit.tsv")
    small_group_summary = read("small_group_method_summary.tsv")
    small_group_decoupling = read("small_group_decoupling_sensitivity.tsv")
    accepted = pd.read_csv(CONTRAST_MANIFEST, sep="\t")

    require(profile_surface.study_id.nunique() == 64, "profile surface lost a study")
    require(profile_surface.n_samples.sum() == 2288, "profile surface sample total changed")
    require(profile_surface.master_universe.eq(
        "Douglas et al. six-method common possible-output KO universe"
    ).all(), "profile master-universe provenance label changed")
    method_scores = scores.loc[scores.source_type.eq("functional_inference_method")]
    require(set(method_scores.category) == METHODS, "profile method set changed")
    for method in METHODS:
        block = method_scores.loc[method_scores.category.eq(method)]
        require(len(block) == 2288, f"{method}: expected one score row per sample")

    sensitivity_counts = (
        decomposition_sensitivity[["minimum_samples", "n_studies"]]
        .drop_duplicates()
        .set_index("minimum_samples")
        .n_studies.astype(int)
        .to_dict()
    )
    require(sensitivity_counts == {1: 64, 5: 58, 10: 44},
            f"decomposition sample-size populations changed: {sensitivity_counts}")
    require(len(decomposition_sensitivity) == 66,
            "decomposition sample-size sensitivity table has an unexpected size")
    for threshold in (1, 5, 10):
        observed = decomposition_sensitivity.loc[
            decomposition_sensitivity.minimum_samples.eq(threshold)
        ]
        expected_shared = (
            components.loc[
                components.n_samples.ge(threshold) & components.component.eq("shared_KO")
            ]
            .groupby("profile").fraction_sum_squares.median()
        )
        checked_shared = observed.loc[
            observed.metric.eq("shared_KO_fraction")
        ].set_index("profile")["median"]
        require(np.allclose(
            checked_shared.sort_index(), expected_shared.sort_index(), atol=1e-14
        ), f"shared-fraction sensitivity medians changed at threshold {threshold}")
        for column, metric in {
            "ordinary_sample_spearman_median": "ordinary_sample_spearman",
            "shared_profile_spearman": "shared_profile_spearman",
            "residualized_sample_spearman_median": "residualized_sample_spearman",
        }.items():
            expected = (
                profile_agreement.loc[profile_agreement.n_samples.ge(threshold)]
                .groupby("prediction_method")[column].median()
            )
            checked = observed.loc[observed.metric.eq(metric)].set_index("profile")["median"]
            require(np.allclose(
                checked.sort_index(), expected.sort_index(), atol=1e-14
            ), f"{metric} sensitivity medians changed at threshold {threshold}")
    sensitivity_pivot = decomposition_sensitivity.pivot_table(
        index=["metric", "profile"], columns="minimum_samples", values="median"
    )
    shared_change_5 = (
        sensitivity_pivot.loc["shared_KO_fraction", 5]
        - sensitivity_pivot.loc["shared_KO_fraction", 1]
    ).abs().max()
    shared_change_10 = (
        sensitivity_pivot.loc["shared_KO_fraction", 10]
        - sensitivity_pivot.loc["shared_KO_fraction", 1]
    ).abs().max()
    require(shared_change_5 < .01 and shared_change_10 < .05,
            "shared-fraction conclusion is sensitive to minimum study size")

    recomputed_q = multipletests(comparisons.pvalue_raw.to_numpy(float), method="fdr_bh")[1]
    require(np.allclose(recomputed_q, comparisons.qvalue_bh_figure_family, atol=1e-14),
            "Figure 1 BH values do not match the displayed comparison family")
    require(len(comparisons) == 60, "Figure 1 comparison family is not 60")
    require(comparisons.test_quantity.eq("paired sample-wise Spearman correlation").all(),
            "Figure 1 significance is not explicitly profile-level")
    require(len(profile_cd_rank) == 5 and
            set(profile_cd_rank.prediction_method) == {*METHODS, "Global"},
            "profile method CD rank table changed")
    require(profile_cd_rank.n_study_blocks.eq(64).all(),
            "profile method CD analysis does not use all 64 studies")
    require(profile_cd_rank.sort_values("mean_rank").prediction_method.iloc[0] == "PICRUSt2",
            "PICRUSt2 is not the top-ranked profile method")
    require(len(small_group_audit) == 14, "small-group audit does not cover 14 contrasts")
    require(set(small_group_audit.loc[
        ~small_group_audit.minimum_10_sensitivity_included.astype(bool), "contrast_id"
    ]) == {"benchmark_blueberry", "benchmark_brooks_forward"},
            "small-group sensitivity exclusion set changed")
    require(small_group_audit.primary_analysis_included.astype(bool).all(),
            "a contrast was removed from the primary analysis")
    require(len(small_group_summary) == 12,
            "small-group method sensitivity must contain three metrics x four methods")
    require(small_group_summary.primary_n_contrasts.eq(14).all() and
            small_group_summary.sensitivity_n_contrasts.eq(12).all(),
            "small-group sensitivity denominators changed")
    require(len(small_group_decoupling) == 3,
            "small-group decoupling sensitivity lost a declared outcome")
    require(len(profile_cd_test) == 1 and int(profile_cd_test.n_study_blocks.iloc[0]) == 64,
            "profile method CD omnibus table changed")
    require(len(profile_cd_nemenyi) == 10,
            "profile method CD Nemenyi table does not contain ten category pairs")

    fixed = prior.loc[prior.n_reference_samples.eq(3)].copy()
    require(fixed.study_id.nunique() == 60, "fixed prior availability changed")
    for study_id, block in fixed.groupby("study_id"):
        reference_sets = block.reference_sample_ids.drop_duplicates()
        require(len(reference_sets) == 1, f"{study_id}: three-sample prior was reselected")
        construction = set(reference_sets.iloc[0].split(";"))
        require(len(construction) == 3, f"{study_id}: fixed prior does not use exactly three samples")
        require(construction.isdisjoint(set(block.sample_id.astype(str))),
                f"{study_id}: construction sample entered held-out evaluation")

    require(run["fixed_three_sample_prior_repeats"] == 100,
            "fixed-prior repeat count changed")
    require(len(prior_repeats) == 6000 and prior_repeats.study_id.nunique() == 60,
            "100-repeat fixed-prior table must contain 60 x 100 study blocks")
    require(prior_repeats.groupby("study_id").repeat_id.nunique().eq(100).all(),
            "a fixed-prior study does not contain 100 repeats")
    require(prior_repeats.n_heldout_samples.eq(
        prior_repeats.n_target_samples - 3
    ).all(), "fixed-prior repeats do not hold out the construction panel")
    require(reference_availability.global_reference_available.astype(bool).all(),
            "global reference lost a study")
    require(reference_availability.cross_study_picrust2_reference_available.astype(bool).all(),
            "cross-study PICRUSt2 reference lost a study")
    require(reference_availability.environment_reference_available.astype(bool).sum() == 56,
            "environment-reference availability changed")
    require(reference_availability.fixed_three_sample_prior_available.astype(bool).sum() == 60,
            "fixed-prior availability changed")
    expected_reference_counts = {
        "Global reference": 64,
        "Environment reference": 56,
        "Cross-study PICRUSt2 reference": 64,
        "Fixed three-sample study prior": 60,
    }
    observed_reference_counts = reference_summary.set_index("category").n_studies.astype(int).to_dict()
    require(observed_reference_counts == expected_reference_counts,
            f"matched reference counts changed: {observed_reference_counts}")
    require(reference_pairs.groupby("category").study_id.nunique().to_dict() ==
            expected_reference_counts, "reference pair table does not match declared availability")
    require(len(picrust2_scope_audit) == 4,
            "PICRUSt2 published-scope audit must contain two scopes x two aggregations")
    original_pooled = picrust2_scope_audit.loc[
        picrust2_scope_audit.study_scope.str.startswith("Douglas")
        & picrust2_scope_audit.aggregation.eq("pooled sample median")
    ].iloc[0]
    expanded_equal = picrust2_scope_audit.loc[
        picrust2_scope_audit.study_scope.str.startswith("expanded")
        & picrust2_scope_audit.aggregation.eq("median of equally weighted study medians")
    ].iloc[0]
    require(int(original_pooled.n_studies) == 7 and int(original_pooled.n_samples) == 418,
            "published-scope audit no longer contains the seven Figure 2 studies")
    require(float(original_pooled.picrust2_median_spearman) >
            float(expanded_equal.picrust2_median_spearman),
            "published-scope audit no longer explains the lower expanded median")

    accepted_ids = set(accepted.contrast_id.astype(str))
    for frame, label in [(surfaces, "surface"), (effects, "effect"), (metrics, "metric"),
                         (direction, "direction")]:
        require(set(frame.contrast_id.astype(str)) == accepted_ids,
                f"{label} table does not contain exactly the 14 accepted contrasts")
    require(
        set(nsti.contrast_id.astype(str)) == accepted_ids - {"sun_human_ty_non_us_vs_us"},
        "NSTI table must cover every accepted contrast except Sun Human TY",
    )
    require(len(surfaces) == 14, "surface table has duplicate contrasts")
    require(set(metrics.prediction_method) == METHODS and len(metrics) == 56,
            "calibration table is not 14 contrasts x four methods")
    require(not any("unbinned" in column.lower() for column in metrics.columns),
            "unbinned slope column entered manuscript calibration table")
    require(len(decoupling) == 56, "direct decoupling table is not 14 contrasts x four methods")
    require(decoupling.contrast_id.nunique() == 14, "direct decoupling table lost a contrast")
    require(decoupling.dataset.nunique() == 13, "direct decoupling table source-study count changed")
    require(set(decoupling.prediction_method) == METHODS, "direct decoupling method set changed")
    require(len(decoupling_associations) == 4, "direct decoupling association family is not four")
    require(decoupling_associations.n_source_studies.eq(13).all(),
            "direct decoupling inference does not use 13 source-study clusters")
    require(set(decoupling_associations.effect_metric) == {"calibration_slope", "direction_agreement"},
            "direct decoupling outcomes changed")
    require(not any("unbinned" in value.lower() for value in decoupling_associations.effect_metric),
            "unbinned slope entered direct decoupling analysis")
    require(len(decoupling_supplement) == 8,
            "supplementary decoupling association family is not eight")
    require(set(decoupling_supplement.effect_metric) == {
        "calibration_slope", "effect_ece", "absolute_calibration_intercept",
        "direction_agreement",
    }, "supplementary decoupling outcomes changed")
    require(decoupling_supplement.n_source_studies.eq(13).all(),
            "supplementary decoupling inference does not use 13 source-study clusters")
    require(decoupling.effect_size_spearman.notna().all(),
            "exploratory KO effect-size correlation is undefined")
    require(decoupling.effect_size_spearman.between(-1, 1).all(),
            "exploratory KO effect-size correlation is outside [-1, 1]")
    require(decoupling.n_effect_kos.eq(decoupling.n_kos).all(),
            "exploratory KO effect-size correlation changed its KO surface")
    require(len(effect_correlation_association) == 2,
            "exploratory effect-correlation association is not two comparisons")
    require(
        effect_correlation_association.effect_metric.eq("effect_size_spearman").all()
        and set(effect_correlation_association.profile_metric) == {
            "ordinary_sample_spearman_median",
            "residualized_sample_spearman_median",
        },
        "exploratory effect-correlation comparison changed",
    )
    require(len(paired_decoupling) == 5,
            "paired decoupling analysis does not contain five effect outcomes")
    require(set(paired_decoupling.effect_metric) == {
        "effect_size_spearman", "calibration_slope", "direction_agreement",
        "effect_ece", "absolute_calibration_intercept",
    }, "paired decoupling outcomes changed")
    require(paired_decoupling.n_source_studies.eq(13).all(),
            "paired decoupling test does not use 13 source-study clusters")
    require(paired_decoupling.n_contrast_method_blocks.eq(56).all(),
            "paired decoupling test does not use all 56 blocks")
    expected_delta = (
        paired_decoupling.residualized_method_adjusted_rank_r
        - paired_decoupling.ordinary_method_adjusted_rank_r
    )
    require(np.allclose(
        paired_decoupling.delta_r_residualized_minus_ordinary,
        expected_delta,
        atol=1e-14,
    ), "paired decoupling delta is not residualized minus ordinary")
    orientation = paired_decoupling.effect_metric_orientation.map({
        "higher_is_better": 1.0,
        "lower_is_better": -1.0,
    })
    require(orientation.notna().all(), "paired decoupling orientation is undefined")
    require(np.allclose(
        paired_decoupling.oriented_delta_r,
        paired_decoupling.delta_r_residualized_minus_ordinary * orientation,
        atol=1e-14,
    ), "paired decoupling oriented delta is inconsistent")
    recomputed_paired_q = multipletests(
        paired_decoupling.paired_bootstrap_pvalue_two_sided.to_numpy(float),
        method="fdr_bh",
    )[1]
    require(np.allclose(
        recomputed_paired_q,
        paired_decoupling.qvalue_bh_five_paired_differences,
        atol=1e-14,
    ), "paired decoupling BH family is inconsistent")
    require(decoupling.ko_wise_sample_spearman_median.notna().all(),
            "KO-wise agreement is undefined for a contrast-method block")
    require(decoupling.ko_wise_sample_spearman_median.between(-1, 1).all(),
            "KO-wise agreement is outside [-1, 1]")
    require(decoupling.ko_wise_defined_kos.gt(0).all(),
            "KO-wise agreement has no defined KOs in a block")
    require((decoupling.ko_wise_defined_kos <= decoupling.ko_wise_total_kos).all(),
            "KO-wise defined-KO count exceeds its profile surface")
    require(len(residual_vs_ko_wise) == 5,
            "residual-versus-KO-wise test does not contain five outcomes")
    require(set(residual_vs_ko_wise.effect_metric) == set(paired_decoupling.effect_metric),
            "residual-versus-KO-wise outcomes differ from the direct test family")
    require(residual_vs_ko_wise.n_source_studies.eq(13).all(),
            "residual-versus-KO-wise test does not use 13 source-study clusters")
    require(residual_vs_ko_wise.n_contrast_method_blocks.eq(56).all(),
            "residual-versus-KO-wise test does not use all 56 blocks")
    expected_competitor_delta = (
        residual_vs_ko_wise.residualized_method_adjusted_rank_r
        - residual_vs_ko_wise.ko_wise_method_adjusted_rank_r
    )
    require(np.allclose(
        residual_vs_ko_wise.delta_r_residualized_minus_ko_wise,
        expected_competitor_delta,
        atol=1e-14,
    ), "residual-versus-KO-wise delta is inconsistent")
    competitor_orientation = residual_vs_ko_wise.effect_metric_orientation.map({
        "higher_is_better": 1.0,
        "lower_is_better": -1.0,
    })
    require(np.allclose(
        residual_vs_ko_wise.oriented_delta_r,
        residual_vs_ko_wise.delta_r_residualized_minus_ko_wise
        * competitor_orientation,
        atol=1e-14,
    ), "residual-versus-KO-wise oriented delta is inconsistent")
    recomputed_competitor_q = multipletests(
        residual_vs_ko_wise.paired_bootstrap_pvalue_two_sided.to_numpy(float),
        method="fdr_bh",
    )[1]
    require(np.allclose(
        recomputed_competitor_q,
        residual_vs_ko_wise.qvalue_bh_five_residual_vs_ko_wise_differences,
        atol=1e-14,
    ), "residual-versus-KO-wise BH family is inconsistent")

    wgs_uniqueness = effects.groupby(["contrast_id", "KO"])[
        ["wgs_pvalue", "wgs_qvalue", "wgs_effect", "direction_relevant"]
    ].nunique(dropna=False)
    require((wgs_uniqueness <= 1).all().all(),
            "WGS truth or KO eligibility depends on prediction method")
    require((effects.direction_relevant == effects.wgs_qvalue.le(0.05)).all(),
            "direction surface is not exactly WGS BH q<=0.05")
    require(surfaces.direction_reporting_min_kos.eq(50).all(),
            "direction-reporting KO support threshold changed")
    require(surfaces.direction_reporting_eligible.astype(bool).all(),
            "a reported direction contrast has fewer than 50 WGS-significant KOs")
    require("prediction_detected" in effects.columns,
            "effect table does not retain method-specific KO detection")
    require(len(prediction_coverage) == 56,
            "prediction coverage is not 14 contrasts x four methods")
    require(set(prediction_coverage.prediction_method) == METHODS,
            "prediction coverage method set changed")
    require(prediction_coverage.wgs_surface_coverage.between(0, 1).all(),
            "WGS-surface prediction coverage is outside [0, 1]")
    require(prediction_coverage.wgs_significant_coverage.between(0, 1).all(),
            "WGS-significant prediction coverage is outside [0, 1]")
    require(len(predicted_calibration) == 56 and
            set(predicted_calibration.prediction_method) == METHODS,
            "predicted-KO calibration is not 14 contrasts x four methods")
    require(predicted_calibration.n_bins.eq(10).all(),
            "predicted-KO calibration was not fitted over ten bin means")
    require(predicted_calibration_bins.groupby(
        ["contrast_id", "prediction_method"]
    ).bin.nunique().eq(10).all(),
            "predicted-KO calibration summary does not contain ten bins")
    require(len(predicted_direction) == 56 and predicted_direction.n_intersection_kos.gt(0).all(),
            "predicted-KO direction sensitivity lost a contrast-method block")
    require(set(predicted_habitat.prediction_method) == METHODS,
            "predicted-KO habitat sensitivity method set changed")
    require({"calibration_slope", "slope_q1", "slope_q3"}.issubset(
        predicted_habitat.columns
    ), "predicted-KO habitat sensitivity lacks calibration slopes")
    require(set(predicted_magnitude.prediction_method) == METHODS,
            "predicted-KO magnitude sensitivity method set changed")

    require(assignments.groupby(["contrast_id", "prediction_method"]).bin.nunique().eq(10).all(),
            "an effect-calibration block does not contain ten equal-count bins")
    require(bins.groupby(["contrast_id", "prediction_method"]).bin.nunique().eq(10).all(),
            "a saved calibration summary does not contain ten bins")
    require(metrics.n_bins.eq(10).all(), "calibration metric was not fitted over ten bin means")
    require(metrics.fit_definition.str.contains("weighted least squares over ten decile means").all(),
            "canonical binned fit definition changed")
    require(metrics.effect_ece_definition.str.contains("mean_WGS_effect_d").all(),
            "effect-ECE definition changed")
    require(direction_points.groupby(["contrast_id", "prediction_method"]).ngroups == 14 * 4,
            "directional response does not cover all contrast-method blocks")
    require(direction_points.effect_interval.between(1, 10).all(),
            "directional response contains an interval outside 1--10")
    require(direction_points.prediction_bin_rule.str.contains("fixed-width intervals").all(),
            "directional response did not use fixed-width prediction intervals")

    require(level1.n_relevant_kos.ge(10).all(), "unsupported KEGG level-1 cell retained")
    require(level2.n_relevant_kos.ge(10).all(), "unsupported KEGG level-2 cell retained")
    require({"ko_effect_mae_skill", "mae_skill_q1", "mae_skill_q3"}.issubset(
        habitat.columns
    ), "habitat context lacks zero-baseline-normalized KO-MAE skill")
    require(np.isfinite(habitat[[
        "ko_effect_mae_skill", "mae_skill_q1", "mae_skill_q3"
    ]].to_numpy(float)).all(), "habitat KO-MAE skill contains a non-finite value")
    expected_habitat_skill = (
        rank_error.merge(context, on="contrast_id", validate="many_to_one")
        .groupby(["empo_1", "empo_2", "empo_3", "prediction_method"], as_index=False)
        .agg(
            expected_median=("ko_effect_mae_skill", "median"),
            expected_q1=("ko_effect_mae_skill", lambda x: x.quantile(0.25)),
            expected_q3=("ko_effect_mae_skill", lambda x: x.quantile(0.75)),
        )
    )
    checked_habitat_skill = habitat.merge(
        expected_habitat_skill,
        on=["empo_1", "empo_2", "empo_3", "prediction_method"],
        validate="one_to_one",
    )
    require(np.allclose(
        checked_habitat_skill.ko_effect_mae_skill,
        checked_habitat_skill.expected_median,
    ), "habitat KO-MAE skill median does not weight contrasts equally")
    require(np.allclose(
        checked_habitat_skill.mae_skill_q1,
        checked_habitat_skill.expected_q1,
    ) and np.allclose(
        checked_habitat_skill.mae_skill_q3,
        checked_habitat_skill.expected_q3,
    ), "habitat KO-MAE skill IQR is inconsistent")
    require(len(nsti) == 13 and nsti.status.eq("available").all(), "NSTI supported contrast count changed")
    require(nsti_associations.n_contrasts.eq(13).all(), "NSTI association denominator changed")
    require(
        (nsti_associations.fisher_z_approximate_ci_low <= nsti_associations.spearman_rho).all()
        and (nsti_associations.spearman_rho <= nsti_associations.fisher_z_approximate_ci_high).all(),
        "NSTI estimate is outside its confidence interval",
    )
    require(~nsti_associations.main_text_inference.astype(bool).any(),
            "NSTI association was promoted from descriptive to inferential")

    main_figure_paths = [FIGURES / name for name in MAIN_FIGURES]
    required_outputs = main_figure_paths + [
        TABLES / "effect_calibration_summary.tex",
        TABLES / "effect_calibration_by_contrast.tex",
        TABLES / "decomposition_sample_size_sensitivity.tex",
        FIGURES / "supp_figure_02_environment_profile_agreement.pdf",
        FIGURES / "supp_figure_04_fixed_study_prior_curve.pdf",
        FIGURES / "supp_figure_05_effect_magnitude_benchmark.pdf",
        FIGURES / "supp_figure_06_effect_magnitude_expansion.pdf",
        FIGURES / "supp_figure_07_metric_decoupling.pdf",
        FIGURES / "supp_figure_08_residualized_vs_ko_wise.pdf",
        FIGURES / "supp_figure_09_directional_classification_benchmark.pdf",
        FIGURES / "supp_figure_10_directional_classification_expansion.pdf",
        FIGURES / "supp_figure_11_kegg_category.pdf",
        FIGURES / "supp_figure_12_habitat_context.pdf",
        FIGURES / "supp_figure_13_nsti_complete.pdf",
        FIGURES / "supp_figure_14_predicted_ko_direction_sensitivity.pdf",
    ]
    for path in required_outputs:
        require(path.exists() and path.stat().st_size > 0, f"missing manuscript output: {path}")

    report = {
        "status": "validated",
        "profile_studies": 64,
        "profile_samples": 2288,
        "profile_master_kos": 6220,
        "figure1_comparisons": 60,
        "accepted_contrasts": 14,
        "calibration_blocks": 56,
        "direct_decoupling_blocks": 56,
        "direct_decoupling_source_studies": 13,
        "paired_decoupling_outcomes": 5,
        "residual_vs_ko_wise_outcomes": 5,
        "calibration_bins_per_block": 10,
        "directional_binning": "ten fixed-width intervals over [-1, 1]",
        "nsti_contrasts": 13,
        "main_figure_sha256": {path.name: sha256(path) for path in main_figure_paths},
    }
    (RESULTS / "CANONICAL_MANUSCRIPT_VALIDATION.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
