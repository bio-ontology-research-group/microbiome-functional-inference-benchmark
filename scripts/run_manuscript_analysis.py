#!/usr/bin/env python3
"""Build the canonical manuscript analysis tables.

The paper-reproduction notebooks and their outputs are treated as frozen
legacy evidence. This runner applies the decisions in
``docs/MANUSCRIPT_ANALYSIS_CONTRACT.md`` and writes a separate, complete set of
tables for the manuscript. Plotting is handled by
``render_canonical_manuscript_figures.py`` and never changes metric values.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import (
    friedmanchisquare,
    spearmanr,
    studentized_range,
    t as student_t,
    wilcoxon,
)
from statsmodels.stats.multitest import multipletests

REPOSITORY = Path(__file__).resolve().parents[1]
MANUSCRIPT = REPOSITORY / "manuscript"
RESULTS = MANUSCRIPT / "results"
PUBLICATION_CONTRASTS = MANUSCRIPT / "manifests" / "biological_contrasts.tsv"
CONTRAST_MEMBERSHIP = MANUSCRIPT / "manifests" / "contrast_sample_membership.tsv.gz"
PROFILE_KOS = MANUSCRIPT / "resources" / "profile_ko_universe.tsv"
KEGG_CATEGORIES = MANUSCRIPT / "resources" / "kegg_categories.tsv"
NSTI_CONTRASTS = MANUSCRIPT / "resources" / "nsti_contrast_summary.tsv"
CONTRACT = REPOSITORY / "docs" / "MANUSCRIPT_ANALYSIS_CONTRACT.md"

from picrust_benchmark_metrics.effect_extensions import (  # noqa: E402
    ko_level_error,
    paired_permutation_effects,
    permutation_metric_row,
    unpaired_permutation_effects,
    weighted_calibration_components,
)
from picrust_benchmark_metrics.matchado import (  # noqa: E402
    benjamini_hochberg,
    r_default_wilcoxon_by_ko,
)
from picrust_benchmark_metrics.profile import (  # noqa: E402
    align_to_ko_universe,
    normalize_rows,
    safe_spearman,
)
from picrust_benchmark_metrics.ranking import decile_outcome_composition  # noqa: E402
from picrust_benchmark_metrics.manuscript_helpers import (  # noqa: E402
    classification_piecewise_fits,
    classification_proportion_points,
    contrast_definitions,
    load_kegg_categories,
    load_profile_ko_universe,
    pair_sides,
    paired_ko_test,
    scalar_spearman,
    summarize_effect_calibration,
)
from picrust_benchmark_metrics.publication_data import (  # noqa: E402
    load_publication_population,
    resolve_dataset_root,
    validate_manuscript_contrast_version,
)

METHODS = ["PICRUSt2", "Tax4Fun2", "PanFP", "MetGEMs"]
PROFILE_MASTER_NAME = "Douglas et al. six-method common possible-output KO universe"
PROFILE_SURFACE_NAME = "study-observed profile surface"
EFFECT_SURFACE_NAME = "WGS-defined contrast surface"
DIRECTION_SURFACE_NAME = "WGS-significant directional surface"
PREVALENCE_THRESHOLD = 0.05
Q_THRESHOLD = 0.05
PSEUDOCOUNT = 1e-6
SEED = 20261026
N_EFFECT_PERMUTATIONS = 1000
DIRECTION_REPORTING_MIN_KOS = 50
SMALL_GROUP_SENSITIVITY_MIN_UNITS = 10
N_ACCEPTED_CONTRASTS = 14
N_SENSITIVITY_CONTRASTS = 12
N_EFFECT_BLOCKS = N_ACCEPTED_CONTRASTS * len(METHODS)
N_EFFECT_SOURCE_STUDIES = 13
N_FIXED_PRIOR_REPEATS = 100
PICRUST2_FIGURE2_STUDIES = [
    "cameroon", "primate", "hmp", "mammal", "ocean", "blueberry", "indian",
]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_table(frame: pd.DataFrame, filename: str) -> Path:
    path = RESULTS / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        path,
        sep="\t",
        index=False,
        compression="gzip" if filename.endswith(".gz") else None,
    )
    return path


def stable_seed(*parts: object) -> int:
    payload = "|".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def row_relative(frame: pd.DataFrame, *, require_positive: bool = False) -> pd.DataFrame:
    relative, totals = normalize_rows(frame.astype(float))
    if require_positive:
        require(bool(totals.gt(0).all()), "a selected matrix contains a zero-total sample")
    return relative.fillna(0.0)


def clr(frame: pd.DataFrame) -> pd.DataFrame:
    relative = row_relative(frame)
    values = np.log(relative.to_numpy(float) + PSEUDOCOUNT)
    values -= values.mean(axis=1, keepdims=True)
    return pd.DataFrame(values, index=relative.index, columns=relative.columns)


def two_way(frame: pd.DataFrame) -> dict[str, object]:
    values = frame.to_numpy(float)
    mu = float(values.mean())
    alpha = pd.Series(values.mean(axis=1) - mu, index=frame.index)
    beta = pd.Series(values.mean(axis=0) - mu, index=frame.columns)
    fitted = mu + alpha.to_numpy()[:, None] + beta.to_numpy()[None, :]
    residual = pd.DataFrame(values - fitted, index=frame.index, columns=frame.columns)
    total = float(np.square(values - mu).sum())
    return {
        "mu": mu,
        "alpha": alpha,
        "beta": beta,
        "residual": residual,
        "ss_sample": float(len(frame.columns) * np.square(alpha).sum()),
        "ss_ko": float(len(frame.index) * np.square(beta).sum()),
        "ss_residual": float(np.square(residual.to_numpy()).sum()),
        "ss_total": total,
    }


def sample_spearman(a: pd.DataFrame, b: pd.DataFrame) -> np.ndarray:
    require(list(a.index.astype(str)) == list(b.index.astype(str)), "sample order mismatch")
    rows = []
    for sample_id in a.index:
        rho, _, status = safe_spearman(
            a.loc[sample_id].to_numpy(float), b.loc[sample_id].to_numpy(float)
        )
        rows.append(rho if status == "defined" else np.nan)
    return np.asarray(rows, float)


def ko_wise_spearman(a: pd.DataFrame, b: pd.DataFrame) -> np.ndarray:
    """Spearman agreement across samples separately for every KO column."""
    require(list(a.index.astype(str)) == list(b.index.astype(str)), "sample order mismatch")
    require(list(a.columns.astype(str)) == list(b.columns.astype(str)), "KO order mismatch")
    a_rank = a.rank(axis=0, method="average").to_numpy(float)
    b_rank = b.rank(axis=0, method="average").to_numpy(float)
    a_rank -= a_rank.mean(axis=0, keepdims=True)
    b_rank -= b_rank.mean(axis=0, keepdims=True)
    numerator = np.sum(a_rank * b_rank, axis=0)
    denominator = np.sqrt(
        np.sum(np.square(a_rank), axis=0) * np.sum(np.square(b_rank), axis=0)
    )
    output = np.full(a.shape[1], np.nan, dtype=float)
    defined = denominator > 0
    output[defined] = numerator[defined] / denominator[defined]
    return output


def load_population(dataset_root: Path):
    cache, studies, registry, environment = load_publication_population(dataset_root)
    require(len(studies) == 64, "canonical profile population must contain 64 studies")
    require(
        sum(len(block["WGS"]) for block in studies.values()) == 2288,
        "canonical profile population must contain 2,288 samples",
    )
    environment = environment.copy()
    for column in ("study_id", "sample_id", "empo_1", "empo_2", "empo_3"):
        if column in environment:
            environment[column] = environment[column].astype(str)
    return cache, studies, registry, environment


def profile_surface(matrices: dict[str, pd.DataFrame], master: list[str]):
    wgs = align_to_ko_universe(matrices["WGS"], master)
    retained = wgs.columns[wgs.sum(axis=0).to_numpy(float) > 0].astype(str).tolist()
    require(bool(retained), "study-observed profile surface is empty")
    aligned = {
        name: align_to_ko_universe(frame, master).loc[:, retained].astype(float)
        for name, frame in matrices.items()
    }
    return aligned, retained


def environment_lookup(environment: pd.DataFrame) -> dict[tuple[str, str], str]:
    unique = environment[["study_id", "sample_id", "empo_3"]].drop_duplicates()
    require(
        not unique.duplicated(["study_id", "sample_id"]).any(),
        "sample has multiple EMPO level-3 labels",
    )
    return unique.set_index(["study_id", "sample_id"]).empo_3.to_dict()


def profile_metrics(studies, registry, environment, master):
    display = registry.drop_duplicates("study_id").set_index("study_id").study_display.to_dict()
    inventory = registry.drop_duplicates("study_id").set_index("study_id").inventory_class.to_dict()
    env_lookup = environment_lookup(environment)
    surface_rows, score_rows, component_rows, agreement_rows = [], [], [], []
    aligned_studies: dict[str, dict[str, pd.DataFrame]] = {}

    for study_id, matrices in studies.items():
        aligned, kos = profile_surface(matrices, master)
        aligned_studies[study_id] = aligned
        surface_rows.append({
            "study_id": study_id,
            "study_display": display[study_id],
            "n_samples": len(aligned["WGS"]),
            "n_kos": len(kos),
            "surface_name": PROFILE_SURFACE_NAME,
            "master_universe": PROFILE_MASTER_NAME,
            "master_n_kos": len(master),
            "wgs_rule": "retain KO when study WGS total abundance > 0",
            "prediction_alignment": "zero-fill absent prediction columns",
        })
        relative = {name: row_relative(frame) for name, frame in aligned.items()}
        require(
            bool(relative["WGS"].sum(axis=1).gt(0).all()),
            f"{study_id}: WGS is zero-total on its own observed profile surface",
        )
        transformed = {name: clr(frame) for name, frame in aligned.items()}
        parts = {name: two_way(frame) for name, frame in transformed.items()}
        for profile, part in parts.items():
            total = float(part["ss_total"])
            for component, value in (
                ("sample", part["ss_sample"]),
                ("shared_KO", part["ss_ko"]),
                ("sample_by_KO_residual", part["ss_residual"]),
            ):
                component_rows.append({
                    "study_id": study_id,
                    "study_display": display[study_id],
                    "inventory_class": inventory[study_id],
                    "profile": profile,
                    "component": component,
                    "sum_squares": value,
                    "fraction_sum_squares": value / total if total else np.nan,
                    "n_samples": len(aligned["WGS"]),
                    "n_kos": len(kos),
                    "surface_name": PROFILE_SURFACE_NAME,
                    "scale": "CLR",
                    "pseudocount": PSEUDOCOUNT,
                })
        for method in METHODS:
            ordinary = sample_spearman(relative["WGS"], relative[method])
            residual = sample_spearman(parts["WGS"]["residual"], parts[method]["residual"])
            shared = scalar_spearman(parts["WGS"]["beta"], parts[method]["beta"])
            agreement_rows.append({
                "study_id": study_id,
                "study_display": display[study_id],
                "inventory_class": inventory[study_id],
                "prediction_method": method,
                "n_samples": len(aligned["WGS"]),
                "n_kos": len(kos),
                "ordinary_sample_spearman_median": float(np.nanmedian(ordinary)),
                "shared_profile_spearman": shared,
                "residualized_sample_spearman_median": float(np.nanmedian(residual)),
                "ordinary_defined_samples": int(np.isfinite(ordinary).sum()),
                "residual_defined_samples": int(np.isfinite(residual).sum()),
                "surface_name": PROFILE_SURFACE_NAME,
            })
            for sample_id, rho in zip(aligned["WGS"].index.astype(str), ordinary):
                score_rows.append({
                    "study_id": study_id,
                    "study_display": display[study_id],
                    "sample_id": sample_id,
                    "environment": env_lookup[(str(study_id), sample_id)],
                    "category": method,
                    "spearman_r": rho,
                    "n_kos": len(kos),
                    "surface_name": PROFILE_SURFACE_NAME,
                    "source_type": "functional_inference_method",
                })

    return (
        aligned_studies,
        pd.DataFrame(surface_rows),
        pd.DataFrame(score_rows),
        pd.DataFrame(component_rows),
        pd.DataFrame(agreement_rows),
    )


def decomposition_sample_size_sensitivity(components, agreement):
    """Repeat decomposition summaries after excluding very small studies.

    The primary analysis retains the complete 64-study population. These
    cutoffs diagnose whether one- to three-sample studies, whose residual
    component is necessarily poorly estimated (and identically zero for a
    one-sample matrix), determine the reported medians.
    """
    rows = []
    populations = (
        ("all_studies", 1),
        ("minimum_5_samples", 5),
        ("minimum_10_samples", 10),
    )
    component_metrics = {
        "shared_KO": "shared_KO_fraction",
        "sample_by_KO_residual": "residual_fraction",
    }
    agreement_metrics = {
        "ordinary_sample_spearman_median": "ordinary_sample_spearman",
        "shared_profile_spearman": "shared_profile_spearman",
        "residualized_sample_spearman_median": "residualized_sample_spearman",
    }

    for population, minimum_samples in populations:
        component_block = components.loc[components.n_samples.ge(minimum_samples)].copy()
        agreement_block = agreement.loc[agreement.n_samples.ge(minimum_samples)].copy()
        component_studies = component_block.study_id.nunique()
        agreement_studies = agreement_block.study_id.nunique()
        require(
            component_studies == agreement_studies,
            f"sample-size sensitivity population mismatch for {population}",
        )
        for component, metric in component_metrics.items():
            block = component_block.loc[component_block.component.eq(component)]
            for profile, values in block.groupby("profile", sort=False):
                rows.append({
                    "population": population,
                    "minimum_samples": minimum_samples,
                    "n_studies": component_studies,
                    "profile": profile,
                    "metric": metric,
                    "median": float(values.fraction_sum_squares.median()),
                })
        for column, metric in agreement_metrics.items():
            for method, values in agreement_block.groupby("prediction_method", sort=False):
                rows.append({
                    "population": population,
                    "minimum_samples": minimum_samples,
                    "n_studies": agreement_studies,
                    "profile": method,
                    "metric": metric,
                    "median": float(values[column].median()),
                })

    return pd.DataFrame(rows)


def row_rank_unit_vectors(frame: pd.DataFrame) -> np.ndarray:
    """Return row-wise centered and unit-scaled ranks for Spearman products."""
    ranks = frame.rank(axis=1, method="average").to_numpy(float)
    ranks -= ranks.mean(axis=1, keepdims=True)
    norms = np.sqrt(np.square(ranks).sum(axis=1, keepdims=True))
    output = np.full_like(ranks, np.nan, dtype=float)
    np.divide(ranks, norms, out=output, where=norms > 0)
    return output


def reference_profiles(aligned_studies, studies, registry, environment, master):
    display = registry.drop_duplicates("study_id").set_index("study_id").study_display.to_dict()
    env_lookup = environment_lookup(environment)
    environment_rows = environment[["study_id", "sample_id", "empo_3"]].drop_duplicates()
    rows, availability_rows, prior_curve_rows, prior_repeat_rows = [], [], [], []

    # Precompute donor means once on the fixed master universe. Restricting a
    # reference vector to the target surface does not change its KO ranks, and
    # avoids recomputing every donor matrix for every target study.
    study_master_means: dict[str, pd.Series] = {}
    study_picrust2_means: dict[str, pd.Series] = {}
    study_environment_means: dict[tuple[str, str], pd.Series] = {}
    for donor, matrices in studies.items():
        donor_wgs = align_to_ko_universe(matrices["WGS"], master)
        donor_relative = row_relative(donor_wgs, require_positive=True)
        study_master_means[str(donor)] = donor_relative.mean(axis=0)
        donor_picrust2 = align_to_ko_universe(matrices["PICRUSt2"], master)
        donor_picrust2_relative = row_relative(donor_picrust2)
        study_picrust2_means[str(donor)] = donor_picrust2_relative.mean(axis=0)
        donor_environment = environment_rows.loc[environment_rows.study_id.eq(str(donor))]
        for environment_name, block in donor_environment.groupby("empo_3"):
            ids = [sample for sample in block.sample_id.astype(str) if sample in donor_relative.index]
            if ids:
                study_environment_means[(str(donor), str(environment_name))] = (
                    donor_relative.loc[ids].mean(axis=0)
                )

    for target, aligned in aligned_studies.items():
        kos = aligned["WGS"].columns.astype(str).tolist()
        truth = row_relative(aligned["WGS"], require_positive=True)
        sample_ids = truth.index.astype(str).tolist()
        target_env = pd.Series(
            [env_lookup[(str(target), sample)] for sample in sample_ids], index=sample_ids
        )

        donor_vectors = [
            vector.loc[kos] for donor, vector in study_master_means.items()
            if donor != str(target)
        ]
        global_vector = pd.concat(donor_vectors, axis=1).mean(axis=1)
        picrust2_donor_vectors = [
            vector.loc[kos] for donor, vector in study_picrust2_means.items()
            if donor != str(target)
        ]
        picrust2_global_vector = pd.concat(picrust2_donor_vectors, axis=1).mean(axis=1)

        environment_vectors = []
        environment_weights = []
        missing_environments = []
        for environment_name, count in target_env.value_counts().items():
            donor_means = []
            for (donor, donor_environment), vector in study_environment_means.items():
                if donor != str(target) and donor_environment == str(environment_name):
                    donor_means.append(vector.loc[kos])
            if not donor_means:
                missing_environments.append(environment_name)
                continue
            environment_vectors.append(pd.concat(donor_means, axis=1).mean(axis=1))
            environment_weights.append(int(count))

        vectors = {
            "Global reference": global_vector,
            "Cross-study PICRUSt2 reference": picrust2_global_vector,
        }
        if not missing_environments:
            matrix = pd.concat(environment_vectors, axis=1)
            environment_vector = pd.Series(
                np.average(matrix.to_numpy(float), axis=1, weights=environment_weights),
                index=matrix.index,
            )
            vectors["Environment reference"] = environment_vector

        for category, vector in vectors.items():
            prediction = pd.DataFrame(
                np.tile(vector.to_numpy(float), (len(truth), 1)),
                index=truth.index,
                columns=truth.columns,
            )
            rho = sample_spearman(truth, prediction)
            for sample_id, value in zip(sample_ids, rho):
                rows.append({
                    "study_id": target,
                    "study_display": display[target],
                    "sample_id": sample_id,
                    "environment": target_env.loc[sample_id],
                    "category": category,
                    "spearman_r": value,
                    "n_kos": len(kos),
                    "surface_name": PROFILE_SURFACE_NAME,
                    "source_type": "constant_reference",
                    "n_reference_samples": np.nan,
                    "reference_sample_ids": "",
                })
        availability_rows.append({
            "study_id": target,
            "n_target_samples": len(sample_ids),
            "global_reference_available": True,
            "environment_reference_available": not missing_environments,
            "fixed_three_sample_prior_available": len(sample_ids) >= 4,
            "cross_study_picrust2_reference_available": True,
            "missing_target_environments": ";".join(missing_environments),
            "n_target_environments": int(target_env.nunique()),
            "environment_combination": "target-study sample proportions",
        })

        n_samples = len(sample_ids)
        if n_samples >= 4:
            # Repeat the fixed three-sample design. Each repeat draws one panel
            # once and applies its mean unchanged to every remaining sample.
            repeat_reference_ids = []
            repeat_vectors = []
            for repeat_id in range(N_FIXED_PRIOR_REPEATS):
                repeat_rng = np.random.default_rng(
                    stable_seed(SEED, "fixed-prior-repeat", target, repeat_id)
                )
                reference_ids = repeat_rng.choice(
                    sample_ids, size=3, replace=False
                ).astype(str).tolist()
                repeat_reference_ids.append(reference_ids)
                repeat_vectors.append(truth.loc[reference_ids].mean(axis=0))

            reference_matrix = pd.DataFrame(
                repeat_vectors,
                index=range(N_FIXED_PRIOR_REPEATS),
                columns=truth.columns,
            )
            truth_rank = row_rank_unit_vectors(truth)
            reference_rank = row_rank_unit_vectors(reference_matrix)
            repeat_correlations = truth_rank @ reference_rank.T
            sample_position = {sample: index for index, sample in enumerate(sample_ids)}
            for repeat_id, reference_ids in enumerate(repeat_reference_ids):
                heldout_mask = np.ones(n_samples, dtype=bool)
                heldout_mask[[sample_position[sample] for sample in reference_ids]] = False
                values = repeat_correlations[heldout_mask, repeat_id]
                prior_repeat_rows.append({
                    "study_id": target,
                    "study_display": display[target],
                    "repeat_id": repeat_id + 1,
                    "n_target_samples": n_samples,
                    "n_heldout_samples": int(heldout_mask.sum()),
                    "n_kos": len(kos),
                    "study_median_spearman": float(np.nanmedian(values)),
                    "study_q1_spearman": float(np.nanquantile(values, 0.25)),
                    "study_q3_spearman": float(np.nanquantile(values, 0.75)),
                    "reference_sample_ids": ";".join(reference_ids),
                    "design": "one fixed three-sample panel per study and repeat",
                })

            for sample_index, sample_id in enumerate(sample_ids):
                eligible = np.asarray([
                    sample_id not in reference_ids
                    for reference_ids in repeat_reference_ids
                ])
                values = repeat_correlations[sample_index, eligible]
                rows.append({
                    "study_id": target,
                    "study_display": display[target],
                    "sample_id": sample_id,
                    "environment": target_env.loc[sample_id],
                    "category": "Fixed three-sample study prior",
                    "spearman_r": float(np.nanmedian(values)),
                    "n_kos": len(kos),
                    "surface_name": PROFILE_SURFACE_NAME,
                    "source_type": "100-repeat fixed-panel reference summary",
                    "n_reference_samples": 3,
                    "reference_sample_ids": "summarized across 100 fixed panels",
                })

            order = list(sample_ids)
            rng = np.random.default_rng(stable_seed(SEED, "fixed-prior", target))
            rng.shuffle(order)
            maximum = max(3, int(math.floor(0.10 * n_samples)))
            maximum = min(maximum, n_samples - 1)
            for k in range(1, maximum + 1):
                reference_ids = order[:k]
                heldout_ids = order[k:]
                vector = truth.loc[reference_ids].mean(axis=0)
                prediction = pd.DataFrame(
                    np.tile(vector.to_numpy(float), (len(heldout_ids), 1)),
                    index=heldout_ids,
                    columns=truth.columns,
                )
                rho = sample_spearman(truth.loc[heldout_ids], prediction)
                for sample_id, value in zip(heldout_ids, rho):
                    row = {
                        "study_id": target,
                        "study_display": display[target],
                        "sample_id": sample_id,
                        "environment": target_env.loc[sample_id],
                        "category": "Fixed three-sample study prior" if k == 3 else "Fixed study prior sensitivity",
                        "spearman_r": value,
                        "n_kos": len(kos),
                        "surface_name": PROFILE_SURFACE_NAME,
                        "source_type": "constant_reference",
                        "n_reference_samples": k,
                        "reference_sample_ids": ";".join(reference_ids),
                    }
                    prior_curve_rows.append(row)
    return (
        pd.DataFrame(rows),
        pd.DataFrame(availability_rows),
        pd.DataFrame(prior_curve_rows),
        pd.DataFrame(prior_repeat_rows),
    )


def matched_reference_comparisons(
    scores: pd.DataFrame,
    agreement: pd.DataFrame,
    prior_repeats: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare each constant reference with PICRUSt2 on identical studies."""
    reference_categories = [
        "Global reference",
        "Environment reference",
        "Cross-study PICRUSt2 reference",
    ]
    reference_study = (
        scores.loc[scores.category.isin(reference_categories)]
        .groupby(["study_id", "category"], as_index=False)
        .spearman_r.median()
    )
    fixed_study = (
        prior_repeats.groupby("study_id", as_index=False)
        .study_median_spearman.median()
        .rename(columns={"study_median_spearman": "spearman_r"})
    )
    fixed_study["category"] = "Fixed three-sample study prior"
    reference_study = pd.concat([reference_study, fixed_study], ignore_index=True)
    picrust2 = (
        agreement.loc[agreement.prediction_method.eq("PICRUSt2")]
        .set_index("study_id").ordinary_sample_spearman_median
    )
    paired_rows = []
    for row in reference_study.itertuples(index=False):
        paired_rows.append({
            "study_id": row.study_id,
            "category": row.category,
            "reference_study_median_spearman": float(row.spearman_r),
            "picrust2_study_median_spearman": float(picrust2.loc[row.study_id]),
            "reference_minus_picrust2": float(row.spearman_r - picrust2.loc[row.study_id]),
        })
    paired = pd.DataFrame(paired_rows)

    summary_rows = []
    for category, block in paired.groupby("category", sort=False):
        differences = block.reference_minus_picrust2.to_numpy(float)
        if np.allclose(differences, 0):
            statistic, pvalue = 0.0, 1.0
        else:
            test = wilcoxon(differences, alternative="two-sided", method="auto")
            statistic, pvalue = float(test.statistic), float(test.pvalue)
        summary_rows.append({
            "category": category,
            "n_studies": int(len(block)),
            "reference_median_study_spearman": float(
                block.reference_study_median_spearman.median()
            ),
            "picrust2_median_on_same_studies": float(
                block.picrust2_study_median_spearman.median()
            ),
            "median_paired_difference_reference_minus_picrust2": float(
                np.median(differences)
            ),
            "paired_wilcoxon_statistic": statistic,
            "paired_wilcoxon_pvalue": pvalue,
            "comparison_unit": "study median sample-wise Spearman",
        })
    summary = pd.DataFrame(summary_rows)
    summary["paired_wilcoxon_qvalue_bh"] = multipletests(
        summary.paired_wilcoxon_pvalue, method="fdr_bh"
    )[1]
    return paired, summary


def picrust2_published_scope_audit(scores: pd.DataFrame) -> pd.DataFrame:
    """Separate aggregation and cohort scope in the PICRUSt2 median audit."""
    block = scores.loc[scores.category.eq("PICRUSt2")].copy()
    original = block.loc[block.study_id.isin(PICRUST2_FIGURE2_STUDIES)].copy()
    require(
        original.study_id.nunique() == len(PICRUST2_FIGURE2_STUDIES),
        "PICRUSt2 Figure 2 audit lost an original validation study",
    )

    def summarize(data: pd.DataFrame, scope: str, provenance: str) -> list[dict[str, object]]:
        study_medians = data.groupby("study_id").spearman_r.median()
        return [
            {
                "study_scope": scope,
                "aggregation": "median of equally weighted study medians",
                "n_studies": int(data.study_id.nunique()),
                "n_samples": int(len(data)),
                "picrust2_median_spearman": float(study_medians.median()),
                "scope_provenance": provenance,
            },
            {
                "study_scope": scope,
                "aggregation": "pooled sample median",
                "n_studies": int(data.study_id.nunique()),
                "n_samples": int(len(data)),
                "picrust2_median_spearman": float(data.spearman_r.median()),
                "scope_provenance": provenance,
            },
        ]

    rows = summarize(
        original,
        "Douglas et al. Figure 2 validation studies",
        "seven datasets named in the released Figure2.R script",
    )
    rows.extend(summarize(
        block,
        "expanded multi-environment benchmark",
        "64-study canonical manuscript population",
    ))
    return pd.DataFrame(rows)


def figure1_comparisons(scores: pd.DataFrame) -> pd.DataFrame:
    categories = ["Environment reference", "Tax4Fun2", "PanFP", "MetGEMs"]
    rows = []
    for environment, block in scores.groupby("environment", sort=True):
        wide = block.pivot_table(
            index=["study_id", "sample_id"], columns="category", values="spearman_r",
            aggfunc="first",
        )
        for category in categories:
            if category not in wide or "PICRUSt2" not in wide:
                continue
            pair = wide[["PICRUSt2", category]].dropna()
            if len(pair) < 3:
                continue
            difference = pair.PICRUSt2 - pair[category]
            if np.allclose(difference, 0):
                statistic, pvalue = 0.0, 1.0
            else:
                test = wilcoxon(pair.PICRUSt2, pair[category], alternative="two-sided", method="auto")
                statistic, pvalue = float(test.statistic), float(test.pvalue)
            rows.append({
                "environment": environment,
                "comparison": f"PICRUSt2 vs {category}",
                "category": category,
                "n_paired_samples": len(pair),
                "n_studies": pair.reset_index().study_id.nunique(),
                "median_picrust2_minus_comparator": float(difference.median()),
                "wilcoxon_statistic": statistic,
                "pvalue_raw": pvalue,
                "test_quantity": "paired sample-wise Spearman correlation",
            })
    out = pd.DataFrame(rows)
    require(len(out) > 0, "Figure 1 produced no comparisons")
    out["qvalue_bh_figure_family"] = multipletests(out.pvalue_raw, method="fdr_bh")[1]
    out["significance_symbol"] = np.select(
        [
            out.qvalue_bh_figure_family < 0.001,
            out.qvalue_bh_figure_family < 0.01,
            out.qvalue_bh_figure_family <= 0.05,
        ],
        ["***", "**", "*"],
        default="ns",
    )
    out["multiplicity_family"] = "all PICRUSt2-versus-comparator tests displayed in Figure 1"
    return out


def profile_method_critical_difference(
    agreement: pd.DataFrame,
    reference_scores: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Rank four inference methods and the target-excluded global null."""
    wide = agreement.pivot(
        index="study_id",
        columns="prediction_method",
        values="ordinary_sample_spearman_median",
    ).reindex(columns=METHODS).dropna()
    global_score = (
        reference_scores.loc[reference_scores.category.eq("Global reference")]
        .groupby("study_id").spearman_r.median()
    )
    wide["Global"] = global_score.reindex(wide.index)
    categories = [*METHODS, "Global"]
    wide = wide.reindex(columns=categories).dropna()
    require(len(wide) == 64, "profile method ranking must contain 64 complete study blocks")
    ranks = wide.rank(axis=1, ascending=False, method="average")
    mean_ranks = ranks.mean(axis=0)
    statistic, pvalue = friedmanchisquare(*(wide[method] for method in categories))
    n_blocks, n_methods = wide.shape
    q_alpha = float(studentized_range.ppf(0.95, n_methods, np.inf) / math.sqrt(2.0))
    rank_se = math.sqrt(n_methods * (n_methods + 1) / (6.0 * n_blocks))
    critical_difference = q_alpha * rank_se

    rank_table = pd.DataFrame({
        "prediction_method": categories,
        "mean_rank": [float(mean_ranks[method]) for method in categories],
        "median_study_spearman": [float(wide[method].median()) for method in categories],
        "n_study_blocks": n_blocks,
        "rank_direction": "1 is best; higher study-median sample Spearman receives the lower rank",
    }).sort_values("mean_rank").reset_index(drop=True)
    test_table = pd.DataFrame([{
        "n_study_blocks": n_blocks,
        "n_methods": n_methods,
        "friedman_chi_square": float(statistic),
        "friedman_df": n_methods - 1,
        "friedman_p_value": float(pvalue),
        "nemenyi_alpha": 0.05,
        "nemenyi_q_alpha": q_alpha,
        "critical_difference": critical_difference,
        "block_score": "study median sample-wise Spearman correlation",
    }])
    pair_rows = []
    for index, method_a in enumerate(categories):
        for method_b in categories[index + 1:]:
            difference = abs(float(mean_ranks[method_a] - mean_ranks[method_b]))
            nemenyi_p = float(studentized_range.sf(
                math.sqrt(2.0) * difference / rank_se,
                n_methods,
                np.inf,
            ))
            pair_rows.append({
                "method_a": method_a,
                "method_b": method_b,
                "absolute_mean_rank_difference": difference,
                "nemenyi_p_value": nemenyi_p,
                "critical_difference": critical_difference,
                "nemenyi_significant_alpha_0_05": bool(
                    difference > critical_difference and pvalue < 0.05
                ),
                "omnibus_gate_applied": True,
            })
    return rank_table, test_table, pd.DataFrame(pair_rows)


def paired_rank_biserial(difference: pd.DataFrame) -> pd.Series:
    values = difference.to_numpy(float)
    output = {}
    for index, ko in enumerate(difference.columns.astype(str)):
        x = values[:, index]
        x = x[x != 0]
        if not len(x):
            output[ko] = 0.0
            continue
        ranks = pd.Series(np.abs(x)).rank(method="average").to_numpy(float)
        denominator = ranks.sum()
        output[ko] = float((ranks[x > 0].sum() - ranks[x < 0].sum()) / denominator)
    return pd.Series(output, dtype=float)


def selected_contrast_data(contrast, cache, master):
    matrices = cache[contrast["stratum_id"]]
    if contrast["design"] == "unpaired":
        labels = contrast["labels"].copy()
        labels.index = labels.index.astype(str)
        labels = labels.astype(str)
        selected = [
            sample for sample in matrices["WGS"].index.astype(str)
            if sample in labels.index and labels.loc[sample] in {contrast["group_a"], contrast["group_b"]}
        ]
        labels = labels.loc[selected]
        units = labels
    else:
        units = contrast["pairs"].copy()
        selected = sorted({
            sample for row in units.itertuples(index=False)
            for sample in list(row.sample_a) + list(row.sample_b)
        })

    normalized = {}
    for name in ("WGS", *METHODS):
        frame = matrices[name].loc[selected].astype(float)
        normalized[name] = row_relative(frame, require_positive=True)
    master_set = set(master)
    wgs_columns = [ko for ko in normalized["WGS"].columns.astype(str) if ko in master_set]
    wgs = normalized["WGS"].loc[:, wgs_columns]
    minimum = int(math.ceil(PREVALENCE_THRESHOLD * len(wgs)))
    family = sorted(wgs.columns[(wgs > 0).sum(axis=0).to_numpy() >= minimum].astype(str))
    require(bool(family), f"{contrast['contrast_id']}: WGS-defined contrast surface is empty")
    aligned = {
        name: frame.reindex(columns=family, fill_value=0.0).fillna(0.0)
        for name, frame in normalized.items()
    }
    return selected, units, aligned, family, minimum


def contrast_effects(cache, master, accepted: pd.DataFrame):
    definitions = {
        item["contrast_id"]: item
        for item in contrast_definitions(PUBLICATION_CONTRASTS, CONTRAST_MEMBERSHIP)
    }
    require(set(accepted.contrast_id) <= set(definitions), "accepted contrast definition is missing")
    effect_rows, surface_rows, prevalence_rows = [], [], []

    for publication in accepted.itertuples(index=False):
        contrast = definitions[publication.contrast_id]
        selected, units, aligned, family, minimum = selected_contrast_data(contrast, cache, master)
        if contrast["design"] == "unpaired":
            labels = units
            wgs_test = r_default_wilcoxon_by_ko(
                aligned["WGS"], labels, contrast["group_a"], contrast["group_b"]
            )
            n_a = int(labels.eq(contrast["group_a"]).sum())
            n_b = int(labels.eq(contrast["group_b"]).sum())
            wgs_effect = pd.Series(
                2 * wgs_test.wilcoxon_u.to_numpy(float) / (n_a * n_b) - 1,
                index=wgs_test.KO.astype(str),
            )
            prediction_effects = {}
            for method in METHODS:
                test = r_default_wilcoxon_by_ko(
                    aligned[method], labels, contrast["group_a"], contrast["group_b"]
                )
                prediction_effects[method] = pd.Series(
                    2 * test.wilcoxon_u.to_numpy(float) / (n_a * n_b) - 1,
                    index=test.KO.astype(str),
                )
            effect_definition = "unpaired rank-biserial effect 2U/(n_A*n_B)-1"
        else:
            pairs = units
            wgs_a, wgs_b = pair_sides(aligned["WGS"], pairs)
            wgs_effect = paired_rank_biserial(wgs_a - wgs_b).reindex(family)
            wgs_test = paired_ko_test(wgs_a, wgs_b)
            prediction_effects = {}
            for method in METHODS:
                pred_a, pred_b = pair_sides(aligned[method], pairs)
                prediction_effects[method] = paired_rank_biserial(pred_a - pred_b).reindex(family)
            effect_definition = "paired matched-pairs rank-biserial effect"

        wgs_test = wgs_test.set_index("KO").reindex(family)
        wgs_q = benjamini_hochberg(wgs_test.pvalue.to_numpy(float))
        prevalence = (aligned["WGS"] > 0).mean(axis=0)
        prediction_detected = {
            method: (aligned[method] > 0).any(axis=0).reindex(family, fill_value=False)
            for method in METHODS
        }
        for ko in family:
            prevalence_rows.append({
                "contrast_id": contrast["contrast_id"],
                "KO": ko,
                "wgs_sample_prevalence": float(prevalence.loc[ko]),
            })
        for method in METHODS:
            for index, ko in enumerate(family):
                effect_rows.append({
                    "contrast_id": contrast["contrast_id"],
                    "dataset": contrast["dataset"],
                    "prediction_method": method,
                    "KO": ko,
                    "wgs_pvalue": float(wgs_test.loc[ko, "pvalue"]),
                    "wgs_qvalue": float(wgs_q[index]),
                    "wgs_effect": float(wgs_effect.loc[ko]),
                    "prediction_effect": float(prediction_effects[method].loc[ko]),
                    "prediction_detected": bool(prediction_detected[method].loc[ko]),
                    "direction_relevant": bool(wgs_q[index] <= Q_THRESHOLD),
                    "direction_match": bool(
                        wgs_q[index] <= Q_THRESHOLD
                        and np.sign(wgs_effect.loc[ko]) == np.sign(prediction_effects[method].loc[ko])
                    ),
                    "effect_definition": effect_definition,
                    "surface_name": EFFECT_SURFACE_NAME,
                })
        surface_rows.append({
            "contrast_id": contrast["contrast_id"],
            "dataset": contrast["dataset"],
            "design": contrast["design"],
            "group_a": contrast["group_a"],
            "group_b": contrast["group_b"],
            "n_selected_samples": len(selected),
            "n_tested_kos": len(family),
            "minimum_wgs_detection_count": minimum,
            "wgs_prevalence_threshold": PREVALENCE_THRESHOLD,
            "n_wgs_directional_kos": int((wgs_q <= Q_THRESHOLD).sum()),
            "direction_reporting_min_kos": DIRECTION_REPORTING_MIN_KOS,
            "direction_reporting_eligible": bool(
                (wgs_q <= Q_THRESHOLD).sum() >= DIRECTION_REPORTING_MIN_KOS
            ),
            "surface_name": EFFECT_SURFACE_NAME,
            "direction_surface_name": DIRECTION_SURFACE_NAME,
            "prediction_alignment": "zero-fill absent prediction KOs",
        })

    effects = pd.DataFrame(effect_rows)
    require(
        effects.contrast_id.nunique() == N_ACCEPTED_CONTRASTS,
        f"canonical effect table must have {N_ACCEPTED_CONTRASTS} contrasts",
    )
    require(set(effects.prediction_method) == set(METHODS), "canonical effect method set changed")
    surfaces = pd.DataFrame(surface_rows)
    require(
        bool(surfaces.direction_reporting_eligible.all()),
        "a manuscript direction-agreement contrast has fewer than 50 WGS-significant KOs",
    )
    return effects, surfaces, pd.DataFrame(prevalence_rows), definitions


def contrast_clr_effects(cache, master, accepted: pd.DataFrame, definitions):
    """Supplementary group-A minus group-B CLR mean differences.

    CLR is calculated after re-closing every sample on the canonical
    WGS-defined contrast surface and adding ``PSEUDOCOUNT``. For paired
    contrasts, samples are first averaged within each pair side and the
    reported effect is the mean of the pairwise A-minus-B differences.
    """
    rows = []
    for publication in accepted.itertuples(index=False):
        contrast = definitions[publication.contrast_id]
        _, units, aligned, family, _ = selected_contrast_data(contrast, cache, master)
        transformed = {name: clr(frame) for name, frame in aligned.items()}
        if contrast["design"] == "unpaired":
            labels = units.reindex(transformed["WGS"].index)
            a_mask = labels.eq(contrast["group_a"])
            b_mask = labels.eq(contrast["group_b"])
            require(bool(a_mask.any() and b_mask.any()), "CLR contrast lost a group")
            effects_by_profile = {
                name: frame.loc[a_mask].mean(axis=0) - frame.loc[b_mask].mean(axis=0)
                for name, frame in transformed.items()
            }
            effect_definition = "group-A minus group-B mean sample CLR"
            n_a, n_b, n_pairs = int(a_mask.sum()), int(b_mask.sum()), np.nan
        else:
            effects_by_profile = {}
            for name, frame in transformed.items():
                side_a, side_b = pair_sides(frame, units)
                effects_by_profile[name] = (side_a - side_b).mean(axis=0)
            effect_definition = "mean paired group-A minus group-B sample CLR difference"
            n_a = n_b = n_pairs = len(units)

        for method in METHODS:
            for ko in family:
                rows.append({
                    "contrast_id": contrast["contrast_id"],
                    "dataset": contrast["dataset"],
                    "prediction_method": method,
                    "KO": ko,
                    "wgs_clr_mean_difference": float(effects_by_profile["WGS"].loc[ko]),
                    "prediction_clr_mean_difference": float(effects_by_profile[method].loc[ko]),
                    "design": contrast["design"],
                    "n_group_a_units": n_a,
                    "n_group_b_units": n_b,
                    "n_pairs": n_pairs,
                    "clr_pseudocount": PSEUDOCOUNT,
                    "clr_input_scale": (
                        "sample-relative abundance re-closed on the WGS-defined contrast surface"
                    ),
                    "effect_definition": effect_definition,
                    "surface_name": EFFECT_SURFACE_NAME,
                })
    output = pd.DataFrame(rows)
    require(
        output.contrast_id.nunique() == N_ACCEPTED_CONTRASTS,
        "CLR sensitivity lost a contrast",
    )
    require(set(output.prediction_method) == set(METHODS), "CLR sensitivity method set changed")
    return output


def calibration_component_tables(
    bins: pd.DataFrame,
    metrics: pd.DataFrame,
    effects: pd.DataFrame,
    clr_effects: pd.DataFrame,
):
    """Audit the binned slope identity and keep unbinned estimands separate."""
    rows = []
    metric_lookup = metrics.set_index(["contrast_id", "prediction_method"])
    clr_lookup = {
        key: block for key, block in clr_effects.groupby(
            ["contrast_id", "prediction_method"], sort=False
        )
    }
    for (contrast_id, dataset, method), block in bins.groupby(
        ["contrast_id", "dataset", "prediction_method"], sort=False
    ):
        block = block.sort_values("bin")
        binned = weighted_calibration_components(
            block.mean_prediction_effect.to_numpy(float),
            block.mean_wgs_effect.to_numpy(float),
            block.n_kos.to_numpy(float),
        )
        reported = metric_lookup.loc[(contrast_id, method)]
        identity_product = (
            binned.pearson_r * binned.observed_to_predicted_sd_ratio
            if np.isfinite(binned.pearson_r)
            and np.isfinite(binned.observed_to_predicted_sd_ratio)
            else np.nan
        )
        effect_block = effects.loc[
            effects.contrast_id.eq(contrast_id)
            & effects.prediction_method.eq(method)
        ].sort_values("KO")
        unbinned = weighted_calibration_components(
            effect_block.prediction_effect.to_numpy(float),
            effect_block.wgs_effect.to_numpy(float),
            np.ones(len(effect_block), dtype=float),
        )
        clr_block = clr_lookup[(contrast_id, method)].sort_values("KO")
        clr_unbinned = weighted_calibration_components(
            clr_block.prediction_clr_mean_difference.to_numpy(float),
            clr_block.wgs_clr_mean_difference.to_numpy(float),
            np.ones(len(clr_block), dtype=float),
        )
        rows.append({
            "contrast_id": contrast_id,
            "dataset": dataset,
            "prediction_method": method,
            "n_bins": len(block),
            "n_kos": int(block.n_kos.sum()),
            "reported_binned_calibration_slope": float(reported.calibration_slope),
            "binned_weighted_intercept": binned.intercept,
            "binned_weighted_slope": binned.slope,
            "binned_weighted_pearson_r": binned.pearson_r,
            "binned_predicted_effect_sd": binned.predicted_sd,
            "binned_wgs_effect_sd": binned.observed_sd,
            "binned_wgs_to_predicted_sd_ratio": binned.observed_to_predicted_sd_ratio,
            "binned_slope_from_component_product": identity_product,
            "binned_slope_identity_absolute_error": float(abs(binned.slope - identity_product)),
            "binned_reported_slope_absolute_error": float(
                abs(binned.slope - float(reported.calibration_slope))
            ),
            "binned_conditional_mean_absolute_gap": binned.identity_error,
            "unbinned_rank_effect_pearson_r": unbinned.pearson_r,
            "unbinned_rank_effect_predicted_sd": unbinned.predicted_sd,
            "unbinned_rank_effect_wgs_sd": unbinned.observed_sd,
            "unbinned_rank_effect_wgs_to_predicted_sd_ratio": (
                unbinned.observed_to_predicted_sd_ratio
            ),
            "unbinned_rank_effect_slope": unbinned.slope,
            "unbinned_clr_effect_pearson_r": clr_unbinned.pearson_r,
            "unbinned_clr_effect_predicted_sd": clr_unbinned.predicted_sd,
            "unbinned_clr_effect_wgs_sd": clr_unbinned.observed_sd,
            "unbinned_clr_effect_wgs_to_predicted_sd_ratio": (
                clr_unbinned.observed_to_predicted_sd_ratio
            ),
            "unbinned_clr_effect_slope": clr_unbinned.slope,
            "binned_estimand": (
                "KO-count-weighted moments across ten predicted-effect rank-bin means"
            ),
            "unbinned_estimand": "equal-weight moments across individual KO effects",
            "slope_identity": "weighted Pearson r * SD(WGS bin means)/SD(predicted bin means)",
        })
    output = pd.DataFrame(rows)
    require(len(output) == N_EFFECT_BLOCKS, "calibration component audit is incomplete")
    require(
        output.binned_slope_identity_absolute_error.max() < 1e-12,
        "weighted calibration slope identity failed",
    )
    require(
        output.binned_reported_slope_absolute_error.max() < 1e-12,
        "reported slope differs from independently reconstructed weighted slope",
    )
    return output


def effect_error_tables(effects: pd.DataFrame, clr_effects: pd.DataFrame):
    """KO-level errors for primary rank effects and supplementary CLR effects."""
    rows, clr_rows = [], []
    for (contrast_id, dataset, method), block in effects.groupby(
        ["contrast_id", "dataset", "prediction_method"], sort=False
    ):
        values = ko_level_error(
            block.wgs_effect.to_numpy(float), block.prediction_effect.to_numpy(float)
        )
        rows.append({
            "contrast_id": contrast_id,
            "dataset": dataset,
            "prediction_method": method,
            "n_kos": block.KO.nunique(),
            **values,
            "effect_scale": "rank-biserial effect",
            "error_unit": "individual KO",
        })
    for (contrast_id, dataset, method), block in clr_effects.groupby(
        ["contrast_id", "dataset", "prediction_method"], sort=False
    ):
        values = ko_level_error(
            block.wgs_clr_mean_difference.to_numpy(float),
            block.prediction_clr_mean_difference.to_numpy(float),
        )
        correlation = spearmanr(
            block.wgs_clr_mean_difference, block.prediction_clr_mean_difference
        ).statistic
        clr_rows.append({
            "contrast_id": contrast_id,
            "dataset": dataset,
            "prediction_method": method,
            "n_kos": block.KO.nunique(),
            "clr_effect_spearman": float(correlation),
            **{f"clr_{key}": value for key, value in values.items()},
            "effect_scale": "group-A minus group-B mean CLR abundance",
            "error_unit": "individual KO",
        })
    rank = pd.DataFrame(rows)
    clr_summary = pd.DataFrame(clr_rows)
    require(
        len(rank) == N_EFFECT_BLOCKS and len(clr_summary) == N_EFFECT_BLOCKS,
        "KO error table is incomplete",
    )
    return rank, clr_summary


def effect_baseline_tables(
    cache,
    master,
    accepted: pd.DataFrame,
    definitions,
    effects: pd.DataFrame,
    metrics: pd.DataFrame,
    direction: pd.DataFrame,
    rank_errors: pd.DataFrame,
):
    """Zero-effect and design-preserving label-permutation baselines.

    Prediction labels are permuted while WGS effects and WGS BH significance
    remain fixed. Unpaired permutations preserve observed group sizes. Paired
    permutations independently swap the two prediction sides within each
    matched pair. The WGS labels are never permuted.
    """
    distribution_rows, audit_rows, zero_rows = [], [], []
    magnitude_permutation_rows, category_permutation_rows = [], []
    category_map = (
        load_kegg_categories(KEGG_CATEGORIES)[["KO", "level1"]]
        .drop_duplicates()
        .groupby("level1").KO.apply(lambda values: set(values.astype(str)))
        .to_dict()
    )
    magnitude_bands = [
        ("<=0.1", lambda values: values <= 0.1),
        ("0.1-0.3", lambda values: (values > 0.1) & (values <= 0.3)),
        ("0.3-0.6", lambda values: (values > 0.3) & (values <= 0.6)),
        (">0.6", lambda values: values > 0.6),
    ]
    for publication in accepted.itertuples(index=False):
        contrast = definitions[publication.contrast_id]
        _, units, aligned, family, _ = selected_contrast_data(contrast, cache, master)
        effect_blocks = {
            method: effects.loc[
                effects.contrast_id.eq(contrast["contrast_id"])
                & effects.prediction_method.eq(method)
            ].set_index("KO").reindex(family)
            for method in METHODS
        }
        for method in METHODS:
            block = effect_blocks[method]
            wgs_effect = block.wgs_effect.to_numpy(float)
            relevant = block.direction_relevant.to_numpy(bool)
            seed = stable_seed(SEED, "prediction-label-permutation", contrast["contrast_id"], method)
            if contrast["design"] == "unpaired":
                permuted, audit = unpaired_permutation_effects(
                    aligned[method],
                    units,
                    contrast["group_a"],
                    contrast["group_b"],
                    n_permutations=N_EFFECT_PERMUTATIONS,
                    seed=seed,
                )
                n_a = int(units.eq(contrast["group_a"]).sum())
                n_b = int(units.eq(contrast["group_b"]).sum())
                preservation = bool(
                    audit.n_group_a.eq(n_a).all() and audit.n_group_b.eq(n_b).all()
                )
                permutation_rule = "permute prediction labels with fixed observed group sizes"
                n_pairs = np.nan
            else:
                side_a, side_b = pair_sides(aligned[method], units)
                permuted, audit = paired_permutation_effects(
                    side_a - side_b,
                    n_permutations=N_EFFECT_PERMUTATIONS,
                    seed=seed,
                )
                n_a = n_b = n_pairs = len(units)
                preservation = bool(audit.n_pairs.eq(len(units)).all())
                permutation_rule = "independent within-pair swap of prediction sides"
            require(preservation, f"{contrast['contrast_id']} {method}: permutation design changed")

            # Directional nulls must be calculated within the same KO strata
            # shown in the context figures. A universal 0.5 reference is not
            # appropriate when a method contains zero-filled, unpredicted KOs.
            permuted_sign = np.sign(permuted)
            wgs_sign = np.sign(wgs_effect)
            absolute_wgs = np.abs(wgs_effect)

            def append_direction_null(mask, rows, **metadata):
                mask = np.asarray(mask, dtype=bool)
                if not mask.any():
                    return
                values = np.mean(
                    permuted_sign[:, mask] == wgs_sign[mask],
                    axis=1,
                )
                q025, median, q975 = np.quantile(values, [.025, .5, .975])
                rows.append({
                    "contrast_id": contrast["contrast_id"],
                    "dataset": contrast["dataset"],
                    "prediction_method": method,
                    "n_relevant_kos": int(mask.sum()),
                    "permutation_q025": float(q025),
                    "permutation_median": float(median),
                    "permutation_q975": float(q975),
                    "n_permutations": N_EFFECT_PERMUTATIONS,
                    **metadata,
                })

            for band_name, selector in magnitude_bands:
                append_direction_null(
                    relevant & selector(absolute_wgs),
                    magnitude_permutation_rows,
                    effect_magnitude_band=band_name,
                )
            family_array = np.asarray(family).astype(str)
            for level1_name, category_kos in category_map.items():
                category_mask = relevant & np.isin(
                    family_array, list(category_kos)
                )
                if int(category_mask.sum()) >= 10:
                    append_direction_null(
                        category_mask,
                        category_permutation_rows,
                        level1=level1_name,
                    )

            for permutation_index, prediction_effect in enumerate(permuted):
                values = permutation_metric_row(
                    np.asarray(family), wgs_effect, prediction_effect, relevant
                )
                distribution_rows.append({
                    "contrast_id": contrast["contrast_id"],
                    "dataset": contrast["dataset"],
                    "prediction_method": method,
                    "permutation": permutation_index,
                    "seed": seed,
                    **values,
                })
            audit_rows.append({
                "contrast_id": contrast["contrast_id"],
                "dataset": contrast["dataset"],
                "prediction_method": method,
                "design": contrast["design"],
                "n_permutations": N_EFFECT_PERMUTATIONS,
                "seed": seed,
                "n_group_a_units": n_a,
                "n_group_b_units": n_b,
                "n_pairs": n_pairs,
                "design_preserved_all_permutations": preservation,
                "permutation_rule": permutation_rule,
                "truth_rule": "WGS effects and WGS BH significance held fixed",
            })

            zero_error = ko_level_error(wgs_effect, np.zeros_like(wgs_effect))
            zero_rows.append({
                "contrast_id": contrast["contrast_id"],
                "dataset": contrast["dataset"],
                "prediction_method": method,
                "n_kos": len(family),
                "n_direction_relevant_kos": int(relevant.sum()),
                "rank_effect_spearman": np.nan,
                "rank_effect_spearman_status": "undefined_constant_prediction",
                "calibration_slope": np.nan,
                "calibration_slope_status": "undefined_constant_prediction",
                "direction_agreement": float(
                    np.mean(np.sign(wgs_effect[relevant]) == 0)
                ) if relevant.any() else np.nan,
                **zero_error,
                "binned_conditional_mean_absolute_gap": np.nan,
                "binned_gap_status": (
                    "undefined_no_prediction_ranking; lexical KO bins would be arbitrary"
                ),
                "baseline_definition": "prediction effect fixed to zero for every KO",
            })

    distribution = pd.DataFrame(distribution_rows)
    audit = pd.DataFrame(audit_rows)
    zero = pd.DataFrame(zero_rows)
    require(
        len(distribution) == N_EFFECT_BLOCKS * N_EFFECT_PERMUTATIONS,
        "permutation distribution is incomplete",
    )
    require(
        len(audit) == N_EFFECT_BLOCKS and len(zero) == N_EFFECT_BLOCKS,
        "effect baseline audit is incomplete",
    )

    observed = (
        rank_errors[[
            "contrast_id", "dataset", "prediction_method", "ko_effect_mae",
            "ko_effect_mae_skill",
        ]]
        .merge(
            metrics[[
                "contrast_id", "prediction_method", "calibration_slope", "effect_ece",
            ]],
            on=["contrast_id", "prediction_method"],
            validate="one_to_one",
        )
        .merge(
            direction[["contrast_id", "prediction_method", "direction_agreement"]],
            on=["contrast_id", "prediction_method"],
            validate="one_to_one",
        )
    )
    effect_spearman = (
        effects.groupby(["contrast_id", "prediction_method"], as_index=False, sort=False)
        .apply(lambda block: pd.Series({
            "rank_effect_spearman": float(
                spearmanr(block.wgs_effect, block.prediction_effect).statistic
            )
        }))
        .reset_index(drop=True)
    )
    observed = observed.merge(
        effect_spearman,
        on=["contrast_id", "prediction_method"],
        validate="one_to_one",
    ).rename(columns={
        "effect_ece": "binned_conditional_mean_absolute_gap",
    })

    metric_orientations = {
        "rank_effect_spearman": "higher_is_better",
        "calibration_slope_closeness": "higher_is_better",
        "direction_agreement": "higher_is_better",
        "ko_effect_mae": "lower_is_better",
        "ko_effect_mae_skill": "higher_is_better",
        "binned_conditional_mean_absolute_gap": "lower_is_better",
    }
    distribution["calibration_slope_closeness"] = -(
        distribution.calibration_slope - 1.0
    ).abs()
    observed["calibration_slope_closeness"] = -(
        observed.calibration_slope - 1.0
    ).abs()
    summary_rows = []
    for (contrast_id, method), baseline_block in distribution.groupby(
        ["contrast_id", "prediction_method"], sort=False
    ):
        observed_row = observed.loc[
            observed.contrast_id.eq(contrast_id)
            & observed.prediction_method.eq(method)
        ].iloc[0]
        for metric_name, orientation in metric_orientations.items():
            values = baseline_block[metric_name].dropna().to_numpy(float)
            observed_value = float(observed_row[metric_name])
            if not len(values) or not np.isfinite(observed_value):
                empirical_p = np.nan
                status = "undefined"
                q025 = median = q975 = np.nan
            else:
                q025, median, q975 = np.quantile(values, [0.025, 0.5, 0.975])
                if orientation == "higher_is_better":
                    empirical_p = (1 + np.count_nonzero(values >= observed_value)) / (len(values) + 1)
                else:
                    empirical_p = (1 + np.count_nonzero(values <= observed_value)) / (len(values) + 1)
                status = "defined"
            summary_rows.append({
                "contrast_id": contrast_id,
                "dataset": observed_row.dataset,
                "prediction_method": method,
                "metric": metric_name,
                "orientation": orientation,
                "observed_value": observed_value,
                "permutation_q025": q025,
                "permutation_median": median,
                "permutation_q975": q975,
                "empirical_one_sided_pvalue": empirical_p,
                "n_defined_permutations": len(values),
                "status": status,
                "inference_scope": (
                    "descriptive per-block permutation baseline; no cross-block multiplicity correction"
                ),
            })
    magnitude_permutation = pd.DataFrame(magnitude_permutation_rows)
    category_permutation = pd.DataFrame(category_permutation_rows)
    require(
        len(magnitude_permutation) > 0 and len(category_permutation) > 0,
        "stratified direction-permutation baselines are empty",
    )
    return (
        distribution,
        pd.DataFrame(summary_rows),
        audit,
        zero,
        magnitude_permutation,
        category_permutation,
    )


def calibration_tables(effects: pd.DataFrame):
    assignments, bins = [], []
    for (contrast_id, dataset, method), block in effects.groupby(
        ["contrast_id", "dataset", "prediction_method"], sort=False
    ):
        block = block.sort_values("KO").reset_index(drop=True)
        assigned, _ = decile_outcome_composition(
            block.KO,
            block.prediction_effect,
            block.wgs_qvalue,
            block.wgs_effect,
            max_bins=10,
        )
        assigned["wgs_effect"] = block.wgs_effect.to_numpy(float)
        assigned["wgs_pvalue"] = block.wgs_pvalue.to_numpy(float)
        assigned["wgs_qvalue"] = block.wgs_qvalue.to_numpy(float)
        assigned.insert(0, "prediction_method", method)
        assigned.insert(0, "dataset", dataset)
        assigned.insert(0, "contrast_id", contrast_id)
        assignments.append(assigned)
        for bin_number, one in assigned.groupby("bin", sort=True):
            observed = one.wgs_effect.to_numpy(float)
            predicted = one.prediction_effect.to_numpy(float)
            bins.append({
                "contrast_id": contrast_id,
                "dataset": dataset,
                "prediction_method": method,
                "bin": int(bin_number),
                "n_kos": len(one),
                "mean_prediction_effect": float(predicted.mean()),
                "mean_wgs_effect": float(observed.mean()),
                "wgs_q1": float(np.quantile(observed, 0.25)),
                "wgs_q3": float(np.quantile(observed, 0.75)),
            })
    assignments = pd.concat(assignments, ignore_index=True)
    bins = pd.DataFrame(bins)
    metrics = summarize_effect_calibration(bins)
    metrics["binned_conditional_mean_absolute_gap"] = metrics.effect_ece
    metrics["binned_gap_scope"] = (
        "KO-count-weighted absolute gap between ten conditional bin means; not KO-level error"
    )
    metrics["canonical_metric"] = True
    metrics["surface_name"] = EFFECT_SURFACE_NAME
    proportions = classification_proportion_points(assignments)
    fits = classification_piecewise_fits(proportions)
    direction = (
        effects.loc[effects.direction_relevant]
        .groupby(["contrast_id", "dataset", "prediction_method"], as_index=False)
        .agg(
            direction_agreement=("direction_match", "mean"),
            n_relevant_kos=("KO", "nunique"),
        )
    )
    require(
        direction.contrast_id.nunique() == N_ACCEPTED_CONTRASTS,
        "a contrast lacks WGS-significant directional KOs",
    )
    return assignments, bins, metrics, proportions, fits, direction


def contrast_profile_agreement(cache, master, accepted: pd.DataFrame, definitions):
    """Profile agreement for the samples entering each accepted contrast.

    Ordinary agreement is evaluated on the conventional study-observed profile
    surface.  Residualization is fitted once to the complete source-study
    matrix and the resulting sample rows are then restricted to the contrast.
    This keeps the profile metric independent of the effect-defined KO surface.
    """
    rows = []
    for publication in accepted.itertuples(index=False):
        contrast = definitions[publication.contrast_id]
        selected, _, _, _, _ = selected_contrast_data(contrast, cache, master)
        aligned, kos = profile_surface(cache[contrast["stratum_id"]], master)
        selected = [sample for sample in selected if sample in aligned["WGS"].index]
        require(bool(selected), f"{publication.contrast_id}: no profile samples selected")

        relative = {name: row_relative(frame) for name, frame in aligned.items()}
        transformed = {name: clr(frame) for name, frame in aligned.items()}
        parts = {name: two_way(frame) for name, frame in transformed.items()}
        for method in METHODS:
            ordinary = sample_spearman(
                relative["WGS"].loc[selected], relative[method].loc[selected]
            )
            residual = sample_spearman(
                parts["WGS"]["residual"].loc[selected],
                parts[method]["residual"].loc[selected],
            )
            ko_wise = ko_wise_spearman(
                relative["WGS"].loc[selected], relative[method].loc[selected]
            )
            rows.append({
                "contrast_id": publication.contrast_id,
                "dataset": contrast["dataset"],
                "prediction_method": method,
                "n_selected_samples": len(selected),
                "n_profile_kos": len(kos),
                "ordinary_sample_spearman_median": float(np.nanmedian(ordinary)),
                "residualized_sample_spearman_median": float(np.nanmedian(residual)),
                "ko_wise_sample_spearman_median": float(np.nanmedian(ko_wise)),
                "ordinary_defined_samples": int(np.isfinite(ordinary).sum()),
                "residual_defined_samples": int(np.isfinite(residual).sum()),
                "ko_wise_defined_kos": int(np.isfinite(ko_wise).sum()),
                "ko_wise_total_kos": len(kos),
                "profile_surface_name": PROFILE_SURFACE_NAME,
                "residualization_scope": "complete source-study matrix before contrast subsetting",
                "ko_wise_definition": (
                    "Spearman WGS-prediction correlation across selected samples "
                    "calculated separately per KO; median over defined KOs"
                ),
            })
    output = pd.DataFrame(rows)
    require(
        len(output) == N_EFFECT_BLOCKS,
        f"direct comparison must contain {N_ACCEPTED_CONTRASTS} contrasts x four methods",
    )
    require(
        output.dataset.nunique() == N_EFFECT_SOURCE_STUDIES,
        f"direct comparison must contain {N_EFFECT_SOURCE_STUDIES} source studies",
    )
    return output


def _method_adjusted_rank_association(frame: pd.DataFrame, x: str, y: str):
    """Spearman-like association after removing method-specific rank means."""
    block = frame[["dataset", "prediction_method", x, y]].dropna().copy()
    block["rank_x"] = block[x].rank(method="average")
    block["rank_y"] = block[y].rank(method="average")
    block["x_residual"] = block.rank_x - block.groupby("prediction_method").rank_x.transform("mean")
    block["y_residual"] = block.rank_y - block.groupby("prediction_method").rank_y.transform("mean")
    adjusted = float(np.corrcoef(block.x_residual, block.y_residual)[0, 1])
    return adjusted, block


def _decoupling_associations(
    blocks: pd.DataFrame,
    comparisons: list[tuple[str, str]],
    q_column: str,
    inference_scope: str,
) -> pd.DataFrame:
    """Calculate one declared family of study-clustered rank associations."""
    source_studies = blocks.dataset.drop_duplicates().to_numpy()
    study_blocks = {
        study: blocks.loc[blocks.dataset.eq(study)] for study in source_studies
    }
    rows = []
    for x, y in comparisons:
        rng = np.random.default_rng(stable_seed(SEED, "metric-decoupling", x, y))
        adjusted, ranked = _method_adjusted_rank_association(blocks, x, y)
        raw = spearmanr(blocks[x], blocks[y])

        bootstrap = []
        for _ in range(5000):
            sampled = rng.choice(source_studies, size=len(source_studies), replace=True)
            replicate = pd.concat(
                [study_blocks[study] for study in sampled],
                ignore_index=True,
            )
            value, _ = _method_adjusted_rank_association(replicate, x, y)
            if np.isfinite(value):
                bootstrap.append(value)
        require(len(bootstrap) >= 4900, f"{x} versus {y}: unstable bootstrap")

        design = sm.add_constant(ranked.x_residual.to_numpy(float))
        fit = sm.OLS(ranked.y_residual.to_numpy(float), design).fit(
            cov_type="cluster",
            cov_kwds={
                "groups": ranked.dataset.to_numpy(),
                "use_correction": True,
            },
        )
        t_value = float(fit.params[1] / fit.bse[1])
        pvalue = float(2 * student_t.sf(abs(t_value), len(source_studies) - 1))
        rows.append({
            "profile_metric": x,
            "effect_metric": y,
            "n_contrast_method_blocks": len(blocks),
            "n_contrasts": blocks.contrast_id.nunique(),
            "n_source_studies": len(source_studies),
            "n_methods": blocks.prediction_method.nunique(),
            "raw_pooled_spearman_rho": float(raw.statistic),
            "method_adjusted_rank_r": adjusted,
            "cluster_bootstrap_ci_low": float(np.quantile(bootstrap, 0.025)),
            "cluster_bootstrap_ci_high": float(np.quantile(bootstrap, 0.975)),
            "cluster_robust_t": t_value,
            "cluster_robust_pvalue": pvalue,
            "association_definition": (
                "Pearson correlation of globally ranked x and y after removing "
                "prediction-method-specific rank means"
            ),
            "uncertainty_definition": "5000 source-study cluster bootstrap replicates",
            "test_definition": "method-adjusted rank regression with source-study clustered SE; t(11)",
        })
    associations = pd.DataFrame(rows)
    associations[q_column] = multipletests(
        associations.cluster_robust_pvalue, method="fdr_bh"
    )[1]
    associations["inference_scope"] = inference_scope
    return associations


def _paired_decoupling_differences(
    blocks: pd.DataFrame,
    effect_metrics: list[tuple[str, str]],
    *,
    q_column: str = "qvalue_bh_five_paired_differences",
) -> pd.DataFrame:
    """Test residualized-versus-ordinary association differences directly.

    Each bootstrap replicate resamples source studies once and uses that same
    replicate to estimate both method-adjusted rank associations. The paired
    difference is therefore evaluated within replicate rather than inferred
    from two separately bootstrapped confidence intervals.

    ``orientation`` makes the scientific direction explicit. For recovery
    metrics where larger values are better, the oriented difference equals
    ``r_residualized - r_ordinary``. For error metrics where smaller values
    are better, it is multiplied by -1. The unmodified signed difference is
    retained exactly as declared in the analysis plan.
    """
    ordinary = "ordinary_sample_spearman_median"
    residual = "residualized_sample_spearman_median"
    source_studies = blocks.dataset.drop_duplicates().to_numpy()
    study_blocks = {
        study: blocks.loc[blocks.dataset.eq(study)] for study in source_studies
    }
    rows = []

    for effect_metric, orientation in effect_metrics:
        require(
            orientation in {"higher_is_better", "lower_is_better"},
            f"{effect_metric}: unknown effect-metric orientation",
        )
        orientation_multiplier = 1.0 if orientation == "higher_is_better" else -1.0
        r_ordinary, _ = _method_adjusted_rank_association(
            blocks, ordinary, effect_metric
        )
        r_residualized, _ = _method_adjusted_rank_association(
            blocks, residual, effect_metric
        )
        delta_r = float(r_residualized - r_ordinary)
        oriented_delta_r = float(orientation_multiplier * delta_r)

        rng = np.random.default_rng(
            stable_seed(SEED, "paired-decoupling-difference", effect_metric)
        )
        bootstrap_delta = []
        for _ in range(5000):
            sampled = rng.choice(
                source_studies, size=len(source_studies), replace=True
            )
            replicate = pd.concat(
                [study_blocks[study] for study in sampled],
                ignore_index=True,
            )
            replicate_ordinary, _ = _method_adjusted_rank_association(
                replicate, ordinary, effect_metric
            )
            replicate_residualized, _ = _method_adjusted_rank_association(
                replicate, residual, effect_metric
            )
            difference = replicate_residualized - replicate_ordinary
            if np.isfinite(difference):
                bootstrap_delta.append(float(difference))
        require(
            len(bootstrap_delta) >= 4900,
            f"{effect_metric}: unstable paired source-study bootstrap",
        )

        bootstrap_delta = np.asarray(bootstrap_delta, dtype=float)
        bootstrap_oriented = orientation_multiplier * bootstrap_delta
        # Centre the paired bootstrap distribution on zero for the direct
        # hypothesis test while retaining the observed percentile interval.
        null_centred = bootstrap_oriented - oriented_delta_r
        pvalue_two_sided = float(
            (1 + np.count_nonzero(np.abs(null_centred) >= abs(oriented_delta_r)))
            / (len(null_centred) + 1)
        )
        pvalue_residual_more_informative = float(
            (1 + np.count_nonzero(null_centred >= oriented_delta_r))
            / (len(null_centred) + 1)
        )
        oriented_low, oriented_high = np.quantile(
            bootstrap_oriented, [0.025, 0.975]
        )
        raw_low, raw_high = np.quantile(bootstrap_delta, [0.025, 0.975])

        rows.append({
            "effect_metric": effect_metric,
            "effect_metric_orientation": orientation,
            "ordinary_method_adjusted_rank_r": r_ordinary,
            "residualized_method_adjusted_rank_r": r_residualized,
            "delta_r_residualized_minus_ordinary": delta_r,
            "paired_bootstrap_delta_ci_low": float(raw_low),
            "paired_bootstrap_delta_ci_high": float(raw_high),
            "oriented_delta_r": oriented_delta_r,
            "paired_bootstrap_oriented_ci_low": float(oriented_low),
            "paired_bootstrap_oriented_ci_high": float(oriented_high),
            "paired_bootstrap_pvalue_two_sided": pvalue_two_sided,
            "paired_bootstrap_pvalue_residual_more_informative": (
                pvalue_residual_more_informative
            ),
            "residual_more_informative_95ci": bool(oriented_low > 0),
            "n_contrast_method_blocks": len(blocks),
            "n_contrasts": blocks.contrast_id.nunique(),
            "n_source_studies": len(source_studies),
            "n_methods": blocks.prediction_method.nunique(),
            "difference_definition": (
                "method-adjusted rank r(residualized profile agreement, effect metric) "
                "minus method-adjusted rank r(ordinary profile agreement, effect metric)"
            ),
            "oriented_difference_definition": (
                "signed delta r for higher-is-better outcomes; negative signed delta r "
                "for lower-is-better error outcomes"
            ),
            "uncertainty_definition": (
                "5000 paired source-study bootstrap replicates; both associations use "
                "the same resampled studies within each replicate"
            ),
            "test_definition": (
                "two-sided null-centred paired bootstrap test of oriented delta r = 0"
            ),
        })

    output = pd.DataFrame(rows)
    output[q_column] = multipletests(
        output.paired_bootstrap_pvalue_two_sided, method="fdr_bh"
    )[1]
    output["multiplicity_family"] = (
        f"BH across {len(output)} paired residualized-versus-comparator outcome tests"
    )
    return output


def _paired_residual_vs_ko_wise_differences(
    blocks: pd.DataFrame,
    effect_metrics: list[tuple[str, str]],
    *,
    q_column: str = "qvalue_bh_five_residual_vs_ko_wise_differences",
) -> pd.DataFrame:
    """Apply the same paired test with KO-wise agreement as comparator."""
    proxy = blocks.copy()
    proxy["ordinary_sample_spearman_median"] = proxy[
        "ko_wise_sample_spearman_median"
    ]
    local_q_column = "qvalue_bh_residual_vs_ko_wise"
    output = _paired_decoupling_differences(
        proxy, effect_metrics, q_column=local_q_column
    ).rename(columns={
        "ordinary_method_adjusted_rank_r": "ko_wise_method_adjusted_rank_r",
        "delta_r_residualized_minus_ordinary": (
            "delta_r_residualized_minus_ko_wise"
        ),
        local_q_column: q_column,
    })
    output["comparison_profile_metric"] = "ko_wise_sample_spearman_median"
    output["difference_definition"] = (
        "method-adjusted rank r(residualized profile agreement, effect metric) "
        "minus method-adjusted rank r(KO-wise across-sample agreement, effect metric)"
    )
    output["uncertainty_definition"] = (
        "5000 paired source-study bootstrap replicates; residualized and KO-wise "
        "associations use the same resampled studies within each replicate"
    )
    output["multiplicity_family"] = (
        f"BH across {len(output)} paired residualized-versus-KO-wise outcome tests"
    )
    return output


def metric_decoupling_tables(
    profile: pd.DataFrame,
    metrics: pd.DataFrame,
    direction: pd.DataFrame,
    effects: pd.DataFrame,
):
    """Directly compare profile agreement with effect-aware outcomes."""
    effect_correlation = (
        effects.groupby(
            ["contrast_id", "prediction_method"], sort=False, as_index=False
        )
        .apply(
            lambda block: pd.Series({
                "effect_size_spearman": float(
                    spearmanr(block.wgs_effect, block.prediction_effect).statistic
                ),
                "n_effect_kos": int(block.KO.nunique()),
            })
        )
        .reset_index(drop=True)
    )
    blocks = profile.merge(
        metrics[[
            "contrast_id", "prediction_method", "calibration_slope",
            "calibration_intercept", "effect_ece", "n_kos",
        ]],
        on=["contrast_id", "prediction_method"],
        validate="one_to_one",
    ).merge(
        direction[[
            "contrast_id", "prediction_method", "direction_agreement", "n_relevant_kos",
        ]],
        on=["contrast_id", "prediction_method"],
        validate="one_to_one",
    ).merge(
        effect_correlation,
        on=["contrast_id", "prediction_method"],
        validate="one_to_one",
    )
    blocks["absolute_calibration_intercept"] = blocks.calibration_intercept.abs()
    require(len(blocks) == N_EFFECT_BLOCKS, "metric-decoupling table is incomplete")

    primary_comparisons = [
        ("ordinary_sample_spearman_median", "calibration_slope"),
        ("ordinary_sample_spearman_median", "direction_agreement"),
        ("residualized_sample_spearman_median", "calibration_slope"),
        ("residualized_sample_spearman_median", "direction_agreement"),
    ]
    primary = _decoupling_associations(
        blocks,
        primary_comparisons,
        "qvalue_bh_four_associations",
        "prespecified direct diagnostic; source studies are the independent clusters",
    )

    supplementary_comparisons = [
        (x, y)
        for x in (
            "ordinary_sample_spearman_median",
            "residualized_sample_spearman_median",
        )
        for y in (
            "calibration_slope",
            "effect_ece",
            "absolute_calibration_intercept",
            "direction_agreement",
        )
    ]
    supplementary = _decoupling_associations(
        blocks,
        supplementary_comparisons,
        "qvalue_bh_eight_supplementary_associations",
        "expanded supplementary diagnostic; source studies are the independent clusters",
    )
    exploratory_effect_correlation = _decoupling_associations(
        blocks,
        [
            ("ordinary_sample_spearman_median", "effect_size_spearman"),
            ("residualized_sample_spearman_median", "effect_size_spearman"),
        ],
        "qvalue_bh_two_exploratory_associations",
        (
            "exploratory KO effect-size correlation comparison; source studies "
            "are the independent clusters; not included in the manuscript"
        ),
    )
    effect_metric_orientations = [
        ("effect_size_spearman", "higher_is_better"),
        ("calibration_slope", "higher_is_better"),
        ("direction_agreement", "higher_is_better"),
        ("effect_ece", "lower_is_better"),
        ("absolute_calibration_intercept", "lower_is_better"),
    ]
    paired_differences = _paired_decoupling_differences(
        blocks,
        effect_metric_orientations,
    )
    residual_vs_ko_wise = _paired_residual_vs_ko_wise_differences(
        blocks,
        effect_metric_orientations,
    )
    return (
        blocks,
        primary,
        supplementary,
        exploratory_effect_correlation,
        paired_differences,
        residual_vs_ko_wise,
    )


def extended_metric_decoupling_tables(
    profile: pd.DataFrame,
    metrics: pd.DataFrame,
    direction: pd.DataFrame,
    effects: pd.DataFrame,
    calibration_components: pd.DataFrame,
    rank_errors: pd.DataFrame,
    clr_summary: pd.DataFrame,
):
    """Rerun paired profile-metric tests over the final supplemental outcomes."""
    rank_spearman = (
        effects.groupby(["contrast_id", "prediction_method"], sort=False, as_index=False)
        .apply(lambda block: pd.Series({
            "rank_effect_spearman": float(
                spearmanr(block.wgs_effect, block.prediction_effect).statistic
            )
        }))
        .reset_index(drop=True)
    )
    blocks = (
        profile.merge(
            metrics[[
                "contrast_id", "prediction_method", "calibration_slope",
                "calibration_intercept", "effect_ece",
            ]],
            on=["contrast_id", "prediction_method"], validate="one_to_one",
        )
        .merge(
            direction[["contrast_id", "prediction_method", "direction_agreement"]],
            on=["contrast_id", "prediction_method"], validate="one_to_one",
        )
        .merge(rank_spearman, on=["contrast_id", "prediction_method"], validate="one_to_one")
        .merge(
            calibration_components[[
                "contrast_id", "prediction_method", "binned_weighted_pearson_r",
                "binned_wgs_to_predicted_sd_ratio",
                "binned_conditional_mean_absolute_gap",
                "unbinned_rank_effect_pearson_r",
                "unbinned_rank_effect_wgs_to_predicted_sd_ratio",
                "unbinned_clr_effect_pearson_r",
                "unbinned_clr_effect_wgs_to_predicted_sd_ratio",
            ]],
            on=["contrast_id", "prediction_method"], validate="one_to_one",
        )
        .merge(
            rank_errors[[
                "contrast_id", "prediction_method", "ko_effect_mae", "zero_effect_mae",
                "ko_effect_mae_skill",
            ]],
            on=["contrast_id", "prediction_method"], validate="one_to_one",
        )
        .merge(
            clr_summary[[
                "contrast_id", "prediction_method", "clr_effect_spearman",
                "clr_ko_effect_mae", "clr_zero_effect_mae", "clr_ko_effect_mae_skill",
            ]],
            on=["contrast_id", "prediction_method"], validate="one_to_one",
        )
    )
    blocks["absolute_calibration_intercept"] = blocks.calibration_intercept.abs()
    blocks["calibration_slope_absolute_error"] = (blocks.calibration_slope - 1.0).abs()
    for source, target in (
        ("binned_wgs_to_predicted_sd_ratio", "binned_dispersion_log_absolute_error"),
        (
            "unbinned_rank_effect_wgs_to_predicted_sd_ratio",
            "unbinned_rank_dispersion_log_absolute_error",
        ),
        (
            "unbinned_clr_effect_wgs_to_predicted_sd_ratio",
            "unbinned_clr_dispersion_log_absolute_error",
        ),
    ):
        ratio = blocks[source].where(blocks[source] > 0)
        blocks[target] = np.log(ratio).abs()
    require(len(blocks) == N_EFFECT_BLOCKS, "extended decoupling table is incomplete")

    outcome_orientations = [
        ("rank_effect_spearman", "higher_is_better"),
        ("direction_agreement", "higher_is_better"),
        ("calibration_slope_absolute_error", "lower_is_better"),
        ("binned_weighted_pearson_r", "higher_is_better"),
        ("binned_dispersion_log_absolute_error", "lower_is_better"),
        ("ko_effect_mae", "lower_is_better"),
        ("ko_effect_mae_skill", "higher_is_better"),
        ("binned_conditional_mean_absolute_gap", "lower_is_better"),
        ("absolute_calibration_intercept", "lower_is_better"),
        ("unbinned_rank_effect_pearson_r", "higher_is_better"),
        ("unbinned_rank_dispersion_log_absolute_error", "lower_is_better"),
        ("clr_effect_spearman", "higher_is_better"),
        ("clr_ko_effect_mae", "lower_is_better"),
        ("clr_ko_effect_mae_skill", "higher_is_better"),
        ("unbinned_clr_effect_pearson_r", "higher_is_better"),
        ("unbinned_clr_dispersion_log_absolute_error", "lower_is_better"),
    ]
    (
        associations,
        ordinary_vs_residual,
        residual_vs_ko_wise,
    ) = _extended_shared_bootstrap(blocks, outcome_orientations)
    return blocks, associations, ordinary_vs_residual, residual_vs_ko_wise


def small_group_sensitivity_tables(
    accepted: pd.DataFrame,
    metrics: pd.DataFrame,
    rank_errors: pd.DataFrame,
    direction: pd.DataFrame,
    extended_blocks: pd.DataFrame,
    all_contrast_differences: pd.DataFrame,
):
    """Repeat key summaries after omitting contrasts with a group below 10 units.

    The 10-unit value is a reviewer-requested sensitivity threshold, not an
    eligibility rule. All 14 contrasts remain in the primary analysis.
    """
    audit = accepted.copy()
    audit["group_a_units"] = pd.to_numeric(audit.group_a_units)
    audit["group_b_units"] = pd.to_numeric(audit.group_b_units)
    audit["minimum_group_units"] = audit[["group_a_units", "group_b_units"]].min(axis=1)
    audit["primary_analysis_included"] = True
    audit["minimum_10_sensitivity_included"] = (
        audit.minimum_group_units >= SMALL_GROUP_SENSITIVITY_MIN_UNITS
    )
    audit["sensitivity_role"] = np.where(
        audit.minimum_10_sensitivity_included,
        "retained in 12-contrast sensitivity",
        "omitted only from 12-contrast sensitivity",
    )
    excluded = set(
        audit.loc[~audit.minimum_10_sensitivity_included, "contrast_id"]
    )
    require(
        excluded == {"benchmark_blueberry", "benchmark_brooks_forward"},
        "reviewer-requested small-group sensitivity set changed",
    )

    summary_rows = []
    for metric_name, frame, value_column in (
        ("calibration_slope", metrics, "calibration_slope"),
        ("ko_effect_mae_skill", rank_errors, "ko_effect_mae_skill"),
        ("direction_agreement", direction, "direction_agreement"),
    ):
        for method in METHODS:
            block = frame.loc[frame.prediction_method.eq(method)]
            sensitivity = block.loc[~block.contrast_id.isin(excluded)]
            summary_rows.append({
                "metric": metric_name,
                "prediction_method": method,
                "primary_median_14_contrasts": float(block[value_column].median()),
                "sensitivity_median_12_contrasts": float(
                    sensitivity[value_column].median()
                ),
                "sensitivity_minus_primary": float(
                    sensitivity[value_column].median() - block[value_column].median()
                ),
                "primary_n_contrasts": int(block.contrast_id.nunique()),
                "sensitivity_n_contrasts": int(sensitivity.contrast_id.nunique()),
                "sensitivity_threshold": (
                    "omit contrasts with either biological group below 10 independent units"
                ),
            })
    method_summary = pd.DataFrame(summary_rows)

    sensitivity_blocks = extended_blocks.loc[
        ~extended_blocks.contrast_id.isin(excluded)
    ].copy()
    key_outcomes = [
        ("rank_effect_spearman", "higher_is_better"),
        ("direction_agreement", "higher_is_better"),
        ("calibration_slope_absolute_error", "lower_is_better"),
    ]
    _, sensitivity_differences, _ = _extended_shared_bootstrap(
        sensitivity_blocks, key_outcomes
    )
    key_names = [name for name, _ in key_outcomes]
    primary = all_contrast_differences.loc[
        all_contrast_differences.effect_metric.isin(key_names)
    ].copy()
    keep = [
        "effect_metric",
        "oriented_delta_r",
        "paired_bootstrap_oriented_ci_low",
        "paired_bootstrap_oriented_ci_high",
    ]
    comparison = primary[keep].rename(columns={
        "oriented_delta_r": "primary_delta_r_14_contrasts",
        "paired_bootstrap_oriented_ci_low": "primary_ci_low",
        "paired_bootstrap_oriented_ci_high": "primary_ci_high",
    }).merge(
        sensitivity_differences[keep].rename(columns={
            "oriented_delta_r": "sensitivity_delta_r_12_contrasts",
            "paired_bootstrap_oriented_ci_low": "sensitivity_ci_low",
            "paired_bootstrap_oriented_ci_high": "sensitivity_ci_high",
        }),
        on="effect_metric",
        validate="one_to_one",
    )
    comparison["excluded_contrasts"] = "Blueberry; Brooks forward"
    comparison["sensitivity_interpretation"] = (
        "positive values favour residualized over ordinary profile agreement"
    )
    return audit, method_summary, comparison


def _multi_method_adjusted_rank_correlations(
    frame: pd.DataFrame,
    profile_metrics: list[str],
    effect_metrics: list[str],
) -> np.ndarray:
    """All profile-by-effect adjusted rank correlations in one operation."""
    columns = [*profile_metrics, *effect_metrics]
    work = frame[["prediction_method", *columns]].copy()
    ranked = work[columns].rank(method="average")
    ranked -= ranked.groupby(work.prediction_method).transform("mean")
    values = ranked.to_numpy(float)
    n_profile = len(profile_metrics)
    output = np.full((n_profile, len(effect_metrics)), np.nan, dtype=float)
    for profile_index in range(n_profile):
        for effect_index in range(len(effect_metrics)):
            x = values[:, profile_index]
            y = values[:, n_profile + effect_index]
            defined = np.isfinite(x) & np.isfinite(y)
            if defined.sum() < 3:
                continue
            x = x[defined] - x[defined].mean()
            y = y[defined] - y[defined].mean()
            denominator = float(np.sqrt(np.square(x).sum() * np.square(y).sum()))
            if denominator > 0:
                output[profile_index, effect_index] = float(np.sum(x * y) / denominator)
    return output


def _extended_shared_bootstrap(
    blocks: pd.DataFrame,
    outcome_orientations: list[tuple[str, str]],
):
    """One shared 5,000-replicate source-study bootstrap for all outcomes."""
    profile_metrics = [
        "ordinary_sample_spearman_median",
        "residualized_sample_spearman_median",
        "ko_wise_sample_spearman_median",
    ]
    effect_metrics = [name for name, _ in outcome_orientations]
    orientations = np.asarray([
        1.0 if orientation == "higher_is_better" else -1.0
        for _, orientation in outcome_orientations
    ])
    observed = _multi_method_adjusted_rank_correlations(
        blocks, profile_metrics, effect_metrics
    )
    source_studies = blocks.dataset.drop_duplicates().to_numpy()
    study_blocks = {
        study: blocks.loc[blocks.dataset.eq(study)] for study in source_studies
    }
    rng = np.random.default_rng(stable_seed(SEED, "extended-shared-cross-metric-bootstrap"))
    bootstrap = np.empty((5000, len(profile_metrics), len(effect_metrics)), dtype=float)
    for replicate_index in range(5000):
        sampled = rng.choice(source_studies, size=len(source_studies), replace=True)
        replicate = pd.concat(
            [study_blocks[study] for study in sampled], ignore_index=True
        )
        bootstrap[replicate_index] = _multi_method_adjusted_rank_correlations(
            replicate, profile_metrics, effect_metrics
        )

    association_rows = []
    for profile_index, profile_metric in enumerate(profile_metrics):
        for effect_index, effect_metric in enumerate(effect_metrics):
            values = bootstrap[:, profile_index, effect_index]
            finite = values[np.isfinite(values)]
            low, high = (
                np.quantile(finite, [0.025, 0.975])
                if len(finite)
                else (np.nan, np.nan)
            )
            association_rows.append({
                "profile_metric": profile_metric,
                "effect_metric": effect_metric,
                "method_adjusted_rank_r": float(observed[profile_index, effect_index]),
                "paired_source_study_bootstrap_ci_low": float(low),
                "paired_source_study_bootstrap_ci_high": float(high),
                "n_contrast_method_blocks": len(blocks),
                "n_contrasts": blocks.contrast_id.nunique(),
                "n_source_studies": len(source_studies),
                "n_methods": blocks.prediction_method.nunique(),
                "n_defined_bootstrap_replicates": len(finite),
                "association_definition": (
                    "Pearson correlation of globally ranked variables after removing "
                    "prediction-method-specific rank means"
                ),
                "uncertainty_definition": (
                    "5000 shared source-study bootstrap replicates across all final outcomes"
                ),
            })

    def difference_rows(comparator_index: int, comparator_name: str, q_column: str):
        observed_delta = observed[1] - observed[comparator_index]
        bootstrap_delta = bootstrap[:, 1, :] - bootstrap[:, comparator_index, :]
        observed_oriented = orientations * observed_delta
        bootstrap_oriented = orientations[None, :] * bootstrap_delta
        rows = []
        for index, (effect_metric, orientation) in enumerate(outcome_orientations):
            raw_defined = bootstrap_delta[:, index]
            raw_defined = raw_defined[np.isfinite(raw_defined)]
            oriented_defined = bootstrap_oriented[:, index]
            oriented_defined = oriented_defined[np.isfinite(oriented_defined)]
            if len(raw_defined) and np.isfinite(observed_oriented[index]):
                raw_low, raw_high = np.quantile(raw_defined, [0.025, 0.975])
                oriented_low, oriented_high = np.quantile(
                    oriented_defined, [0.025, 0.975]
                )
                null_centred = oriented_defined - observed_oriented[index]
                pvalue = float(
                    (1 + np.count_nonzero(np.abs(null_centred) >= abs(observed_oriented[index])))
                    / (len(null_centred) + 1)
                )
            else:
                raw_low = raw_high = oriented_low = oriented_high = pvalue = np.nan
            rows.append({
                "effect_metric": effect_metric,
                "effect_metric_orientation": orientation,
                "comparison_profile_metric": comparator_name,
                "comparator_method_adjusted_rank_r": float(observed[comparator_index, index]),
                "residualized_method_adjusted_rank_r": float(observed[1, index]),
                "delta_r_residualized_minus_comparator": float(observed_delta[index]),
                "paired_bootstrap_delta_ci_low": float(raw_low),
                "paired_bootstrap_delta_ci_high": float(raw_high),
                "oriented_delta_r": float(observed_oriented[index]),
                "paired_bootstrap_oriented_ci_low": float(oriented_low),
                "paired_bootstrap_oriented_ci_high": float(oriented_high),
                "paired_bootstrap_pvalue_two_sided": pvalue,
                "paired_bootstrap_support_residual_more_informative": float(
                    np.mean(oriented_defined > 0)
                    + 0.5 * np.mean(oriented_defined == 0)
                ) if len(oriented_defined) else np.nan,
                "residual_more_informative_95ci": bool(oriented_low > 0),
                "n_contrast_method_blocks": len(blocks),
                "n_contrasts": blocks.contrast_id.nunique(),
                "n_source_studies": len(source_studies),
                "n_methods": blocks.prediction_method.nunique(),
                "n_defined_bootstrap_replicates": len(oriented_defined),
                "difference_definition": (
                    f"method-adjusted rank r(residualized, outcome) minus r({comparator_name}, outcome)"
                ),
                "uncertainty_definition": (
                    "5000 shared paired source-study bootstrap replicates; both associations "
                    "use the same resampled studies within each replicate"
                ),
                "bootstrap_support_definition": (
                    "proportion of paired source-study bootstrap replicates in which the "
                    f"correctly oriented residualized association exceeds the {comparator_name} "
                    "association, with ties contributing one half; 0.5 denotes no consistent advantage"
                ),
            })
        output = pd.DataFrame(rows)
        defined_p = output.paired_bootstrap_pvalue_two_sided.notna()
        output[q_column] = np.nan
        if defined_p.any():
            output.loc[defined_p, q_column] = multipletests(
                output.loc[defined_p, "paired_bootstrap_pvalue_two_sided"],
                method="fdr_bh",
            )[1]
        output["multiplicity_family"] = (
            f"BH across {len(output)} final-outcome comparisons against {comparator_name}"
        )
        return output

    return (
        pd.DataFrame(association_rows),
        difference_rows(
            0,
            "ordinary_sample_spearman_median",
            "qvalue_bh_16_residualized_vs_ordinary",
        ),
        difference_rows(
            2,
            "ko_wise_sample_spearman_median",
            "qvalue_bh_16_residualized_vs_ko_wise",
        ),
    )


def contrast_context(accepted: pd.DataFrame, environment: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for meta in accepted.itertuples(index=False):
        scope = environment.loc[environment.stratum_id.eq(str(meta.technical_stratum_id))]
        require(len(scope) > 0, f"{meta.contrast_id}: environment scope is empty")
        empo1_values = sorted(scope.empo_1.dropna().unique())
        empo2_values = sorted(scope.empo_2.dropna().unique())
        empo3_values = sorted(scope.empo_3.dropna().unique())
        rows.append({
            "contrast_id": meta.contrast_id,
            "empo_1": empo1_values[0] if len(empo1_values) == 1 else "Cross-context",
            "empo_2": " + ".join(empo2_values),
            "empo_3": " + ".join(empo3_values),
        })
    return pd.DataFrame(rows)


def context_tables(
    effects: pd.DataFrame,
    metrics: pd.DataFrame,
    direction: pd.DataFrame,
    effect_errors: pd.DataFrame,
    prevalence: pd.DataFrame,
    accepted: pd.DataFrame,
    environment: pd.DataFrame,
):
    context = contrast_context(accepted, environment)
    combined = metrics.merge(direction, on=["contrast_id", "dataset", "prediction_method"])
    combined = combined.merge(
        effect_errors[[
            "contrast_id", "dataset", "prediction_method",
            "ko_effect_mae", "zero_effect_mae", "ko_effect_mae_skill",
        ]],
        on=["contrast_id", "dataset", "prediction_method"],
        validate="one_to_one",
    )
    combined = combined.merge(context, on="contrast_id", validate="many_to_one")
    habitat = (
        combined.groupby(["empo_1", "empo_2", "empo_3", "prediction_method"], as_index=False)
        .agg(
            calibration_slope=("calibration_slope", "median"),
            slope_q1=("calibration_slope", lambda x: x.quantile(0.25)),
            slope_q3=("calibration_slope", lambda x: x.quantile(0.75)),
            ko_effect_mae_skill=("ko_effect_mae_skill", "median"),
            mae_skill_q1=("ko_effect_mae_skill", lambda x: x.quantile(0.25)),
            mae_skill_q3=("ko_effect_mae_skill", lambda x: x.quantile(0.75)),
            direction_agreement=("direction_agreement", "median"),
            direction_q1=("direction_agreement", lambda x: x.quantile(0.25)),
            direction_q3=("direction_agreement", lambda x: x.quantile(0.75)),
            n_contrasts=("contrast_id", "nunique"),
        )
    )

    relevant = effects.loc[effects.direction_relevant].merge(
        prevalence, on=["contrast_id", "KO"], validate="many_to_one"
    )
    relevant["absolute_wgs_effect"] = relevant.wgs_effect.abs()
    relevant["effect_magnitude_band"] = pd.cut(
        relevant.absolute_wgs_effect,
        [-np.inf, 0.1, 0.3, 0.6, np.inf],
        labels=["<=0.1", "0.1-0.3", "0.3-0.6", ">0.6"],
    )
    relevant["wgs_prevalence_band"] = pd.cut(
        relevant.wgs_sample_prevalence,
        [-0.001, 0.25, 0.5, 0.75, 1.001],
        labels=["0-25%", "25-50%", "50-75%", "75-100%"],
    )

    def equal_contrast(frame: pd.DataFrame, column: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        by_contrast = (
            frame.groupby([column, "prediction_method", "contrast_id"], observed=True, as_index=False)
            .agg(
                direction_agreement=("direction_match", "mean"),
                n_relevant_kos=("KO", "nunique"),
            )
        )
        summary = (
            by_contrast.groupby([column, "prediction_method"], observed=True, as_index=False)
            .agg(
                direction_median=("direction_agreement", "median"),
                direction_q1=("direction_agreement", lambda x: x.quantile(0.25)),
                direction_q3=("direction_agreement", lambda x: x.quantile(0.75)),
                n_contrasts=("contrast_id", "nunique"),
                n_relevant_ko_contrast_rows=("n_relevant_kos", "sum"),
            )
        )
        return by_contrast, summary

    magnitude_by_contrast, magnitude = equal_contrast(relevant, "effect_magnitude_band")
    prevalence_by_contrast, prevalence_summary = equal_contrast(relevant, "wgs_prevalence_band")

    categories = load_kegg_categories(KEGG_CATEGORIES)[["KO", "level1", "level2"]].drop_duplicates()
    functional = relevant.merge(categories, on="KO", how="inner", validate="many_to_many")
    functional = functional.merge(context[["contrast_id", "empo_1"]], on="contrast_id", validate="many_to_one")
    level1 = (
        functional.groupby(
            ["empo_1", "level1", "prediction_method", "contrast_id"], as_index=False
        ).agg(
            direction_agreement=("direction_match", "mean"),
            n_relevant_kos=("KO", "nunique"),
        )
    )
    level1 = level1.loc[level1.n_relevant_kos >= 10].copy()
    level2 = (
        functional.groupby(
            ["empo_1", "level1", "level2", "prediction_method", "contrast_id"], as_index=False
        ).agg(
            direction_agreement=("direction_match", "mean"),
            n_relevant_kos=("KO", "nunique"),
        )
    )
    level2 = level2.loc[level2.n_relevant_kos >= 10].copy()
    return (
        context,
        habitat,
        relevant,
        magnitude_by_contrast,
        magnitude,
        prevalence_by_contrast,
        prevalence_summary,
        level1,
        level2,
    )


def predicted_ko_sensitivity_tables(
    effects: pd.DataFrame,
    accepted: pd.DataFrame,
    environment: pd.DataFrame,
):
    """Sensitivity summaries conditioned on the KOs predicted by each method.

    A KO is predicted when its abundance is non-zero in at least one selected
    sample for the contrast. Calibration retains predicted KOs from the complete
    WGS-defined contrast surface; direction agreement retains predicted KOs from
    the WGS-significant subset. These are coverage-conditioned sensitivity
    analyses and do not replace the common WGS-defined primary comparisons.
    """
    context = contrast_context(accepted, environment)
    working = effects.copy()
    working["significant_and_predicted"] = (
        working.direction_relevant & working.prediction_detected
    )
    coverage = (
        working.groupby(
            ["contrast_id", "dataset", "prediction_method"], as_index=False
        )
        .agg(
            n_wgs_surface_kos=("KO", "nunique"),
            n_predicted_surface_kos=("prediction_detected", "sum"),
            n_wgs_significant_kos=("direction_relevant", "sum"),
            n_predicted_wgs_significant_kos=("significant_and_predicted", "sum"),
        )
    )
    coverage["wgs_surface_coverage"] = (
        coverage.n_predicted_surface_kos / coverage.n_wgs_surface_kos
    )
    coverage["wgs_significant_coverage"] = (
        coverage.n_predicted_wgs_significant_kos / coverage.n_wgs_significant_kos
    )
    coverage["prediction_detection_rule"] = (
        "non-zero predicted abundance in at least one selected contrast sample"
    )

    predicted_effects = working.loc[working.prediction_detected].copy()
    (
        _, predicted_calibration_bins, predicted_calibration,
        _, _, _,
    ) = calibration_tables(predicted_effects)
    predicted_calibration["sensitivity_surface"] = (
        "WGS-defined contrast surface intersected with method-predicted KOs"
    )
    predicted_calibration_bins["sensitivity_surface"] = (
        "WGS-defined contrast surface intersected with method-predicted KOs"
    )
    predicted_calibration["surface_name"] = (
        "method-predicted KO sensitivity surface"
    )
    predicted_calibration_bins["surface_name"] = (
        "method-predicted KO sensitivity surface"
    )

    relevant = working.loc[working.significant_and_predicted].copy()
    predicted_direction = (
        relevant.groupby(
            ["contrast_id", "dataset", "prediction_method"], as_index=False
        )
        .agg(
            direction_agreement=("direction_match", "mean"),
            n_intersection_kos=("KO", "nunique"),
        )
    )
    require(
        len(predicted_direction) == N_EFFECT_BLOCKS,
        "predicted-KO sensitivity lost a contrast-method block",
    )
    predicted_direction = predicted_direction.merge(
        context, on="contrast_id", validate="many_to_one"
    )
    direction_habitat = (
        predicted_direction.groupby(
            ["empo_1", "empo_2", "empo_3", "prediction_method"], as_index=False
        )
        .agg(
            direction_agreement=("direction_agreement", "median"),
            direction_q1=("direction_agreement", lambda x: x.quantile(0.25)),
            direction_q3=("direction_agreement", lambda x: x.quantile(0.75)),
            n_contrasts=("contrast_id", "nunique"),
            n_intersection_ko_contrast_rows=("n_intersection_kos", "sum"),
        )
    )
    calibration_habitat = (
        predicted_calibration.merge(
            context, on="contrast_id", validate="many_to_one"
        )
        .groupby(
            ["empo_1", "empo_2", "empo_3", "prediction_method"], as_index=False
        )
        .agg(
            calibration_slope=("calibration_slope", "median"),
            slope_q1=("calibration_slope", lambda x: x.quantile(0.25)),
            slope_q3=("calibration_slope", lambda x: x.quantile(0.75)),
            n_calibration_contrasts=("contrast_id", "nunique"),
        )
    )
    habitat = direction_habitat.merge(
        calibration_habitat,
        on=["empo_1", "empo_2", "empo_3", "prediction_method"],
        validate="one_to_one",
    )

    relevant["absolute_wgs_effect"] = relevant.wgs_effect.abs()
    relevant["effect_magnitude_band"] = pd.cut(
        relevant.absolute_wgs_effect,
        [-np.inf, 0.1, 0.3, 0.6, np.inf],
        labels=["<=0.1", "0.1-0.3", "0.3-0.6", ">0.6"],
    )
    magnitude_by_contrast = (
        relevant.groupby(
            ["effect_magnitude_band", "prediction_method", "contrast_id"],
            observed=True,
            as_index=False,
        )
        .agg(
            direction_agreement=("direction_match", "mean"),
            n_intersection_kos=("KO", "nunique"),
        )
    )
    magnitude = (
        magnitude_by_contrast.groupby(
            ["effect_magnitude_band", "prediction_method"],
            observed=True,
            as_index=False,
        )
        .agg(
            direction_median=("direction_agreement", "median"),
            direction_q1=("direction_agreement", lambda x: x.quantile(0.25)),
            direction_q3=("direction_agreement", lambda x: x.quantile(0.75)),
            n_contrasts=("contrast_id", "nunique"),
            n_intersection_ko_contrast_rows=("n_intersection_kos", "sum"),
        )
    )
    return (
        coverage,
        predicted_calibration_bins,
        predicted_calibration,
        predicted_direction,
        habitat,
        magnitude_by_contrast,
        magnitude,
    )


def nsti_tables(metrics: pd.DataFrame, direction: pd.DataFrame):
    source = pd.read_csv(
        NSTI_CONTRASTS, sep="\t"
    )
    require(
        set(source.loc[source.status.ne("available"), "contrast_id"])
        == {"sun_human_ty_non_us_vs_us"},
        "unexpected NSTI availability pattern",
    )
    source = source.loc[source.status.eq("available")].copy()
    require(
        set(source.contrast_id).issubset(set(metrics.contrast_id)),
        "NSTI table contains a contrast outside the accepted effect cohort",
    )
    picrust_metrics = metrics.loc[metrics.prediction_method.eq("PICRUSt2")]
    picrust_direction = direction.loc[direction.prediction_method.eq("PICRUSt2")]
    joined = source.merge(
        picrust_metrics[[
            "contrast_id", "calibration_slope", "calibration_intercept", "effect_ece", "n_kos"
        ]],
        on="contrast_id",
        validate="one_to_one",
    ).merge(
        picrust_direction[["contrast_id", "direction_agreement", "n_relevant_kos"]],
        on="contrast_id",
        validate="one_to_one",
    )
    comparisons = [
        ("median_weighted_nsti", "calibration_slope"),
        ("median_weighted_nsti", "effect_ece"),
        ("median_weighted_nsti", "direction_agreement"),
        ("abs_group_median_nsti_difference", "effect_ece"),
    ]
    rows = []
    for x, y in comparisons:
        result = spearmanr(joined[x], joined[y])
        rho_for_ci = float(np.clip(result.statistic, -0.999999, 0.999999))
        fisher_z = math.atanh(rho_for_ci)
        fisher_se = 1.0 / math.sqrt(len(joined) - 3)
        ci_low = math.tanh(fisher_z - 1.959963984540054 * fisher_se)
        ci_high = math.tanh(fisher_z + 1.959963984540054 * fisher_se)
        rows.append({
            "x_metric": x,
            "y_metric": y,
            "n_contrasts": len(joined),
            "spearman_rho": float(result.statistic),
            "fisher_z_approximate_ci_low": float(ci_low),
            "fisher_z_approximate_ci_high": float(ci_high),
            "pvalue_descriptive_unadjusted": float(result.pvalue),
            "main_text_inference": False,
            "uncertainty_definition": "approximate 95% Fisher-z interval for Spearman rho",
            "scope": "descriptive PICRUSt2-specific association; no threshold or causal claim",
        })
    return joined, pd.DataFrame(rows)


def write_manifest() -> None:
    paths = sorted(
        path for path in RESULTS.iterdir()
        if path.is_file() and path.name not in {"output_manifest.tsv"}
    )
    pd.DataFrame({
        "artifact": [str(path.relative_to(REPOSITORY)) for path in paths],
        "bytes": [path.stat().st_size for path in paths],
        "sha256": [sha256(path) for path in paths],
    }).to_csv(RESULTS / "output_manifest.tsv", sep="\t", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce the manuscript analysis tables from processed matrices."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        help=(
            "Local dataset directory. If omitted, FUNCTIONAL_INFERENCE_DATA or "
            "the Hugging Face dataset is used."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS,
        help="Output directory (default: manuscript/results).",
    )
    parser.add_argument(
        "--strict-release",
        action="store_true",
        help="Fail if the dataset snapshot's contrast manifest is older than the manuscript manifest.",
    )
    return parser.parse_args()


def main() -> None:
    global RESULTS
    args = parse_args()
    RESULTS = args.output_dir.expanduser().resolve()
    RESULTS.mkdir(parents=True, exist_ok=True)
    require(CONTRACT.exists(), "canonical manuscript analysis contract is missing")
    dataset_root = resolve_dataset_root(args.dataset_root)
    accepted = pd.read_csv(PUBLICATION_CONTRASTS, sep="\t", dtype=str)
    validate_manuscript_contrast_version(
        dataset_root, accepted, strict=args.strict_release
    )
    cache, studies, registry, environment = load_population(dataset_root)
    master = load_profile_ko_universe(PROFILE_KOS)
    require(
        len(accepted) == N_ACCEPTED_CONTRASTS
        and accepted.contrast_id.nunique() == N_ACCEPTED_CONTRASTS,
        "accepted contrast registry changed",
    )

    print("[canonical] calculating 64-study profile surfaces and decomposition", flush=True)
    aligned, profile_surfaces, method_scores, components, profile_agreement = profile_metrics(
        studies, registry, environment, master
    )
    decomposition_sensitivity = decomposition_sample_size_sensitivity(
        components, profile_agreement
    )
    print("[canonical] constructing reference profiles", flush=True)
    references, reference_availability, prior_curve, prior_repeats = reference_profiles(
        aligned, studies, registry, environment, master
    )
    profile_scores = pd.concat([method_scores, references], ignore_index=True, sort=False)
    reference_comparison_by_study, reference_comparison_summary = (
        matched_reference_comparisons(profile_scores, profile_agreement, prior_repeats)
    )
    picrust2_scope_audit = picrust2_published_scope_audit(profile_scores)
    figure1 = figure1_comparisons(profile_scores)
    profile_cd_rank, profile_cd_test, profile_cd_nemenyi = (
        profile_method_critical_difference(profile_agreement, references)
    )

    print(f"[canonical] calculating {N_ACCEPTED_CONTRASTS} contrast effect surfaces", flush=True)
    effects, effect_surfaces, prevalence, definitions = contrast_effects(cache, master, accepted)
    print("[canonical] calculating supplementary CLR mean-difference effects", flush=True)
    clr_effect_table = contrast_clr_effects(cache, master, accepted, definitions)
    print("[canonical] calculating binned calibration and directional response", flush=True)
    assignments, bins, metrics, proportions, fits, direction = calibration_tables(effects)
    calibration_components = calibration_component_tables(
        bins, metrics, effects, clr_effect_table
    )
    rank_effect_errors, clr_effect_summary = effect_error_tables(
        effects, clr_effect_table
    )
    print(
        f"[canonical] calculating {N_EFFECT_PERMUTATIONS} design-preserving effect permutations per block",
        flush=True,
    )
    (
        effect_permutation_distribution,
        effect_permutation_summary,
        effect_permutation_audit,
        zero_effect_baseline,
        effect_magnitude_permutation,
        kegg_level1_permutation,
    ) = effect_baseline_tables(
        cache,
        master,
        accepted,
        definitions,
        effects,
        metrics,
        direction,
        rank_effect_errors,
    )
    print("[canonical] directly comparing profile agreement and effect recovery", flush=True)
    contrast_profiles = contrast_profile_agreement(cache, master, accepted, definitions)
    (
        decoupling_blocks,
        decoupling_associations,
        decoupling_supplement,
        effect_correlation_association,
        paired_decoupling_differences,
        residual_vs_ko_wise_differences,
    ) = metric_decoupling_tables(contrast_profiles, metrics, direction, effects)
    (
        extended_decoupling_blocks,
        extended_decoupling_associations,
        extended_paired_decoupling,
        extended_residual_vs_ko_wise,
    ) = extended_metric_decoupling_tables(
        contrast_profiles,
        metrics,
        direction,
        effects,
        calibration_components,
        rank_effect_errors,
        clr_effect_summary,
    )
    (
        small_group_audit,
        small_group_method_summary,
        small_group_decoupling_sensitivity,
    ) = small_group_sensitivity_tables(
        accepted,
        metrics,
        rank_effect_errors,
        direction,
        extended_decoupling_blocks,
        extended_paired_decoupling,
    )
    (
        context, habitat, relevant, magnitude_by_contrast, magnitude,
        prevalence_by_contrast, prevalence_summary, level1, level2,
    ) = context_tables(
        effects, metrics, direction, rank_effect_errors, prevalence, accepted, environment
    )
    (
        prediction_coverage,
        predicted_calibration_bins,
        predicted_calibration,
        predicted_direction,
        predicted_habitat,
        predicted_magnitude_by_contrast,
        predicted_magnitude,
    ) = predicted_ko_sensitivity_tables(effects, accepted, environment)
    nsti, nsti_associations = nsti_tables(metrics, direction)

    outputs = {
        "profile_surface_by_study.tsv": profile_surfaces,
        "profile_sample_scores.tsv.gz": profile_scores,
        "profile_component_variance.tsv": components,
        "profile_agreement_by_study.tsv": profile_agreement,
        "decomposition_sample_size_sensitivity.tsv": decomposition_sensitivity,
        "reference_availability.tsv": reference_availability,
        "fixed_prior_sensitivity.tsv.gz": prior_curve,
        "fixed_prior_100_repeat_summary.tsv.gz": prior_repeats,
        "reference_comparison_by_study.tsv": reference_comparison_by_study,
        "reference_comparison_summary.tsv": reference_comparison_summary,
        "picrust2_published_scope_audit.tsv": picrust2_scope_audit,
        "figure1_paired_wilcoxon_bh.tsv": figure1,
        "profile_method_cd_rank.tsv": profile_cd_rank,
        "profile_method_cd_test.tsv": profile_cd_test,
        "profile_method_cd_nemenyi.tsv": profile_cd_nemenyi,
        "accepted_contrast_surfaces.tsv": effect_surfaces,
        "ko_effects.tsv.gz": effects,
        "ko_clr_mean_difference_effects.tsv.gz": clr_effect_table,
        "wgs_prevalence.tsv.gz": prevalence,
        "effect_bin_assignments.tsv.gz": assignments,
        "effect_calibration_bins.tsv": bins,
        "effect_calibration_metrics.tsv": metrics,
        "effect_calibration_component_audit.tsv": calibration_components,
        "ko_effect_absolute_error.tsv": rank_effect_errors,
        "clr_effect_sensitivity_summary.tsv": clr_effect_summary,
        "effect_permutation_baseline_distribution.tsv.gz": effect_permutation_distribution,
        "effect_permutation_baseline_summary.tsv": effect_permutation_summary,
        "effect_permutation_design_audit.tsv": effect_permutation_audit,
        "zero_effect_baseline.tsv": zero_effect_baseline,
        "effect_magnitude_direction_permutation.tsv": effect_magnitude_permutation,
        "kegg_level1_direction_permutation.tsv": kegg_level1_permutation,
        "directional_response_points.tsv": proportions,
        "directional_response_fits.tsv": fits,
        "direction_agreement_by_contrast.tsv": direction,
        "prediction_ko_coverage_by_contrast.tsv": prediction_coverage,
        "effect_calibration_bins_predicted_kos.tsv": predicted_calibration_bins,
        "effect_calibration_predicted_kos.tsv": predicted_calibration,
        "direction_agreement_predicted_kos_by_contrast.tsv": predicted_direction,
        "metric_decoupling_blocks.tsv": decoupling_blocks,
        "metric_decoupling_associations.tsv": decoupling_associations,
        "metric_decoupling_supplement_associations.tsv": decoupling_supplement,
        "effect_correlation_profile_association.tsv": effect_correlation_association,
        "metric_decoupling_paired_differences.tsv": paired_decoupling_differences,
        "metric_decoupling_residual_vs_ko_wise.tsv": residual_vs_ko_wise_differences,
        "metric_decoupling_extended_blocks.tsv": extended_decoupling_blocks,
        "metric_decoupling_extended_associations.tsv": extended_decoupling_associations,
        "metric_decoupling_extended_paired_differences.tsv": extended_paired_decoupling,
        "metric_decoupling_extended_residual_vs_ko_wise.tsv": extended_residual_vs_ko_wise,
        "small_group_contrast_audit.tsv": small_group_audit,
        "small_group_method_summary.tsv": small_group_method_summary,
        "small_group_decoupling_sensitivity.tsv": small_group_decoupling_sensitivity,
        "contrast_context.tsv": context,
        "habitat_context.tsv": habitat,
        "directional_relevant_kos.tsv.gz": relevant,
        "effect_magnitude_by_contrast.tsv": magnitude_by_contrast,
        "effect_magnitude_context.tsv": magnitude,
        "predicted_ko_habitat_context.tsv": predicted_habitat,
        "predicted_ko_effect_magnitude_by_contrast.tsv": predicted_magnitude_by_contrast,
        "predicted_ko_effect_magnitude_context.tsv": predicted_magnitude,
        "prevalence_by_contrast.tsv": prevalence_by_contrast,
        "prevalence_context.tsv": prevalence_summary,
        "kegg_level1_by_contrast.tsv": level1,
        "kegg_level2_by_contrast.tsv": level2,
        "nsti_effect_recovery.tsv": nsti,
        "nsti_associations.tsv": nsti_associations,
    }
    for filename, frame in outputs.items():
        write_table(frame, filename)

    summary = {
        "status": "complete",
        "dataset_release": json.loads((dataset_root / "release.json").read_text()).get(
            "release_version", "unknown"
        ),
        "contract_sha256": sha256(CONTRACT),
        "n_profile_studies": 64,
        "n_profile_samples": 2288,
        "profile_master_kos": len(master),
        "n_accepted_contrasts": N_ACCEPTED_CONTRASTS,
        "small_group_sensitivity": (
            "primary analysis retains all 14 contrasts; supplementary sensitivity "
            "omits Blueberry and Brooks forward because one group has fewer than 10 units"
        ),
        "direction_reporting_minimum_wgs_significant_kos": DIRECTION_REPORTING_MIN_KOS,
        "methods": METHODS,
        "profile_surface": PROFILE_SURFACE_NAME,
        "effect_surface": EFFECT_SURFACE_NAME,
        "direction_surface": DIRECTION_SURFACE_NAME,
        "figure1_multiple_testing": "BH across all displayed paired-Wilcoxon comparisons",
        "profile_method_cd_blocks": 64,
        "fixed_three_sample_prior_repeats": N_FIXED_PRIOR_REPEATS,
        "constant_reference_comparison": (
            "each reference compared with PICRUSt2 on the identical eligible studies"
        ),
        "picrust2_published_scope_audit": (
            "released seven-study Figure 2 scope versus expanded 64-study scope; "
            "pooled-sample and equal-study summaries reported separately"
        ),
        "calibration_metric": "KO-count-weighted fit across ten prediction-quantile bin means",
        "calibration_slope_component_identity": (
            "weighted Pearson r across bin means multiplied by "
            "SD(WGS bin means)/SD(predicted bin means)"
        ),
        "ko_level_error_metric": (
            "mean absolute rank-biserial-effect error with zero-effect MAE and skill"
        ),
        "clr_effect_sensitivity": (
            "group-A minus group-B mean CLR abundance after re-closing on the "
            "canonical effect surface; pseudocount 1e-6"
        ),
        "effect_permutation_baseline": (
            f"{N_EFFECT_PERMUTATIONS} deterministic prediction-label permutations per "
            "contrast-method block; fixed group sizes or within-pair swaps"
        ),
        "directional_response_binning": "ten fixed-width intervals over [-1, 1]",
        "direct_decoupling_blocks": N_EFFECT_BLOCKS,
        "direct_decoupling_source_studies": N_EFFECT_SOURCE_STUDIES,
        "exploratory_effect_correlation": (
            "Spearman across KO-level predicted and WGS rank-biserial effects "
            "on the complete WGS-defined contrast surface, compared separately "
            "with ordinary and residualized profile agreement"
        ),
        "paired_decoupling_test": (
            "direct paired source-study bootstrap of residualized-minus-ordinary "
            "method-adjusted rank association across five effect-recovery outcomes"
        ),
        "ko_wise_competitor_test": (
            "direct paired source-study bootstrap of residualized-minus-KO-wise "
            "method-adjusted rank association across five effect-recovery outcomes"
        ),
        "unbinned_slope_used": False,
        "nsti_scope": (
            "descriptive PICRUSt2-specific; n=13 of 14 contrasts because a "
            "weighted-NSTI file was unavailable for Sun Human TY"
        ),
        "predicted_ko_sensitivity": (
            "calibration on WGS-surface KOs predicted by each method; direction "
            "on WGS BH-significant KOs predicted by each method"
        ),
    }
    (RESULTS / "RUN_COMPLETE.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_manifest()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
