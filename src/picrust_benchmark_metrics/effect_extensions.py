"""Reusable supplemental effect-metric diagnostics for the canonical benchmark.

The rank-biserial effect remains the primary biological-effect estimand.  This
module keeps four supplemental questions separate:

* does the conclusion persist for group-mean CLR differences?;
* which association and dispersion terms produce the binned calibration slope?;
* how large is the error for individual KOs, rather than for bin means?; and
* what values arise after a design-preserving permutation of prediction labels?

All functions are deterministic for an explicit seed and contain no plotting
or manuscript-writing side effects.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr


@dataclass(frozen=True)
class WeightedCalibration:
    intercept: float
    slope: float
    pearson_r: float
    predicted_sd: float
    observed_sd: float
    observed_to_predicted_sd_ratio: float
    identity_error: float


def weighted_calibration_components(
    predicted: np.ndarray,
    observed: np.ndarray,
    weights: np.ndarray,
) -> WeightedCalibration:
    """Return the exact components of a weighted observed-on-predicted fit.

    Population weighted moments are used throughout.  Consequently, whenever
    both variances are positive, ``slope == pearson_r * observed_sd / predicted_sd``.
    ``identity_error`` is the weighted absolute gap between observed and
    predicted values; for decile means this is the historical binned effect-ECE.
    """
    x = np.asarray(predicted, dtype=float)
    y = np.asarray(observed, dtype=float)
    w = np.asarray(weights, dtype=float)
    if x.shape != y.shape or x.shape != w.shape or x.ndim != 1:
        raise ValueError("predicted, observed and weights must be equal-length vectors")
    if not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("predicted and observed values must be finite and non-empty")
    if not np.isfinite(w).all() or (w < 0).any() or float(w.sum()) <= 0:
        raise ValueError("weights must be finite, non-negative and have positive sum")

    mean_x = float(np.average(x, weights=w))
    mean_y = float(np.average(y, weights=w))
    centred_x = x - mean_x
    centred_y = y - mean_y
    variance_x = float(np.average(np.square(centred_x), weights=w))
    variance_y = float(np.average(np.square(centred_y), weights=w))
    covariance = float(np.average(centred_x * centred_y, weights=w))
    predicted_sd = float(np.sqrt(max(variance_x, 0.0)))
    observed_sd = float(np.sqrt(max(variance_y, 0.0)))

    if variance_x <= 0:
        slope = pearson = ratio = np.nan
        intercept = mean_y
    else:
        slope = covariance / variance_x
        intercept = mean_y - slope * mean_x
        ratio = observed_sd / predicted_sd
        pearson = (
            covariance / (predicted_sd * observed_sd)
            if variance_y > 0
            else np.nan
        )
    return WeightedCalibration(
        intercept=float(intercept),
        slope=float(slope),
        pearson_r=float(pearson),
        predicted_sd=predicted_sd,
        observed_sd=observed_sd,
        observed_to_predicted_sd_ratio=float(ratio),
        identity_error=float(np.average(np.abs(y - x), weights=w)),
    )


def ko_level_error(observed: np.ndarray, predicted: np.ndarray) -> dict[str, float | str]:
    """KO-level MAE, the zero-effect MAE, and skill relative to that baseline."""
    y = np.asarray(observed, dtype=float)
    x = np.asarray(predicted, dtype=float)
    if y.shape != x.shape or y.ndim != 1 or not len(y):
        raise ValueError("observed and predicted must be equal-length non-empty vectors")
    if not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError("effect vectors must be finite")
    mae = float(np.mean(np.abs(y - x)))
    zero_mae = float(np.mean(np.abs(y)))
    if zero_mae == 0:
        skill = np.nan
        status = "undefined_zero_baseline_mae_is_zero"
    else:
        skill = float(1.0 - mae / zero_mae)
        status = "defined"
    return {
        "ko_effect_mae": mae,
        "zero_effect_mae": zero_mae,
        "ko_effect_mae_skill": skill,
        "mae_skill_status": status,
    }


def unpaired_permutation_effects(
    matrix: pd.DataFrame,
    labels: pd.Series,
    group_a: str,
    group_b: str,
    *,
    n_permutations: int,
    seed: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Rank-biserial effects after fixed-size label permutations.

    Rows are samples and columns are KOs.  Every permutation contains exactly
    the observed number of group-A and group-B samples.
    """
    if n_permutations < 1:
        raise ValueError("n_permutations must be positive")
    labels = labels.reindex(matrix.index).astype(str)
    if labels.isna().any() or not labels.isin([group_a, group_b]).all():
        raise ValueError("labels do not align to the two selected groups")
    n_a = int(labels.eq(group_a).sum())
    n_b = int(labels.eq(group_b).sum())
    if n_a == 0 or n_b == 0:
        raise ValueError("both groups must contain samples")

    values = matrix.to_numpy(float)
    ranks = np.apply_along_axis(rankdata, 0, values, method="average")
    rng = np.random.default_rng(seed)
    indicators = np.zeros((n_permutations, len(matrix)), dtype=np.int8)
    for index in range(n_permutations):
        indicators[index, rng.permutation(len(matrix))[:n_a]] = 1
    rank_sum_a = indicators @ ranks
    u_a = rank_sum_a - n_a * (n_a + 1) / 2.0
    effects = 2.0 * u_a / (n_a * n_b) - 1.0
    audit = pd.DataFrame({
        "permutation": np.arange(n_permutations, dtype=int),
        "n_group_a": indicators.sum(axis=1).astype(int),
        "n_group_b": (len(matrix) - indicators.sum(axis=1)).astype(int),
    })
    return effects, audit


def paired_permutation_effects(
    paired_differences: pd.DataFrame,
    *,
    n_permutations: int,
    seed: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Matched-pairs rank-biserial effects after within-pair side swaps."""
    if n_permutations < 1:
        raise ValueError("n_permutations must be positive")
    values = paired_differences.to_numpy(float)
    absolute = np.abs(values)
    signed_ranks = np.zeros_like(values, dtype=float)
    denominators = np.zeros(values.shape[1], dtype=float)
    for column in range(values.shape[1]):
        nonzero = absolute[:, column] > 0
        if nonzero.any():
            ranks = rankdata(absolute[nonzero, column], method="average")
            signed_ranks[nonzero, column] = np.sign(values[nonzero, column]) * ranks
            denominators[column] = ranks.sum()

    rng = np.random.default_rng(seed)
    swaps = rng.integers(0, 2, size=(n_permutations, len(paired_differences)), dtype=np.int8)
    multipliers = 1.0 - 2.0 * swaps
    numerators = multipliers @ signed_ranks
    effects = np.zeros_like(numerators, dtype=float)
    defined = denominators > 0
    effects[:, defined] = numerators[:, defined] / denominators[defined]
    audit = pd.DataFrame({
        "permutation": np.arange(n_permutations, dtype=int),
        "n_pairs": len(paired_differences),
        "n_swapped_pairs": swaps.sum(axis=1).astype(int),
    })
    return effects, audit


def equal_count_calibration(
    ko_ids: np.ndarray,
    predicted: np.ndarray,
    observed: np.ndarray,
    *,
    n_bins: int = 10,
) -> WeightedCalibration:
    """Apply deterministic lexical tie-breaking and fit over equal-count bins."""
    ids = np.asarray(ko_ids).astype(str)
    x = np.asarray(predicted, dtype=float)
    y = np.asarray(observed, dtype=float)
    if len(ids) != len(x) or len(x) != len(y) or len(set(ids)) != len(ids):
        raise ValueError("KO identifiers and effect vectors are inconsistent")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("effect vectors must be finite")
    actual_bins = min(n_bins, len(ids))
    order = np.lexsort((ids, x + 0.0))
    rank0 = np.empty(len(ids), dtype=int)
    rank0[order] = np.arange(len(ids))
    bin_id = (actual_bins * rank0) // len(ids)
    mean_x, mean_y, weights = [], [], []
    for value in range(actual_bins):
        mask = bin_id == value
        mean_x.append(float(x[mask].mean()))
        mean_y.append(float(y[mask].mean()))
        weights.append(int(mask.sum()))
    return weighted_calibration_components(
        np.asarray(mean_x), np.asarray(mean_y), np.asarray(weights)
    )


def permutation_metric_row(
    ko_ids: np.ndarray,
    observed: np.ndarray,
    predicted: np.ndarray,
    direction_relevant: np.ndarray,
) -> dict[str, float | str]:
    """Calculate the defined effect outcomes for one permuted prediction vector."""
    y = np.asarray(observed, dtype=float)
    x = np.asarray(predicted, dtype=float)
    relevant = np.asarray(direction_relevant, dtype=bool)
    calibration = equal_count_calibration(ko_ids, x, y)
    correlation = spearmanr(y, x).statistic
    direction = (
        float(np.mean(np.sign(y[relevant]) == np.sign(x[relevant])))
        if relevant.any()
        else np.nan
    )
    return {
        "rank_effect_spearman": float(correlation),
        "calibration_slope": calibration.slope,
        "calibration_intercept": calibration.intercept,
        "binned_conditional_mean_absolute_gap": calibration.identity_error,
        "direction_agreement": direction,
        **ko_level_error(y, x),
    }
