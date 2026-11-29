"""Small reusable helpers for the manuscript reproduction analysis."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from .matchado import benjamini_hochberg


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def scalar_spearman(x, y) -> float:
    """Return a scalar Spearman coefficient or NaN for a constant vector."""

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if len(x) < 3 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return np.nan
    return float(spearmanr(x, y).statistic)


def load_profile_ko_universe(path: str | Path) -> list[str]:
    """Load the fixed Douglas et al. six-method common possible-output surface."""

    values = pd.read_csv(path, sep="\t", header=None).iloc[:, 0].astype(str).str.strip()
    universe = sorted(set(values[values.str.fullmatch(r"K\d{5}")]))
    if len(universe) != 6_220:
        raise ValueError(f"expected 6,220 KOs, found {len(universe)}")
    return universe


def load_kegg_categories(path: str | Path) -> pd.DataFrame:
    """Load the KEGG hierarchy table used for context stratification."""

    table = pd.read_csv(path, sep="\t", dtype=str)
    required = {"level1", "level2", "pathway", "KO"}
    if not required <= set(table):
        raise ValueError(f"KEGG category table is missing {sorted(required - set(table))}")
    table = table.loc[:, ["level1", "level2", "pathway", "KO"]].copy()
    table["KO"] = table["KO"].astype(str).str.strip()
    return table.loc[table.KO.str.fullmatch(r"K\d{5}")].drop_duplicates(
        ["level1", "level2", "KO"]
    )


def contrast_definitions(
    contrast_path: str | Path,
    membership_path: str | Path,
) -> list[dict]:
    """Construct analysis-ready group labels and matched-pair definitions."""

    contrasts = pd.read_csv(contrast_path, sep="\t", dtype=str).sort_values(
        "reporting_order", key=lambda x: x.astype(int)
    )
    membership = pd.read_csv(membership_path, sep="\t", dtype=str)
    definitions: list[dict] = []
    for row in contrasts.itertuples(index=False):
        selected = membership.loc[membership.contrast_id.eq(row.contrast_id)].copy()
        if selected.empty:
            raise ValueError(f"{row.contrast_id}: no sample membership rows")
        base = {
            "contrast_id": row.contrast_id,
            "dataset": row.dataset,
            "stratum_id": row.technical_stratum_id,
            "design": row.design,
            "group_a": row.group_a,
            "group_b": row.group_b,
            "provenance": row.publication_reporting_group,
        }
        if row.design == "unpaired":
            labels = selected.set_index("sample_id")["group"].astype(str)
            if labels.index.duplicated().any():
                raise ValueError(f"{row.contrast_id}: duplicate unpaired sample")
            base["labels"] = labels
        elif row.design == "paired":
            if selected.pair_id.isna().any():
                raise ValueError(f"{row.contrast_id}: paired membership lacks pair_id")
            pairs = []
            for pair_id, block in selected.groupby("pair_id", sort=True):
                sample_a = block.loc[block.group.eq(row.group_a), "sample_id"].tolist()
                sample_b = block.loc[block.group.eq(row.group_b), "sample_id"].tolist()
                if not sample_a or not sample_b:
                    raise ValueError(f"{row.contrast_id}/{pair_id}: incomplete pair")
                pairs.append({"pair_id": str(pair_id), "sample_a": sample_a, "sample_b": sample_b})
            base["pairs"] = pd.DataFrame(pairs)
        else:
            raise ValueError(f"{row.contrast_id}: unsupported design {row.design!r}")
        definitions.append(base)
    return definitions


def pair_sides(frame: pd.DataFrame, pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average replicate samples within each side of every matched pair."""

    a = pd.DataFrame(
        [frame.loc[row.sample_a].mean(axis=0) for row in pairs.itertuples()],
        index=pairs.pair_id,
    )
    b = pd.DataFrame(
        [frame.loc[row.sample_b].mean(axis=0) for row in pairs.itertuples()],
        index=pairs.pair_id,
    )
    return a, b


def paired_ko_test(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Two-sided paired Wilcoxon test for each aligned KO."""

    if list(a.columns) != list(b.columns) or list(a.index) != list(b.index):
        raise ValueError("paired matrices are not aligned")
    difference = a.to_numpy(float) - b.to_numpy(float)
    all_zero = np.all(difference == 0, axis=0)
    pvalue = np.ones(difference.shape[1], dtype=float)
    statistic = np.zeros(difference.shape[1], dtype=float)
    if (~all_zero).any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = wilcoxon(
                difference[:, ~all_zero],
                axis=0,
                zero_method="wilcox",
                correction=False,
                alternative="two-sided",
                method="auto",
            )
        statistic[~all_zero] = np.asarray(result.statistic, dtype=float)
        pvalue[~all_zero] = np.nan_to_num(np.asarray(result.pvalue, dtype=float), nan=1.0)
    return pd.DataFrame(
        {
            "KO": a.columns,
            "wilcoxon_statistic": statistic,
            "pvalue": pvalue,
            "bh_qvalue": benjamini_hochberg(pvalue),
        }
    )


def summarize_effect_calibration(calibration: pd.DataFrame) -> pd.DataFrame:
    """Fit KO-count-weighted WGS-on-prediction lines over decile means."""

    rows = []
    keys = ["contrast_id", "dataset", "prediction_method"]
    for group, block in calibration.groupby(keys, sort=False):
        block = block.sort_values("bin")
        x = block.mean_prediction_effect.to_numpy(float)
        y = block.mean_wgs_effect.to_numpy(float)
        weights = block.n_kos.to_numpy(float)
        design = np.column_stack([np.ones(len(x)), x])
        information = design.T @ (weights[:, None] * design)
        covariance_base = np.linalg.pinv(information)
        intercept, slope = covariance_base @ design.T @ (weights * y)
        residual = y - (intercept + slope * x)
        degrees_of_freedom = max(len(x) - 2, 1)
        residual_variance = float(np.sum(weights * residual**2) / degrees_of_freedom)
        coefficient_covariance = residual_variance * covariance_base
        rows.append(
            {
                **dict(zip(keys, group)),
                "n_bins": int(len(block)),
                "n_kos": int(weights.sum()),
                "calibration_intercept": float(intercept),
                "calibration_intercept_se": float(np.sqrt(max(coefficient_covariance[0, 0], 0.0))),
                "calibration_slope": float(slope),
                "calibration_slope_se": float(np.sqrt(max(coefficient_covariance[1, 1], 0.0))),
                "effect_ece": float(np.average(np.abs(y - x), weights=weights)),
                "fit_definition": (
                    "KO-count-weighted least squares over ten decile means: "
                    "mean_WGS_effect = intercept + slope * mean_predicted_effect"
                ),
                "effect_ece_definition": (
                    "sum_d n_d/N * abs(mean_WGS_effect_d - mean_predicted_effect_d)"
                ),
            }
        )
    return pd.DataFrame(rows)


def classification_proportion_points(assignments: pd.DataFrame) -> pd.DataFrame:
    """Summarize WGS directional classes in fixed predicted-effect intervals."""

    work = assignments.copy()
    work["effect_interval"] = pd.cut(
        work.prediction_effect,
        bins=np.linspace(-1.0, 1.0, 11),
        labels=False,
        include_lowest=True,
        right=True,
    )
    if work.effect_interval.isna().any():
        raise ValueError("prediction effect outside [-1, 1]")
    work["effect_interval"] = work.effect_interval.astype(int) + 1
    rows = []
    keys = ["contrast_id", "dataset", "prediction_method", "effect_interval"]
    for group, block in work.groupby(keys, sort=False):
        rows.append(
            {
                **dict(zip(keys, group)),
                "n_kos": int(len(block)),
                "mean_prediction_effect": float(block.prediction_effect.mean()),
                "wgs_sig_positive_share": float(block.wgs_class.eq("sig_positive").mean()),
                "wgs_sig_negative_share": float(block.wgs_class.eq("sig_negative").mean()),
                "prediction_bin_rule": "ten fixed-width intervals over [-1, 1]",
                "wgs_class_rule": "BH q <= 0.05 and WGS effect sign",
            }
        )
    return pd.DataFrame(rows)


def classification_piecewise_fits(proportions: pd.DataFrame) -> pd.DataFrame:
    """Fit separate KO-weighted lines on either side of zero."""

    rows = []
    keys = ["contrast_id", "dataset", "prediction_method"]
    for group, block in proportions.groupby(keys, sort=False):
        x_all = block.mean_prediction_effect.to_numpy(float)
        weights_all = block.n_kos.to_numpy(float)
        for class_name, y_all in (
            ("sig_positive", block.wgs_sig_positive_share.to_numpy(float)),
            ("sig_negative", -block.wgs_sig_negative_share.to_numpy(float)),
        ):
            for side, mask in (("x_lt_0", x_all < 0), ("x_ge_0", x_all >= 0)):
                x, y, weights = x_all[mask], y_all[mask], weights_all[mask]
                estimable = len(x) >= 2 and np.ptp(x) > 1e-12
                if estimable:
                    design = np.column_stack([np.ones(len(x)), x])
                    intercept, slope = (
                        np.linalg.pinv(design.T @ (weights[:, None] * design))
                        @ design.T
                        @ (weights * y)
                    )
                else:
                    intercept, slope = np.nan, np.nan
                ideal_slope = float(
                    (class_name == "sig_positive" and side == "x_ge_0")
                    or (class_name == "sig_negative" and side == "x_lt_0")
                )
                rows.append(
                    {
                        **dict(zip(keys, group)),
                        "class_name": class_name,
                        "side": side,
                        "n_intervals": int(len(x)),
                        "n_kos": int(weights.sum()),
                        "x_min": float(x.min()) if len(x) else np.nan,
                        "x_max": float(x.max()) if len(x) else np.nan,
                        "intercept": float(intercept),
                        "slope": float(slope),
                        "ideal_intercept": 0.0,
                        "ideal_slope": ideal_slope,
                        "status": "defined" if estimable else "insufficient_intervals",
                        "fit_definition": (
                            "KO-count-weighted least squares fitted separately for x<0 and x>=0"
                        ),
                    }
                )
    return pd.DataFrame(rows)
