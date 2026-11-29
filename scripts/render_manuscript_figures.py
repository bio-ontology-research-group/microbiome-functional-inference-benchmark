#!/usr/bin/env python3
"""Render manuscript figures and LaTeX tables from canonical result tables."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

REPOSITORY = Path(__file__).resolve().parents[1]
MANUSCRIPT = REPOSITORY / "manuscript"
RESULTS = MANUSCRIPT / "results"
CONTRAST_MANIFEST = MANUSCRIPT / "manifests" / "biological_contrasts.tsv"
FIGURES = MANUSCRIPT / "figures"
TABLES = MANUSCRIPT / "tables"
PREVIEW_FIGURES = MANUSCRIPT / "figures" / "exploratory"

METHODS = ["PICRUSt2", "Tax4Fun2", "PanFP", "MetGEMs"]
METHOD_COLORS = {
    "PICRUSt2": "#0072B2",
    "Tax4Fun2": "#E69F00",
    "PanFP": "#CC79A7",
    "MetGEMs": "#009E73",
}
CATEGORY_ORDER = ["Environment reference", "Tax4Fun2", "PanFP", "MetGEMs", "PICRUSt2"]
CATEGORY_LABELS = {
    "Environment reference": "Enviro",
    "PICRUSt2": "PICRUSt2",
    "Tax4Fun2": "Tax4Fun2",
    "PanFP": "PanFP",
    "MetGEMs": "MetGEMs",
}
CATEGORY_COLORS = {"Environment reference": "#8C8C8C", **METHOD_COLORS}
PRIOR_COLOR = "#6A51A3"
POSITIVE = "#C51B2E"
NEGATIVE = "#2166AC"
ENGINEERED = "Engineered systems (activated sludge and bioreactor)"
SHOW_INLINE = False
AXIS_LINE_COLOR = "#B7BEC5"
AXIS_LINE_WIDTH = .55


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def read(name: str) -> pd.DataFrame:
    path = RESULTS / name
    require(path.exists(), f"missing canonical table: {path}")
    return pd.read_csv(path, sep="\t")


def soften_axis_lines(fig) -> None:
    """Use one quiet axis treatment across every manuscript figure."""
    for ax in fig.axes:
        for spine in ax.spines.values():
            if spine.get_visible():
                spine.set_color(AXIS_LINE_COLOR)
                spine.set_linewidth(AXIS_LINE_WIDTH)
        ax.tick_params(
            axis="both", which="both",
            color=AXIS_LINE_COLOR,
            labelcolor="#222222",
            width=AXIS_LINE_WIDTH,
        )


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    soften_axis_lines(fig)
    fig.savefig(
        FIGURES / name, bbox_inches="tight", pad_inches=.025,
        facecolor="white",
    )
    if SHOW_INLINE:
        from IPython.display import display
        display(fig)
    plt.close(fig)


def save_preview(fig, name: str) -> None:
    """Save an exploratory figure outside the manuscript figure directory."""
    PREVIEW_FIGURES.mkdir(parents=True, exist_ok=True)
    soften_axis_lines(fig)
    fig.savefig(PREVIEW_FIGURES / name, bbox_inches="tight", facecolor="white")
    if SHOW_INLINE:
        from IPython.display import display
        display(fig)
    plt.close(fig)


def short_contrast(contrast_id: str) -> str:
    names = {
        "benchmark_blueberry": "Blueberry",
        "benchmark_cameroon": "Cameroon",
        "benchmark_hmp": "HMP",
        "benchmark_indian": "Indian",
        "benchmark_primate": "Primate",
        "benchmark_matchado": "Matchado CRC",
        "benchmark_brooks_forward": "Brooks forward",
        "benchmark_sun_human_kw": "Sun Human KW",
        "benchmark_activated_sludge": "Activated sludge",
        "benchmark_han_river": "Han upstream",
        "sun_soil_lwm_agricultural_vs_amazon_dark_earth": "Sun soil LWM",
        "han_river_summer_vs_winter_site_paired": "Han summer/winter",
        "empty_quarter_surface_vs_deep_site_paired": "Empty Quarter",
    }
    return names.get(contrast_id, contrast_id.replace("_", " "))


def plot_figure1(scores: pd.DataFrame, comparisons: pd.DataFrame) -> None:
    # Symbols come from the canonical manuscript comparison table, with BH
    # adjustment across the displayed comparison family.
    methods = scores.loc[scores.source_type.eq("functional_inference_method")]
    meta = (
        methods.loc[methods.category.eq("PICRUSt2")]
        .groupby("environment", as_index=False)
        .agg(n_studies=("study_id", "nunique"), n_samples=("sample_id", "nunique"))
    )
    meta = meta.loc[~meta.environment.eq(ENGINEERED)].sort_values("environment")
    environments = meta.environment.tolist()
    lookup = meta.set_index("environment")
    sig = comparisons.set_index(["environment", "category"]).significance_symbol.to_dict()
    rng = np.random.default_rng(20261026)

    # First construct the original slide-oriented axes and artists.
    fig, axes = plt.subplots(2, 8, figsize=(36, 10), sharey=True, squeeze=False)
    for ax, environment in zip(axes.flat, environments):
        block = scores.loc[scores.environment.eq(environment)].copy()
        for xpos, category in enumerate(CATEGORY_ORDER):
            values = block.loc[block.category.eq(category), "spearman_r"].dropna().to_numpy(float)
            if not len(values):
                continue
            q1, median, q3 = np.quantile(values, [.25, .5, .75])
            lo, hi = values.min(), values.max()
            color = CATEGORY_COLORS[category]
            ax.plot([xpos, xpos], [lo, hi], color=color, lw=.8, alpha=.8)
            ax.add_patch(plt.Rectangle(
                (xpos - .27, q1), .54, q3 - q1,
                facecolor=color, edgecolor="#333333", lw=.55, alpha=.82,
            ))
            ax.plot([xpos - .27, xpos + .27], [median, median], color="white", lw=1.3)
            jitter = rng.uniform(-.19, .19, len(values))
            point_alpha = float(np.clip(.45 / np.log10(len(values) + 10), .10, .36))
            point_size = float(np.clip(18.0 / np.log2(len(values) + 2), 2.0, 5.5))
            ax.scatter(xpos + jitter, values, s=point_size, c="#111111",
                       alpha=point_alpha, linewidth=0, zorder=3)

        prior = block.loc[
            block.category.eq("Fixed three-sample study prior"), "spearman_r"
        ].dropna().to_numpy(float)
        if len(prior):
            ax.hlines(
                float(np.median(prior)), -.38, len(CATEGORY_ORDER) - .62,
                color=PRIOR_COLOR, lw=1.35, alpha=.48,
                linestyles=(0, (5, 3)), zorder=2,
            )

        item = lookup.loc[environment]
        ax.set_title(
            f"{environment}\n{int(item.n_studies)} studies; {int(item.n_samples)} samples",
            fontsize=8.2,
            bbox={"facecolor": "#ECECEC", "edgecolor": "none", "pad": 2.5},
        )
        ax.set_xticks(
            range(len(CATEGORY_ORDER)),
            [CATEGORY_LABELS[item] for item in CATEGORY_ORDER],
            rotation=52, ha="right", fontsize=7,
        )
        ax.set_ylim(-.12, 1.78)
        ax.set_yticks(np.arange(0, 1.01, .2))
        ax.axhline(0, color="#7B8794", ls=(0, (3, 2)), lw=.7)
        ax.grid(axis="y", color="#E4E7EA", lw=.55)
        ax.spines[["top", "right"]].set_visible(False)

    for ax in axes[:, 0]:
        ax.set_ylabel("Spearman rho")
    handles = [
        Line2D([0], [0], marker="s", color="none",
               markerfacecolor=CATEGORY_COLORS[item], markeredgecolor="none",
               markersize=8, label=CATEGORY_LABELS[item])
        for item in CATEGORY_ORDER
    ]
    handles.append(Line2D(
        [0], [0], color=PRIOR_COLOR, lw=1.35, alpha=.48,
        linestyle=(0, (5, 3)), label="Fixed 3-sample study prior (median)",
    ))
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False,
               bbox_to_anchor=(.5, .935))

    # Apply the exact paper export used previously: one marker per compared
    # method, short count labels, and a manual 4 x 4 reflow of the same axes.
    for panel_index, (axis, environment) in enumerate(zip(fig.axes, environments)):
        for xpos, category in enumerate(CATEGORY_ORDER):
            if category == "PICRUSt2":
                continue
            symbol = sig.get((environment, category), "ns")
            if symbol != "ns":
                axis.text(
                    xpos, 1.045, symbol,
                    ha="center", va="bottom", fontsize=11.5,
                    weight="bold", color="#111111", clip_on=False,
                )
        counts = lookup.loc[environment]
        if panel_index == 0:
            title = (
                f"{environment} "
                f"({int(counts.n_studies)} studies / {int(counts.n_samples)} samples)"
            )
        else:
            title = f"{environment} ({int(counts.n_studies)} / {int(counts.n_samples)})"
        axis.set_title(
            title, fontsize=8.2,
            bbox={"facecolor": "#ECECEC", "edgecolor": "none", "pad": 2.5},
        )
        axis.set_ylim(-.12, 1.18)

    fig.set_size_inches(16, 14, forward=True)
    paper_axes = list(fig.axes)
    left, right, bottom, top = .055, .995, .055, .925
    hgap, vgap = .020, .055
    panel_width = (right - left - 3 * hgap) / 4
    panel_height = (top - bottom - 3 * vgap) / 4
    for index, axis in enumerate(paper_axes):
        row, column = divmod(index, 4)
        x0 = left + column * (panel_width + hgap)
        y0 = bottom + (3 - row) * (panel_height + vgap)
        axis.set_position([x0, y0, panel_width, panel_height])
        if column != 0:
            axis.set_ylabel("")
    if fig.legends:
        fig.legends[0].set_bbox_to_anchor((.5, .985), transform=fig.transFigure)
    save(fig, "supp_figure_02_environment_profile_agreement.pdf")


def _maximal_rank_groups(ranks: pd.DataFrame, critical_difference: float) -> list[tuple[float, float]]:
    values = ranks.sort_values("mean_rank").mean_rank.to_numpy(float)
    candidates = []
    for left in range(len(values)):
        for right in range(left + 1, len(values)):
            if values[right] - values[left] <= critical_difference + 1e-12:
                candidates.append((left, right))
    maximal = []
    for left, right in candidates:
        if not any(
            other_left <= left and other_right >= right
            and (other_left, other_right) != (left, right)
            for other_left, other_right in candidates
        ):
            maximal.append((values[left], values[right]))
    return maximal


def plot_profile_method_cd(ranks: pd.DataFrame, test: pd.DataFrame) -> None:
    """Render the four methods and global-null study-level CD diagram."""
    ranks = ranks.sort_values("mean_rank").reset_index(drop=True)
    row = test.iloc[0]
    n_methods = len(ranks)
    fig, ax = plt.subplots(figsize=(3.45, 1.92))
    ax.set_xlim(.72, n_methods + .28)
    ax.set_ylim(0, 1)
    ax.axis("off")
    axis_y = .69
    ax.plot([1, n_methods], [axis_y, axis_y], color=AXIS_LINE_COLOR, lw=.75)
    for value in np.arange(1, n_methods + .01, .5):
        height = .035 if float(value).is_integer() else .020
        ax.plot([value, value], [axis_y - height, axis_y + height],
                color=AXIS_LINE_COLOR, lw=.55)
        if float(value).is_integer():
            ax.text(value, axis_y + .060, f"{int(value)}", ha="center", va="bottom", fontsize=6.4)

    by_method = ranks.set_index("prediction_method")
    layout = [
        ("PICRUSt2", "left", .45),
        ("PanFP", "left", .28),
        ("Global", "left", .11),
        ("Tax4Fun2", "right", .36),
        ("MetGEMs", "right", .16),
    ]
    for method, side, y in layout:
        rank = float(by_method.loc[method, "mean_rank"])
        edge = .78 if side == "left" else n_methods + .22
        color = METHOD_COLORS.get(method, "#7A7A7A")
        ax.plot([rank, rank], [axis_y, y], color=color, lw=1.25)
        ax.plot([min(rank, edge), max(rank, edge)], [y, y], color=color, lw=1.25)
        x_text = edge - .025 if side == "left" else edge + .025
        ax.text(
            x_text, y, f"{method}  {rank:.2f}",
            ha="right" if side == "left" else "left",
            va="center", fontsize=6.25, color=color, weight="bold",
        )

    for level, (low, high) in enumerate(
        _maximal_rank_groups(ranks, float(row.critical_difference))
    ):
        ax.plot([low, high], [.585 - level * .040] * 2, color="#111820", lw=2.7,
                solid_capstyle="butt")

    ax.text(
        .5, .94,
        f"Friedman $\\chi^2$({int(row.friedman_df)}) = {row.friedman_chi_square:.3f}, "
        f"$p$ = {row.friedman_p_value:.3g}; {int(row.n_study_blocks)} study blocks",
        transform=ax.transAxes, ha="center", va="center", fontsize=5.35, color="#4D5965",
    )
    fig.tight_layout()
    save(fig, "figure_01_profile_method_cd.pdf")


def plot_figure2(components: pd.DataFrame, agreement: pd.DataFrame) -> None:
    shared_color = "#3B6383"
    residual_color = "#E37759"
    ordinary_color = "#444444"
    component_order = ["shared_KO", "sample_by_KO_residual"]
    profiles = ["WGS", *METHODS]
    comp = (
        components.loc[components.component.isin(component_order)]
        .groupby(["profile", "component"]).fraction_sum_squares.median().unstack()
        .reindex(profiles)
    )
    medians = agreement.groupby("prediction_method").agg(
        shared=("shared_profile_spearman", "median"),
        ordinary=("ordinary_sample_spearman_median", "median"),
        residual=("residualized_sample_spearman_median", "median"),
    ).reindex(METHODS)
    # Integrate both summaries in one row-aligned display.  The pale bars show
    # the CLR variance fractions; the overlaid symbols show the three profile-
    # agreement correlations.  Method identity is carried by colour, while
    # marker shape/fill identifies the agreement calculation.
    fig, ax = plt.subplots(figsize=(3.45, 2.16))
    y = np.arange(len(profiles))
    profile_colors = {"WGS": "#5F6870", **METHOD_COLORS}
    for index, profile in enumerate(profiles):
        shared = float(comp.loc[profile, "shared_KO"])
        residual = float(comp.loc[profile, "sample_by_KO_residual"])
        color = profile_colors[profile]
        ax.barh(
            index, shared, height=.58, color=color, alpha=.20,
            edgecolor="none", zorder=0,
        )
        ax.barh(
            index, residual, height=.58, left=shared,
            color="#E9ECEF", edgecolor="none", zorder=0,
        )
        ax.plot(
            [shared, shared], [index - .29, index + .29],
            color=color, alpha=.72, lw=.65, zorder=1,
        )
        ax.text(
            shared / 2, index, f"{100*shared:.0f}%", color=color,
            ha="center", va="center", fontsize=6.15, weight="bold", zorder=2,
        )
        if residual >= .075:
            ax.text(
                shared + residual / 2, index, f"{100*residual:.0f}%",
                color="#626A70", ha="center", va="center", fontsize=5.55,
                weight="bold", zorder=2,
            )
        else:
            ax.text(
                1.012, index, f"{100*residual:.0f}%", color="#626A70",
                ha="left", va="center", fontsize=5.45, weight="bold", zorder=2,
            )

    method_positions = {method: profiles.index(method) for method in METHODS}
    for method in METHODS:
        index = method_positions[method]
        row = medians.loc[method]
        color = METHOD_COLORS[method]
        ax.scatter(
            row.shared, index - .10, color=color, edgecolor="white",
            linewidth=.45, s=28, zorder=4,
        )
        ax.scatter(
            row.ordinary, index, color=color, edgecolor="#333333",
            linewidth=.45, marker="D", s=24, zorder=5,
        )
        ax.scatter(
            row.residual, index + .10, facecolor="white", edgecolor=color,
            linewidth=.9, s=27, zorder=4,
        )

    ax.set_xlim(-.015, 1.055)
    ax.set_yticks(y, profiles, fontsize=6.45)
    ax.invert_yaxis()
    for label, profile in zip(ax.get_yticklabels(), profiles):
        label.set_color(profile_colors[profile])
        label.set_weight("bold" if profile != "WGS" else "normal")
    ax.set_xlabel("Value (0-1)", fontsize=6.8)
    ax.text(
        .5, 1.035, "background: CLR fraction   |   symbols: Spearman ρ",
        transform=ax.transAxes, ha="center", va="bottom",
        fontsize=5.7, color="#5D666D",
    )
    ax.grid(axis="x", color="#E5E9EC", lw=.55)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="x", labelsize=6.2, colors="#4F5961")
    ax.tick_params(axis="y", length=0)
    ax.set_axisbelow(True)
    fig.legend(handles=[
        Line2D([0], [0], marker="o", lw=0, color="#4F5961",
               markerfacecolor="#4F5961", markeredgecolor="white",
               label="Shared-profile ρ"),
        Line2D([0], [0], marker="D", lw=0, color="#4F5961",
               markerfacecolor="#4F5961", markeredgecolor="#333333",
               label="Ordinary ρ"),
        Line2D([0], [0], marker="o", lw=0, color="#4F5961",
               markerfacecolor="white", markeredgecolor="#4F5961",
               label="Residualized ρ"),
    ], loc="lower center", bbox_to_anchor=(.5, .005), ncol=3,
       frameon=False, fontsize=5.8, handletextpad=.25, columnspacing=.7)
    fig.subplots_adjust(left=.225, right=.975, top=.87, bottom=.25)
    save(fig, "figure_02_shared_ko_structure.pdf")


def plot_figure3(paired: pd.DataFrame, summary: pd.DataFrame) -> None:
    order = [
        "Global reference",
        "Environment reference",
        "Cross-study PICRUSt2 reference",
        "Fixed three-sample study prior",
    ]
    labels = ["Global WGS", "Habitat WGS", "Donor PICRUSt2", "Fixed prior"]
    colors = ["#9E9E9E", "#5F7F8F", "#8FB7CF", PRIOR_COLOR]
    fig, ax = plt.subplots(figsize=(3.45, 2.08))
    ax.axhspan(2.55, 3.45, color="#F3F3F3", zorder=0)
    rng = np.random.default_rng(20261029)
    for ypos, (category, color) in enumerate(zip(order, colors)):
        block = paired.loc[paired.category.eq(category)]
        values = block.reference_study_median_spearman.dropna().to_numpy(float)
        ax.scatter(values, ypos + rng.uniform(-.10, .10, len(values)), s=9,
                   color=color, alpha=.30, edgecolor="none", zorder=2)
        row = summary.loc[summary.category.eq(category)].iloc[0]
        reference_median = float(row.reference_median_study_spearman)
        picrust_median = float(row.picrust2_median_on_same_studies)
        ax.plot([reference_median, picrust_median], [ypos, ypos], color="#7F8C94",
                lw=.85, alpha=.7, zorder=3)
        ax.scatter([reference_median], [ypos], s=49, marker="D", color=color,
                   edgecolor="white", linewidth=.7, zorder=4)
        ax.scatter([picrust_median], [ypos], s=43, marker="D", facecolor="white",
                   edgecolor=METHOD_COLORS["PICRUSt2"], linewidth=1.0, zorder=5)
        ax.text(1.015, ypos, f"n={int(row.n_studies)}", va="center", ha="right",
                fontsize=5.8, color="#555555")
    ax.set_yticks(range(4), labels, fontsize=6.1)
    ax.tick_params(axis="y", pad=2)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Study-median sample-wise Spearman ρ", fontsize=7.0)
    ax.tick_params(axis="x", labelsize=6.5)
    ax.grid(axis="x", color="#E5E5E5", linewidth=.55)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[
        Line2D([0], [0], marker="D", lw=0, color="#777777",
               markerfacecolor="#777777", label="Constant reference"),
        Line2D([0], [0], marker="D", lw=0, color=METHOD_COLORS["PICRUSt2"],
               markerfacecolor="white", label="PICRUSt2, same studies"),
    ], loc="lower center", bbox_to_anchor=(.5, -.43), ncol=2, frameon=False,
       fontsize=5.8, handletextpad=.3, columnspacing=.9)
    fig.subplots_adjust(left=.255, right=.98, top=.97, bottom=.31)
    save(fig, "figure_03_constant_profile_references.pdf")


def selected_examples(metrics: pd.DataFrame, method: str | None = None) -> list[str]:
    selected = metrics if method is None else metrics.loc[metrics.prediction_method.eq(method)]
    ranking = selected.groupby("contrast_id").calibration_slope.median().sort_values()
    return [ranking.index[-1], ranking.index[0]]


def plot_effect_grid(bins, metrics, contrast_ids, filename, figsize=(3.45, 5.45)) -> None:
    method_order = ["MetGEMs", "PanFP", "Tax4Fun2", "PICRUSt2"]
    indexed = metrics.set_index(["contrast_id", "prediction_method"])
    paper_main = len(contrast_ids) == 2 and filename == "figure_04_effect_magnitude_examples.pdf"
    if paper_main:
        # Compact single-column manuscript surface: methods remain vertical,
        # while the two selected contrasts form the columns.
        figsize = (3.45, 3.82)
    fig, axes = plt.subplots(len(method_order), len(contrast_ids), figsize=figsize,
                             sharex=True, sharey=True, squeeze=False)
    cells = [
        (row, col, method, contrast_id)
        for row, method in enumerate(method_order)
        for col, contrast_id in enumerate(contrast_ids)
    ]
    for row, col, method, contrast_id in cells:
            ax = axes[row, col]
            block = bins.loc[bins.contrast_id.eq(contrast_id) & bins.prediction_method.eq(method)].sort_values("bin")
            metric = indexed.loc[(contrast_id, method)]
            color = METHOD_COLORS[method]
            ax.axhline(0, color="#D5D5D5", lw=.5); ax.axvline(0, color="#D5D5D5", lw=.5)
            ax.plot([-1, 1], [-1, 1], color="#666666", lw=.7, ls=(0, (4, 3)))
            ax.vlines(block.mean_prediction_effect, block.wgs_q1, block.wgs_q3,
                      color=color, lw=1.7, alpha=.28)
            fit_x = np.linspace(block.mean_prediction_effect.min(), block.mean_prediction_effect.max(), 100)
            ax.plot(fit_x, metric.calibration_intercept + metric.calibration_slope * fit_x,
                    color=color, alpha=.9, lw=1.2)
            ax.scatter(block.mean_prediction_effect, block.mean_wgs_effect,
                       color=color, edgecolor="white", linewidth=.35, s=18, zorder=3)
            if row == 0:
                if paper_main:
                    prefix = "Lowest ECE" if col == 0 else "Highest ECE"
                    title = f"{prefix}\n{short_contrast(contrast_id)}"
                else:
                    title = short_contrast(contrast_id)
                ax.set_title(title,
                             fontsize=5.8 if paper_main else 7.0,
                             weight="bold", pad=2.5 if paper_main else 4)
            if col == 0:
                ax.text(.04, .94, method, transform=ax.transAxes, color=color,
                        fontsize=5.5 if paper_main else 6.8,
                        weight="bold", ha="left", va="top",
                        bbox=dict(facecolor="white", edgecolor="none", alpha=.78, pad=.6))
            ax.set(xlim=(-1, 1), ylim=(-1, 1), xticks=[-1, 0, 1], yticks=[-1, 0, 1])
            ax.tick_params(labelsize=5.4 if paper_main else 6.5)
            ax.spines[["top", "right"]].set_visible(False)
            if not paper_main:
                ax.set_aspect("equal", adjustable="box")
    fig.tight_layout(
        rect=(.055, .105, 1, .995) if paper_main else (.01, .01, 1, 1),
        w_pad=.32 if paper_main else .45,
        h_pad=.22 if paper_main else .48,
    )
    axes_left = min(ax.get_position().x0 for ax in axes.flat)
    axes_bottom = min(ax.get_position().y0 for ax in axes.flat)
    fig.supylabel("Mean WGS rank-biserial effect", fontsize=7.4,
                 x=max(.01, axes_left - .095))
    fig.supxlabel(
        "Mean predicted rank-biserial effect", fontsize=7.4,
        y=.025 if paper_main else max(.005, axes_bottom - .070),
    )
    save(fig, filename)


def plot_effect_summary_examples(
    bins: pd.DataFrame,
    metrics: pd.DataFrame,
    contrast_ids: list[str],
) -> None:
    """Summarize calibration slopes and illustrate contrasting PICRUSt2 fits."""
    require(len(contrast_ids) == 2, "main calibration figure requires two examples")
    fig = plt.figure(figsize=(3.45, 3.52))
    grid = fig.add_gridspec(2, 2, height_ratios=[.82, 1], hspace=.58, wspace=.28)

    method_order = ["PICRUSt2", "Tax4Fun2", "PanFP", "MetGEMs"]
    ax = fig.add_subplot(grid[0, :])
    for method_index, method in enumerate(method_order):
        values = metrics.loc[
            metrics.prediction_method.eq(method), "calibration_slope"
        ].to_numpy(float)
        y = len(method_order) - 1 - method_index
        offsets = np.linspace(-.11, .11, len(values))
        ax.scatter(
            values, y + offsets, s=12, color=METHOD_COLORS[method],
            edgecolor="white", linewidth=.3, alpha=.72, zorder=2,
        )
        q1, median, q3 = np.quantile(values, [.25, .50, .75])
        ax.plot([q1, q3], [y, y], color=METHOD_COLORS[method], lw=2.0,
                solid_capstyle="round", zorder=3)
        ax.scatter([median], [y], marker="D", s=17,
                   color=METHOD_COLORS[method], edgecolor="white",
                   linewidth=.4, zorder=4)
    ax.axvline(1.0, color="#777777", lw=.75, ls=(0, (4, 3)), zorder=1)
    ax.set_xlim(-.12, 1.06)
    ax.set_ylim(-.45, len(method_order) - .55)
    ax.set_yticks(range(len(method_order)))
    labels = list(reversed(method_order))
    ax.set_yticklabels(labels, fontsize=5.8)
    for label, method in zip(ax.get_yticklabels(), labels):
        label.set_color(METHOD_COLORS[method])
        label.set_weight("bold")
    ax.set_xlabel("Calibration slope", fontsize=6.5)
    ax.set_title(
        "A  Calibration slopes across 14 biological contrasts",
        loc="left", fontsize=7.4, weight="bold",
    )
    ax.grid(axis="x", color="#E6E6E6", lw=.45)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="x", labelsize=5.8)
    ax.tick_params(axis="y", length=0, pad=1.5)

    indexed = metrics.set_index(["contrast_id", "prediction_method"])
    for column, contrast_id in enumerate(contrast_ids):
        ax = fig.add_subplot(grid[1, column])
        block = bins.loc[
            bins.contrast_id.eq(contrast_id)
            & bins.prediction_method.eq("PICRUSt2")
        ].sort_values("bin")
        metric = indexed.loc[(contrast_id, "PICRUSt2")]
        color = METHOD_COLORS["PICRUSt2"]
        ax.axhline(0, color="#D5D5D5", lw=.5)
        ax.axvline(0, color="#D5D5D5", lw=.5)
        ax.plot([-1, 1], [-1, 1], color="#666666", lw=.7, ls=(0, (4, 3)))
        ax.vlines(
            block.mean_prediction_effect,
            block.wgs_q1,
            block.wgs_q3,
            color=color,
            lw=1.5,
            alpha=.28,
        )
        fit_x = np.linspace(
            block.mean_prediction_effect.min(),
            block.mean_prediction_effect.max(),
            100,
        )
        ax.plot(
            fit_x,
            metric.calibration_intercept + metric.calibration_slope * fit_x,
            color=color,
            lw=1.15,
        )
        ax.scatter(
            block.mean_prediction_effect,
            block.mean_wgs_effect,
            color=color,
            edgecolor="white",
            linewidth=.35,
            s=17,
            zorder=3,
        )
        prefix = "B  Higher slope" if column == 0 else "C  Lower slope"
        ax.set_title(f"{prefix}\n{short_contrast(contrast_id)}", fontsize=6.4, weight="bold")
        ax.text(
            .04,
            .95,
            f"slope={metric.calibration_slope:.2f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=5.1,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .82, "pad": .5},
        )
        ax.set(xlim=(-1, 1), ylim=(-1, 1), xticks=[-1, 0, 1], yticks=[-1, 0, 1])
        ax.set_aspect("equal", adjustable="box")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=5.7)
        if column == 0:
            ax.set_ylabel("Mean WGS effect", fontsize=6.3)
        ax.set_xlabel("Mean predicted effect", fontsize=6.3)
    fig.subplots_adjust(left=.18, right=.98, top=.86, bottom=.10)
    save(fig, "figure_04_effect_magnitude_examples.pdf")


def plot_direction_grid(points, fits, contrast_ids, filename, figsize=(3.45, 5.85)) -> None:
    method_order = ["MetGEMs", "PanFP", "Tax4Fun2", "PICRUSt2"]
    paper_main = len(contrast_ids) == 2 and filename == "figure_05_directional_classification_examples.pdf"
    if paper_main:
        # Match the effect-calibration figure: four method rows by two
        # contrast columns at a compact single-column manuscript size.
        figsize = (3.45, 4.12)
    fig, axes = plt.subplots(len(method_order), len(contrast_ids), figsize=figsize,
                             sharex=True, sharey=True, squeeze=False)
    cells = [
        (row, col, method, contrast_id)
        for row, method in enumerate(method_order)
        for col, contrast_id in enumerate(contrast_ids)
    ]
    reference_x = np.linspace(-1, 1, 201)
    for row, col, method, contrast_id in cells:
            ax = axes[row, col]
            block = points.loc[points.contrast_id.eq(contrast_id) & points.prediction_method.eq(method)].sort_values("mean_prediction_effect")
            x = block.mean_prediction_effect.to_numpy(float)
            ax.axhline(0, color="#CCCCCC", lw=.5); ax.axvline(0, color="#CCCCCC", lw=.5)
            ax.plot(reference_x, np.maximum(reference_x, 0), color=POSITIVE, lw=.7, ls=(0, (4, 3)), alpha=.6)
            ax.plot(reference_x, np.minimum(reference_x, 0), color=NEGATIVE, lw=.7, ls=(0, (4, 3)), alpha=.6)
            ax.scatter(x, block.wgs_sig_positive_share, color=POSITIVE, s=18, edgecolor="white", linewidth=.3)
            ax.scatter(x, -block.wgs_sig_negative_share, color=NEGATIVE, s=18, edgecolor="white", linewidth=.3)
            panel = fits.loc[
                fits.contrast_id.eq(contrast_id) & fits.prediction_method.eq(method)
                & fits.status.eq("defined")
            ]
            for fit in panel.itertuples(index=False):
                fit_x = np.linspace(fit.x_min, fit.x_max, 100)
                color = POSITIVE if fit.class_name == "sig_positive" else NEGATIVE
                ax.plot(fit_x, fit.intercept + fit.slope * fit_x, color=color, lw=1, alpha=.25)
            if row == 0:
                if paper_main:
                    prefix = "Higher slope" if col == 0 else "Lower slope"
                    title = f"{prefix}\n{short_contrast(contrast_id)}"
                else:
                    title = short_contrast(contrast_id)
                ax.set_title(title,
                             fontsize=5.8 if paper_main else 7.0,
                             weight="bold", pad=2.5 if paper_main else 4)
            if col == 0:
                color = METHOD_COLORS[method]
                ax.text(.04, .94, method, transform=ax.transAxes, color=color,
                        fontsize=5.5 if paper_main else 6.8,
                        weight="bold", ha="left", va="top",
                        bbox=dict(facecolor="white", edgecolor="none", alpha=.78, pad=.6))
            ax.set(xlim=(-1, 1), ylim=(-1, 1), xticks=[-1, 0, 1], yticks=[-1, 0, 1])
            ax.tick_params(labelsize=5.4 if paper_main else 6.5)
            ax.spines[["top", "right"]].set_visible(False)
            if not paper_main:
                ax.set_aspect("equal", adjustable="box")
    legend = [
        Line2D([0], [0], color=POSITIVE, marker="o", lw=0,
               markersize=4, label="WGS positive share"),
        Line2D([0], [0], color=NEGATIVE, marker="o", lw=0,
               markersize=4, label="WGS negative share (signed)"),
        Line2D([0], [0], color="#555555", ls=(0, (4, 3)), lw=.8,
               label="Directional reference"),
        Line2D([0], [0], color="#777777", lw=.9, alpha=.35,
               label="Observed piecewise fit"),
    ]
    legend_y = .012 if paper_main else .04
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, legend_y),
               ncol=2, frameon=False, fontsize=5.0 if paper_main else 5.7,
               columnspacing=.65 if paper_main else .8,
               handletextpad=.35)
    fig.tight_layout(
        rect=(.055, .205, 1, .995) if paper_main else (.01, .13, 1, 1),
        w_pad=.32 if paper_main else .45,
        h_pad=.22 if paper_main else .48,
    )
    axes_left = min(ax.get_position().x0 for ax in axes.flat)
    axes_bottom = min(ax.get_position().y0 for ax in axes.flat)
    fig.supylabel("Signed WGS class proportion", fontsize=7.4,
                 x=max(.01, axes_left - .095))
    fig.supxlabel(
        "Mean predicted rank-biserial effect within interval", fontsize=7.4,
        y=.115 if paper_main else max(.07, axes_bottom - .070),
    )
    save(fig, filename)


def plot_figure6(
    habitat: pd.DataFrame,
    permutation: pd.DataFrame,
    context: pd.DataFrame,
    magnitude: pd.DataFrame,
    magnitude_permutation: pd.DataFrame,
) -> None:
    habitat_rows = [
        ("Host-associated", "Animal", "Animal distal gut"),
        ("Host-associated", "Animal", "Animal distal gut + Animal surface"),
        ("Host-associated", "Animal", "Animal secretion"),
        ("Free-living", "Non-saline", "Soil (non-saline)"),
        ("Free-living", "Non-saline", "Water (non-saline)"),
        ("Engineered", "Not assigned", ENGINEERED),
        ("Cross-context", "Non-saline + Plant", "Plant rhizosphere + Soil (non-saline)"),
    ]
    habitat_index = pd.MultiIndex.from_tuples(
        habitat_rows, names=["empo_1", "empo_2", "empo_3"]
    )
    support = (
        habitat.groupby(["empo_1", "empo_2", "empo_3"]).n_contrasts.max()
        .reindex(habitat_index)
    )
    permutation_habitat = (
        permutation.loc[permutation.metric.eq("direction_agreement"), [
            "contrast_id", "prediction_method", "permutation_median"
        ]]
        .merge(context, on="contrast_id", validate="many_to_one")
        .groupby(
            ["empo_1", "empo_2", "empo_3", "prediction_method"],
            as_index=False,
        )
        .agg(permutation_median=("permutation_median", "median"))
    )
    labels = [
        "HOST-ASSOCIATED / Animal\n  Animal distal gut",
        "  Animal distal gut + surface",
        "  Animal secretion",
        "FREE-LIVING / Non-saline\n  Soil",
        "  Fresh water",
        "ENGINEERED / Not assigned\n  Engineered systems",
        "CROSS-CONTEXT / Plant + Non-saline\n  Rhizosphere + soil",
    ]
    labels = [f"{label}  (n={int(n)})" for label, n in zip(labels, support)]
    bands = {
        "Host-associated": (0, 2, "#DCEAF5"),
        "Free-living": (3, 4, "#DDF2E8"),
        "Engineered": (5, 5, "#FBE8CC"),
        "Cross-context": (6, 6, "#ECECEC"),
    }
    fig = plt.figure(figsize=(10.4, 4.35))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.12, 1.0])
    axes = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[0, 2]),
    ]
    axes[1].sharey(axes[0])
    offsets = dict(zip(METHODS, [-.21, -.07, .07, .21]))
    specs = [
        (axes[0], "ko_effect_mae_skill", "mae_skill_q1", "mae_skill_q3",
         "A  Individual-KO magnitude recovery", "KO-MAE skill vs zero effect",
         (-.85, .45), [0]),
        (axes[1], "direction_agreement", "direction_q1", "direction_q3",
         "B  Effect-direction recovery", "Direction agreement (WGS-significant KOs)",
         (-.03, .86), []),
    ]
    for ax, *_ in specs:
        for _, (first, last, color) in bands.items():
            ax.axhspan(first - .46, last + .46, color=color, alpha=.42,
                       linewidth=0, zorder=0)
    for method in METHODS:
        block = (
            habitat.loc[habitat.prediction_method.eq(method)]
            .set_index(["empo_1", "empo_2", "empo_3"]).reindex(habitat_index)
        )
        y = np.arange(len(habitat_rows), dtype=float) + offsets[method]
        for ax, metric, q1, q3, *_ in specs:
            x = block[metric].to_numpy(float)
            err = np.vstack([x - block[q1].to_numpy(float), block[q3].to_numpy(float) - x])
            if metric == "direction_agreement":
                null = (
                    permutation_habitat.loc[
                        permutation_habitat.prediction_method.eq(method)
                    ]
                    .set_index(["empo_1", "empo_2", "empo_3"])
                    .reindex(habitat_index)
                    .permutation_median.to_numpy(float)
                )
                finite_null = np.isfinite(null) & np.isfinite(x)
                ax.hlines(
                    y[finite_null], null[finite_null], x[finite_null],
                    color=METHOD_COLORS[method], lw=.75, alpha=.28, zorder=1,
                )
                ax.scatter(
                    null[finite_null], y[finite_null], marker="D", s=13,
                    facecolor="white", edgecolor=METHOD_COLORS[method],
                    linewidth=.7, alpha=.72, zorder=2,
                )
            ax.errorbar(x, y, xerr=err, fmt="none", ecolor=METHOD_COLORS[method],
                        elinewidth=.9, capsize=1.4, alpha=.9, zorder=2)
            single = block.n_contrasts.to_numpy(float) == 1
            ax.scatter(x[~single], y[~single], color=METHOD_COLORS[method], s=22,
                       edgecolor="white", linewidth=.35, zorder=3)
            ax.scatter(x[single], y[single], facecolor="white", edgecolor=METHOD_COLORS[method],
                       s=22, linewidth=1.1, zorder=3)
    for ax, _, _, _, title, xlabel, xlim, references in specs:
        for reference in references:
            ax.axvline(reference, color="#777777" if reference in {0, .5} else "#AAAAAA",
                       linestyle=":" if reference in {0, .5} else "--", linewidth=.75)
        ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.grid(axis="x", color="#E6E6E6", lw=.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=7.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(np.arange(len(habitat_rows)), labels, fontsize=7.2)
    axes[0].invert_yaxis()
    axes[1].tick_params(axis="y", labelleft=False)

    # The third panel keeps the same contrast-first aggregation but asks
    # whether direction recovery changes with the magnitude of the measured
    # WGS effect. It belongs with the habitat summaries because both are
    # descriptive context analyses of the same primary directional outcome.
    magnitude_bands = ["<=0.1", "0.1-0.3", "0.3-0.6", ">0.6"]
    magnitude_x = np.arange(len(magnitude_bands))
    magnitude_null = (
        magnitude_permutation.groupby(
            ["effect_magnitude_band", "prediction_method"],
            observed=True,
            as_index=False,
        )
        .agg(permutation_median=("permutation_median", "median"))
    )
    for method in METHODS:
        block = (
            magnitude.loc[magnitude.prediction_method.eq(method)]
            .set_index("effect_magnitude_band")
            .reindex(magnitude_bands)
        )
        null = (
            magnitude_null.loc[magnitude_null.prediction_method.eq(method)]
            .set_index("effect_magnitude_band")
            .reindex(magnitude_bands)
            .permutation_median.to_numpy(float)
        )
        observed = block.direction_median.to_numpy(float)
        finite = np.isfinite(observed) & np.isfinite(null)
        axes[2].vlines(
            magnitude_x[finite], null[finite], observed[finite],
            color=METHOD_COLORS[method], lw=.65, alpha=.22, zorder=1,
        )
        axes[2].plot(
            magnitude_x, null, marker="D", markerfacecolor="white",
            markeredgewidth=.7, ms=2.8, lw=.7, ls=(0, (2.5, 2)),
            color=METHOD_COLORS[method], alpha=.62, zorder=2,
        )
        axes[2].plot(
            magnitude_x, observed, marker="o", ms=3.5, lw=1.1,
            color=METHOD_COLORS[method], zorder=3,
        )
        axes[2].fill_between(
            magnitude_x, block.direction_q1, block.direction_q3,
            color=METHOD_COLORS[method], alpha=.12,
        )
    axes[2].set_xticks(magnitude_x, magnitude_bands, fontsize=6.5)
    axes[2].set_ylim(-.03, .86)
    axes[2].set_xlabel("Absolute WGS effect band", fontsize=8)
    axes[2].set_ylabel("Direction agreement\n(WGS-significant KOs)", fontsize=8)
    axes[2].set_title("C  Effect magnitude", loc="left", fontsize=9.5)
    axes[2].grid(color="#E6E6E6", lw=.5)
    axes[2].set_axisbelow(True)
    axes[2].tick_params(axis="y", labelsize=7.2)
    axes[2].spines[["top", "right"]].set_visible(False)
    method_handles = [Line2D([0], [0], marker="o", color=METHOD_COLORS[m], lw=0,
                             markersize=4.8, label=m) for m in METHODS]
    open_handle = Line2D([0], [0], marker="o", markerfacecolor="white",
                         markeredgecolor="#555555", lw=0, markersize=4.8,
                         label="Open: one contrast")
    permutation_handle = Line2D(
        [0], [0], marker="D", markerfacecolor="white",
        markeredgecolor="#777777", lw=.7, color="#AAAAAA", markersize=3.8,
        label="Permutation median",
    )
    fig.legend(handles=method_handles + [open_handle, permutation_handle], loc="lower center",
               bbox_to_anchor=(.5, .005), ncol=6, frameon=False, fontsize=6.8,
               handletextpad=.3, columnspacing=.8)
    fig.tight_layout(rect=(0, .075, 1, 1), w_pad=1.2)
    save(fig, "figure_06_context_trust_map.pdf")


def summarize_functional(
    level1: pd.DataFrame,
    permutation: pd.DataFrame,
) -> pd.DataFrame:
    merged = level1.merge(
        permutation[[
            "contrast_id", "prediction_method", "level1",
            "permutation_median",
        ]],
        on=["contrast_id", "prediction_method", "level1"],
        how="left",
        validate="one_to_one",
    )
    return merged.groupby(["empo_1", "level1", "prediction_method"], as_index=False).agg(
        direction_median=("direction_agreement", "median"),
        direction_q1=("direction_agreement", lambda x: x.quantile(.25)),
        direction_q3=("direction_agreement", lambda x: x.quantile(.75)),
        permutation_median=("permutation_median", "median"),
        n_contrasts=("contrast_id", "nunique"),
    )


def plot_figure7(level1: pd.DataFrame, permutation: pd.DataFrame) -> None:
    summary = summarize_functional(level1, permutation)
    contexts = ["Host-associated", "Free-living", "Engineered", "Cross-context"]
    categories = [
        "Brite Hierarchies", "Cellular Processes", "Environmental Information Processing",
        "Human Diseases", "Metabolism", "Not Included in Pathway or Brite",
        "Organismal Systems",
    ]
    category_labels = [
        "Brite hierarchies", "Cellular processes", "Environmental information",
        "Human diseases", "Metabolism", "Not in pathway/Brite", "Organismal systems",
    ]
    titles = {
        "Host-associated": "A  Host-associated (7 contrasts)",
        "Free-living": "B  Free-living (4 contrasts)",
        "Engineered": "C  Engineered (1 contrast)",
        "Cross-context": "D  Cross-context (1 contrast)",
    }
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.55), sharex=True, sharey=True)
    offsets = dict(zip(METHODS, [-.21, -.07, .07, .21]))
    for ax, context in zip(axes.flat, contexts):
        for method in METHODS:
            block = summary.loc[summary.empo_1.eq(context) & summary.prediction_method.eq(method)].set_index("level1").reindex(categories)
            x = block.direction_median.to_numpy(float); y = np.arange(len(categories)) + offsets[method]
            finite = np.isfinite(x)
            null = block.permutation_median.to_numpy(float)
            finite_null = finite & np.isfinite(null)
            err = np.vstack([x - block.direction_q1.to_numpy(float), block.direction_q3.to_numpy(float) - x])
            ax.hlines(
                y[finite_null], null[finite_null], x[finite_null],
                color=METHOD_COLORS[method], lw=.7, alpha=.26, zorder=1,
            )
            ax.scatter(
                null[finite_null], y[finite_null], marker="D", s=11,
                facecolor="white", edgecolor=METHOD_COLORS[method],
                linewidth=.65, alpha=.72, zorder=2,
            )
            ax.errorbar(x[finite], y[finite], xerr=err[:, finite], fmt="none",
                        ecolor=METHOD_COLORS[method], elinewidth=.75,
                        capsize=1.2, alpha=.8)
            single = block.n_contrasts.to_numpy(float) == 1
            ax.scatter(x[finite & ~single], y[finite & ~single], color=METHOD_COLORS[method],
                       s=20, edgecolor="white", linewidth=.3, zorder=3)
            ax.scatter(x[finite & single], y[finite & single], facecolor="white",
                       edgecolor=METHOD_COLORS[method], s=20, linewidth=1.0, zorder=3)
        ax.set_xlim(-.03, 1.03)
        ax.set_title(titles[context], loc="left", fontsize=9)
        ax.grid(axis="x", color="#E6E6E6", lw=.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_yticks(np.arange(len(categories)), category_labels, fontsize=7)
        ax.invert_yaxis()
    for ax in axes[1]:
        ax.set_xlabel("Direction agreement (WGS-significant KOs)", fontsize=7.5)
    method_handles = [Line2D([0], [0], marker="o", color=METHOD_COLORS[m], lw=0,
                             markersize=4.8, label=m) for m in METHODS]
    open_handle = Line2D([0], [0], marker="o", markerfacecolor="white",
                         markeredgecolor="#555555", lw=0, markersize=4.8,
                         label="Open: one contrast")
    permutation_handle = Line2D(
        [0], [0], marker="D", markerfacecolor="white",
        markeredgecolor="#777777", lw=.7, color="#AAAAAA", markersize=3.8,
        label="Permutation median",
    )
    fig.legend(handles=method_handles + [open_handle, permutation_handle], loc="lower center",
               bbox_to_anchor=(.5, .005), ncol=6, frameon=False, fontsize=6.7,
               handletextpad=.3, columnspacing=.8)
    fig.tight_layout(rect=(0, .075, 1, 1), h_pad=1.4, w_pad=1.1)
    save(fig, "figure_07_functional_context.pdf")


def plot_figure8(
    magnitude: pd.DataFrame,
    magnitude_permutation: pd.DataFrame,
    nsti: pd.DataFrame,
    associations: pd.DataFrame,
) -> None:
    # Two vertically stacked panels sized for one manuscript column.
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 4.35))
    bands = ["<=0.1", "0.1-0.3", "0.3-0.6", ">0.6"]
    x = np.arange(len(bands))
    permutation_summary = (
        magnitude_permutation.groupby(
            ["effect_magnitude_band", "prediction_method"],
            observed=True,
            as_index=False,
        )
        .agg(permutation_median=("permutation_median", "median"))
    )
    for method in METHODS:
        block = magnitude.loc[magnitude.prediction_method.eq(method)].set_index("effect_magnitude_band").reindex(bands)
        null = (
            permutation_summary.loc[
                permutation_summary.prediction_method.eq(method)
            ]
            .set_index("effect_magnitude_band")
            .reindex(bands)
            .permutation_median.to_numpy(float)
        )
        observed = block.direction_median.to_numpy(float)
        finite = np.isfinite(observed) & np.isfinite(null)
        axes[0].vlines(
            x[finite], null[finite], observed[finite],
            color=METHOD_COLORS[method], lw=.65, alpha=.22, zorder=1,
        )
        axes[0].plot(
            x, null, marker="D", markerfacecolor="white",
            markeredgewidth=.7, ms=2.8, lw=.7, ls=(0, (2.5, 2)),
            color=METHOD_COLORS[method], alpha=.62, zorder=2,
        )
        axes[0].plot(x, block.direction_median, marker="o", ms=3.5, lw=1.1,
                     color=METHOD_COLORS[method], label=method)
        axes[0].fill_between(x, block.direction_q1, block.direction_q3,
                             color=METHOD_COLORS[method], alpha=.12)
    axes[0].set_xticks(x, bands, fontsize=5.9)
    axes[0].set_ylim(-.03, .86)
    axes[0].set_xlabel("Absolute WGS effect band", fontsize=6.6)
    axes[0].set_ylabel("Direction agreement among\nWGS-significant KOs", fontsize=6.6)
    axes[0].set_title("A  WGS effect magnitude", loc="left", fontsize=8.1)

    def scatter(ax, xcol, ycol, title, xlabel, ylabel, reference=None):
        data = nsti[[xcol, ycol]].dropna()
        ax.scatter(data[xcol], data[ycol], color=METHOD_COLORS["PICRUSt2"], s=23,
                   edgecolor="white", linewidth=.35, zorder=3)
        if reference is not None:
            ax.axhline(reference, color="#999999", lw=.7, ls=(0, (4, 3)))
        if len(data) >= 2:
            coefficient = np.polyfit(data[xcol], data[ycol], 1)
            grid = np.linspace(data[xcol].min(), data[xcol].max(), 100)
            ax.plot(grid, coefficient[0] * grid + coefficient[1],
                    color=METHOD_COLORS["PICRUSt2"], alpha=.28, lw=.9)
        row = associations.loc[associations.x_metric.eq(xcol) & associations.y_metric.eq(ycol)].iloc[0]
        ax.text(
                .97, .95,
                f"rho={row.spearman_rho:.2f}  "
                f"95% CI [{row.fisher_z_approximate_ci_low:.2f}, "
                f"{row.fisher_z_approximate_ci_high:.2f}]\n"
                f"P={row.pvalue_descriptive_unadjusted:.3f}; n={int(row.n_contrasts)}",
                transform=ax.transAxes, ha="right", va="top", fontsize=6.2,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .8, "pad": .7})
        ax.set_title(title, loc="left", fontsize=8.1)
        ax.set_xlabel(xlabel, fontsize=6.6); ax.set_ylabel(ylabel, fontsize=6.6)

    scatter(axes[1], "median_weighted_nsti", "calibration_slope",
            "B  Overall PICRUSt2 reference distance",
            "Overall reference distance (median weighted NSTI)",
            "Effect-calibration slope", reference=1)
    for ax in axes:
        ax.grid(color="#E6E6E6", lw=.45)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=5.9)
    method_handles = [
        Line2D([0], [0], marker="o", color=METHOD_COLORS[m], lw=0,
               markersize=4.8, label=m)
        for m in METHODS
    ]
    observed_handle = Line2D(
        [0], [0], marker="o", color="#555555", lw=1.0,
        markersize=4.0, label="Observed",
    )
    permutation_handle = Line2D(
        [0], [0], marker="D", markerfacecolor="white",
        markeredgecolor="#777777", color="#999999", lw=.7,
        ls=(0, (2.5, 2)), markersize=3.3, label="Permutation median",
    )
    fig.legend(
        handles=method_handles + [observed_handle, permutation_handle],
        loc="lower center", bbox_to_anchor=(.5, .005), ncol=3,
        frameon=False, fontsize=5.6, handletextpad=.3, columnspacing=.7,
    )
    fig.tight_layout(rect=(0, .17, 1, 1), h_pad=.9)
    save(fig, "figure_08_effect_magnitude_nsti_context.pdf")


def plot_predicted_ko_direction_sensitivity(
    habitat: pd.DataFrame,
    magnitude: pd.DataFrame,
) -> None:
    """Direction recovery after intersecting WGS-significant and predicted KOs."""
    habitat_rows = [
        ("Host-associated", "Animal", "Animal distal gut"),
        ("Host-associated", "Animal", "Animal distal gut + Animal surface"),
        ("Host-associated", "Animal", "Animal secretion"),
        ("Free-living", "Non-saline", "Soil (non-saline)"),
        ("Free-living", "Non-saline", "Water (non-saline)"),
        ("Engineered", "Not assigned", ENGINEERED),
        ("Cross-context", "Non-saline + Plant", "Plant rhizosphere + Soil (non-saline)"),
    ]
    habitat_index = pd.MultiIndex.from_tuples(
        habitat_rows, names=["empo_1", "empo_2", "empo_3"]
    )
    support = (
        habitat.groupby(["empo_1", "empo_2", "empo_3"]).n_contrasts.max()
        .reindex(habitat_index)
    )
    labels = [
        "HOST-ASSOCIATED / Animal\n  Animal distal gut",
        "  Animal distal gut + surface",
        "  Animal secretion",
        "FREE-LIVING / Non-saline\n  Soil",
        "  Fresh water",
        "ENGINEERED / Not assigned\n  Engineered systems",
        "CROSS-CONTEXT / Plant + Non-saline\n  Rhizosphere + soil",
    ]
    labels = [f"{label}  (n={int(n)})" for label, n in zip(labels, support)]
    bands = {
        "Host-associated": (0, 2, "#DCEAF5"),
        "Free-living": (3, 4, "#DDF2E8"),
        "Engineered": (5, 5, "#FBE8CC"),
        "Cross-context": (6, 6, "#ECECEC"),
    }
    fig, axes = plt.subplots(
        1, 3, figsize=(7.2, 3.9),
        gridspec_kw={"width_ratios": [1.30, 1.05, 1]},
    )
    offsets = dict(zip(METHODS, [-.21, -.07, .07, .21]))

    def habitat_panel(
        ax, value_column, q1_column, q3_column, title, xlabel, limits,
        reference, show_labels,
    ):
        for _, (first, last, color) in bands.items():
            ax.axhspan(first - .46, last + .46, color=color, alpha=.42, linewidth=0)
        for method in METHODS:
            block = (
                habitat.loc[habitat.prediction_method.eq(method)]
                .set_index(["empo_1", "empo_2", "empo_3"])
                .reindex(habitat_index)
            )
            x = block[value_column].to_numpy(float)
            y = np.arange(len(habitat_rows), dtype=float) + offsets[method]
            err = np.vstack([
                x - block[q1_column].to_numpy(float),
                block[q3_column].to_numpy(float) - x,
            ])
            ax.errorbar(
                x, y, xerr=err, fmt="none", ecolor=METHOD_COLORS[method],
                elinewidth=.85, capsize=1.3, alpha=.9,
            )
            single = block.n_contrasts.to_numpy(float) == 1
            ax.scatter(
                x[~single], y[~single], color=METHOD_COLORS[method], s=22,
                edgecolor="white", linewidth=.35, zorder=3,
            )
            ax.scatter(
                x[single], y[single], facecolor="white",
                edgecolor=METHOD_COLORS[method], s=22, linewidth=1.1, zorder=3,
            )
        ax.axvline(reference, color="#777777", lw=.7,
                   ls=(0, (4, 3)) if reference == 1 else ":")
        ax.set_xlim(*limits)
        if show_labels:
            ax.set_yticks(np.arange(len(habitat_rows)), labels, fontsize=6.2)
        else:
            ax.set_yticks(np.arange(len(habitat_rows)), [])
        ax.invert_yaxis()
        ax.set_xlabel(xlabel, fontsize=7.1)
        ax.set_title(title, loc="left", fontsize=8.4)

    habitat_panel(
        axes[0], "calibration_slope", "slope_q1", "slope_q3",
        "A  Habitat effect scaling", "Effect-calibration slope",
        (-.12, 1.05), 1, True,
    )
    habitat_panel(
        axes[1], "direction_agreement", "direction_q1", "direction_q3",
        "B  Habitat direction", "Direction agreement",
        (.42, 1.02), .5, False,
    )

    ax = axes[2]
    band_order = ["<=0.1", "0.1-0.3", "0.3-0.6", ">0.6"]
    positions = np.arange(len(band_order))
    for method in METHODS:
        block = (
            magnitude.loc[magnitude.prediction_method.eq(method)]
            .set_index("effect_magnitude_band")
            .reindex(band_order)
        )
        ax.plot(
            positions, block.direction_median, marker="o", ms=3.6, lw=1.05,
            color=METHOD_COLORS[method], label=method,
        )
        ax.fill_between(
            positions, block.direction_q1, block.direction_q3,
            color=METHOD_COLORS[method], alpha=.12,
        )
    ax.axhline(.5, color="#777777", lw=.7, ls=":")
    ax.set_xticks(positions, band_order, fontsize=6.3)
    ax.set_ylim(.42, 1.02)
    ax.set_xlabel("Absolute WGS effect band", fontsize=7.4)
    ax.set_ylabel("Direction agreement", fontsize=7.4)
    ax.set_title("C  WGS effect magnitude", loc="left", fontsize=8.4)

    for ax in axes:
        ax.grid(color="#E6E6E6", lw=.45)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=6.3)
    handles = [
        Line2D([0], [0], marker="o", color=METHOD_COLORS[method], lw=0,
               markersize=4.6, label=method)
        for method in METHODS
    ]
    handles.append(
        Line2D([0], [0], marker="o", markerfacecolor="white",
               markeredgecolor="#555555", lw=0, markersize=4.6,
               label="Open: one contrast")
    )
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(.5, .005),
        ncol=5, frameon=False, fontsize=6.7, handletextpad=.3, columnspacing=.8,
    )
    fig.suptitle(
        "Coverage-conditioned effect recovery within KOs predicted by each method",
        fontsize=9.3, y=.995,
    )
    fig.tight_layout(rect=(0, .075, 1, .965), w_pad=.8)
    save(fig, "supp_figure_14_predicted_ko_direction_sensitivity.pdf")


def plot_nsti_supplement(nsti: pd.DataFrame, associations: pd.DataFrame) -> None:
    """Render the complete overall-NSTI audit without the imbalance diagnostic."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55))
    specifications = [
        ("calibration_slope", "A  Effect scaling", "Effect-calibration slope", 1),
        ("effect_ece", "B  Total calibration error", "Effect-ECE", 0),
        ("direction_agreement", "C  Effect direction", "KO direction agreement", .5),
    ]
    for ax, (ycol, title, ylabel, reference) in zip(axes, specifications):
        data = nsti[["median_weighted_nsti", ycol]].dropna()
        ax.scatter(data.median_weighted_nsti, data[ycol],
                   color=METHOD_COLORS["PICRUSt2"], s=22,
                   edgecolor="white", linewidth=.35, zorder=3)
        ax.axhline(reference, color="#999999", lw=.7, ls=(0, (4, 3)))
        coefficient = np.polyfit(data.median_weighted_nsti, data[ycol], 1)
        grid = np.linspace(data.median_weighted_nsti.min(), data.median_weighted_nsti.max(), 100)
        ax.plot(grid, coefficient[0] * grid + coefficient[1],
                color=METHOD_COLORS["PICRUSt2"], alpha=.28, lw=.9)
        row = associations.loc[
            associations.x_metric.eq("median_weighted_nsti")
            & associations.y_metric.eq(ycol)
        ].iloc[0]
        ax.text(
                .97, .95,
                f"rho={row.spearman_rho:.2f}\n"
                f"95% CI [{row.fisher_z_approximate_ci_low:.2f}, "
                f"{row.fisher_z_approximate_ci_high:.2f}]\n"
                f"P={row.pvalue_descriptive_unadjusted:.3f}; n={int(row.n_contrasts)}",
                transform=ax.transAxes, ha="right", va="top", fontsize=6.1,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .8, "pad": .7})
        ax.set_title(title, loc="left", fontsize=8.2)
        ax.set_xlabel("Overall reference distance\n(median weighted NSTI)", fontsize=6.8)
        ax.set_ylabel(ylabel, fontsize=6.8)
        ax.grid(color="#E6E6E6", lw=.45)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=6.2)
    fig.tight_layout(w_pad=1.1)
    save(fig, "supp_figure_13_nsti_complete.pdf")


def plot_prior_sensitivity(
    prior: pd.DataFrame,
    repeats: pd.DataFrame,
    agreement: pd.DataFrame,
) -> None:
    study = prior.groupby(["study_id", "n_reference_samples"], as_index=False).spearman_r.median()
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.0))
    per_repeat = repeats.groupby("repeat_id").study_median_spearman.median()
    axes[0].scatter(
        np.arange(1, len(per_repeat) + 1), per_repeat.to_numpy(float),
        s=8, color=PRIOR_COLOR, alpha=.45, edgecolor="none",
    )
    axes[0].axhline(per_repeat.median(), color=PRIOR_COLOR, lw=1.2)
    axes[0].fill_between(
        [1, len(per_repeat)], per_repeat.quantile(.25), per_repeat.quantile(.75),
        color=PRIOR_COLOR, alpha=.13,
    )
    axes[0].set_xlabel("Fixed three-sample draw", fontsize=7)
    axes[0].set_ylabel("Median across study blocks", fontsize=7)
    axes[0].text(.02, .98, "A", transform=axes[0].transAxes,
                 va="top", ha="left", fontsize=8, weight="bold")
    for k, xpos in [(1, 0), (3, 1)]:
        values = study.loc[study.n_reference_samples.eq(k), "spearman_r"]
        axes[1].scatter(np.full(len(values), xpos) + np.random.default_rng(k).uniform(-.08, .08, len(values)),
                        values, s=8, color=PRIOR_COLOR, alpha=.35)
        axes[1].boxplot(values, positions=[xpos], widths=.35, showfliers=False,
                        boxprops={"color": PRIOR_COLOR}, medianprops={"color": PRIOR_COLOR})
    axes[1].set_xticks([0, 1], ["1 sample", "3 samples"])
    axes[1].set_ylabel("Study-median held-out Spearman ρ", fontsize=7)
    axes[1].text(.02, .98, "B", transform=axes[1].transAxes,
                 va="top", ha="left", fontsize=8, weight="bold")
    for _, block in study.groupby("study_id"):
        axes[2].plot(block.n_reference_samples, block.spearman_r,
                     color=PRIOR_COLOR, alpha=.18, lw=.7)
    curve = study.groupby("n_reference_samples").spearman_r.agg(
        median="median", q1=lambda x: x.quantile(.25), q3=lambda x: x.quantile(.75)).reset_index()
    # The exact percentage differs by study; k is retained as the transparent
    # sensitivity coordinate and the caption states the 10% cap.
    axes[2].plot(curve.n_reference_samples, curve["median"], color=PRIOR_COLOR, lw=1.5)
    axes[2].fill_between(curve.n_reference_samples, curve.q1, curve.q3, color=PRIOR_COLOR, alpha=.15)
    for method in ["PICRUSt2", "Tax4Fun2"]:
        value = agreement.loc[agreement.prediction_method.eq(method), "ordinary_sample_spearman_median"].median()
        axes[2].axhline(value, color=METHOD_COLORS[method], lw=.8, ls=(0, (4, 3)), label=method)
    axes[2].set_xlabel("Fixed reference-panel size k (up to 10% per study)", fontsize=7)
    axes[2].set_ylabel("Median held-out Spearman ρ", fontsize=7); axes[2].legend(frameon=False, fontsize=6)
    axes[2].text(.02, .98, "C", transform=axes[2].transAxes,
                 va="top", ha="left", fontsize=8, weight="bold")
    for ax in axes:
        ax.grid(axis="y", color="#E6E6E6", lw=.5); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=6.5)
    fig.tight_layout(w_pad=1.0)
    save(fig, "supp_figure_04_fixed_study_prior_curve.pdf")


def plot_prevalence(prevalence: pd.DataFrame) -> None:
    order = ["0-25%", "25-50%", "50-75%", "75-100%"]
    fig, ax = plt.subplots(figsize=(3.45, 2.8))
    for method in METHODS:
        block = prevalence.loc[prevalence.prediction_method.eq(method)].set_index("wgs_prevalence_band").reindex(order)
        x = np.arange(len(order))
        ax.plot(x, block.direction_median, marker="o", ms=3.5, color=METHOD_COLORS[method], lw=1, label=method)
        ax.fill_between(x, block.direction_q1, block.direction_q3, color=METHOD_COLORS[method], alpha=.12)
    ax.axhline(.5, color="#777777", lw=.6, ls=":")
    ax.set_xticks(np.arange(len(order)), order); ax.set_xlabel("WGS sample prevalence", fontsize=7)
    ax.set_ylabel("KO direction agreement", fontsize=7); ax.legend(frameon=False, fontsize=6)
    ax.grid(color="#E6E6E6", lw=.5); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=6.5)
    fig.tight_layout(); save_preview(fig, "exploratory_ko_prevalence.pdf")


def plot_level2(level2: pd.DataFrame) -> None:
    summary = level2.groupby(["level1", "level2", "prediction_method"], as_index=False).agg(
        direction_median=("direction_agreement", "median"), n_contrasts=("contrast_id", "nunique"))
    categories = (summary[["level1", "level2"]].drop_duplicates().sort_values(["level1", "level2"]))
    order = categories.level2.tolist()
    fig, axes = plt.subplots(1, 4, figsize=(10.5, max(6, .18 * len(order))), sharey=True)
    for ax, method in zip(axes, METHODS):
        block = summary.loc[summary.prediction_method.eq(method)].set_index("level2").reindex(order)
        ax.scatter(block.direction_median, np.arange(len(order)), color=METHOD_COLORS[method], s=12)
        ax.axvline(.5, color="#777777", lw=.5, ls=":"); ax.set_xlim(0, 1)
        ax.set_title(method, fontsize=8); ax.set_xlabel("Direction agreement", fontsize=6.5)
        ax.grid(axis="x", color="#E8E8E8", lw=.4); ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(np.arange(len(order)), order, fontsize=5.4); axes[0].invert_yaxis()
    fig.tight_layout(w_pad=.8); save(fig, "supp_figure_11_kegg_category.pdf")


def plot_metric_decoupling(
    blocks: pd.DataFrame,
    associations: pd.DataFrame,
    filename: str = "metric_decoupling_main_single_column.png",
    output_dir: Path = PREVIEW_FIGURES,
) -> Path:
    """Render the primary KO-effect comparison at a single-column width."""
    x_metrics = [
        ("ordinary_sample_spearman_median", "Ordinary profile agreement"),
        ("residualized_sample_spearman_median", "Residualized profile agreement"),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.55), sharey=True)
    for row, (ax, (x, panel_label)) in enumerate(zip(axes, x_metrics)):
        for method in METHODS:
            one = blocks.loc[blocks.prediction_method.eq(method)]
            ax.scatter(
                one[x], one.effect_size_spearman, s=10, color=METHOD_COLORS[method],
                alpha=.78, edgecolor="white", linewidth=.2, zorder=3,
            )
            coefficient = np.polyfit(one[x], one.effect_size_spearman, 1)
            xx = np.linspace(one[x].min(), one[x].max(), 40)
            ax.plot(xx, np.polyval(coefficient, xx), color=METHOD_COLORS[method],
                    lw=.52, alpha=.27, zorder=2)
        ax.axhline(0, color="#666666", lw=.55, ls=(0, (3, 2)), zorder=1)
        ax.text(.985, 0, "reference = 0", transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=4.3, color="#5A5A5A")
        result = associations.loc[
            associations.profile_metric.eq(x)
            & associations.effect_metric.eq("effect_size_spearman")
        ].iloc[0]
        ax.text(
            .04, .84,
            (
                f"adjusted r = {result.method_adjusted_rank_r:+.2f}\n"
                f"95% CI [{result.cluster_bootstrap_ci_low:+.2f}, "
                f"{result.cluster_bootstrap_ci_high:+.2f}]"
            ),
            transform=ax.transAxes, ha="left", va="top", fontsize=4.8,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .82, "pad": .7},
        )
        ax.text(-.12, 1.025, "AB"[row], transform=ax.transAxes,
                ha="left", va="bottom", fontsize=6.5, weight="bold")
        ax.set_title(panel_label, fontsize=6.0, weight="bold", pad=5)
        ax.set_xlabel("Median sample-wise Spearman ρ", fontsize=5.2)
        ax.set_ylim(-.08, .75)
        ax.grid(color="#E7E7E7", lw=.35)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=4.7, width=.5, length=2.2)
        ax.set_ylabel("KO effect-size Spearman ρ", fontsize=5.2)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=METHOD_COLORS[method],
               markeredgecolor="white", markersize=3.5, label=method)
        for method in METHODS
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .998),
               ncol=4, frameon=False, fontsize=4.7, handletextpad=.2, columnspacing=.65)
    fig.tight_layout(rect=(.02, .01, 1, .925), h_pad=.75)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / filename
    soften_axis_lines(fig)
    fig.savefig(output, dpi=450, bbox_inches="tight", facecolor="white")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    if SHOW_INLINE:
        from IPython.display import display
        display(fig)
    plt.close(fig)
    return output


def plot_metric_decoupling_supplement(
    blocks: pd.DataFrame,
    associations: pd.DataFrame,
    filename: str = "metric_decoupling_supplement.pdf",
    output_dir: Path = PREVIEW_FIGURES,
) -> Path:
    """Render the expanded eight-comparison diagnostic at full page width."""
    x_metrics = [
        ("ordinary_sample_spearman_median", "Ordinary Spearman ρ"),
        ("residualized_sample_spearman_median", "Residualized Spearman ρ"),
    ]
    outcomes = [
        ("calibration_slope", "Calibration slope", 1.0, "ideal = 1"),
        ("effect_ece", "Effect-ECE", 0.0, "ideal = 0"),
        ("absolute_calibration_intercept", "|Calibration intercept|", 0.0, "ideal = 0"),
        ("direction_agreement", "Directional agreement", 0.5, "reference = 0.5"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(7.1, 3.7), squeeze=False)
    letters = iter("ABCDEFGH")
    for row, (x, x_label) in enumerate(x_metrics):
        for col, (y, title, reference, reference_label) in enumerate(outcomes):
            ax = axes[row, col]
            for method in METHODS:
                one = blocks.loc[blocks.prediction_method.eq(method)]
                ax.scatter(one[x], one[y], s=9, color=METHOD_COLORS[method], alpha=.75,
                           edgecolor="white", linewidth=.2, zorder=3)
                coefficient = np.polyfit(one[x], one[y], 1)
                xx = np.linspace(one[x].min(), one[x].max(), 40)
                ax.plot(xx, np.polyval(coefficient, xx), color=METHOD_COLORS[method],
                        lw=.5, alpha=.25, zorder=2)
            ax.axhline(reference, color="#666666", lw=.5, ls=(0, (3, 2)), zorder=1)
            ax.text(.98, reference, reference_label, transform=ax.get_yaxis_transform(),
                    ha="right", va="bottom", fontsize=4.2, color="#5A5A5A")
            result = associations.loc[
                associations.profile_metric.eq(x) & associations.effect_metric.eq(y)
            ].iloc[0]
            qvalue = result.qvalue_bh_eight_supplementary_associations
            q_text = "q < 0.001" if qvalue < .001 else f"q = {qvalue:.3f}"
            ax.text(.035, .96, f"r = {result.method_adjusted_rank_r:+.2f}\n{q_text}",
                    transform=ax.transAxes, ha="left", va="top", fontsize=4.7,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": .78, "pad": .6})
            ax.text(-.16, 1.02, next(letters), transform=ax.transAxes,
                    fontsize=6.3, weight="bold", va="bottom")
            if row == 0:
                ax.set_title(title, fontsize=6.2, weight="bold", pad=5)
            ax.set_xlabel(x_label, fontsize=4.8)
            ax.grid(color="#E7E7E7", lw=.35)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=4.6, width=.5, length=2)
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=METHOD_COLORS[method],
               markeredgecolor="white", markersize=3.5, label=method)
        for method in METHODS
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .998), ncol=4,
               frameon=False, fontsize=5.3, handletextpad=.25, columnspacing=1.0)
    fig.tight_layout(rect=(.01, .01, 1, .93), h_pad=.8, w_pad=.65)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / filename
    soften_axis_lines(fig)
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    fig.savefig(output.with_suffix(".png"), dpi=350, bbox_inches="tight", facecolor="white")
    if SHOW_INLINE:
        from IPython.display import display
        display(fig)
    plt.close(fig)
    return output


def plot_effect_correlation_vs_profile_agreement(
    blocks: pd.DataFrame,
    association: pd.DataFrame,
    filename: str = "exploratory_effect_correlation_vs_profile_agreement.pdf",
    output_dir: Path = PREVIEW_FIGURES,
) -> Path:
    """Compare ordinary and residualized profile agreement with effect correlation."""
    x_metrics = [
        ("ordinary_sample_spearman_median", "Ordinary profile agreement"),
        ("residualized_sample_spearman_median", "Residualized profile agreement"),
    ]
    y = "effect_size_spearman"
    require(
        all(x in blocks for x, _ in x_metrics) and y in blocks,
        "exploratory effect-correlation columns are missing",
    )
    require(len(blocks) == 56, "exploratory comparison must contain 56 blocks")

    fig, axes = plt.subplots(2, 1, figsize=(3.45, 5.0), sharey=True)
    for row, (ax, (x, panel_title)) in enumerate(zip(axes, x_metrics)):
        for method in METHODS:
            one = blocks.loc[blocks.prediction_method.eq(method)].sort_values(x)
            ax.scatter(
                one[x], one[y], s=16, color=METHOD_COLORS[method], alpha=.82,
                edgecolor="white", linewidth=.3, zorder=3,
            )
            coefficient = np.polyfit(one[x], one[y], 1)
            xx = np.linspace(one[x].min(), one[x].max(), 50)
            ax.plot(
                xx, np.polyval(coefficient, xx), color=METHOD_COLORS[method],
                lw=.65, alpha=.28, zorder=2,
            )

        ax.axhline(0, color="#777777", lw=.6, ls=(0, (3, 2)), zorder=1)
        result = association.loc[association.profile_metric.eq(x)].iloc[0]
        ax.text(
            .035, .965,
            (
                f"method-adjusted r = {result.method_adjusted_rank_r:+.2f}\n"
                f"study-bootstrap 95% CI "
                f"[{result.cluster_bootstrap_ci_low:+.2f}, "
                f"{result.cluster_bootstrap_ci_high:+.2f}]"
            ),
            transform=ax.transAxes, ha="left", va="top", fontsize=5.3,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .84, "pad": .7},
        )
        ax.text(-.11, 1.02, "AB"[row], transform=ax.transAxes,
                fontsize=6.6, weight="bold", va="bottom")
        ax.set_title(panel_title, fontsize=6.4, weight="bold", pad=5)
        ax.set_xlabel("Median sample-wise Spearman ρ", fontsize=5.8)
        ax.set_ylabel("KO effect-size Spearman ρ", fontsize=5.8)
        ax.set_ylim(-.1, 1.02)
        if x == "ordinary_sample_spearman_median":
            ax.set_xlim(0, 1)
        else:
            ax.set_xlim(-.05, .35)
        ax.grid(color="#E7E7E7", lw=.4)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=5.2, width=.5, length=2.2)

    handles = [
        Line2D(
            [0], [0], marker="o", color="none",
            markerfacecolor=METHOD_COLORS[method], markeredgecolor="white",
            markersize=4.0, label=method,
        )
        for method in METHODS
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(.5, .992),
        ncol=4, frameon=False, fontsize=5.2, handletextpad=.25,
        columnspacing=.75,
    )
    fig.suptitle(
        "Profile agreement versus KO effect-size correlation",
        fontsize=7.1, weight="bold", y=.955,
    )
    fig.tight_layout(rect=(.02, .01, 1, .91), h_pad=.9)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / filename
    soften_axis_lines(fig)
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    fig.savefig(output.with_suffix(".png"), dpi=450, bbox_inches="tight", facecolor="white")
    if SHOW_INLINE:
        from IPython.display import display
        display(fig)
    plt.close(fig)
    return output


def plot_paired_association_differences(
    differences: pd.DataFrame,
    filename: str = "exploratory_paired_association_differences.pdf",
    output_dir: Path = PREVIEW_FIGURES,
    title: str = "Direct paired test: is residualized agreement more informative?",
) -> Path:
    """Forest plot of the paired residualized-minus-ordinary association test."""
    order = [
        "effect_size_spearman",
        "calibration_slope",
        "direction_agreement",
        "effect_ece",
        "absolute_calibration_intercept",
    ]
    labels = {
        "effect_size_spearman": "KO effect-size Spearman",
        "calibration_slope": "Calibration slope",
        "direction_agreement": "Direction agreement",
        "effect_ece": "Effect-ECE (lower is better)",
        "absolute_calibration_intercept": "|Calibration intercept| (lower is better)",
    }
    require(set(differences.effect_metric) == set(order),
            "paired association-difference outcomes changed")
    plot = differences.set_index("effect_metric").loc[order].reset_index()
    y = np.arange(len(plot))[::-1]
    estimate = plot.oriented_delta_r.to_numpy(float)
    low = plot.paired_bootstrap_oriented_ci_low.to_numpy(float)
    high = plot.paired_bootstrap_oriented_ci_high.to_numpy(float)

    fig, ax = plt.subplots(figsize=(4.8, 2.65))
    ax.axvline(0, color="#666666", lw=.75, ls=(0, (3, 2)), zorder=1)
    ax.errorbar(
        estimate, y,
        xerr=np.vstack([estimate - low, high - estimate]),
        fmt="o", color="#315D7C", ecolor="#7E9AAF", elinewidth=1.1,
        capsize=2.2, markersize=4.8, markeredgecolor="white",
        markeredgewidth=.45, zorder=3,
    )
    for row_y, value, upper, supported in zip(
        y, estimate, high, plot.residual_more_informative_95ci
    ):
        ax.text(
            upper + .025, row_y,
            f"{value:+.2f}" + ("*" if bool(supported) else ""),
            ha="left", va="center", fontsize=6.3,
            weight="bold" if bool(supported) else "normal",
        )

    ax.set_yticks(y, [labels[name] for name in order], fontsize=6.5)
    ax.set_xlabel(
        "Oriented association gain after residualization, Δr\n"
        "positive values favor residualized agreement",
        fontsize=6.5,
    )
    ax.set_title(title, fontsize=7.5, weight="bold", pad=7)
    ax.grid(axis="x", color="#E7E7E7", lw=.45)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="x", labelsize=5.8, width=.5, length=2.2)
    ax.tick_params(axis="y", length=0)
    xmin = min(-.1, float(low.min()) - .05)
    xmax = max(.1, float(high.max()) + .17)
    ax.set_xlim(xmin, xmax)
    fig.text(
        .01, .005,
        "Points are paired Δr estimates; bars are 95% source-study bootstrap CIs. "
        "For error metrics, signs are reversed so positive always means better alignment "
        "with effect recovery. * CI excludes zero.",
        ha="left", va="bottom", fontsize=5.1, color="#555555",
    )
    fig.tight_layout(rect=(0, .075, 1, 1))
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / filename
    soften_axis_lines(fig)
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    fig.savefig(output.with_suffix(".png"), dpi=450, bbox_inches="tight", facecolor="white")
    if SHOW_INLINE:
        from IPython.display import display
        display(fig)
    plt.close(fig)
    return output


def plot_selected_extended_association_gain(
    differences: pd.DataFrame,
    filename: str,
    title: str,
    output_dir: Path = PREVIEW_FIGURES,
    paper_format: bool = False,
) -> Path:
    """Render one extended residualized-minus-comparator forest plot."""
    order = [
        "rank_effect_spearman",
        "direction_agreement",
        "ko_effect_mae",
        "calibration_slope_absolute_error",
        "binned_weighted_pearson_r",
        "binned_dispersion_log_absolute_error",
        "binned_conditional_mean_absolute_gap",
        "absolute_calibration_intercept",
    ]
    labels = {
        "rank_effect_spearman": "KO effect-size Spearman",
        "direction_agreement": "Direction agreement",
        "ko_effect_mae": "Individual-KO MAE",
        "calibration_slope_absolute_error": "Calibration-slope accuracy",
        "binned_weighted_pearson_r": "   - pattern correlation ($r_w$)",
        "binned_dispersion_log_absolute_error": "   - scale accuracy ($R_s$)",
        "binned_conditional_mean_absolute_gap": "Effect-ECE",
        "absolute_calibration_intercept": "|Calibration intercept|",
    }
    require(set(order).issubset(set(differences.effect_metric)),
            "selected extended association outcomes are incomplete")
    plot = differences.set_index("effect_metric").loc[order].reset_index()
    y = np.arange(len(order))[::-1]
    estimate = plot.oriented_delta_r.to_numpy(float)
    low = plot.paired_bootstrap_oriented_ci_low.to_numpy(float)
    high = plot.paired_bootstrap_oriented_ci_high.to_numpy(float)

    fig, ax = plt.subplots(figsize=(4.05, 3.25) if paper_format else (5.25, 3.65))
    # Calibration slope is the parent diagnostic; pattern correlation and
    # scale accuracy are its two multiplicative components.  Keep the three
    # rows in one restrained visual group rather than presenting the
    # components as additional stand-alone outcomes.
    ax.axhspan(1.55, 4.45, color="#EEF4F8", alpha=.9, zorder=0)
    ax.axvline(0, color="#687B8B", lw=.8, ls=(0, (3, 2)), zorder=1)
    component_metrics = {
        "binned_weighted_pearson_r",
        "binned_dispersion_log_absolute_error",
    }
    for index, metric in enumerate(order):
        is_component = metric in component_metrics
        ax.errorbar(
            estimate[index], y[index],
            xerr=np.array([[estimate[index] - low[index]],
                           [high[index] - estimate[index]]]),
            fmt="o", color="#315D7C", ecolor="#86A2B7",
            elinewidth=.85 if is_component else 1.15,
            capsize=1.8 if is_component else 2.3,
            markersize=3.7 if is_component else 4.8,
            markeredgecolor="white", markeredgewidth=.45,
            alpha=.82 if is_component else 1.0, zorder=3,
        )
    for row_y, value, upper, supported in zip(
        y, estimate, high, plot.residual_more_informative_95ci
    ):
        ax.text(
            upper + .035, row_y,
            ("0.00" if abs(value) < .005 else f"{value:+.2f}")
            + ("*" if bool(supported) else ""),
            ha="left", va="center", fontsize=6.3,
            weight="bold" if bool(supported) else "normal",
        )
    # Separate direct effect-recovery outcomes from calibration diagnostics.
    ax.axhline(4.5, color="#D8DEE3", lw=.7, zorder=0)
    ax.set_yticks(y, [labels[name] for name in order], fontsize=6.4)
    for metric, tick_label in zip(order, ax.get_yticklabels()):
        if metric in component_metrics:
            tick_label.set_fontsize(5.5)
            tick_label.set_color("#5C6F7A")
    ax.set_xlabel(
        "Association difference, Δr\n(positive favors residualized)",
        fontsize=6.5,
    )
    if not paper_format:
        ax.set_title(title, loc="left", fontsize=8.2, weight="bold", pad=7)
    ax.grid(axis="x", color="#E4E9ED", lw=.5)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="x", labelsize=5.8, width=.5, length=2.2)
    ax.tick_params(axis="y", length=0)
    xmin = min(-.15, float(low.min()) - .07)
    xmax = max(.15, float(high.max()) + .17)
    ax.set_xlim(xmin, xmax)
    if paper_format:
        fig.tight_layout(rect=(.01, .01, 1, 1))
    else:
        fig.text(
            .01, .005,
            "Points are paired Δr estimates; bars are 95% source-study bootstrap CIs. "
            "Error outcomes are sign-reversed so positive always favors residualized "
            "agreement. Pattern and scale are components of the calibration slope. "
            "* CI excludes zero.",
            ha="left", va="bottom", fontsize=5.0, color="#555555",
        )
        fig.tight_layout(rect=(.01, .075, 1, 1))
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / filename
    soften_axis_lines(fig)
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    fig.savefig(output.with_suffix(".png"), dpi=450, bbox_inches="tight", facecolor="white")
    if SHOW_INLINE:
        from IPython.display import display
        display(fig)
    plt.close(fig)
    return output


def plot_selected_extended_association_support(
    differences: pd.DataFrame,
    filename: str = "figure_05_residualized_association_gain.pdf",
    output_dir: Path = FIGURES,
) -> Path:
    """Plot paired-bootstrap support for residualized over ordinary agreement."""
    order = [
        "rank_effect_spearman",
        "direction_agreement",
        "ko_effect_mae",
        "calibration_slope_absolute_error",
        "binned_weighted_pearson_r",
        "binned_dispersion_log_absolute_error",
    ]
    labels = {
        "rank_effect_spearman": "KO effect-size Spearman",
        "direction_agreement": "Direction agreement",
        "ko_effect_mae": "Individual-KO MAE",
        "calibration_slope_absolute_error": "Calibration-slope accuracy",
        "binned_weighted_pearson_r": "   - pattern correlation ($r_w$)",
        "binned_dispersion_log_absolute_error": "   - scale accuracy ($R_s$)",
    }
    required = "paired_bootstrap_support_residual_more_informative"
    require(required in differences.columns, "paired-bootstrap support is unavailable")
    require(set(order).issubset(set(differences.effect_metric)),
            "selected association-support outcomes are incomplete")
    plot = differences.set_index("effect_metric").loc[order].reset_index()
    support = plot[required].to_numpy(float)
    y = np.arange(len(order))[::-1]

    fig, ax = plt.subplots(figsize=(4.05, 2.75))
    # The slope and its two multiplicative components remain one visual group.
    ax.axhspan(-.45, 2.45, color="#EEF4F8", alpha=.9, zorder=0)
    ax.axvline(.5, color="#687B8B", lw=.8, ls=(0, (3, 2)), zorder=1)
    component_metrics = {
        "binned_weighted_pearson_r",
        "binned_dispersion_log_absolute_error",
    }
    for index, metric in enumerate(order):
        is_component = metric in component_metrics
        ax.hlines(
            y[index], .5, support[index], color="#86A2B7",
            lw=.9 if is_component else 1.35,
            alpha=.72 if is_component else 1.0, zorder=2,
        )
        ax.scatter(
            support[index], y[index], color="#315D7C",
            s=17 if is_component else 27,
            edgecolor="white", linewidth=.45,
            alpha=.82 if is_component else 1.0, zorder=3,
        )
        ax.text(
            min(support[index] + .025, .985), y[index],
            f"{100 * support[index]:.1f}%",
            ha="left" if support[index] < .955 else "right",
            va="center", fontsize=6.2,
            weight="bold" if support[index] >= .975 else "normal",
        )
    ax.axhline(2.5, color="#D8DEE3", lw=.7, zorder=0)
    ax.set_yticks(y, [labels[name] for name in order], fontsize=6.4)
    for metric, tick_label in zip(order, ax.get_yticklabels()):
        if metric in component_metrics:
            tick_label.set_fontsize(5.5)
            tick_label.set_color("#5C6F7A")
    ax.set_xlim(.45, 1.01)
    ax.set_xticks([.5, .6, .7, .8, .9, 1.0],
                  ["50%", "60%", "70%", "80%", "90%", "100%"])
    ax.set_xlabel(
        "Paired-bootstrap support for residualized agreement\n"
        "(50% = no consistent advantage)",
        fontsize=6.5,
    )
    ax.grid(axis="x", color="#E4E9ED", lw=.5)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="x", labelsize=5.8, width=.5, length=2.2)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout(rect=(.01, .01, 1, 1))
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / filename
    soften_axis_lines(fig)
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    fig.savefig(output.with_suffix(".png"), dpi=450, bbox_inches="tight", facecolor="white")
    if SHOW_INLINE:
        from IPython.display import display
        display(fig)
    plt.close(fig)
    return output


def plot_selected_extended_association_comparison(
    associations: pd.DataFrame,
    differences: pd.DataFrame,
    filename: str = "figure_05_residualized_association_gain.pdf",
    output_dir: Path = FIGURES,
) -> Path:
    """Compare ordinary and residualized effect associations with paired CIs."""
    order = [
        "rank_effect_spearman",
        "direction_agreement",
        "ko_effect_mae",
        "calibration_slope_absolute_error",
        "binned_weighted_pearson_r",
        "binned_dispersion_log_absolute_error",
    ]
    labels = {
        "rank_effect_spearman": "KO effect-size Spearman",
        "direction_agreement": "Direction agreement",
        "ko_effect_mae": "Individual-KO MAE",
        "calibration_slope_absolute_error": "Calibration-slope accuracy",
        "binned_weighted_pearson_r": "   - pattern correlation ($r_w$)",
        "binned_dispersion_log_absolute_error": "   - scale-ratio accuracy ($R_s$)",
    }
    profile_styles = [
        ("ordinary_sample_spearman_median", "Ordinary", "#9CA6AD", "o"),
        ("residualized_sample_spearman_median", "Residualized", "#315D7C", "D"),
    ]
    require(set(order).issubset(set(differences.effect_metric)),
            "selected association-comparison outcomes are incomplete")
    orientation = differences.set_index("effect_metric")[
        "effect_metric_orientation"
    ].to_dict()
    significant = differences.set_index("effect_metric")[
        "residual_more_informative_95ci"
    ].to_dict()
    indexed = associations.set_index(["profile_metric", "effect_metric"])
    y = np.arange(len(order))[::-1]

    fig, ax = plt.subplots(figsize=(4.10, 3.02))
    ax.axhspan(-.48, 2.48, color="#EEF4F8", alpha=.9, zorder=0)
    ax.axhline(2.5, color="#D8DEE3", lw=.7, zorder=0)
    ax.axvline(0, color="#687B8B", lw=.75, ls=(0, (3, 2)), zorder=1)

    offsets = {"Ordinary": -.105, "Residualized": .105}
    for index, metric in enumerate(order):
        point_values = {}
        for profile_metric, display_name, color, marker in profile_styles:
            row = indexed.loc[(profile_metric, metric)]
            sign = 1.0 if orientation[metric] == "higher_is_better" else -1.0
            estimate = sign * float(row.method_adjusted_rank_r)
            if sign > 0:
                low = float(row.paired_source_study_bootstrap_ci_low)
                high = float(row.paired_source_study_bootstrap_ci_high)
            else:
                low = -float(row.paired_source_study_bootstrap_ci_high)
                high = -float(row.paired_source_study_bootstrap_ci_low)
            yy = y[index] + offsets[display_name]
            is_component = metric in {
                "binned_weighted_pearson_r",
                "binned_dispersion_log_absolute_error",
            }
            ax.errorbar(
                estimate,
                yy,
                xerr=[[estimate - low], [high - estimate]],
                fmt=marker,
                ms=3.6 if is_component else 4.5,
                color=color,
                ecolor=color,
                elinewidth=.75 if is_component else 1.0,
                capsize=1.7,
                capthick=.65,
                markeredgecolor="white",
                markeredgewidth=.35,
                alpha=.88 if is_component else 1.0,
                zorder=3,
            )
            point_values[display_name] = estimate
        ax.plot(
            [point_values["Ordinary"], point_values["Residualized"]],
            [y[index] + offsets["Ordinary"], y[index] + offsets["Residualized"]],
            color="#C7CED3", lw=.65, zorder=1,
        )
        if bool(significant[metric]):
            ax.text(1.025, y[index], "*", ha="center", va="center",
                    fontsize=8.0, weight="bold", color="#315D7C")

    ax.set_yticks(y, [labels[name] for name in order], fontsize=6.3)
    for metric, tick_label in zip(order, ax.get_yticklabels()):
        if metric in {
            "binned_weighted_pearson_r",
            "binned_dispersion_log_absolute_error",
        }:
            tick_label.set_fontsize(5.4)
            tick_label.set_color("#5C6F7A")
    ax.set_xlim(-1.02, 1.07)
    ax.set_xticks([-.8, -.4, 0, .4, .8])
    ax.set_xlabel(
        "Oriented association with effect recovery\n"
        "(higher = more informative)",
        fontsize=6.5,
    )
    ax.grid(axis="x", color="#E4E9ED", lw=.5)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="x", labelsize=5.8, width=.5, length=2.2)
    ax.tick_params(axis="y", length=0)
    handles = [
        Line2D([0], [0], marker=marker, lw=1.0, color=color,
               markerfacecolor=color, markeredgecolor="white", markersize=4.5,
               label=display_name)
        for _, display_name, color, marker in profile_styles
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 1.005),
              ncol=2, frameon=False, fontsize=6.0, handletextpad=.4,
              columnspacing=1.2)
    fig.tight_layout(rect=(.01, .01, .99, .94))
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / filename
    soften_axis_lines(fig)
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    fig.savefig(output.with_suffix(".png"), dpi=450, bbox_inches="tight", facecolor="white")
    if SHOW_INLINE:
        from IPython.display import display
        display(fig)
    plt.close(fig)
    return output


def plot_grouped_profile_effect_diagnostics(
    blocks: pd.DataFrame,
    associations: pd.DataFrame,
    calibration_associations: pd.DataFrame,
    filename: str = "exploratory_grouped_profile_effect_diagnostics.pdf",
    output_dir: Path = PREVIEW_FIGURES,
) -> Path:
    """Show two agreement summaries against effect and calibration outcomes."""
    profile_rows = [
        ("ordinary_sample_spearman_median", "Ordinary Spearman ρ"),
        ("residualized_sample_spearman_median", "Residualized Spearman ρ"),
    ]
    effect_outcomes = [
        ("rank_effect_spearman", "KO effect-size Spearman", 0.0, "reference = 0"),
        ("direction_agreement", "Directional agreement", 0.5, "reference = 0.5"),
        ("ko_effect_mae", "Individual-KO MAE", 0.0, "ideal = 0"),
    ]
    calibration_outcomes = [
        ("calibration_slope", "Calibration slope", 1.0, "ideal = 1"),
        ("effect_ece", "Effect-ECE", 0.0, "ideal = 0"),
        ("absolute_calibration_intercept", "|Calibration intercept|", 0.0, "ideal = 0"),
    ]
    sections = [
        ("Biological agreement", effect_outcomes, associations),
        ("Magnitude calibration", calibration_outcomes, calibration_associations),
    ]

    fig = plt.figure(figsize=(7.1, 6.65))
    grid = fig.add_gridspec(
        5, 3, height_ratios=(1, 1, .20, 1, 1),
        left=.085, right=.985, bottom=.06, top=.88,
        hspace=.52, wspace=.48,
    )
    axes = np.empty((4, 3), dtype=object)
    for plot_row, grid_row in enumerate((0, 1, 3, 4)):
        for col in range(3):
            axes[plot_row, col] = fig.add_subplot(grid[grid_row, col])
    section_axis = fig.add_subplot(grid[2, :])
    section_axis.axis("off")
    section_axis.text(
        .5, .5, "Magnitude calibration", ha="center", va="center",
        fontsize=6.5, weight="bold", color="#444444",
    )
    panel_index = 0
    for section_index, (_, outcomes, association_table) in enumerate(sections):
        for profile_row, (x, x_label) in enumerate(profile_rows):
            row = section_index * 2 + profile_row
            for col, (y_metric, title, reference, reference_label) in enumerate(outcomes):
                ax = axes[row, col]
                for method in METHODS:
                    one = blocks.loc[blocks.prediction_method.eq(method)].sort_values(x)
                    ax.scatter(
                        one[x], one[y_metric], s=10,
                        color=METHOD_COLORS[method], alpha=.75,
                        edgecolor="white", linewidth=.2, zorder=3,
                    )
                    coefficient = np.polyfit(one[x], one[y_metric], 1)
                    xx = np.linspace(one[x].min(), one[x].max(), 40)
                    ax.plot(
                        xx, np.polyval(coefficient, xx),
                        color=METHOD_COLORS[method], lw=.5, alpha=.25, zorder=2,
                    )
                ax.axhline(
                    reference, color="#666666", lw=.5,
                    ls=(0, (3, 2)), zorder=1,
                )
                ax.text(
                    .98, reference, reference_label,
                    transform=ax.get_yaxis_transform(),
                    ha="right", va="bottom", fontsize=4.2, color="#5A5A5A",
                )
                result = association_table.loc[
                    association_table.profile_metric.eq(x)
                    & association_table.effect_metric.eq(y_metric)
                ].iloc[0]
                if "paired_source_study_bootstrap_ci_low" in association_table:
                    statistic_text = (
                        f"r = {result.method_adjusted_rank_r:+.2f}\n"
                        f"95% CI [{result.paired_source_study_bootstrap_ci_low:+.2f}, "
                        f"{result.paired_source_study_bootstrap_ci_high:+.2f}]"
                    )
                else:
                    qvalue = result.qvalue_bh_eight_supplementary_associations
                    q_text = "q < 0.001" if qvalue < .001 else f"q = {qvalue:.3f}"
                    statistic_text = (
                        f"r = {result.method_adjusted_rank_r:+.2f}\n{q_text}"
                    )
                ax.text(
                    .035, .96, statistic_text, transform=ax.transAxes,
                    ha="left", va="top", fontsize=4.5,
                    bbox={
                        "facecolor": "white", "edgecolor": "none",
                        "alpha": .78, "pad": .6,
                    },
                )
                ax.text(
                    -.13, 1.02, chr(ord("A") + panel_index),
                    transform=ax.transAxes, fontsize=6.3,
                    weight="bold", va="bottom",
                )
                panel_index += 1
                if profile_row == 0:
                    ax.set_title(title, fontsize=6.2, weight="bold", pad=5)
                ax.set_xlabel(x_label, fontsize=4.8)
                ax.grid(color="#E7E7E7", lw=.35)
                ax.spines[["top", "right"]].set_visible(False)
                ax.tick_params(labelsize=4.6, width=.5, length=2)

    handles = [
        Line2D(
            [0], [0], marker="o", color="none",
            markerfacecolor=METHOD_COLORS[method], markeredgecolor="white",
            markersize=3.5, label=method,
        )
        for method in METHODS
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(.5, .985), ncol=4,
        frameon=False, fontsize=5.3, handletextpad=.25, columnspacing=1.0,
    )
    fig.suptitle(
        "Profile agreement versus biological-effect recovery",
        fontsize=8.2, weight="bold", y=.997,
    )
    fig.text(.5, .915, "Biological agreement", ha="center", va="center",
             fontsize=6.5, weight="bold", color="#444444")
    for row, label in enumerate(("Ordinary", "Residualized", "Ordinary", "Residualized")):
        position = axes[row, 0].get_position()
        fig.text(
            .025, (position.y0 + position.y1) / 2, label,
            ha="left", va="center", rotation=90,
            fontsize=6.3, weight="bold", color="#444444",
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / filename
    soften_axis_lines(fig)
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    fig.savefig(output.with_suffix(".png"), dpi=350, bbox_inches="tight", facecolor="white")
    if SHOW_INLINE:
        from IPython.display import display
        display(fig)
    plt.close(fig)
    return output


def latex_escape(value: str) -> str:
    return str(value).replace("&", "\\&").replace("_", "\\_")


def write_tables(
    metrics: pd.DataFrame,
    extended_blocks: pd.DataFrame,
    ko_error: pd.DataFrame,
    zero_effect: pd.DataFrame,
    permutation: pd.DataFrame,
    small_group_summary: pd.DataFrame,
    small_group_decoupling: pd.DataFrame,
) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    summary = metrics.groupby("prediction_method").agg(
        slope_median=("calibration_slope", "median"),
        slope_q1=("calibration_slope", lambda x: x.quantile(.25)),
        slope_q3=("calibration_slope", lambda x: x.quantile(.75)),
    ).reindex(METHODS)
    component_summary = extended_blocks.groupby("prediction_method").agg(
        bin_r_median=("binned_weighted_pearson_r", "median"),
        scale_ratio_median=("binned_wgs_to_predicted_sd_ratio", "median"),
    ).reindex(METHODS)
    error_summary = ko_error.groupby("prediction_method").agg(
        ko_mae_median=("ko_effect_mae", "median"),
        ko_mae_q1=("ko_effect_mae", lambda x: x.quantile(.25)),
        ko_mae_q3=("ko_effect_mae", lambda x: x.quantile(.75)),
    ).reindex(METHODS)
    direction_summary = extended_blocks.groupby("prediction_method").agg(
        direction_median=("direction_agreement", "median"),
        direction_q1=("direction_agreement", lambda x: x.quantile(.25)),
        direction_q3=("direction_agreement", lambda x: x.quantile(.75)),
    ).reindex(METHODS)
    summary = (
        summary.join(component_summary)
        .join(error_summary)
        .join(direction_summary)
    )
    lines = [
        "\\setlength{\\tabcolsep}{1.2pt}",
        "\\begin{tabular}{@{}lcccc@{}}", "\\toprule",
        "Method & Slope & \\shortstack{Components\\\\$r_w$ / $R_s$} "
        "& KO-MAE & \\shortstack{Direction\\\\agreement} \\\\", "\\midrule",
    ]
    for method, row in summary.iterrows():
        lines.append(
            f"{method} & {row.slope_median:.2f} [{row.slope_q1:.2f}--{row.slope_q3:.2f}] "
            f"& {row.bin_r_median:.2f} / {row.scale_ratio_median:.2f} "
            f"& {row.ko_mae_median:.2f} [{row.ko_mae_q1:.2f}--{row.ko_mae_q3:.2f}] "
            f"& {row.direction_median:.2f} [{row.direction_q1:.2f}--{row.direction_q3:.2f}] \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "effect_calibration_summary.tex").write_text("\n".join(lines) + "\n")

    # Keep the numerical audit compact and comparison-oriented: each panel is
    # one metric, each row is one contrast and the four methods are columns.
    # This avoids the difficult-to-read 52-row long form that repeats every
    # contrast once per method.
    lines = [
        "\\captionof{table}{Canonical effect-calibration values by biological contrast and prediction method. Panel A reports each calibration slope with its exact weighted bin-correlation and WGS-to-predicted scale-ratio decomposition; panels B--D report intercept, bin-level effect-ECE and individual-KO mean absolute error (KO-MAE). Intercept and effect-ECE are descriptive diagnostics without a benchmark-specific good/bad threshold. In panel D, Zero is the error obtained by predicting zero effect for every KO; $\\dagger$ marks a method value lower than that paired baseline and is descriptive, not a significance test.}",
        "\\label{tab:s-effect-detail}",
        "\\vspace{1mm}",
    ]
    contrast_order = metrics["contrast_id"].drop_duplicates().tolist()
    table_contrast_labels = {
        "han_river_summer_vs_winter_site_paired": "Han seasonal",
    }
    def formatted_values(
        frame: pd.DataFrame,
        contrast_id: str,
        column: str,
        signed: bool,
    ) -> list[str]:
        block = frame.loc[frame.contrast_id.eq(contrast_id)].set_index(
            "prediction_method"
        )
        values = []
        for method in METHODS:
            value = float(block.loc[method, column])
            if abs(value) < 0.0005:
                value = 0.0
            values.append(f"{value:+.3f}" if signed else f"{value:.3f}")
        return values

    def formatted_slope_components(contrast_id: str) -> list[str]:
        block = extended_blocks.loc[
            extended_blocks.contrast_id.eq(contrast_id)
        ].set_index("prediction_method")
        values = []
        for method in METHODS:
            row = block.loc[method]
            slope = float(row["calibration_slope"])
            if abs(slope) < 0.0005:
                slope = 0.0
            values.append(
                f"\\shortstack{{{slope:.3f}\\\\[-1pt]"
                f"{{\\tiny {row.binned_weighted_pearson_r:.3f}$\\times$"
                f"{row.binned_wgs_to_predicted_sd_ratio:.3f}}}}}"
            )
        return values

    def formatted_mae_and_zero(contrast_id: str) -> list[str]:
        block = ko_error.loc[
            ko_error.contrast_id.eq(contrast_id)
        ].set_index("prediction_method")
        zero_values = block.zero_effect_mae.to_numpy(float)
        require(
            np.allclose(zero_values, zero_values[0]),
            f"{contrast_id}: zero-effect MAE differs among methods",
        )
        zero_value = float(zero_values[0])
        values = []
        for method in METHODS:
            mae = float(block.loc[method, "ko_effect_mae"])
            marker = "$^{\\dagger}$" if mae < zero_value else ""
            values.append(f"{mae:.3f}{marker}")
        values.append(f"{zero_value:.3f}")
        return values

    lines.extend([
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.2pt}",
        "\\setlength{\\arrayrulewidth}{0.3pt}",
        "\\renewcommand{\\arraystretch}{0.96}",
        "\\begin{tabular}{@{}p{2.30cm}|rrrr|rrrr@{}}",
        "\\toprule",
        "Contrast & \\multicolumn{4}{c|}{\\textbf{A. Calibration slope decomposition}} & "
        "\\multicolumn{4}{c}{\\textbf{B. Calibration intercept}} \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(l){6-9}",
        " & PICRUSt2 & Tax4Fun2 & PanFP & MetGEMs "
        "& PICRUSt2 & Tax4Fun2 & PanFP & MetGEMs \\\\",
        "\\midrule",
    ])
    for contrast_id in contrast_order:
        label = table_contrast_labels.get(contrast_id, short_contrast(contrast_id))
        slope = formatted_slope_components(contrast_id)
        intercept = formatted_values(
            metrics, contrast_id, "calibration_intercept", True
        )
        lines.append(
            f"{latex_escape(label)} & "
            + " & ".join(slope + intercept)
            + " \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\vspace{1mm}",
        "{\\scriptsize In panel A, the first line is $b$ and the smaller line is "
        "$r_w\\times R_s$, where $r_w$ is the weighted bin correlation and "
        "$R_s$ is the WGS-to-predicted weighted standard-deviation ratio.}",
        "\\par",
        "\\vspace{4mm}",
        "\\begin{tabular}{@{}p{2.30cm}|rrrr|rrrrr@{}}",
        "\\toprule",
        "Contrast & \\multicolumn{4}{c|}{\\textbf{C. Bin-level effect-ECE}} & "
        "\\multicolumn{5}{c}{\\textbf{D. Individual-KO MAE}} \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(l){6-10}",
        " & PICRUSt2 & Tax4Fun2 & PanFP & MetGEMs "
        "& PICRUSt2 & Tax4Fun2 & PanFP & MetGEMs & Zero \\\\",
        "\\midrule",
    ])
    for contrast_id in contrast_order:
        label = table_contrast_labels.get(contrast_id, short_contrast(contrast_id))
        ece = formatted_values(metrics, contrast_id, "effect_ece", False)
        mae = formatted_mae_and_zero(contrast_id)
        lines.append(
            f"{latex_escape(label)} & " + " & ".join(ece + mae) + " \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
    ])
    (TABLES / "effect_calibration_by_contrast.tex").write_text("\n".join(lines) + "\n")

    effect_definition = extended_blocks.groupby("prediction_method").agg(
        rank_median=("rank_effect_spearman", "median"),
        rank_q1=("rank_effect_spearman", lambda x: x.quantile(.25)),
        rank_q3=("rank_effect_spearman", lambda x: x.quantile(.75)),
        clr_median=("clr_effect_spearman", "median"),
        clr_q1=("clr_effect_spearman", lambda x: x.quantile(.25)),
        clr_q3=("clr_effect_spearman", lambda x: x.quantile(.75)),
    ).reindex(METHODS)
    lines = [
        "\\begin{tabular}{lcc}",
        "\\toprule",
        "Method & Rank-biserial effect agreement [IQR] & CLR mean-difference agreement [IQR] \\\\",
        "\\midrule",
    ]
    for method, row in effect_definition.iterrows():
        lines.append(
            f"{method} & {row.rank_median:.2f} [{row.rank_q1:.2f}--{row.rank_q3:.2f}] "
            f"& {row.clr_median:.2f} [{row.clr_q1:.2f}--{row.clr_q3:.2f}] \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    (TABLES / "effect_definition_sensitivity.tex").write_text("\n".join(lines) + "\n")

    # Baseline audit. A constant effect vector has a defined individual-KO
    # error but no ranking, spread or prediction-ordered calibration bins.
    # Prediction-label permutations are method-specific because they preserve
    # each method's KO support and effect distribution.
    zero_reference = (
        zero_effect[["contrast_id", "zero_effect_mae"]]
        .drop_duplicates("contrast_id")
    )
    zero_q1 = float(zero_reference.zero_effect_mae.quantile(.25))
    zero_median = float(zero_reference.zero_effect_mae.median())
    zero_q3 = float(zero_reference.zero_effect_mae.quantile(.75))
    error_baseline = ko_error.groupby("prediction_method").agg(
        observed_median=("ko_effect_mae", "median"),
        observed_q1=("ko_effect_mae", lambda x: x.quantile(.25)),
        observed_q3=("ko_effect_mae", lambda x: x.quantile(.75)),
        n_better=("ko_effect_mae_skill", lambda x: int((x > 0).sum())),
    ).reindex(METHODS)

    baseline_metrics = [
        "rank_effect_spearman",
        "direction_agreement",
        "ko_effect_mae",
        "binned_conditional_mean_absolute_gap",
    ]
    permutation_pivot = {}
    for metric_name in baseline_metrics:
        block = permutation.loc[permutation.metric.eq(metric_name)]
        permutation_pivot[metric_name] = block.groupby("prediction_method").agg(
            observed=("observed_value", "median"),
            permuted=("permutation_median", "median"),
        ).reindex(METHODS)

    lines = [
        "\\captionof{table}{Effect-analysis baselines across the 14 accepted "
        "biological contrasts. Panel A compares individual-KO error with a "
        "zero-effect prediction. Panel B reports the median observed value "
        "and the median of each contrast--method permutation distribution "
        "(observed/permuted). Permutations preserve group sizes or matched "
        "pairs and hold the WGS effects and WGS significance calls fixed.}",
        "\\label{tab:s-effect-baselines}",
        "\\vspace{1mm}",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{4.0pt}",
        "\\begin{tabular}{@{}lccc@{}}",
        "\\toprule",
        "\\multicolumn{4}{c}{\\textbf{A. Individual-KO error versus zero effect}} \\\\",
        "\\midrule",
        "Method & Observed KO-MAE [IQR] & Zero-effect KO-MAE [IQR] & Better contrasts \\\\",
        "\\midrule",
    ]
    for method, row in error_baseline.iterrows():
        lines.append(
            f"{method} & {row.observed_median:.2f} "
            f"[{row.observed_q1:.2f}--{row.observed_q3:.2f}] & "
            f"{zero_median:.2f} [{zero_q1:.2f}--{zero_q3:.2f}] & "
            f"{int(row.n_better)}/13 \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\vspace{4mm}",
        "\\setlength{\\tabcolsep}{2.8pt}",
        "\\begin{tabular}{@{}lcccc@{}}",
        "\\toprule",
        "\\multicolumn{5}{c}{\\textbf{B. Observed versus prediction-label permutation}} \\\\",
        "\\midrule",
        "Method & Effect Spearman & Direction agreement & KO-MAE & Bin ECE \\\\",
        "\\midrule",
    ])
    for method in METHODS:
        values = []
        for metric_name in baseline_metrics:
            row = permutation_pivot[metric_name].loc[method]
            observed_value = 0.0 if abs(row.observed) < .005 else row.observed
            permuted_value = 0.0 if abs(row.permuted) < .005 else row.permuted
            values.append(f"{observed_value:.2f}/{permuted_value:.2f}")
        lines.append(f"{method} & " + " & ".join(values) + " \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\vspace{1mm}",
        "{\\scriptsize In panel A, lower KO-MAE is better and better means "
        "lower error than the zero-effect prediction in that contrast. In "
        "panel B, higher is better for effect Spearman and direction agreement; "
        "lower is better for KO-MAE and bin ECE.}",
    ])
    (TABLES / "effect_baseline_summary.tex").write_text("\n".join(lines) + "\n")

    metric_labels = {
        "calibration_slope": "Calibration slope",
        "ko_effect_mae_skill": "KO-MAE skill",
        "direction_agreement": "Direction agreement",
    }
    method_sensitivity = small_group_summary.copy()
    method_sensitivity["metric_order"] = method_sensitivity.metric.map({
        "calibration_slope": 0,
        "ko_effect_mae_skill": 1,
        "direction_agreement": 2,
    })
    method_sensitivity["method_order"] = method_sensitivity.prediction_method.map({
        method: index for index, method in enumerate(METHODS)
    })
    method_sensitivity = method_sensitivity.sort_values(["metric_order", "method_order"])
    outcome_labels = {
        "rank_effect_spearman": "KO effect-size Spearman",
        "direction_agreement": "Direction agreement",
        "calibration_slope_absolute_error": "Calibration-slope accuracy",
    }
    lines = [
        "\\captionof{table}{Sensitivity to the two established contrasts with a biological group below 10 samples. The primary analysis retains all 14 contrasts. The sensitivity calculation omits only Blueberry and Brooks forward and repeats the same summaries across the remaining 12 contrasts. Panel A reports method medians as primary/sensitivity. Panel B reports the oriented association gain of residualized over ordinary profile agreement with 95\\% source-study bootstrap intervals. Positive values in panel B favour residualized agreement.}",
        "\\label{tab:s-small-group-sensitivity}",
        "\\vspace{1mm}",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.2pt}",
        "\\begin{tabular}{@{}llc@{}}",
        "\\toprule",
        "\\multicolumn{3}{c}{\\textbf{A. Method summaries, 14 contrasts / 12-contrast sensitivity}} \\\\",
        "\\midrule",
        "Metric & Method & Primary / sensitivity \\\\",
        "\\midrule",
    ]
    for item in method_sensitivity.itertuples(index=False):
        lines.append(
            f"{metric_labels[item.metric]} & {item.prediction_method} & "
            f"{item.primary_median_14_contrasts:.3f} / "
            f"{item.sensitivity_median_12_contrasts:.3f} \\\\"
        )
    lines.extend([
        "\\midrule",
        "\\multicolumn{3}{c}{\\textbf{B. Residualized-minus-ordinary association gain}} \\\\",
        "\\midrule",
        "Outcome & Primary $\\Delta r$ [95\\% CI] & Sensitivity $\\Delta r$ [95\\% CI] \\\\",
        "\\midrule",
    ])
    for item in small_group_decoupling.itertuples(index=False):
        lines.append(
            f"{outcome_labels[item.effect_metric]} & "
            f"{item.primary_delta_r_14_contrasts:.2f} "
            f"[{item.primary_ci_low:.2f}--{item.primary_ci_high:.2f}] & "
            f"{item.sensitivity_delta_r_12_contrasts:.2f} "
            f"[{item.sensitivity_ci_low:.2f}--{item.sensitivity_ci_high:.2f}] \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
    ])
    (TABLES / "small_group_sensitivity.tex").write_text("\n".join(lines) + "\n")


def write_decomposition_sample_size_table(sensitivity: pd.DataFrame) -> None:
    """Write the supplementary cohort-size sensitivity table."""
    TABLES.mkdir(parents=True, exist_ok=True)
    expected_counts = {1: 64, 5: 58, 10: 44}
    observed_counts = (
        sensitivity[["minimum_samples", "n_studies"]]
        .drop_duplicates()
        .set_index("minimum_samples")
        .n_studies.astype(int)
        .to_dict()
    )
    require(observed_counts == expected_counts,
            f"unexpected decomposition sensitivity populations: {observed_counts}")
    pivot = sensitivity.pivot_table(
        index=["metric", "profile"], columns="minimum_samples", values="median"
    )
    profile_labels = {
        "WGS": "WGS",
        "PICRUSt2": "PICRUSt2",
        "Tax4Fun2": "Tax4Fun2",
        "PanFP": "PanFP",
        "MetGEMs": "MetGEMs",
    }
    metric_groups = [
        ("shared_KO_fraction", "A. Shared KO fraction", list(profile_labels)),
        ("ordinary_sample_spearman", "B. Ordinary sample-wise Spearman", METHODS),
        ("shared_profile_spearman", "C. Shared-profile Spearman", METHODS),
        ("residualized_sample_spearman", "D. Residualized sample-wise Spearman", METHODS),
    ]
    lines = [
        "\\captionof{table}{Sensitivity of the decomposition summaries to minimum study size. The primary analysis retains all 64 studies. Entries are medians across equally weighted studies after retaining all studies, studies with at least 5 samples, or studies with at least 10 samples.}",
        "\\label{tab:s-decomposition-sample-size}",
        "\\vspace{1mm}",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{5pt}",
        "\\begin{tabular}{@{}lccc@{}}",
        "\\toprule",
        "Profile & All ($n=64$) & $\\geq5$ samples ($n=58$) & $\\geq10$ samples ($n=44$) \\\\",
    ]
    for group_number, (metric, heading, profiles) in enumerate(metric_groups):
        lines.extend([
            "\\midrule",
            f"\\multicolumn{{4}}{{l}}{{\\textbf{{{heading}}}}} \\\\",
        ])
        for profile in profiles:
            values = pivot.loc[(metric, profile)]
            lines.append(
                f"{profile_labels[profile]} & {values[1]:.3f} & "
                f"{values[5]:.3f} & {values[10]:.3f} \\\\"
            )
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    (TABLES / "decomposition_sample_size_sensitivity.tex").write_text(
        "\n".join(lines) + "\n"
    )


def write_reference_audit_tables(
    summary: pd.DataFrame,
    audit: pd.DataFrame,
    repeats: pd.DataFrame,
) -> None:
    labels = {
        "Global reference": "Global WGS",
        "Environment reference": "Habitat WGS",
        "Cross-study PICRUSt2 reference": "Donor-study PICRUSt2",
        "Fixed three-sample study prior": "Fixed three-sample prior",
    }
    order = list(labels)
    indexed = summary.set_index("category").loc[order]

    def pvalue(value: float) -> str:
        return f"{value:.3f}" if value >= .001 else f"{value:.1e}"

    lines = [
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Reference & Studies & Reference $\\rho$ & Matched PICRUSt2 $\\rho$ & Median $\\Delta\\rho$ & BH $q$ \\\\",
        "\\midrule",
    ]
    for category, row in indexed.iterrows():
        lines.append(
            f"{labels[category]} & {int(row.n_studies)} & "
            f"{row.reference_median_study_spearman:.3f} & "
            f"{row.picrust2_median_on_same_studies:.3f} & "
            f"{row.median_paired_difference_reference_minus_picrust2:+.3f} & "
            f"{pvalue(float(row.paired_wilcoxon_qvalue_bh))} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    (TABLES / "reference_comparison_summary.tex").write_text("\n".join(lines) + "\n")

    scope_labels = {
        "Douglas et al. Figure 2 validation studies": "Douglas et al. Figure 2 studies",
        "expanded multi-environment benchmark": "Expanded benchmark",
    }
    aggregation_labels = {
        "median of equally weighted study medians": "Equal-study median",
        "pooled sample median": "Pooled-sample median",
    }
    lines = [
        "\\begin{tabular}{llrrr}",
        "\\toprule",
        "Study scope & Aggregation & Studies & Samples & PICRUSt2 $\\rho$ \\\\",
        "\\midrule",
    ]
    for row in audit.itertuples(index=False):
        lines.append(
            f"{scope_labels[row.study_scope]} & {aggregation_labels[row.aggregation]} & "
            f"{int(row.n_studies)} & {int(row.n_samples)} & "
            f"{row.picrust2_median_spearman:.3f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    (TABLES / "picrust2_scope_audit.tex").write_text("\n".join(lines) + "\n")

    per_repeat = repeats.groupby("repeat_id").study_median_spearman.median()
    lines = [
        "\\begin{tabular}{rrrrr}",
        "\\toprule",
        "Repeats & Median & Q1 & Q3 & Range \\\\",
        "\\midrule",
        f"{len(per_repeat)} & {per_repeat.median():.3f} & "
        f"{per_repeat.quantile(.25):.3f} & {per_repeat.quantile(.75):.3f} & "
        f"{per_repeat.min():.3f}--{per_repeat.max():.3f} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
    ]
    (TABLES / "fixed_prior_repeat_summary.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    scores = read("profile_sample_scores.tsv.gz")
    comparisons = read("figure1_paired_wilcoxon_bh.tsv")
    components = read("profile_component_variance.tsv")
    agreement = read("profile_agreement_by_study.tsv")
    prior = read("fixed_prior_sensitivity.tsv.gz")
    prior_repeats = read("fixed_prior_100_repeat_summary.tsv.gz")
    reference_paired = read("reference_comparison_by_study.tsv")
    reference_summary = read("reference_comparison_summary.tsv")
    picrust2_scope_audit = read("picrust2_published_scope_audit.tsv")
    bins = read("effect_calibration_bins.tsv")
    metrics = read("effect_calibration_metrics.tsv")
    points = read("directional_response_points.tsv")
    fits = read("directional_response_fits.tsv")
    habitat = read("habitat_context.tsv")
    context = read("contrast_context.tsv")
    level1 = read("kegg_level1_by_contrast.tsv")
    level1_permutation = read("kegg_level1_direction_permutation.tsv")
    level2 = read("kegg_level2_by_contrast.tsv")
    magnitude = read("effect_magnitude_context.tsv")
    magnitude_permutation = read("effect_magnitude_direction_permutation.tsv")
    prevalence = read("prevalence_context.tsv")
    nsti = read("nsti_effect_recovery.tsv")
    associations = read("nsti_associations.tsv")
    prediction_coverage = read("prediction_ko_coverage_by_contrast.tsv")
    predicted_habitat = read("predicted_ko_habitat_context.tsv")
    predicted_magnitude = read("predicted_ko_effect_magnitude_context.tsv")
    profile_cd_rank = read("profile_method_cd_rank.tsv")
    profile_cd_test = read("profile_method_cd_test.tsv")
    decoupling_blocks = read("metric_decoupling_blocks.tsv")
    decoupling_associations = read("metric_decoupling_associations.tsv")
    decoupling_supplement = read("metric_decoupling_supplement_associations.tsv")
    effect_correlation_association = read("effect_correlation_profile_association.tsv")
    paired_decoupling_differences = read("metric_decoupling_paired_differences.tsv")
    residual_vs_ko_wise = read("metric_decoupling_residual_vs_ko_wise.tsv")
    extended_blocks = read("metric_decoupling_extended_blocks.tsv")
    extended_associations = read("metric_decoupling_extended_associations.tsv")
    extended_residual_vs_ordinary = read(
        "metric_decoupling_extended_paired_differences.tsv"
    )
    extended_residual_vs_ko_wise = read(
        "metric_decoupling_extended_residual_vs_ko_wise.tsv"
    )
    ko_error = read("ko_effect_absolute_error.tsv")
    zero_effect = read("zero_effect_baseline.tsv")
    permutation = read("effect_permutation_baseline_summary.tsv")
    small_group_summary = read("small_group_method_summary.tsv")
    small_group_decoupling = read("small_group_decoupling_sensitivity.tsv")
    decomposition_sensitivity = read("decomposition_sample_size_sensitivity.tsv")

    plot_figure1(scores, comparisons)
    plot_figure2(components, agreement)
    plot_figure3(reference_paired, reference_summary)
    picrust_examples = selected_examples(metrics, method="PICRUSt2")
    plot_effect_summary_examples(bins, metrics, picrust_examples)
    direction_examples = picrust_examples
    plot_direction_grid(
        points, fits, direction_examples,
        "figure_05_directional_classification_examples.pdf",
    )
    plot_figure6(habitat, permutation, context, magnitude, magnitude_permutation)
    plot_figure7(level1, level1_permutation)
    plot_figure8(magnitude, magnitude_permutation, nsti, associations)
    plot_profile_method_cd(profile_cd_rank, profile_cd_test)
    plot_predicted_ko_direction_sensitivity(predicted_habitat, predicted_magnitude)
    plot_metric_decoupling(
        decoupling_blocks, effect_correlation_association,
        "figure_04b_profile_effect_decoupling.png", FIGURES,
    )
    plot_metric_decoupling_supplement(
        decoupling_blocks, decoupling_supplement,
    )
    plot_effect_correlation_vs_profile_agreement(
        decoupling_blocks,
        effect_correlation_association,
    )
    plot_paired_association_differences(paired_decoupling_differences)
    plot_paired_association_differences(
        residual_vs_ko_wise,
        "exploratory_residual_vs_ko_wise_differences.pdf",
        PREVIEW_FIGURES,
        "Direct paired test: residualized versus KO-wise agreement",
    )
    plot_selected_extended_association_gain(
        extended_residual_vs_ordinary,
        "exploratory_residualized_vs_ordinary_extended.pdf",
        "Residualized minus ordinary agreement",
    )
    plot_selected_extended_association_gain(
        extended_residual_vs_ko_wise,
        "exploratory_residualized_vs_ko_wise_extended.pdf",
        "Residualized minus KO-wise agreement",
    )
    plot_selected_extended_association_comparison(
        extended_associations,
        extended_residual_vs_ordinary,
    )
    plot_selected_extended_association_gain(
        extended_residual_vs_ko_wise,
        "supp_figure_08_residualized_vs_ko_wise.pdf",
        "",
        FIGURES,
        paper_format=True,
    )
    plot_grouped_profile_effect_diagnostics(
        extended_blocks,
        extended_associations,
        decoupling_supplement,
        "supp_figure_07_metric_decoupling.pdf",
        FIGURES,
    )

    accepted = read("accepted_contrast_surfaces.tsv")
    require(CONTRAST_MANIFEST.exists(), f"missing contrast manifest: {CONTRAST_MANIFEST}")
    reporting = pd.read_csv(CONTRAST_MANIFEST, sep="\t").sort_values("reporting_order")
    require(set(reporting.contrast_id) == set(accepted.contrast_id),
            "canonical contrasts and publication manifest do not match")
    historical = reporting.loc[
        reporting.publication_reporting_group.eq("historical_benchmark"), "contrast_id"
    ].tolist()
    expansion = reporting.loc[
        reporting.publication_reporting_group.eq("expanded_benchmark"), "contrast_id"
    ].tolist()
    plot_prior_sensitivity(prior, prior_repeats, agreement)
    plot_effect_grid(bins, metrics, historical, "supp_figure_05_effect_magnitude_benchmark.pdf", (12, 5.5))
    plot_effect_grid(bins, metrics, expansion, "supp_figure_06_effect_magnitude_expansion.pdf", (8.5, 5.5))
    plot_direction_grid(points, fits, historical, "supp_figure_09_directional_classification_benchmark.pdf", (12, 5.5))
    plot_direction_grid(points, fits, expansion, "supp_figure_10_directional_classification_expansion.pdf", (8.5, 5.5))
    plot_prevalence(prevalence)
    plot_level2(level2)
    # The complete habitat figure mirrors the manuscript context summary;
    # the supplementary NSTI figure audits all three outcomes against the
    # overall contrast-level reference distance.
    plot_figure6(habitat, permutation, context, magnitude, magnitude_permutation)
    (FIGURES / "supp_figure_12_habitat_context.pdf").write_bytes(
        (FIGURES / "figure_06_context_trust_map.pdf").read_bytes()
    )
    plot_nsti_supplement(nsti, associations)
    write_tables(
        metrics,
        extended_blocks,
        ko_error,
        zero_effect,
        permutation,
        small_group_summary,
        small_group_decoupling,
    )
    write_decomposition_sample_size_table(decomposition_sensitivity)
    write_reference_audit_tables(
        reference_summary, picrust2_scope_audit, prior_repeats
    )
    print(f"Rendered canonical manuscript figures in {FIGURES}")


if __name__ == "__main__":
    main()
