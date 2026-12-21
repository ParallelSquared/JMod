#  Copyright (c) 2026 Parallel Squared Technology Institute
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#          http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

"""What the run's scoring writes, into <run>/scoring/, whichever scored it:
the precursors label-free (fdr_precursor.score_precursors) or the plex sets
with 2 or more channels (fdr_plexset.run_plex_scoring).

Both hand over the same table, one row per scored unit (a precursor or a plex
set), with is_decoy, PredVal, Qvalue and the features the model was fitted on,
and the model's feature importance (model.feature_importance), and get
the same files (write_scoring_report).
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from src import config
from src.utils.figures import BLUE, debug_folder, panel, save_figure
from src.utils.logger import logger

FOLDER = "scoring"
IDS_PLOT = "ids_vs_qvalue.png"
SCORE_PLOT = "score.png"
# The features with the most gain, each group's distribution of them
# (plot_feature_distributions)
ECDF_PLOT = "ecdf_top_features.png"
HIST_PLOT = "hist_top_features.png"
N_PLOTTED_FEATURES = 30
# model.feature_importance's table: each feature's share of the model's total
# gain (the gain summed over the splits on it), over the CV folds' models: mean
# and spread
IMPORTANCE_COLUMN = "share_of_total_gain"
IMPORTANCE_SPREAD_COLUMN = "share_of_total_gain_sd"


def write_scoring_report(table, importance, folder, fdr_threshold, unit):
    """The scoring's figures for one run into *folder*: the feature importance
    (report.plot_feature_importance) and the score of the targets and the
    decoys; with --debug also the IDs against Qvalue and the top features'
    distributions, into the run's debug_folder.  *table* is one row per scored
    *unit* ("precursor" or "plex set"): its is_decoy, PredVal, Qvalue and
    features; *importance* model.feature_importance's table, or None for a
    model without one (no importance plot, nor feature distributions, which are
    ranked by it)."""
    os.makedirs(folder, exist_ok=True)
    # *folder* is <run>/scoring
    debug = debug_folder(os.path.dirname(os.path.normpath(folder))) if config.args.debug else None
    if importance is not None:
        plot_feature_importance(importance, folder)
        if debug:
            plot_feature_distributions(table, importance, debug, fdr_threshold, unit=unit)
    if debug:
        plot_ids_vs_qvalue(table, debug, fdr_threshold, unit=unit)
    plot_score(table, folder, fdr_threshold, unit=unit)
    logger.info(f"Target {unit}s at {fdr_threshold:g} FDR: {target_count(table, fdr_threshold)}")


def target_count(table, fdr_threshold):
    """The targets of *table* at Qvalue < *fdr_threshold*, as JMod's filters count them."""
    return int((table.filter(~pl.col("is_decoy"))["Qvalue"] < fdr_threshold).sum())


# The q-value axis of the IDs plots (IDS_PLOT, and report_channel's): log, from
# this to 1, so the threshold's region and each curve's whole run both show,
# whatever --fdr is
Q_AXIS_MIN = 1e-4


def qvalue_steps(ax, q, **style):
    """The number of *q* at or below each q-value: a step at each, carried on
    to 1, where any above 1 are drawn.  Returns the lowest, for log_q_axis
    (None when *q* is empty)."""
    shown = np.sort(np.minimum(np.asarray(q, dtype=float), 1.0))
    ax.step(np.append(shown, 1.0), np.append(np.arange(1, shown.size + 1), shown.size), where="post", **style)
    return shown[0] if shown.size else None


def log_q_axis(ax, lowest):
    """The q-value axis: log, from Q_AXIS_MIN (or *lowest*, the lowest q drawn,
    when below it) to 1."""
    ax.set_xscale("log")
    ax.set_xlim(min(Q_AXIS_MIN, lowest) if lowest else Q_AXIS_MIN, 1.0)


def plot_ids_vs_qvalue(table, folder, fdr_threshold, unit="plex set"):
    """Targets at or below each Qvalue, with the threshold marked.  Into
    *folder*/IDS_PLOT."""
    targets = table.filter(~pl.col("is_decoy"))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    q = targets["Qvalue"].drop_nulls().drop_nans().to_numpy()
    n_at = int((q < fdr_threshold).sum())
    lowest = qvalue_steps(ax, q, label=f"{n_at:,} below {fdr_threshold:g}")
    ax.axvline(fdr_threshold, color="grey", linestyle=":", linewidth=1)
    log_q_axis(ax, lowest)
    ax.set_xlabel("Qvalue")
    ax.set_ylabel(f"Target {unit}s at or below it")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")        # on the log axis the curve starts low and right
    ax.set_title(f"{unit.capitalize()}s vs Qvalue")
    fig.tight_layout()
    save_figure(os.path.join(folder, IDS_PLOT), fig)


# A score is drawn as logit(score), clipped to [SCORE_CLIP, 1 - SCORE_CLIP]: it
# saturates near 0 and 1, and the logit of those runs off
SCORE_CLIP = 1e-4
# A group with fewer scores than this gets its median but no violin
MIN_VIOLIN = 20
DECOY_COLOR = (0.5, 0.5, 0.5)


def clipped_logit(p):
    """logit(*p*), *p* clipped to [SCORE_CLIP, 1 - SCORE_CLIP]."""
    p = np.clip(np.asarray(p, dtype=float), SCORE_CLIP, 1 - SCORE_CLIP)
    return np.log(p / (1 - p))


def score_violin(ax, values, x, colour):
    """A violin of *values* at *x*, its median as a white line: the score plots'
    (plot_score here, report_channel.plot_channel_scores)."""
    if values.size >= MIN_VIOLIN:
        body = ax.violinplot(values, positions=[x], widths=0.8, showextrema=False, bw_method=0.15)["bodies"][0]
        body.set_facecolor(colour)
        body.set_edgecolor("none")
        body.set_alpha(0.9)
    if values.size:
        ax.plot([x - 0.18, x + 0.18], [np.median(values)] * 2, color="white", linewidth=1.6, solid_capstyle="butt")


def plot_score(table, folder, fdr_threshold, unit="plex set"):
    """A violin of logit(PredVal) for the targets (blue) and the decoys (grey),
    each with its median (white), and the score the targets' Qvalue cuts at at
    *fdr_threshold* (black, across both); above the targets, those passing out
    of all of them, above the decoys their number.  Drawn as the channel score
    is (report_channel.plot_channel_scores).  Into *folder*/SCORE_PLOT."""
    score = table["PredVal"].cast(pl.Float64).to_numpy()
    is_decoy = table["is_decoy"].to_numpy().astype(bool)
    q = (table["Qvalue"].cast(pl.Float64).fill_null(np.nan).to_numpy() if "Qvalue" in table.columns
         else np.full(score.shape, np.nan))
    scored = np.isfinite(score)
    passing = ~is_decoy & scored & (q < fdr_threshold)
    fig, ax = panel()
    for i, (rows, colour) in enumerate([(~is_decoy & scored, BLUE), (is_decoy & scored, DECOY_COLOR)]):
        score_violin(ax, clipped_logit(score[rows]), i, colour)
        n = int(rows.sum())
        if i == 0:
            note = f"{int(passing.sum()):,}/{n:,}\n({passing.sum() / n:.0%})" if n else "0"
        else:
            note = f"n={n:,}"
        ax.annotate(note, (i, 1.0), xycoords=("data", "axes fraction"), ha="center", va="bottom", fontsize=8)
    if passing.any():
        ax.plot([-0.42, 1.42], [clipped_logit(score[passing].min())] * 2, color="black", linewidth=1.6)
    ax.set_xticks([0, 1], ["Targets", "Decoys"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("logit(PredVal)")
    handles = [plt.Line2D([0], [0], color="black", linewidth=1.6, label=f"Qvalue = {fdr_threshold:g}")]
    fig.legend(handles=handles, loc="outside lower center", fontsize=8, frameon=False)
    fig.suptitle(f"{unit.capitalize()} score distribution", fontsize=11)
    save_figure(os.path.join(folder, SCORE_PLOT), fig)


# plot_feature_distributions: each panel's x range is this percentile range
# over every group, so a long tail does not squeeze the rest
_DISTRIBUTION_CLIP = (0.5, 99.5)
_DISTRIBUTION_COLUMNS = 6
# Each group's colour and line style: the IDs, the other targets, the decoys
_GROUP_STYLES = {"IDs": ("#1baf7a", "-"), "non-ID targets": ("#2a78d6", "--"), "decoys": ("#eb6834", "-")}


def _feature_values(table, mask, feature):
    """*feature*'s finite values over the rows in *mask* (nulls, NaN and inf left out)."""
    values = table[feature].filter(mask).drop_nulls().to_numpy().astype(float)
    return values[np.isfinite(values)]


def _feature_grid(n):
    n_rows = int(np.ceil(n / _DISTRIBUTION_COLUMNS))
    fig, axes = plt.subplots(n_rows, _DISTRIBUTION_COLUMNS, figsize=(3.3 * _DISTRIBUTION_COLUMNS, 2.7 * n_rows),
                             squeeze=False)
    for ax in axes.flat[n:]:
        ax.axis("off")
    return fig, axes.flat


def _feature_panel(ax, title):
    ax.set_title(title, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def plot_feature_distributions(table, importance, folder, fdr_threshold, n=N_PLOTTED_FEATURES,
                               unit="plex set"):
    """How the *n* features with the most gain (*importance*) are distributed
    in three groups: the IDs (targets at Qvalue < *fdr_threshold*), the other
    targets (non-ID targets: above it, or with none), and the decoys -- the
    model's stand-in for false targets, so what separates the IDs from them is
    what it uses.  Into *folder*:

      - ECDF_PLOT: each group's ECDF, a panel per feature
      - HIST_PLOT: each group's histogram, as a density (the groups differ in
        size)

    Each panel's title gives the feature's share of the gain and each group's
    share of rows missing it (null, NaN or inf, so a placeholder made null
    counts).  Its x range is the _DISTRIBUTION_CLIP percentiles over the
    groups, and the histograms clip into their end bins.  Features not in
    *table* (or with no value in any group) are left out; nothing is drawn
    without a Qvalue.
    """
    if "Qvalue" not in table.columns:
        return
    targets = ~table["is_decoy"].cast(pl.Boolean)
    ids = targets & (table["Qvalue"] < fdr_threshold).fill_null(False)
    groups = {"IDs": ids, "non-ID targets": targets & ~ids, "decoys": ~targets}
    sizes = {g: int(mask.sum()) for g, mask in groups.items()}
    share = importance[IMPORTANCE_COLUMN].sort_values(ascending=False)
    top = [f for f in share.index if f in table.columns
           and any(_feature_values(table, mask, f).size for mask in groups.values())][:n]
    if not top:
        return
    labels = {g: f"{g} ({sizes[g]:,})" for g in groups}
    ids_label = f"IDs = target {unit}s at Qvalue < {fdr_threshold:g}"
    clip = f"{_DISTRIBUTION_CLIP[0]:g}-{_DISTRIBUTION_CLIP[1]:g}th percentile"
    values = {f: {g: _feature_values(table, mask, f) for g, mask in groups.items()} for f in top}

    def title(rank, feature):
        missing = ", ".join(f"{g} {1 - values[feature][g].size / sizes[g]:.0%}" if sizes[g] else f"{g} -"
                            for g in groups)
        return f"{rank}. {feature} ({share[feature]:.1%} of gain)\nmissing: {missing}"

    def x_range(feature):
        lo, hi = np.percentile(np.concatenate([v for v in values[feature].values() if v.size]), _DISTRIBUTION_CLIP)
        return lo, hi

    fig, axes = _feature_grid(len(top))
    quantiles = np.linspace(0, 1, 500)
    for rank, (ax, feature) in enumerate(zip(axes, top), start=1):
        for g, (color, style) in _GROUP_STYLES.items():
            if values[feature][g].size:
                ax.plot(np.quantile(values[feature][g], quantiles), quantiles, color=color, ls=style, lw=1.5,
                        label=labels[g])
        lo, hi = x_range(feature)
        if hi > lo:
            ax.set_xlim(lo, hi)
        _feature_panel(ax, title(rank, feature))
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle(f"Top {unit} features: ECDFs ({ids_label}; x: {clip})", y=1.0)
    fig.tight_layout()
    save_figure(os.path.join(folder, ECDF_PLOT), fig)

    fig, axes = _feature_grid(len(top))
    for rank, (ax, feature) in enumerate(zip(axes, top), start=1):
        lo, hi = x_range(feature)
        bins = np.linspace(lo, hi, 61) if hi > lo else 60
        for g, (color, style) in _GROUP_STYLES.items():
            if values[feature][g].size:
                ax.hist(np.clip(values[feature][g], lo, hi), bins=bins, density=True, histtype="step", lw=1.5,
                        ls=style, color=color, label=labels[g])
        _feature_panel(ax, title(rank, feature))
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"Top {unit} features: density ({ids_label}; clipped to {clip})", y=1.0)
    fig.tight_layout()
    save_figure(os.path.join(folder, HIST_PLOT), fig)


IMPORTANCE_PLOT = "feature_importance.png"
# The importance plot shows this many features, the most important (as many as
# a report panel holds legibly); the rest are in the CSV
TOP_FEATURES = 15
# Its feature names, in a fixed margin the same in every importance plot (so
# the plex-set and channel ones line up on the report), shortened past this
IMPORTANCE_NAME_CHARS = 32
IMPORTANCE_LEFT = 0.42                # the margin, a share of the panel's width


def _short(name):
    """*name*, shortened to IMPORTANCE_NAME_CHARS with an ellipsis if longer."""
    return name if len(name) <= IMPORTANCE_NAME_CHARS else name[:IMPORTANCE_NAME_CHARS - 1] + "…"


def plot_feature_importance(importance, folder, top=TOP_FEATURES):
    """The *top* features of *importance* (model.feature_importance's
    table), the most important at the top: each one's mean share of the total
    gain over the CV folds' models, with their standard deviation as error bars.  In
    the style of the run's own scoring plots (score_model), which draw one of
    these per fold.  Into *folder*/IMPORTANCE_PLOT."""
    shown = importance.sort_values(IMPORTANCE_COLUMN, ascending=False).head(top).iloc[::-1]
    fig, ax = panel(grid="x", layout=None)
    rows = np.arange(len(shown))
    ax.barh(rows, shown[IMPORTANCE_COLUMN], xerr=shown[IMPORTANCE_SPREAD_COLUMN], capsize=2,
            error_kw=dict(elinewidth=0.8))
    ax.set_yticks(rows, [_short(str(name)) for name in shown.index])
    ax.tick_params(axis="y", labelsize=7)
    # centred on the panel, not the bars (which start past the names), so it fits
    fig.suptitle("Feature Importance" + (f" (top {len(shown)} of {len(importance)})"
                                         if len(shown) < len(importance) else ""))
    ax.set_xlabel("Share of total gain (mean ± SD, CV folds)")
    ax.set_xlim(left=0)                # a share is never below 0; the error bars may reach past it
    # fixed margins, not fitted to the names, so every importance plot's bars line up
    fig.subplots_adjust(left=IMPORTANCE_LEFT, right=0.96, top=0.9, bottom=0.14)
    path = os.path.join(folder, IMPORTANCE_PLOT)
    save_figure(path, fig)
    return path
