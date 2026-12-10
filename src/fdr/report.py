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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from src.utils.logger import logger

FOLDER = "scoring"
FEATURE_IMPORTANCE_FILE = "feature_importance.csv"
IDS_PLOT = "ids_vs_qvalue.png"
SCORE_PLOT = "score.png"
# The features with the most gain, each group's distribution of them
# (plot_feature_distributions)
ECDF_PLOT = "ecdf_top_features.png"
HIST_PLOT = "hist_top_features.png"
N_PLOTTED_FEATURES = 30
# Each feature's share of the model's gain, over the CV folds: mean and spread
# (model.feature_importance's table)
IMPORTANCE_COLUMN = "share_of_gain"
IMPORTANCE_SPREAD_COLUMN = "share_of_gain_sd"
IMPORTANCE_DPI = 120


def write_scoring_report(table, importance, folder, fdr_threshold, unit):
    """The scoring's files for one run into *folder*: FEATURE_IMPORTANCE_FILE
    and its plot (report.plot_feature_importance), the IDs against
    Qvalue, the score of the targets and the decoys, and the top features'
    distributions.  *table* is one row per scored *unit* ("precursor" or
    "plex set"): its is_decoy, PredVal, Qvalue and features; *importance*
    model.feature_importance's table, or None for a model without one
    (no importance file, nor feature distributions, which are ranked by it)."""
    os.makedirs(folder, exist_ok=True)
    if importance is not None:
        importance.to_csv(os.path.join(folder, FEATURE_IMPORTANCE_FILE))
        plot_feature_importance(importance, folder)
        plot_feature_distributions(table, importance, folder, fdr_threshold, unit=unit)
    plot_ids_vs_qvalue(table, folder, fdr_threshold, unit=unit)
    plot_score(table, folder, unit=unit)
    logger.info(f"Target {unit}s at {fdr_threshold:g} FDR: {target_count(table, fdr_threshold)}")


def target_count(table, fdr_threshold):
    """The targets of *table* at Qvalue <= *fdr_threshold*."""
    return int((table.filter(~pl.col("is_decoy"))["Qvalue"] <= fdr_threshold).sum())


# The x axis of IDS_PLOT runs from 0 to this
Q_RANGE = 0.1


def plot_ids_vs_qvalue(table, folder, fdr_threshold=0.01, unit="plex set"):
    """Targets at or below each Qvalue, with the threshold marked.  Into
    *folder*/IDS_PLOT."""
    targets = table.filter(~pl.col("is_decoy"))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    q = targets["Qvalue"].drop_nulls().drop_nans().to_numpy()
    shown = np.sort(q[q <= Q_RANGE])
    n_at = int((q <= fdr_threshold).sum())
    ax.step(np.append(shown, Q_RANGE), np.append(np.arange(1, shown.size + 1), shown.size),
            where="post", label=f"{n_at:,} at {fdr_threshold:g}")
    ax.axvline(fdr_threshold, color="grey", linestyle=":", linewidth=1)
    ax.set_xlim(0, Q_RANGE)
    ax.set_xlabel("Qvalue")
    ax.set_ylabel(f"Target {unit}s at or below it")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title(f"{unit.capitalize()}s vs Qvalue")
    fig.tight_layout()
    _save(fig, os.path.join(folder, IDS_PLOT))


def plot_score(table, folder, bins=50, unit="plex set"):
    """PredVal of the targets and the decoys.  Into *folder*/SCORE_PLOT."""
    score = table["PredVal"].to_numpy()
    is_decoy = table["is_decoy"].to_numpy().astype(bool)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    edges = np.histogram_bin_edges(score[np.isfinite(score)], bins)
    ax.hist(score[~is_decoy], edges, alpha=0.5, label=f"Targets ({int((~is_decoy).sum()):,})")
    ax.hist(score[is_decoy], edges, alpha=0.5, label=f"Decoys ({int(is_decoy.sum()):,})")
    ax.set_xlabel("PredVal")
    ax.set_ylabel(f"{unit.capitalize()}s")
    ax.legend()
    fig.tight_layout()
    _save(fig, os.path.join(folder, SCORE_PLOT))


# plot_feature_distributions: each panel's x range is this percentile range
# over every group, so a long tail does not squeeze the rest
_DISTRIBUTION_CLIP = (0.5, 99.5)
_DISTRIBUTION_COLUMNS = 6
# A 30-panel figure is about 20 x 14 inches: 300 dpi would be 6000 pixels wide
_DISTRIBUTION_DPI = 110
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


def plot_feature_distributions(table, importance, folder, fdr_threshold=0.01, n=N_PLOTTED_FEATURES,
                               unit="plex set"):
    """How the *n* features with the most gain (*importance*) are distributed
    in three groups: the IDs (targets at Qvalue <= *fdr_threshold*), the other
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
    ids = targets & (table["Qvalue"] <= fdr_threshold).fill_null(False)
    groups = {"IDs": ids, "non-ID targets": targets & ~ids, "decoys": ~targets}
    sizes = {g: int(mask.sum()) for g, mask in groups.items()}
    share = importance[IMPORTANCE_COLUMN].sort_values(ascending=False)
    top = [f for f in share.index if f in table.columns
           and any(_feature_values(table, mask, f).size for mask in groups.values())][:n]
    if not top:
        return
    labels = {g: f"{g} ({sizes[g]:,})" for g in groups}
    ids_label = f"IDs = target {unit}s at Qvalue <= {fdr_threshold:g}"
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
    _save(fig, os.path.join(folder, ECDF_PLOT), dpi=_DISTRIBUTION_DPI)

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
    _save(fig, os.path.join(folder, HIST_PLOT), dpi=_DISTRIBUTION_DPI)


IMPORTANCE_PLOT = "feature_importance.png"
# The importance plot shows this many features, the most important; the rest
# are in the CSV
TOP_FEATURES = 30


def plot_feature_importance(importance, folder, top=TOP_FEATURES):
    """The *top* features of *importance* (model.feature_importance's
    table), the most important at the top: each one's mean share of the gain
    over the CV folds' models, with their standard deviation as error bars.  In
    the style of the run's own scoring plots (score_model), which draw one of
    these per fold.  Into *folder*/IMPORTANCE_PLOT."""
    shown = importance.sort_values(IMPORTANCE_COLUMN, ascending=False).head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(3.0, len(shown) * 0.3)))
    ax.barh(shown.index, shown[IMPORTANCE_COLUMN], xerr=shown[IMPORTANCE_SPREAD_COLUMN], capsize=2,
            error_kw=dict(elinewidth=0.8))
    ax.set_title("Feature Importance" + (f" (top {len(shown)} of {len(importance)})"
                                         if len(shown) < len(importance) else ""))
    ax.set_xlabel("Share of gain, mean +/- SD over the CV folds")
    fig.tight_layout()
    path = os.path.join(folder, IMPORTANCE_PLOT)
    _save(fig, path, dpi=IMPORTANCE_DPI)
    return path


def _save(fig, path, dpi=300):
    try:
        fig.savefig(path, dpi=dpi)
    except OSError as error:
        # e.g. the file is open in a viewer on Windows
        logger.warning(f"Scoring: could not write {path} ({error})")
    finally:
        plt.close(fig)
