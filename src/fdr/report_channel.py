"""The channel-FDR plots of a run, into <run>/channel_fdr/.

IDs vs Channel_Qvalue, each channel's IDs retained at the FDR threshold, the
fitted model's feature importance, and logit(ChannelScore) per channel with
each channel's score cutoff at the FDR threshold (plot_channel_scores), the
decoy channel set apart.
"""
import os

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import numpy as np
import polars as pl

from src.fdr.report import plot_feature_importance
from src.utils.figures import channel_colors, channel_linestyles, panel, save_figure
from src.utils.logger import logger


def _by_channel(features, column):
    """[(channel, is the decoy channel, finite values, number null)], in channel order."""
    out = []
    # the column alone, not the table: grouping copies every column it is given
    rows = features.select("channel", "is_decoy_channel", column)
    for (channel, decoy), group in sorted(rows.group_by(["channel", "is_decoy_channel"]),
                                          key=lambda kv: kv[0][0]):
        values = group[column].cast(pl.Float64).to_numpy()
        finite = values[np.isfinite(values)]          # null is NaN here
        out.append((channel, bool(decoy), finite, values.size - finite.size))
    return out


def _styles(groups):
    """The real channels in the channel colours and line styles
    (figures.channel_colors, as in the experiment's plots, and
    figures.channel_linestyles: dashed once the colours start again), the decoy
    channel a dashed black line, so "the real channels together, the decoy
    apart" reads without the legend."""
    n_real = sum(not decoy for _, decoy, _, _ in groups)
    real = iter(zip(channel_colors(n_real), channel_linestyles(n_real)))
    styles = []
    for _, decoy, _, _ in groups:
        if decoy:
            styles.append(dict(color="black", linestyle="--", linewidth=2.0))
        else:
            colour, linestyle = next(real)
            styles.append(dict(color=colour, linestyle=linestyle, linewidth=1.4))
    return styles


IDS_PLOT = "ids_vs_channel_qvalue.png"
RETAINED_PLOT = "ids_retained_at_channel_qvalue.png"
# The x axis of IDS_PLOT runs from 0 to this
Q_RANGE = 0.1


def plot_ids_vs_channel_qvalue(features, folder, fdr_threshold=0.01):
    """Each real channel's number of precursors at Channel_Qvalue <= q, against
    q, with the run's threshold marked.  Into *folder*/IDS_PLOT; nothing if
    there are no channel q-values."""
    if not _has_channel_qvalues(features):
        logger.info("Channel FDR plots: no Channel_Qvalue, so no IDs vs Channel_Qvalue plot")
        return
    fig, ax = panel()
    groups = _by_channel(features, "Channel_Qvalue")
    for (channel, decoy, q, _), style in zip(groups, _styles(groups)):
        if decoy or q.size == 0:            # the decoy channel has no q-values
            continue
        n_at = int((q <= fdr_threshold).sum())
        # a step at each q-value on the axis, carried on to its edge
        shown = np.sort(q[q <= Q_RANGE])
        ax.step(np.append(shown, Q_RANGE), np.append(np.arange(1, shown.size + 1), shown.size),
                where="post", label=f"{channel:g}: {n_at} at {fdr_threshold:g}", **style)
    ax.axvline(fdr_threshold, color="grey", linestyle=":", linewidth=1)
    ax.set_xlim(0, Q_RANGE)
    ax.set_xlabel("Channel_Qvalue")
    ax.set_ylabel("Precursors at or below it")
    ax.legend(fontsize=8, loc="lower right")       # the curves start high: that corner is empty
    fig.suptitle("IDs vs Channel_Qvalue")
    fig.tight_layout()
    save_figure(os.path.join(folder, IDS_PLOT), fig)


def _has_channel_qvalues(features):
    return "Channel_Qvalue" in features.columns and features["Channel_Qvalue"].drop_nulls().len() > 0


def retained_counts(features, fdr_threshold):
    """{real channel: (its rows at Channel_Qvalue <= *fdr_threshold*, all its
    rows)}, in channel order.  The rows are the IDs the channel FDR scored."""
    return {channel: (int((q <= fdr_threshold).sum()), q.size + n_null)
            for channel, decoy, q, n_null in _by_channel(features, "Channel_Qvalue") if not decoy}


def _lighter(colour, amount=0.55):
    """*colour* mixed towards white by *amount*."""
    return tuple(c + (1 - c) * amount for c in to_rgb(colour))


def _is_dark(colour):
    """Whether white text reads on *colour* (by its luma); else black."""
    r, g, b = to_rgb(colour)
    return 0.299 * r + 0.587 * g + 0.114 * b < 0.6


def plot_ids_retained(features, folder, fdr_threshold=0.01):
    """A stacked bar per real channel: of its IDs, those retained at
    Channel_Qvalue <= *fdr_threshold* (the channel's colour, with the share
    retained) and those removed (a lighter shade of it).  Into
    *folder*/RETAINED_PLOT; nothing if there are no channel q-values."""
    if not _has_channel_qvalues(features):
        return
    fig, ax = panel()
    counts = retained_counts(features, fdr_threshold)
    # the real channels' colours, as in the other plots
    colours = [s["color"] for s in _styles([(c, False, None, None) for c in counts])]
    for i, ((kept, n), colour) in enumerate(zip(counts.values(), colours)):
        ax.bar(i, kept, color=colour, label="retained" if i == 0 else None)
        ax.bar(i, n - kept, bottom=kept, color=_lighter(colour), label="removed" if i == 0 else None)
        if n:
            ax.text(i, kept / 2, f"{kept / n:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if _is_dark(colour) else "black")
    ax.set_xticks(range(len(counts)), [f"{channel:g}" for channel in counts])
    ax.set_xlabel("Channel")
    ax.set_ylabel("IDs")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)       # room for the legend above the bars
    ax.legend(fontsize=8, loc="upper right", ncol=2)
    fig.suptitle(f"IDs retained at Channel_Qvalue <= {fdr_threshold:g}")
    fig.tight_layout()
    save_figure(os.path.join(folder, RETAINED_PLOT), fig)


SCORE_PLOT = "channel_score_by_channel.png"
# logit(ChannelScore) is drawn with the score clipped to [SCORE_CLIP,
# 1 - SCORE_CLIP]: it saturates near 0 and 1, and the logit of those runs off
SCORE_CLIP = 1e-4
# A channel with fewer scores than this gets its median but no violin
MIN_VIOLIN = 20
# Up to this many violins (channels and the decoy channel) each is labelled with
# its rows passing out of those scored; past it, with the share alone
MAX_COUNTED_VIOLINS = 7


def score_cutoffs(features, fdr_threshold):
    """{real channel: its lowest ChannelScore at Channel_Qvalue <=
    *fdr_threshold*, None if no row gets there}, in channel order: the score
    the channel's q-values cut at."""
    rows = features.filter(~pl.col("is_decoy_channel"))
    passed = (rows.filter(pl.col("Channel_Qvalue") <= fdr_threshold)
              .group_by("channel").agg(pl.col("ChannelScore").min()))
    lowest = dict(passed.iter_rows())
    return {channel: lowest.get(channel) for channel in sorted(rows["channel"].unique().to_list())}


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), SCORE_CLIP, 1 - SCORE_CLIP)
    return np.log(p / (1 - p))


def _violin(ax, values, x, colour):
    """A violin of *values* at *x*, its median as a white line."""
    if values.size >= MIN_VIOLIN:
        body = ax.violinplot(values, positions=[x], widths=0.8, showextrema=False, bw_method=0.15)["bodies"][0]
        body.set_facecolor(colour)
        body.set_edgecolor("none")
        body.set_alpha(0.9)
    if values.size:
        ax.plot([x - 0.18, x + 0.18], [np.median(values)] * 2, color="white", linewidth=1.6, solid_capstyle="butt")


def _passing(rows, channel, fdr_threshold):
    """(rows of *channel* at Channel_Qvalue <= *fdr_threshold*, its rows with a score)."""
    rows = rows.filter((pl.col("channel") == channel) & pl.col("ChannelScore").is_not_null())
    return int((rows["Channel_Qvalue"] <= fdr_threshold).sum()), rows.height


def plot_channel_scores(features, folder, fdr_threshold=0.01):
    """A violin per channel of logit(ChannelScore), the decoy channel in grey,
    with each channel's median (white) and, for a real channel, the score its
    Channel_Qvalue cuts at at *fdr_threshold* (black; score_cutoffs), and its
    rows passing out of those scored above it (past MAX_COUNTED_VIOLINS, the
    share alone).  Where the cutoff sits against
    the scores shows how much the decoy channel holds each channel back.  Into
    *folder*/SCORE_PLOT; nothing if there are no scores (no fit)."""
    if "ChannelScore" not in features.columns or features["ChannelScore"].drop_nulls().len() == 0:
        logger.info("Channel FDR plots: no ChannelScore, so no score by channel plot")
        return
    has_q = _has_channel_qvalues(features)
    cutoffs = score_cutoffs(features, fdr_threshold) if has_q else {}
    groups = _by_channel(features, "ChannelScore")
    fig, ax = panel()
    # Past this many violins the counts above them would overlap: the share alone
    few = len(groups) <= MAX_COUNTED_VIOLINS
    for i, ((channel, decoy, _, _), style) in enumerate(zip(groups, _styles(groups))):
        colour = (0.5, 0.5, 0.5) if decoy else style["color"]
        scores = features.filter(pl.col("channel") == channel)["ChannelScore"].drop_nulls().to_numpy()
        _violin(ax, _logit(scores), i, colour)
        if decoy or not has_q:
            note = f"n={scores.size:,}" if few else f"{scores.size:,}"
        else:
            kept, n = _passing(features, channel, fdr_threshold)
            note = (f"{kept:,}/{n:,}\n({kept / n:.0%})" if few else f"{kept / n:.0%}") if n else "0"
        if cutoffs.get(channel) is not None and not decoy:
            ax.plot([i - 0.42, i + 0.42], [_logit(cutoffs[channel])] * 2, color="black", linewidth=1.6)
        ax.annotate(note, (i, 1.0), xycoords=("data", "axes fraction"), ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(range(len(groups)), [f"{channel:g}{chr(10) + '(decoy)' if decoy else ''}"
                                       for channel, decoy, _, _ in groups])
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_xlabel("Channel")
    ax.set_ylabel("logit(ChannelScore)")
    handles = [plt.Line2D([0], [0], color="black", linewidth=1.6, label=f"Channel_Qvalue = {fdr_threshold:g}")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, frameon=False)
    fig.suptitle("ChannelScore distribution", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save_figure(os.path.join(folder, SCORE_PLOT), fig)


def plot_channel_fdr(features, folder, importance=None, fdr_threshold=0.01):
    """The channel-FDR plots of a run into *folder*: IDs vs Channel_Qvalue, the
    IDs it retains at *fdr_threshold*, and the feature importance if there is
    one."""
    plot_ids_vs_channel_qvalue(features, folder, fdr_threshold=fdr_threshold)
    plot_ids_retained(features, folder, fdr_threshold=fdr_threshold)
    if importance is not None:
        plot_feature_importance(importance, folder)
