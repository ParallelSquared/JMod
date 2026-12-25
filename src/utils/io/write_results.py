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

"""What a run writes about its IDs: the ID counts (report_id_counts), one
table per file of the IDs at the run's FDR (--fdr) in each channel, into the log and
ID_SUMMARY; the ID plots (write_id_plots), for the run's report; and the ID
tables (write_results): FILTERED_IDS, the run's IDs (filtered_ids), and ALL_PRECURSORS,
every scored precursor, both with ID_COLUMNS, and with --output_level 2 or 3
ALL_PRECURSORS_FULL, every scored precursor with every column.  Writing only: every column is made
before (MS1_quality: ms1_quant.add_ms1_quality)."""

import os

import numpy as np
import pandas as pd

from src.utils.figures import BLUE, CHANNEL_COLORS, MUTED_COLOR, ORANGE, panel, save_figure
from src.utils.logger import logger


_ID_COUNT_KEYS = ["file_name", "channel", "silac_channel"]

# The run's ID tables, at the top of its results folder
FILTERED_IDS = "filtered_IDs.parquet"
ALL_PRECURSORS = "all_precursors.parquet"
ALL_PRECURSORS_FULL = "all_precursors_full.parquet"
# Runs written before these names had ALL_PRECURSORS here, in their outputs/ folder
OLD_ALL_PRECURSORS = os.path.join("outputs", "all_IDs_filtered.parquet")
ID_SUMMARY = "id_summary.txt"
# FILTERED_IDS' and ALL_PRECURSORS' columns, those the run has: everything combining
# the runs (multi_run.combine_runs) and the MBR library read, and the IDs' own
ID_COLUMNS = ["stripped_seq", "z", "untag_prec", "file_name", "channel", "is_decoy", "is_decoy_channel", "Qvalue",
              "Protein_Qvalue", "PredVal", "ChannelScore", "protein", "protein_group", "Channel_Qvalue",
              "Protein_Channel_Qvalue", "plex_Area", "plex_bg", "plex_snr", "MS1_quality", "MS1_quality_pass",
              "seq", "silac_channel", "untag_seq", "rt", "mz", "prec_im", "coeff", "time_channel"]


def all_precursors_path(results_folder):
    """A run's ALL_PRECURSORS, or for a run written before it, its
    OLD_ALL_PRECURSORS; None when it has neither (a run that did not complete)."""
    for name in (ALL_PRECURSORS, OLD_ALL_PRECURSORS):
        path = os.path.join(results_folder, name)
        if os.path.isfile(path):
            return path
    return None


def id_counts(df, experiment):
    """The run's IDs at its FDR (--fdr), one row per (file, channel, SILAC
    channel), columns (kind, level), kind "Precursors" (untag_prec) or
    "Proteins" (protein groups, protein_group).  The real channels only: the
    decoy channel's IDs are none.

    Each level is what a precursor or protein in that channel must pass:
      - "Q": the run-level q-value, Qvalue (a protein: Protein_Qvalue, and a
        precursor there at that q-value)
      - "chan Q", when the run has a channel FDR: Channel_Qvalue (a
        protein: Protein_Qvalue and Protein_Channel_Qvalue)
    """
    real = ~df["is_decoy_channel"].astype(bool) if "is_decoy_channel" in df.columns else True
    targets = (df["is_decoy"] == False) & real
    passes = lambda column: df[column] < experiment.fdr       # NaN passes nothing
    levels = [("Q", passes("Qvalue"), passes("Qvalue"))]
    if {"Channel_Qvalue", "Protein_Channel_Qvalue"} <= set(df.columns) and df["Channel_Qvalue"].notna().any():
        levels.append(("chan Q", passes("Channel_Qvalue"), passes("Protein_Channel_Qvalue")))
    counts = {}
    for kind, unit in (("Precursors", "untag_prec"), ("Proteins", "protein_group")):
        for label, precursor, protein in levels:
            passing = targets & (precursor if kind == "Precursors" else protein & passes("Protein_Qvalue"))
            counts[(kind, label)] = (df[passing].drop_duplicates(subset=_ID_COUNT_KEYS + [unit])
                                     .groupby(_ID_COUNT_KEYS, dropna=False).size())
    return pd.DataFrame(counts).fillna(0).astype(int)


def _key_text(value):
    """A channel as it reads: 4, not 4.0; "-" for none (a row with no SILAC label)."""
    if isinstance(value, float):
        if np.isnan(value):
            return "-"
        if value.is_integer():
            return str(int(value))
    return str(value)


def _channel_columns(channel, silac_channel, timeplex, silac):
    """The key columns of one ID-count row: ([names], [texts]).  A tagged
    timeplex channel is "<time channel>_<tag channel>": two columns."""
    channel = _key_text(channel)
    if timeplex and "_" in channel:
        names, values = ["time", "channel"], channel.split("_", 1)
    else:
        names, values = (["time"] if timeplex else ["channel"]), [channel]
    if silac:
        names, values = names + ["SILAC"], values + [_key_text(silac_channel)]
    return names, values


def _sort_key(texts):
    return tuple((0, float(t), "") if t.replace(".", "", 1).lstrip("-").isdigit() else (1, 0.0, t)
                 for t in texts)


def id_table_lines(table, experiment, timeplex=False, silac=False, gap=3):
    """*table* (id_counts) as the lines of a text table, one per file: its
    channels sorted as numbers, the totals last, and over each kind's columns
    the kind ("Precursors", "Proteins") when it has more than one."""
    if table.empty:
        return [f"IDs at {_percent(experiment.fdr)} FDR: none"]
    columns = list(table.columns)
    two_levels = any(sum(k == kind for k, _ in columns) > 1 for kind, _ in columns)
    lines = []
    for file_name, rows in table.groupby(level="file_name", sort=False):
        keys = [_channel_columns(channel, silac_channel, timeplex, silac)
                for _, channel, silac_channel in rows.index]
        key_names = keys[0][0]
        body = sorted(([*values, *map(str, counts)] for (_, values), counts in zip(keys, rows.to_numpy())),
                      key=lambda row: _sort_key(row[:len(key_names)]))
        total = ["total"] + [""] * (len(key_names) - 1) + [str(int(n)) for n in rows.sum()]
        header = key_names + [label if two_levels else kind for kind, label in columns]
        widths = [max(len(row[i]) for row in [header, total, *body]) for i in range(len(header))]

        def line(cells):
            return (" " * gap).join(cell.rjust(width) for cell, width in zip(cells, widths)).rstrip()

        lines.append(f"IDs at {_percent(experiment.fdr)} FDR, {os.path.basename(str(file_name))}")
        if two_levels:
            # each kind's name over its columns, from the first of them
            spans, at = [], len(key_names)
            for kind in dict.fromkeys(kind for kind, _ in columns):
                n = sum(k == kind for k, _ in columns)
                spans.append((kind, sum(widths[at:at + n]) + gap * (n - 1)))
                at += n
            lead = sum(widths[:len(key_names)]) + gap * len(key_names)
            lines.append((" " * lead + (" " * gap).join(kind.ljust(width) for kind, width in spans)).rstrip())
        lines += [line(header), *map(line, body), line(total), ""]
    return lines[:-1]

def _percent(fraction):
    # 0.01 as "1%", 0.001 as "0.1%"
    return f"{100 * fraction:g}%"


def report_id_counts(df, experiment, results_folder=None):
    """The run's ID table (id_counts): into the log, its run-level IDs alone
    (Qvalue and Protein_Qvalue); into <results_folder>/ID_SUMMARY, those and, when the run
    has a channel FDR, its precursors and proteins at the channel q-value too."""
    table = id_counts(df, experiment)
    run_level = table[[column for column in table.columns if column[1] != "chan Q"]]
    layout = dict(timeplex=experiment.timeplex, silac=experiment.SILAC is not None)
    logger.info("")
    for line in id_table_lines(run_level, experiment, **layout):
        logger.info(line)
    if results_folder is not None:
        with open(os.path.join(results_folder, ID_SUMMARY), 'a') as f:
            print(*id_table_lines(table, experiment, **layout), sep="\n", file=f)


def filtered_ids(df, experiment):
    """The rows of *df* (pandas) that are the run's filtered IDs: targets, in a
    real channel, at Qvalue < experiment.fdr.  A boolean array."""
    return np.logical_and.reduce([~df["is_decoy"].astype(bool), ~df["is_decoy_channel"].astype(bool),
                                  (df["Qvalue"] < experiment.fdr).to_numpy()])


def write_full_parquet(df, path):
    """Write *df* to Parquet, column by column.

    Each column keeps the type pyarrow infers (lists stay lists, as the MS1
    quant's per-scan arrays do).  A column pyarrow cannot type -- an object
    column mixing numbers with strings -- is written as strings, as the CSV
    this replaces wrote everything.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    def _is_null(v):
        return v is None or (isinstance(v, float) and np.isnan(v))

    arrays = []
    for col in df.columns:
        try:
            arrays.append(pa.array(df[col], from_pandas=True))
        except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError):
            arrays.append(pa.array([None if _is_null(v) else str(v) for v in df[col]],
                                   type=pa.string()))
    pq.write_table(pa.Table.from_arrays(arrays, names=[str(c) for c in df.columns]), path)


def write_results(fdx_quant, fdc_list_cols, results_folder, experiment, output_level):
    """Into *results_folder*: ALL_PRECURSORS, every scored precursor (targets and
    decoys, at any q-value, the decoy channel flagged by is_decoy_channel), and
    FILTERED_IDS, the run's IDs (filtered_ids), both with ID_COLUMNS.  With full
    output (*output_level* 2 or 3), ALL_PRECURSORS_FULL too: every scored precursor with
    every column, its list columns (*fdc_list_cols*) joined back on, which is
    done only then."""
    logger.info("")
    logger.info(f"Saving Results to Folder - {os.path.abspath(results_folder)}")
    columns = [c for c in ID_COLUMNS if c in fdx_quant.columns]
    fdx_quant[columns].to_parquet(os.path.join(results_folder, ALL_PRECURSORS), index=False)
    fdx_quant.loc[filtered_ids(fdx_quant, experiment), columns].to_parquet(os.path.join(results_folder, FILTERED_IDS),
                                                               index=False)
    if output_level >= 2:
        # Parquet: it writes faster and far smaller than CSV, and the fragment
        # list columns stay lists
        full = fdx_quant.merge(fdc_list_cols.to_pandas(), on="__fdc_idx", how="left").drop(columns=["__fdc_idx"])
        write_full_parquet(full, os.path.join(results_folder, ALL_PRECURSORS_FULL))


# The ID plots (write_id_plots), into the run's results folder
IDS_OVER_RT_PLOT = "ids_over_rt.png"
IDS_OVER_MZ_PLOT = "ids_over_mz.png"
IDS_BY_LAST_AA_PLOT = "ids_by_last_aa_over_rt.png"
IDS_BY_CHARGE_PLOT = "ids_by_charge.png"
ID_PLOT_BINS = 50
# A last amino acid ending more than this share of the IDs gets a line of its
# own (last_aa_lines); the rest are drawn together as "other"
LAST_AA_MIN_SHARE = 0.10
# K and R keep their colours from run to run; any other amino acid with a line
# takes the next of the channel colours, the most frequent first
LAST_AA_COLORS = {"K": BLUE, "R": ORANGE}
OTHER_AA_COLOR = MUTED_COLOR


def write_id_plots(ids, results_folder, experiment):
    """The run's IDs over the gradient, over precursor m/z, by their last amino
    acid over the gradient, and by precursor charge, into
    *results_folder*, for its report.  *ids* is the run's scored IDs (pandas);
    the plots count identified_precursors.  Nothing if no precursor passes."""
    precursors = identified_precursors(ids, experiment)
    if precursors.empty:
        logger.info("ID plots: no precursor passes the FDR, so no ID plots")
        return
    folder = results_folder
    plot_ids_over_rt(precursors, folder)
    plot_ids_over_mz(precursors, folder)
    plot_ids_by_last_aa_over_rt(precursors, folder)
    plot_ids_by_charge(precursors, folder)


def identified_precursors(ids, experiment):
    """The filtered IDs of *ids* (filtered_ids), one row per untagged precursor
    however many channels it was found in (on timeplex, one per time channel,
    whose RTs differ): its row with the lowest Qvalue."""
    keys = ["untag_prec"] + (["time_channel"] if "time_channel" in ids.columns else [])
    passing = ids[filtered_ids(ids, experiment)]
    return passing.sort_values("Qvalue", kind="stable").drop_duplicates(subset=keys)


def _id_axes(title, xlabel, ylabel="Precursors"):
    fig, ax = panel()
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return fig, ax


def _id_histogram(values, title, xlabel, folder, name):
    fig, ax = _id_axes(f"{title} (n = {len(values):,})", xlabel)
    ax.hist(values, bins=ID_PLOT_BINS, color=BLUE, edgecolor="white", linewidth=0.5)
    save_figure(os.path.join(folder, name), fig)


# TODO: no RT unit on the ID plots' axes: once RT units are standardized across
# vendors (minutes on .raw/.mzML, seconds on .d), put the unit here too.
def plot_ids_over_rt(precursors, folder):
    """The precursors' RTs, a histogram.  Into *folder*/IDS_OVER_RT_PLOT."""
    _id_histogram(precursors["rt"].astype(float), "IDs over the gradient", "RT", folder, IDS_OVER_RT_PLOT)


def plot_ids_over_mz(precursors, folder):
    """The precursors' m/z, a histogram.  Into *folder*/IDS_OVER_MZ_PLOT."""
    _id_histogram(precursors["mz"].astype(float), "IDs over precursor m/z", "Precursor m/z", folder,
                  IDS_OVER_MZ_PLOT)


def last_aa_lines(last):
    """[(amino acid, colour)] of the last amino acids *last* (one per ID) that
    end more than LAST_AA_MIN_SHARE of them, the most frequent first: K and R
    in LAST_AA_COLORS, any other in the next channel colour not taken."""
    counts = pd.Series(last).value_counts()
    shown = [aa for aa, n in counts.items() if n > LAST_AA_MIN_SHARE * len(last)]
    spare = iter(c for c in CHANNEL_COLORS if c not in LAST_AA_COLORS.values())
    return [(aa, LAST_AA_COLORS[aa] if aa in LAST_AA_COLORS else next(spare)) for aa in shown]


def plot_ids_by_last_aa_over_rt(precursors, folder):
    """The precursors' RTs, one line for those ending in each of last_aa_lines
    and one for the rest, over the same bins.  Into *folder*/IDS_BY_LAST_AA_PLOT."""
    rt = precursors["rt"].astype(float).to_numpy()
    last = precursors["stripped_seq"].astype(str).str[-1].to_numpy()
    edges = np.histogram_bin_edges(rt, bins=ID_PLOT_BINS)
    fig, ax = _id_axes("IDs by last amino acid over the gradient", "RT")
    lines = last_aa_lines(last)
    groups = [(aa, colour, last == aa) for aa, colour in lines]
    groups.append(("other", OTHER_AA_COLOR, ~np.isin(last, [aa for aa, _ in lines])))
    for label, colour, mask in groups:
        if mask.any():
            counts, _ = np.histogram(rt[mask], bins=edges)
            ax.stairs(counts, edges, color=colour, linewidth=2, label=f"{label} (n = {mask.sum():,})")
    ax.legend(frameon=False)
    save_figure(os.path.join(folder, IDS_BY_LAST_AA_PLOT), fig)


def plot_ids_by_charge(precursors, folder):
    """The precursors at each charge, a bar each, labelled with its count.  Into
    *folder*/IDS_BY_CHARGE_PLOT."""
    counts = precursors["z"].astype(int).value_counts().sort_index()
    fig, ax = _id_axes(f"IDs by precursor charge (n = {counts.sum():,})", "Precursor charge")
    bars = ax.bar(counts.index, counts.to_numpy(), color=BLUE, width=0.7)
    ax.bar_label(bars, labels=[f"{n:,}" for n in counts.to_numpy()], padding=2, fontsize=8)
    ax.set_xticks(counts.index)
    ax.margins(y=0.1)
    save_figure(os.path.join(folder, IDS_BY_CHARGE_PLOT), fig)
