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
table per file of the IDs at ID_COUNT_FDR in each channel, into the log and
Summary.txt; the ID plots (write_id_plots), into <run>/ids/; and the ID tables
(write_results), every scored precursor, the filtered IDs (filtered_ids), and
the narrower tables of both.  Writing only: every column is made before
(MS1_quality: ms1_quant.add_ms1_quality)."""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.utils.figures import BLUE, CHANNEL_COLORS, GRID_COLOR, MUTED_COLOR, ORANGE, PANEL_SIZE, save_figure
from src.utils.logger import logger


# The ID counts' FDR, in the log and Summary.txt
ID_COUNT_FDR = 0.01
_ID_COUNT_KEYS = ["file_name", "channel", "silac_channel"]


def id_counts(df):
    """The run's IDs at ID_COUNT_FDR, one row per (file, channel, SILAC
    channel), columns (kind, level), kind "Precursors" or "Proteins".  The
    real channels only: the decoy channel's IDs are none.

    Each level is what a precursor or protein in that channel must pass:
      - "Q": the run-level q-value, Qvalue (a protein: Protein_Qvalue, and a
        precursor there at that q-value)
      - "chan Q", when the run has a channel FDR: Channel_Qvalue (a
        protein: Protein_Qvalue and Protein_Channel_Qvalue)
    """
    real = ~df["is_decoy_channel"].astype(bool) if "is_decoy_channel" in df.columns else True
    targets = (df["is_decoy"] == False) & real
    passes = lambda column: df[column] < ID_COUNT_FDR          # NaN passes nothing
    levels = [("Q", passes("Qvalue"), passes("Qvalue"))]
    if {"Channel_Qvalue", "Protein_Channel_Qvalue"} <= set(df.columns) and df["Channel_Qvalue"].notna().any():
        levels.append(("chan Q", passes("Channel_Qvalue"), passes("Protein_Channel_Qvalue")))
    counts = {}
    for kind, unit in (("Precursors", "untag_prec"), ("Proteins", "protein")):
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


def id_table_lines(table, timeplex=False, silac=False, gap=3):
    """*table* (id_counts) as the lines of a text table, one per file: its
    channels sorted as numbers, the totals last, and over each kind's columns
    the kind ("Precursors", "Proteins") when it has more than one."""
    if table.empty:
        return [f"IDs at {ID_COUNT_FDR:.0%} FDR: none"]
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

        lines.append(f"IDs at {ID_COUNT_FDR:.0%} FDR, {os.path.basename(str(file_name))}")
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

def report_id_counts(df, results_folder=None):
    """The run's ID table (id_counts): into the log, its run-level IDs alone
    (Qvalue and Protein_Qvalue); into <results_folder>/Summary.txt, those and, when the run
    has a channel FDR, its precursors and proteins at the channel q-value too."""
    table = id_counts(df)
    run_level = table[[column for column in table.columns if column[1] != "chan Q"]]
    layout = dict(timeplex=config.args.timeplex, silac=config.args.SILAC is not None)
    logger.info("")
    for line in id_table_lines(run_level, **layout):
        logger.info(line)
    if results_folder is not None:
        with open(results_folder + '/Summary.txt', 'a') as f:
            print(*id_table_lines(table, **layout), sep="\n", file=f)


def filtered_ids(df):
    """The rows of *df* (pandas) that are the run's filtered IDs: targets, in a
    real channel, at Qvalue < config.fdr_threshold.  A boolean array."""
    return np.logical_and.reduce([~df["is_decoy"].astype(bool), ~df["is_decoy_channel"].astype(bool),
                                  (df["Qvalue"] < config.fdr_threshold).to_numpy()])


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


def write_results(fdx_quant, fdc_list_cols, results_folder):
    """Into *results_folder*: outputs/all_precursors.parquet (every scored
    precursor with every column, its list columns, *fdc_list_cols*, joined back
    on; MS1_quality NaN outside the filtered IDs),
    filtered_precursors.parquet (filtered_ids, the fragment names decoded),
    and the same two with the main columns only, outputs/all_IDs_filtered.parquet
    and filtered_IDs.parquet."""
    # Re-attach the list columns we held back from fdc through the heavy
    # in-memory phase. Done here, just before the CSV write, so the merge
    # only happens once and the pipeline ran on a slim frame until now.
    _list_cols_pd = fdc_list_cols.to_pandas()
    fdx_quant = fdx_quant.merge(_list_cols_pd, on="__fdc_idx", how="left").drop(columns=["__fdc_idx"])
    del _list_cols_pd
    import gc as _gc_attach
    _gc_attach.collect()

    logger.info("")
    logger.info(f"Saving Results to Folder - {os.path.abspath(results_folder)}")
    ## save to results folder
    # Every scored precursor, targets and decoys (and the decoy channel, flagged
    # by is_decoy_channel).  Parquet rather than CSV: it writes faster and far
    # smaller, and the fragment list columns stay lists.
    write_full_parquet(fdx_quant, results_folder+"/outputs/all_precursors.parquet")
    filtered = fdx_quant[filtered_ids(fdx_quant)].copy()

    # Decode packed int32 frag codes into "y5_1" / "b3-H2O_2" strings, only for
    # the FDR-passing rows since decoding is expensive. In-place reassignment
    # keeps frag_names in its parquet position adjacent to the other six
    # fragment list columns (frag_errors, frag_mz, frag_int, obs_int,
    # unique_frag_mz, unique_obs_int).
    if "frag_names" in filtered.columns:
        from src.utils.frag_encoding import decode_frag_names
        filtered["frag_names"] = [
            list(decode_frag_names(np.asarray(codes, dtype=np.int32)))
            if codes is not None and len(codes) > 0 else []
            for codes in filtered["frag_names"]
        ]
    # The filtered precursors with every column.  Parquet: the CSV this replaced
    # took ~50 s and ~1 GB on a 9-plex run.
    write_full_parquet(filtered, results_folder+"/filtered_precursors.parquet")

    ### select minimum columns for parquet
    parquet_columns = ["stripped_seq","z","untag_prec","file_name","channel","is_decoy","is_decoy_channel","Qvalue", "Protein_Qvalue","PredVal","ChannelScore",
                       "protein", 'Channel_Qvalue', 'Protein_Channel_Qvalue', 'plex_Area', 'plex_bg', 'plex_snr', 'MS1_quality', 'MS1_quality_pass', 'seq', 'silac_channel', 'untag_seq',"rt","mz","prec_im","coeff",
                       "time_channel"]
    parquet_columns = [i for i in parquet_columns if i in fdx_quant.columns]
    fdx_quant[parquet_columns].to_parquet(results_folder+"/outputs/all_IDs_filtered.parquet")

    # filtered IDs with parquet columns 
    filtered[parquet_columns].to_parquet(results_folder + "/filtered_IDs.parquet", index=False)


# The ID plots (write_id_plots), into <run>/ID_PLOT_FOLDER
ID_PLOT_FOLDER = "ids"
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


def write_id_plots(ids, results_folder):
    """The run's IDs over the gradient, over precursor m/z, by their last amino
    acid over the gradient, and by precursor charge, into
    <results_folder>/ID_PLOT_FOLDER.  *ids* is the run's scored IDs (pandas);
    the plots count identified_precursors.  Nothing if no precursor passes."""
    precursors = identified_precursors(ids)
    if precursors.empty:
        logger.info("ID plots: no precursor passes the FDR, so no ID plots")
        return
    folder = os.path.join(results_folder, ID_PLOT_FOLDER)
    os.makedirs(folder, exist_ok=True)
    plot_ids_over_rt(precursors, folder)
    plot_ids_over_mz(precursors, folder)
    plot_ids_by_last_aa_over_rt(precursors, folder)
    plot_ids_by_charge(precursors, folder)


def identified_precursors(ids):
    """The filtered IDs of *ids* (filtered_ids), one row per untagged precursor
    however many channels it was found in (on timeplex, one per time channel,
    whose RTs differ): its row with the lowest Qvalue."""
    keys = ["untag_prec"] + (["time_channel"] if "time_channel" in ids.columns else [])
    passing = ids[filtered_ids(ids)]
    return passing.sort_values("Qvalue", kind="stable").drop_duplicates(subset=keys)


def _id_axes(title, xlabel, ylabel="Precursors"):
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _id_histogram(values, title, xlabel, folder, name):
    fig, ax = _id_axes(f"{title} (n = {len(values):,})", xlabel)
    ax.hist(values, bins=ID_PLOT_BINS, color=BLUE, edgecolor="white", linewidth=0.5)
    fig.tight_layout()
    save_figure(os.path.join(folder, name), fig)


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
    fig.tight_layout()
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
    fig.tight_layout()
    save_figure(os.path.join(folder, IDS_BY_CHARGE_PLOT), fig)
