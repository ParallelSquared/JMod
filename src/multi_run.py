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

import math
import os
from typing import NamedTuple

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import polars as pl

from statsmodels.nonparametric.smoothers_lowess import lowess

from src.fdr.fdr_protein import experiment_protein_fdr
from src.fdr.model import target_decoy_qvalues
from src.protein_quant import protein_quantities
from src.utils.logger import logger
from src.utils.parse_peptides import change_seq, tag_site_residues, untag_sequences
from src.utils.errors import JModError
from src.utils.figures import (BLUE, BLUE_RAMP, DARK_BLUE, GRID_COLOR, LIGHT_BLUE, MUTED_COLOR, ORANGE,
                               SURFACE_COLOR, TEXT_COLOR)
from src.utils.io.write_results import all_precursors_path
from src.utils.misc_functions import datestamped
from src.utils.run_report import pdf_pages, write_experiment_report as write_experiment_qc_report

# The first pass's IDs that go into the match-between-runs library are those
# with their run-level q-value, Qvalue, below the FDR threshold.  Global_Qvalue
# is the stricter choice, keeping the union of the runs' IDs at the FDR threshold.

# A run is aligned to the reference only if they share at least this many precursors
_MIN_SHARED_FOR_ALIGNMENT = 20


class _Level(NamedTuple):
    """What the experiment report's figures of one level (precursor or
    protein) are about.  Its q-values are named in the labels by their columns."""
    key: str             # the column the global q-value is computed per
    noun: str            # e.g. "precursor", in the labels
    global_q: str        # its global q-value
    channel_q: str       # its channel FDR's q-value
    run_q: str           # its run-level q-value


_PRECURSOR_LEVEL = _Level("untag_prec", "precursor", "Global_Qvalue", "Channel_Qvalue", "Qvalue")
_PROTEIN_LEVEL = _Level("protein_group", "protein", "Protein_Global_Qvalue", "Protein_Channel_Qvalue", "Protein_Qvalue")

# The columns that can tell an ID's channel apart within a run, and their names
# in the plots, outermost first: within a run, time channels group channels.
# Those that vary in an experiment make its (run, channel) units
_CHANNEL_COLUMNS = {"time_channel": "time channel", "silac_channel": "SILAC channel", "channel": "channel"}


class _IdLevel(NamedTuple):
    """One q-value an ID can pass in a (run, channel), for the data
    completeness figure."""
    column: str          # the per-run table's column saying whether the ID passes; None: every ID does
    label: str           # in the legends: the q-value's column (_Units.id_levels)
    shade: str           # its shade of the channel's colour: "dark", "full" or "light"


# The q-value levels' shades of blue, the palette's own steps
_BLUE_SHADES = {"dark": DARK_BLUE, "full": BLUE, "light": LIGHT_BLUE}

# From the strictest, as (column, shade).  The run-level IDs pass their
# run-level q-value (Qvalue; Protein_Qvalue); the
# global q-value is per ID over the experiment, so it can sit anywhere below
# them.  qvalue_pass is on the channel FDR's q-value, and plotted only when the
# runs have one
_ID_LEVELS = [("qvalue_pass", "dark"), ("retained", "full"), (None, "light")]


def combine_runs(completed_run_folders, experiment_dir, target_decoy_ratio, fdr_threshold,
                 protein_mode="restricted"):
    """Combine the completed runs into one table, and report on it.

    *completed_run_folders* maps each completed run's index to its results
    folder.  Writes combined_filtered_IDs.parquet in *experiment_dir*: every
    run's IDs that pass the run-level FDR, with a global q-value per untagged
    precursor and, on the experiment's protein groups (collect_results), per
    protein group, made with *protein_mode* (--protein_groups).  Nothing is
    filtered on the global q-values; that is left to the user.  Beside it the
    groups' quantities, combined_proteins.parquet (combined_proteins), the
    experiment's report, EXPERIMENT_REPORT (write_experiment_report), and its
    QC report, experiment_qc_report.pdf: every run's search QC page
    (run_report.write_experiment_report).  Each is datestamped if its name is
    taken.  Returns the combined table.
    """
    logger.info("")
    logger.info(f"Combining the results of {len(completed_run_folders)} run(s)")
    df, _, _ = collect_results(completed_run_folders, target_decoy_ratio, fdr_threshold,
                               protein_mode)

    combined_path = datestamped(os.path.join(experiment_dir, "combined_filtered_IDs.parquet"))
    df.write_parquet(combined_path)
    logger.info(f"Combined IDs written to {os.path.abspath(combined_path)}")
    proteins_path = datestamped(os.path.join(experiment_dir, "combined_proteins.parquet"))
    combined_proteins(df, fdr_threshold).write_parquet(proteins_path)
    logger.info(f"Combined proteins written to {os.path.abspath(proteins_path)}")
    write_experiment_report(df, sorted(completed_run_folders), experiment_dir, fdr_threshold)
    write_experiment_qc_report(experiment_dir, completed_run_folders)
    return df


def collect_results(folder_path_dict, target_decoy_ratio, fdr_threshold, protein_mode="restricted"):
    """Every run's IDs, with a global q-value for each untagged precursor
    (global_qvalues), and on the experiment's protein groups
    (fdr_protein.experiment_protein_fdr: made with *protein_mode*) each run's
    protein q-values and the groups' global one.  Each run's own groups and protein q-values are
    replaced.

    Returns (the run-level IDs that pass *fdr_threshold*, sorted by precursor,
    with both global q-values; global_qvalues' table for untagged precursors;
    the protein groups' maps).
    """
    df = pl.concat([
        pl.scan_parquet(all_precursors_path(folder_path))
        .with_columns(pl.lit(run_idx).alias("run_idx"))
        for run_idx, folder_path in folder_path_dict.items()
    ], how="vertical_relaxed")  # a column's type can differ between runs (e.g. channel int vs float)
    available = df.collect_schema().names()

    # The protein groups and q-values, before the library decoys and the decoy
    # channel are dropped: they are the nulls
    protein_inputs = ["run_idx", "protein", "untag_prec", "untag_seq", "Qvalue", "PredVal", "is_decoy", "channel",
                      *(c for c in ("is_decoy_channel", "ChannelScore", "time_channel") if c in available)]
    df = df.drop([c for c in ("protein_group", "Protein_Qvalue", "Protein_Channel_Qvalue") if c in available]
                 ).with_row_index("_row")
    proteins, protein_maps = experiment_protein_fdr(df.select("_row", *protein_inputs).collect().to_pandas(),
                                                    fdr_threshold, protein_mode, target_decoy_ratio)
    protein_columns = [c for c in ("protein_group", "Protein_Qvalue", "Protein_Channel_Qvalue",
                                   "Protein_Global_Qvalue") if c in proteins.columns]
    df = df.join(pl.from_pandas(proteins[["_row", *protein_columns]]).lazy(), on="_row", how="left")

    # Every column of the runs' filtered IDs (write_results.ID_COLUMNS), those
    # they carry: timeplex runs have each ID's time channel, the channel FDR's
    # columns are there with a decoy channel, and the rest when the results were
    # written with them
    available = df.collect_schema().names()
    # The decoy channel is a null draw, not an identification: it is left out of
    # the combined IDs entirely, so it reaches neither the global q-values, the
    # per-run counts and plots, nor the MBR library (which reads these IDs)
    if "is_decoy_channel" in available:
        df = df.filter(~pl.col("is_decoy_channel").fill_null(False))
    def carried(*columns):
        return [c for c in columns if c in available]
    df = (
        df
        .select(["run_idx", "file_name", "protein", "protein_group", "seq", "z", "channel", "silac_channel",
                 *carried("time_channel"),
                 "PredVal", *carried("ChannelScore"), "Qvalue", *carried("Channel_Qvalue"),
                 "Protein_Qvalue",
                 *carried("Protein_Channel_Qvalue"), "Protein_Global_Qvalue",
                 "plex_Area", *carried("plex_bg", "plex_snr", "coeff", "MS1_quality", "MS1_quality_pass"),
                 "stripped_seq", "untag_seq", "untag_prec",
                 "mz", "rt", *carried("prec_im"), "is_decoy"])
        .with_columns(
            (pl.col("seq") + pl.lit("_") + pl.col("z").cast(pl.Int16).cast(pl.String)).alias("Prec")
        )
    )

    untag_prec_global_qs = global_qvalues(df, "untag_prec", target_decoy_ratio, "Global_Qvalue")

    df = (
        df
        .filter(pl.col("Qvalue") < fdr_threshold)
        .filter(pl.col("is_decoy") == False)
        .join(
            untag_prec_global_qs.lazy().select(["untag_prec", "Global_Qvalue"]),
            on="untag_prec",
            how="left",
        )
        .sort(["untag_prec", "Prec", "run_idx"])
        .collect()
    )

    return df, untag_prec_global_qs, protein_maps


def combined_proteins(df, fdr_threshold):
    """The experiment's protein groups, long: one row per target group, run
    and channel with a run-level ID (Qvalue) of the group's, from
    collect_results' table *df*.

    Protein_MaxLFQ and Protein_Channel_MaxLFQ are the group's quantity in the
    run and channel (protein_quant.protein_quantities): from its precursors
    there, or only those also passing Channel_Qvalue; NaN where MaxLFQ gives
    none.  N_Precursors_Global is the group's untagged precursors (untag_prec)
    at Global_Qvalue < *fdr_threshold*, the same on every row of the group.
    The protein q-values are *df*'s; Protein_Channel_Qvalue and
    Protein_Channel_MaxLFQ only with a decoy channel."""
    available = df.columns
    channels = [c for c in _CHANNEL_COLUMNS if c in available]
    keys = ["protein_group", "run_idx", "file_name", *channels]
    qvalues = [c for c in ("Protein_Qvalue", "Protein_Channel_Qvalue", "Protein_Global_Qvalue")
               if c in available]
    n_global = (df.filter(pl.col("Global_Qvalue") < fdr_threshold)
                .group_by("protein_group")
                .agg(pl.col("untag_prec").n_unique().cast(pl.UInt32).alias("N_Precursors_Global")))
    quantities = protein_quantities(df, fdr_threshold, ["run_idx", *channels])
    sample_keys = ["protein_group", "run_idx", *channels]
    maxlfq = [c for c in quantities.columns if c not in sample_keys]
    return (
        df.filter(pl.col("protein_group").is_not_null())
        .group_by(keys)
        .agg(pl.col(qvalues).first())
        .join(n_global, on="protein_group", how="left")
        .join(quantities, on=sample_keys, how="left", nulls_equal=True)
        .with_columns(pl.col("N_Precursors_Global").fill_null(0), pl.col(maxlfq).fill_null(float("nan")))
        .select(*keys, *maxlfq, "N_Precursors_Global", *qvalues)
        .sort(keys)
    )


def global_qvalues(df, key, target_decoy_ratio, qvalue_name):
    """A global q-value for each *key* (untag_prec, or protein), over every run.

    Each key's target and decoy are ranked by their best score across runs,
    channels and SILAC channels (and a protein's precursors), PredVal, and targets and
    decoys are counted as the per-run q-value does.  Returns one row per key and
    is_decoy with its best score (MaxScore) and the q-value, named
    *qvalue_name*: JMod's estimator (model.target_decoy_qvalues), with
    tied scores ranked targets first, then by *key*, so the order never depends
    on the runs' row order.
    """
    # A decoy shares its target's protein name, so they are told apart by is_decoy
    scores = df.group_by(key, "is_decoy").agg(pl.col("PredVal").max().alias("MaxScore"))

    # group_by's order is arbitrary: sorted, so the output's row order is fixed
    scores = scores.sort("is_decoy", key).collect()
    qvalues = target_decoy_qvalues(scores["MaxScore"].to_numpy(), scores["is_decoy"].to_numpy(),
                                   target_decoy_ratio)
    return scores.with_columns(pl.Series(qvalue_name, qvalues))


def _channel_q(df, column="Channel_Qvalue"):
    """*column* (Channel_Qvalue, Protein_Channel_Qvalue) where the channel FDR
    gave it; None where not."""
    return column if column in df.columns and df[column].is_not_null().any() else None


def _passes_channel_q(df, fdr_threshold, column="Channel_Qvalue"):
    """Whether a row passes its channel FDR's *column*, or with no channel FDR
    True: every run-level ID is in its channel."""
    column = _channel_q(df, column)
    return pl.col(column) < fdr_threshold if column else pl.lit(True)


def precursors_per_run(df, units, fdr_threshold):
    """One row per (run, channel) unit and untagged precursor it identifies,
    for the plots, with the unit's index in *units* (``unit``).

    ``area`` is the plex_Area (0 when there is none), ``log2_area`` its log2
    (null when there is none), ``retained`` whether the precursor passes the
    global q-value, and ``qvalue_pass`` whether it passes its channel's own
    q-value (Channel_Qvalue), not only its plex set's Qvalue: True throughout without
    a channel FDR.
    """
    return units.index(
        df.group_by("run_idx", *units.columns, "untag_prec")
        .agg(
            pl.col("plex_Area").fill_nan(None).sum().alias("area"),
            (pl.col("Global_Qvalue").first() < fdr_threshold).alias("retained"),
            _passes_channel_q(df, fdr_threshold).any().alias("qvalue_pass"),
        )
        .with_columns(
            pl.when(pl.col("area") > 0).then(pl.col("area").log(2)).alias("log2_area")
        )
    )


def proteins_per_run(df, units, fdr_threshold):
    """One row per (run, channel) unit and protein group it identifies at the
    run-level protein q-value, among its run-level precursor IDs, for the
    plots, with the unit's index in *units* (``unit``).

    ``retained`` is whether the protein passes the global protein q-value, and
    ``qvalue_pass`` whether it passes its channel FDR there
    (Protein_Channel_Qvalue): True throughout without one.  The protein q-value
    is the run's, over every channel.
    """
    return units.index(
        df.filter(pl.col("Protein_Qvalue") < fdr_threshold)
        .group_by("run_idx", *units.columns, "protein_group")
        .agg((pl.col("Protein_Global_Qvalue").first() < fdr_threshold).alias("retained"),
             _passes_channel_q(df, fdr_threshold, "Protein_Channel_Qvalue").any().alias("qvalue_pass"))
    )


class _Units:
    """The (run, channel) units the experiment report shows, in order: each
    run's channels.

    The channel columns are those that vary in the experiment (time channel,
    SILAC channel, mass tag channel), outermost first.  With none, as
    label-free, a unit is a run.  Every run is given every channel, so one with
    no IDs in a channel still shows it, empty.
    """

    def __init__(self, df, run_idxs):
        self.run_idxs = run_idxs
        self.columns = [c for c in _CHANNEL_COLUMNS if c in df.columns and df[c].n_unique() > 1]
        runs = pl.DataFrame({"run_idx": run_idxs}, schema={"run_idx": df.schema["run_idx"]})
        if self.columns:
            channels = df.select(self.columns).unique().sort(self.columns)
            runs = runs.join(channels, how="cross")
        self.frame = runs.sort("run_idx", *self.columns).with_row_index("unit")
        self.channels = [tuple(row) for row in channels.rows()] if self.columns else [()]
        self.n_units = self.frame.height
        # e.g. "channel", and "(run, channel) pairs" for the axis labels
        self.channel_name = ", ".join(_CHANNEL_COLUMNS[c] for c in self.columns)
        self.plural = f"(run, {self.channel_name}) pairs" if self.columns else "runs"
        # Each channel's name in the figures, e.g. "Channel 4", or "Time channel 1, Channel 4"
        self.channel_labels = [", ".join(f"{_first_upper(_CHANNEL_COLUMNS[c])} {self._value(v)}"
                                         for c, v in zip(self.columns, channel)) for channel in self.channels]
        # Whether the runs have a channel FDR's q-value
        self.has_channel_q = _channel_q(df) is not None

    def index(self, table):
        """*table* with each row's unit index (``unit``), matched on its run and channel columns."""
        keys = self.frame.select("unit", "run_idx", *self.columns)
        return table.join(keys, on=["run_idx", *self.columns], how="inner")

    def counts(self, table, column=None):
        """Per unit, in order: *table*'s rows, or its rows where *column* is true."""
        rows = table if column is None else table.filter(pl.col(column))
        by_unit = dict(rows.group_by("unit").len().iter_rows())
        return np.array([by_unit.get(u, 0) for u in range(self.n_units)])

    def id_levels(self, level):
        """The q-value levels to plot for *level*, each labelled with its
        column: the channel FDR's when the runs have one, the global q-value,
        and the run-level q-value."""
        labels = {"qvalue_pass": level.channel_q, "retained": level.global_q, None: level.run_q}
        return [_IdLevel(column, labels[column], shade) for column, shade in _ID_LEVELS
                if column != "qvalue_pass" or self.has_channel_q]

    @staticmethod
    def _value(v):
        return f"{v:g}" if isinstance(v, float) else str(v)


def _first_upper(text):
    # "SILAC channel" stays as it is, "time channel" becomes "Time channel"
    return text[:1].upper() + text[1:]


def first_pass_decoy_ids(completed_run_folders, fdr_threshold, qvalue_column=None):
    """The first pass's decoy IDs below *fdr_threshold* on *qvalue_column*
    (Qvalue), from each run's all_precursors.parquet (write_results.all_precursors_path), the file its target
    IDs come from (the combined IDs keep no decoys).  The decoy channel is
    left out, as it is of the targets.  Rows as the combined IDs'
    (run_idx, untag_prec, rt, PredVal, the q-value, is_decoy, and
    time_channel on timeplex), for mbr_library_rts."""
    qvalue_column = qvalue_column or "Qvalue"
    frames = []
    for run_idx, folder in sorted(completed_run_folders.items()):
        lf = pl.scan_parquet(all_precursors_path(folder))
        available = lf.collect_schema().names()
        keep = pl.col("is_decoy") & (pl.col(qvalue_column) < fdr_threshold)
        if "is_decoy_channel" in available:
            keep = keep & ~pl.col("is_decoy_channel").fill_null(False)
        frames.append(lf.filter(keep).select(
            pl.lit(run_idx).alias("run_idx"), "untag_prec", "rt", "PredVal", qvalue_column, "is_decoy",
            *(["time_channel"] if "time_channel" in available else [])).collect())
    return pl.concat(frames, how="vertical_relaxed") if frames else None


def mbr_library_rts(combined_ids, fdr_threshold, pdf=None, qvalue_column=None, decoy_ids=None):
    """One aligned RT for every untagged precursor the first pass identified,
    target or decoy (*decoy_ids*, first_pass_decoy_ids): decoys go through
    the same selection and alignment as the targets, so that in the
    match-between-runs search they are as close to the false targets the
    library carries as the first pass's decoys were to its own.

    The IDs are those with *qvalue_column* below *fdr_threshold*: by default
    their run-level q-value, Qvalue.  Each run's
    RTs are aligned to a reference run, the one with the most IDs: a LOWESS fit
    of the RT difference over the precursors the two share, after dropping
    differences more than 4 SD from their mean, is added to every RT of the
    run.  A precursor's library RT is then its reference-run RT, or else the
    median of its aligned RTs.  Within a run, a precursor identified in several
    channels takes the RT of its best-scoring one (by PredVal; with channels
    every channel of a plex set has the set's PredVal, and it takes the earliest).

    On timeplex each time channel of each run is aligned as a unit of its own,
    so the channels' offsets are removed along with the drift between runs.
    ##TODO test on timeplex data once the timeplex changes are merged

    The alignment is fitted on the targets alone, and applied to both.

    With *pdf* (an open PdfPages: --output_level 3's mbr.pdf), its pages: the library's
    size by run, then each run's alignment to the reference.  Returns one row
    per untag_prec and is_decoy, with its rt.
    """
    qvalue_column = qvalue_column or "Qvalue"
    ids = combined_ids.filter(pl.col(qvalue_column) < fdr_threshold, ~pl.col("is_decoy"))
    if ids.is_empty():
        raise JModError("The first pass identified no precursors, so there is no "
                        "match-between-runs library to build")
    unit_columns = ["run_idx"] + (["time_channel"] if "time_channel" in ids.columns else [])
    columns = [*unit_columns, "untag_prec", "rt", "PredVal", "is_decoy"]
    if decoy_ids is not None:
        ids = pl.concat([ids.select(columns),
                         decoy_ids.filter(pl.col(qvalue_column) < fdr_threshold, pl.col("is_decoy"))
                         .select(columns)], how="vertical_relaxed")
    unit_rts = (
        ids.group_by(*unit_columns, "untag_prec", "is_decoy")
        .agg(pl.col("rt").sort_by(["PredVal", "rt"], descending=[True, False]).first().cast(pl.Float64))
    )
    units = {unit: frame.drop(unit_columns)
             for unit, frame in unit_rts.partition_by(unit_columns, as_dict=True).items()}
    n_targets = {unit: int((~frame["is_decoy"]).sum()) for unit, frame in units.items()}
    reference = max(sorted(units), key=lambda unit: n_targets[unit])
    logger.info(f"MBR library: aligning RTs to {_unit_name(reference, unit_columns)}, "
                f"which has the most IDs ({n_targets[reference]:,})")
    reference_rts = units[reference].filter(~pl.col("is_decoy")).drop("is_decoy").rename({"rt": "reference_rt"})

    if pdf is not None:
        _add_page(pdf, plot_library_size_by_run(combined_ids.filter(~pl.col("is_decoy")), fdr_threshold,
                                                qvalue_column))
    aligned = [units[reference].with_columns(pl.lit(True).alias("is_reference"))]
    for unit in sorted(units):
        if unit == reference:
            continue
        name = _unit_name(unit, unit_columns)
        shared = units[unit].filter(~pl.col("is_decoy")).join(reference_rts, on="untag_prec")
        if shared.height < _MIN_SHARED_FOR_ALIGNMENT:
            logger.warning(f"MBR library: {name} shares only {shared.height} precursors with the "
                           f"reference, too few to align; its RTs are left out")
            continue
        shared_rt = shared["rt"].to_numpy()
        delta, kept, curve = _fit_rt_alignment(shared_rt, shared["reference_rt"].to_numpy())
        if pdf is not None:
            _add_page(pdf, plot_rt_alignment(shared_rt, delta, kept, curve, name))
        rt = units[unit]["rt"].to_numpy()
        aligned.append(units[unit].with_columns(
            pl.Series("rt", rt + np.interp(rt, curve[:, 0], curve[:, 1])),
            pl.lit(False).alias("is_reference"),
        ))

    return (
        pl.concat(aligned)
        .group_by("untag_prec", "is_decoy")
        .agg(
            pl.when(pl.col("is_reference").any())
            .then(pl.col("rt").filter(pl.col("is_reference")).first())
            .otherwise(pl.col("rt").median())
            .alias("rt")
        )
        .sort("is_decoy", "untag_prec")
    )


def library_untag_prec(store, mass_tag, SILAC):
    """Each entry's untag_prec, as the results name it: the sequence without
    its mass tag or SILAC label, and the charge."""
    return (pl.Series(untag_sequences(store.mod_seq, mass_tag, SILAC), dtype=pl.String)
            + "_" + pl.Series(store.prec_z).cast(pl.Int64).cast(pl.String))


def mbr_targets(targets, library_rts, mass_tag, SILAC, untag_prec=None):
    """The library targets the first pass identified, with their aligned RTs.

    *targets* is the input library as loaded, before decoys and tagging.
    Tagged or detagged, it is matched on untag_prec (*untag_prec*, its
    library_untag_prec, when already made).  Returns a new target store of
    the matched entries, with their iRT replaced by the aligned RT (on the
    reference run's time scale).
    """
    if untag_prec is None:
        untag_prec = library_untag_prec(targets, mass_tag, SILAC)
    rt = untag_prec.replace_strict(library_rts["untag_prec"], library_rts["rt"],
                                   default=None, return_dtype=pl.Float64)
    matched = rt.is_not_null()
    if not matched.any():
        raise JModError("No first-pass ID matches an entry of the spectral library, "
                        "so there is no match-between-runs library to build")
    logger.info(f"MBR library: {int(matched.sum()):,} of {len(targets):,} library precursors "
                f"were identified in the first pass")
    mbr = targets.subset_entries(matched.to_numpy())
    mbr.iRT = rt.filter(matched).to_numpy().astype(targets.iRT.dtype)
    return mbr


# --decoy rules that are their own inverse: applied to a decoy, they give its target
_SELF_INVERSE_RULES = ("rev", "rev_nc", "rev_tag")


def _composition(stripped, z):
    """Residue composition and charge, e.g. "EIKLV_2": what a decoy shares
    with the target it was made from, under any --decoy rule that only
    moves residues (mbr_decoys, for shuffle)."""
    return pl.Series(stripped, dtype=pl.String).str.split("").list.sort().list.join("") + "_" + z


def mbr_decoys(targets, decoy_rts, mass_tag, SILAC, rules, mods, tag=None, tag_sites="", untag_prec=None):
    """The first pass's decoys in *decoy_rts* (untag_prec, rt), made again
    from their targets in *targets*, the input library as loaded.

    A decoy is a function of its target's sequence alone (decoy_permutation),
    so it is the decoy create_decoy_lib makes from that target with the
    first pass's *rules* (--decoy), *tag* and *tag_sites*.  Each decoy's
    target is found by applying *rules* to the decoy: rev, rev_nc and rev_tag
    are their own inverses (rev_tag keeping the same tag sites).  shuffle,
    seeded on the target's sequence, cannot be undone: its candidates are the
    targets with the decoy's residues and charge (_composition).  The
    candidates' decoys are made, and matched on untag_prec.

    Returns a store of the decoys found, in *decoy_rts*' order, each with its
    aligned RT as its iRT, or None when there are none.
    """
    from src.models.spec_lib.library_store import SpectrumLibraryStore
    if decoy_rts is None or decoy_rts.is_empty():
        return None
    if untag_prec is None:
        untag_prec = library_untag_prec(targets, mass_tag, SILAC)
    decoy_prec = decoy_rts["untag_prec"]
    parts = decoy_prec.str.extract_groups(r"^(.*)_(\d+)$")
    decoy_seq, z = parts.struct.field("1"), parts.struct.field("2")
    if rules in _SELF_INVERSE_RULES:
        # untag_prec has no tag, so rev_tag is given the tag's residues: the
        # positions a tagged library's tags anchor, and an untagged one's tag_sites
        sites = tag_sites or tag_site_residues(tag)
        target_prec = pl.Series([f"{change_seq(s, rules, tag_sites=sites)}_{c}"
                                 for s, c in zip(decoy_seq.to_list(), z.to_list())], dtype=pl.String)
        candidates = np.flatnonzero(untag_prec.is_in(target_prec.unique()).to_numpy())
    else:
        wanted = _composition(decoy_seq.str.replace_all(r"\([^)]*\)", ""), z)
        composition = _composition(pl.Series(targets.seq, dtype=pl.String),
                                   pl.Series(targets.prec_z).cast(pl.Int64).cast(pl.String))
        candidates = np.flatnonzero(composition.is_in(wanted.unique()).to_numpy())
    made = SpectrumLibraryStore.from_target_with_decoys(targets.take_entries(candidates), rules, mods,
                                                        tag=tag, tag_sites=tag_sites)
    n = made.n_targets
    made_prec = library_untag_prec(made, mass_tag, SILAC)
    position = dict(zip(made_prec[n:].to_list(), range(n, len(made))))
    found = [position.get(prec) for prec in decoy_prec.to_list()]
    if None in found:
        logger.warning(f"MBR library: {found.count(None)} of {len(found)} first-pass decoys could not be "
                       f"made again from the library, and are left out")
    keep = np.array([i for i, f in enumerate(found) if f is not None], dtype=np.intp)
    if keep.size == 0:
        return None
    decoys = made.take_entries([found[i] for i in keep])
    decoys.iRT = decoy_rts["rt"].to_numpy()[keep].astype(targets.iRT.dtype)
    return decoys


def _fit_rt_alignment(rt, reference_rt):
    """LOWESS fit of the difference reference_rt - rt against rt.

    Differences more than 4 SD from their mean are left out of the fit.
    Returns (delta, kept, curve); the curve's columns are rt and the
    correction to add to it.
    """
    delta = reference_rt - rt
    # <= rather than <: runs with no spread at all keep every point
    kept = np.abs(delta - delta.mean()) <= 4 * np.std(delta, ddof=1)
    # delta: fit at points 1% of the RT range apart and interpolate between
    # them, the same curve in a fraction of the time
    curve = lowess(delta[kept], rt[kept], frac=0.2, delta=0.01 * np.ptp(rt[kept]), return_sorted=True)
    return delta, kept, curve


def _unit_name(unit, unit_columns):
    # e.g. "run 3", or "run 3, time channel 1" on timeplex
    parts = [f"run {unit[0]}"]
    if len(unit_columns) > 1:
        parts.append(f"time channel {int(unit[1])}")
    return ", ".join(parts)


# ---------------------------------------------------------------- the experiment report

EXPERIMENT_REPORT = "experiment_report.pdf"
# Its pages: landscape US letter, two figures to a page
_REPORT_PAGE = (11, 8.5)
_REPORT_STYLE = {"font.size": 8, "axes.titlesize": 11, "axes.titlecolor": TEXT_COLOR,
                 "axes.labelcolor": MUTED_COLOR, "xtick.color": MUTED_COLOR, "ytick.color": MUTED_COLOR}
# The heat strips: a sequential blue, and peach, a light orange apart from the
# blues, for a (run, channel) with no IDs
_STRIP_CMAP = LinearSegmentedColormap.from_list("blues", BLUE_RAMP)
_NO_IDS_COLOR = matplotlib.colors.to_hex(0.4 * np.array(matplotlib.colors.to_rgb(ORANGE)) + 0.6)
_STRIP_CMAP.set_bad(_NO_IDS_COLOR)
# Up to this many runs every run is named on the run axis; past it about this many, evenly spread
_MAX_RUN_LABELS = 40
# A run's name on the axis is cut to this many characters, keeping its start and end
_MAX_RUN_LABEL = 20
# The runs page: runs down a column, and at most this many columns to a page
_RUNS_PER_COLUMN, _MAX_RUN_COLUMNS = 45, 3


# Common proteases, to tell from a sample's peptides which digested it: the
# residues each cuts at, on which side of them ("C": after, "N": before), and
# the residues after a site that block the cut (trypsin's P)
_PROTEASES = {
    "Trypsin": ("KR", "C", "P"),
    "Lys-C": ("K", "C", ""),
    "Arg-C": ("R", "C", "P"),
    "Glu-C": ("E", "C", ""),
    "Chymotrypsin": ("FWY", "C", "P"),
    "Asp-N": ("D", "N", ""),
    "Lys-N": ("K", "N", ""),
}
# A protease is taken only when at least this share of the peptides end where it cuts
_MIN_PROTEASE_END_SHARE = 0.8


def _detect_protease(peptides):
    """The protease (a _PROTEASES key) where most of *peptides* (stripped
    sequences) end, or None when none fits at least _MIN_PROTEASE_END_SHARE of
    them: a digest's peptides end where it cut, protein termini aside.  Of
    those fitting about as well as the best (within 2 points), the one cutting
    at the fewest residues: peptides ending only in K are Lys-C's, not trypsin's.
    """
    peptides = [p for p in peptides if p]
    if not peptides:
        return None
    shares = {name: sum((p[-1] if side == "C" else p[0]) in residues for p in peptides) / len(peptides)
              for name, (residues, side, _) in _PROTEASES.items()}
    best = max(shares.values())
    if best < _MIN_PROTEASE_END_SHARE:
        return None
    return min((name for name, share in shares.items() if share >= best - 0.02),
               key=lambda name: len(_PROTEASES[name][0]))


def _missed_cleavages(peptide, protease):
    """How many sites *protease* (a _PROTEASES key) cuts at inside *peptide* (a
    stripped sequence), not at its ends: its missed cleavages."""
    residues, side, blocked = _PROTEASES[protease]
    if side == "C":
        return sum(peptide[i] in residues and peptide[i + 1] not in blocked for i in range(len(peptide) - 1))
    return sum(peptide[i] in residues for i in range(1, len(peptide)))


def write_experiment_report(df, run_idxs, experiment_dir, fdr_threshold):
    """The experiment's figures, <experiment_dir>/EXPERIMENT_REPORT
    (datestamped if one is there already), from the combined IDs *df* of the
    runs *run_idxs*.

    Two figures to a landscape page: the precursors and proteins each run
    identifies; each run's intensity; its missed cleavages, when the protease
    can be told from the peptides; the data completeness; then the runs, listed
    in order.  The per-run figures have the runs along x, by name
    (_run_labels), so they read the same at 1 run or 200.  With channels (mass
    tag, SILAC or time channels) the run-level value is a line above a heat
    strip of the channels, a row each, so a channel low in every run shows as a
    pale row and a bad run as a pale column.  Returns its path, or None (a
    warning) when it could not be written: the experiment goes on without it.
    """
    out = datestamped(os.path.join(experiment_dir, EXPERIMENT_REPORT))
    part = out + ".part"
    try:
        with matplotlib.rc_context(_REPORT_STYLE):
            report = _ExperimentReport(df, run_idxs, fdr_threshold)
            with pdf_pages()(part) as pdf:
                for page in report.pages():
                    pdf.savefig(page)
        os.replace(part, out)
    except Exception as error:
        logger.warning(f"Could not write the experiment report {out} ({type(error).__name__}: {error})")
        if os.path.exists(part):
            os.remove(part)
        return None
    return out


def _run_labels(names):
    """The runs' names on the axes: *names* without the start and end they all
    share (cut at a _, -, . or space, so a label starts and ends on a word),
    each cut to _MAX_RUN_LABEL characters around a "…", keeping its start and
    end.  The runs' numbers instead where that leaves two alike."""
    labels = list(names)
    if len(names) > 1:
        seps = "_-. "
        prefix = os.path.commonprefix(names)
        start = max(prefix.rfind(c) for c in seps) + 1
        suffix = os.path.commonprefix([n[start:][::-1] for n in names])
        end = max(suffix.rfind(c) for c in seps) + 1
        trimmed = [n[start:len(n) - end] for n in names]
        if all(trimmed):
            labels = trimmed
    head = (_MAX_RUN_LABEL - 1) // 2
    tail = _MAX_RUN_LABEL - 1 - head
    labels = [label if len(label) <= _MAX_RUN_LABEL else f"{label[:head]}…{label[-tail:]}" for label in labels]
    if len(set(labels)) < len(labels):
        labels = [str(i) for i in range(1, len(names) + 1)]
    return labels


def _file_stem(path):
    # A data file's name without its folder or extension (a Bruker .d folder's too)
    return os.path.splitext(os.path.basename(str(path).replace("\\", "/").rstrip("/")))[0]


class _ExperimentReport:
    """The experiment report's pages, from the combined IDs."""

    def __init__(self, df, run_idxs, fdr_threshold):
        self.fdr = fdr_threshold
        self.units = _Units(df, run_idxs)
        self.n_runs = len(run_idxs)
        self.x = np.arange(1, self.n_runs + 1)
        self.precursors = precursors_per_run(df, self.units, fdr_threshold)
        self.proteins = proteins_per_run(df, self.units, fdr_threshold)
        files = dict(df.group_by("run_idx").agg(pl.col("file_name").first()).iter_rows())
        # A run with no IDs has no file name in the IDs
        self.names = [_file_stem(files[r]) if r in files else f"run {r}" for r in run_idxs]
        self.labels = _run_labels(self.names)
        peptides = df.select("untag_prec", "stripped_seq").unique("untag_prec")
        self.protease = _detect_protease(peptides["stripped_seq"].to_list())
        self.missed = None
        if self.protease:
            self.missed = peptides.select(
                "untag_prec", pl.col("stripped_seq").map_elements(lambda p: _missed_cleavages(p, self.protease),
                                                                  return_dtype=pl.Int32).alias("missed"))

    def pages(self):
        """The figures' pages, then the runs'."""
        P, R = _PRECURSOR_LEVEL, _PROTEIN_LEVEL
        yield self._page(lambda sub: self._ids(sub, P, self.precursors),
                         lambda sub: self._ids(sub, R, self.proteins))
        yield self._page(self._intensity, whole=True)
        last = [draw for draw, made in ((self._missed_cleavages_per_run, self.protease is not None),
                                        (self._completeness, self.units.n_units >= 2)) if made]
        if last:
            yield self._page(*last)
        width = 0.03 + (max(map(len, self.labels)) + 2 + max(map(len, self.names))) * 0.006
        columns = max(1, min(_MAX_RUN_COLUMNS, int(1 / width)))
        for first in range(0, self.n_runs, _RUNS_PER_COLUMN * columns):
            yield self._runs_page(first, columns)

    @staticmethod
    def _page(*draws, whole=False):
        """A page of *draws*' figures, one to each half, or the first filling it (*whole*)."""
        fig = Figure(figsize=_REPORT_PAGE, layout="constrained")
        # Little padding within a figure, so a line sits right on its strip; the halves get hspace
        fig.get_layout_engine().set(h_pad=0.04, w_pad=0.1)
        if whole:
            draws[0](fig)
        else:
            for sub, draw in zip(fig.subfigures(2, 1, hspace=0.12), draws):
                draw(sub)
        return fig

    def _grid(self, values):
        """Per-unit *values* as runs x channels."""
        return np.asarray(values, dtype=float).reshape(self.n_runs, len(self.units.channels))

    def _strip_q(self, level):
        """The q-value the strips' channels are at: the channel FDR's when the
        runs have one, else the run-level q-value."""
        return level.channel_q if self.units.has_channel_q else level.run_q

    # ---- the figures

    def _ids(self, sub, level, table):
        """The run's distinct IDs at the run-level q-value, over each channel's
        at its channel FDR's (none: the no-IDs colour)."""
        noun = level.noun.capitalize()
        by_run = dict(table.group_by("run_idx").agg(pl.col(level.key).n_unique()).iter_rows())
        line = np.array([by_run.get(r, 0) for r in self.units.run_idxs], dtype=float)
        counts = self._grid(self.units.counts(table, "qvalue_pass"))
        counts[counts == 0] = np.nan
        self._line_and_strip(sub, line, counts, f"{noun}s\n{level.run_q} < {self.fdr:g}",
                             f"{noun}s, {self._strip_q(level)} < {self.fdr:g}", f"{noun}s Per Run")

    def _intensity(self, fig):
        """Each channel's median log2 plex_Area over the run's run-level IDs
        and, with a channel FDR, over its own IDs passing it, on one colour
        scale.  Without channels a line per run."""
        level = _PRECURSOR_LEVEL
        panels = [(f"{level.run_q} < {self.fdr:g}", self._medians(self.precursors))]
        if self.units.has_channel_q:
            panels.append((f"{level.channel_q} < {self.fdr:g}",
                           self._medians(self.precursors.filter(pl.col("qvalue_pass")))))
        # Two strips fill the page; one figure takes its top half
        target = fig if len(panels) == 2 else fig.subfigures(2, 1, hspace=0.12)[0]
        if not self.units.columns:
            ax = target.subplots()
            self._line(ax, panels[0][1][:, 0], "Median log2 plex_Area", names=True, from_zero=False)
            ax.set_title(f"Intensity Per Run: {panels[0][0]}")
            return
        values = np.concatenate([grid.ravel() for _, grid in panels])
        finite = values[np.isfinite(values)]
        lo, hi = (finite.min(), finite.max()) if finite.size else (0, 1)
        axes = target.subplots(len(panels), 1, sharex=True, squeeze=False)[:, 0]
        for i, (ax, (label, grid)) in enumerate(zip(axes, panels)):
            image = self._strip(ax, grid, lo, hi, names=i == len(panels) - 1)
            ax.set_title(f"Intensity Per Run: {label}")
        self._colorbar(target, image, list(axes), "Median log2 plex_Area")

    def _medians(self, ids):
        median = dict(ids.filter(pl.col("log2_area").is_not_null()).group_by("unit")
                      .agg(pl.col("log2_area").median()).iter_rows())
        return self._grid([median.get(u, np.nan) for u in range(self.units.n_units)])

    def _missed_cleavages_per_run(self, sub):
        """% of the run's run-level precursors with a missed cleavage, over each
        channel's at its channel FDR's."""
        level = _PRECURSOR_LEVEL
        line = self._missed_share(self.precursors.unique(["run_idx", "untag_prec"]), "run_idx")
        grid = self._grid(self._missed_share(self.precursors.filter(pl.col("qvalue_pass")), "unit"))
        self._line_and_strip(sub, line, grid, f"Missed cleavage (%)\n{level.run_q} < {self.fdr:g}",
                             f"Missed cleavage (%), {self._strip_q(level)} < {self.fdr:g}",
                             f"Missed Cleavages Per Run: {self.protease}")

    def _missed_share(self, ids, by):
        """% of *ids*' precursors with a missed cleavage, per *by* (run_idx or unit)."""
        share = dict(ids.join(self.missed, on="untag_prec", how="left").group_by(by)
                     .agg(100 * (pl.col("missed") > 0).mean()).iter_rows())
        keys = self.units.run_idxs if by == "run_idx" else range(self.units.n_units)
        return np.array([share.get(k, np.nan) for k in keys], dtype=float)

    def _completeness(self, sub):
        """How many precursors (proteins) are identified in at least K (run,
        channel) units, for every K, at each q-value level."""
        n = self.units.n_units
        k = np.arange(1, n + 1)
        points = {"marker": "o", "markersize": 3.5} if n <= 30 else {}
        for ax, level, table in zip(sub.subplots(1, 2), (_PRECURSOR_LEVEL, _PROTEIN_LEVEL),
                                    (self.precursors, self.proteins)):
            for lvl in self.units.id_levels(level):
                rows = table if lvl.column is None else table.filter(pl.col(lvl.column))
                n_units = rows.group_by(level.key).agg(pl.col("unit").n_unique())["unit"].to_numpy()
                at_least = np.cumsum(np.bincount(n_units, minlength=n + 1)[::-1])[::-1][1:]
                # The global q-value's line stays on top where the lines meet
                ax.plot(k, at_least, color=_BLUE_SHADES[lvl.shade], linewidth=2, label=f"{lvl.label} < {self.fdr:g}",
                        zorder=3 if lvl.column == "retained" else 2, **points)
            _style_axes(ax, k)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_xlabel(f"Identified in at least K {self.units.plural}")
            ax.set_ylabel(f"{level.noun.capitalize()}s")
            ax.set_title(f"{level.noun.capitalize()} Data Completeness")
            ax.legend(frameon=False, fontsize=7, labelcolor=MUTED_COLOR)

    def _runs_page(self, first, columns):
        """The runs in order from *first*: each one's number, its name on the
        axes, and its data file's name."""
        fig = Figure(figsize=_REPORT_PAGE)
        fig.text(0.04, 0.94, "Runs", fontsize=11, color=TEXT_COLOR)
        ax = fig.add_axes((0.04, 0.04, 0.92, 0.86))
        ax.set_axis_off()
        # About one 7 pt character, as a share of the page's width
        names_at = 0.03 + (max(map(len, self.labels)) + 2) * 0.006
        last = min(first + _RUNS_PER_COLUMN * columns, self.n_runs)
        for k, i in enumerate(range(first, last)):
            column, row = divmod(k, _RUNS_PER_COLUMN)
            x, y = column / columns, 1 - (row + 0.5) / _RUNS_PER_COLUMN
            ax.text(x, y, str(i + 1), fontsize=7, color=MUTED_COLOR, va="center")
            ax.text(x + 0.03, y, self.labels[i], fontsize=7, color=TEXT_COLOR, va="center", fontweight="bold")
            if self.labels[i] != self.names[i]:
                ax.text(x + names_at, y, self.names[i], fontsize=6.5, color=MUTED_COLOR, va="center")
        return fig

    # ---- the pieces

    def _line_and_strip(self, sub, line, grid, line_label, strip_label, title):
        """The run-level *line* above the channels' strip of *grid* (a count or a
        share, coloured from zero), with one colour bar beside both so they keep
        the same width.  Without channels the line alone."""
        if not self.units.columns:
            ax = sub.subplots()
            self._line(ax, line, line_label, names=True)
            ax.set_title(title)
            return
        top, bottom = sub.subplots(2, 1, sharex=True, height_ratios=[1, 1.5])
        self._line(top, line, line_label, names=False)
        top.set_title(title)
        # Counts and shares from zero, so channels a few IDs apart look alike
        finite = grid[np.isfinite(grid)]
        image = self._strip(bottom, grid, 0, finite.max() if finite.size and finite.max() > 0 else 1)
        self._colorbar(sub, image, [top, bottom], strip_label)

    def _line(self, ax, y, ylabel, names, from_zero=True):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID_COLOR)
        ax.grid(axis="y", color=GRID_COLOR, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.plot(self.x, y, color=TEXT_COLOR, linewidth=1.6,
                **({"marker": "o", "markersize": 3.5} if self.n_runs <= 30 else {}))
        self._run_axis(ax, names)
        if from_zero:
            top = np.nanmax(y) if np.isfinite(y).any() else 0
            ax.set_ylim(0, max(top, 1) * 1.1)
        ax.set_ylabel(ylabel)

    def _strip(self, ax, grid, vmin=None, vmax=None, names=True):
        """*grid* (runs x channels) as a heat strip: a row per channel, a column per run."""
        if not np.isfinite(grid).any():
            vmin, vmax = 0, 1
        image = ax.imshow(np.ma.masked_invalid(grid.T), aspect="auto", cmap=_STRIP_CMAP, interpolation="nearest",
                          extent=(0.5, self.n_runs + 0.5, len(self.units.channels) - 0.5, -0.5),
                          vmin=vmin, vmax=vmax)
        ax.set_yticks(range(len(self.units.channels)), self.units.channel_labels)
        for spine in ax.spines.values():
            spine.set_visible(False)
        self._run_axis(ax, names)
        return image

    def _run_axis(self, ax, names):
        """The runs along x by name, every run while _MAX_RUN_LABELS fit, else
        every k-th (the runs page lists them all); names hidden on a line above a strip."""
        ax.set_xlim(0.5, self.n_runs + 0.5)
        step = -(-self.n_runs // _MAX_RUN_LABELS)
        ticks = list(range(1, self.n_runs + 1, step))
        labels = [self.labels[t - 1] for t in ticks]
        # On end only when side by side they would not fit (about 0.07 in a character, 9 in of axis)
        on_end = len(ticks) * (max(map(len, labels)) + 1) * 0.07 > 9
        ax.set_xticks(ticks, labels if names else [""] * len(ticks), rotation=90 if on_end else 0)
        ax.tick_params(length=0)
        if names:
            ax.set_xlabel("Run")

    @staticmethod
    def _colorbar(sub, image, axes, label):
        bar = sub.colorbar(image, ax=axes, fraction=0.025, pad=0.01, aspect=12)
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0)
        bar.set_label(label)
        # The no-IDs colour, as a swatch under the bar
        bar.ax.legend(handles=[Patch(facecolor=_NO_IDS_COLOR, label="No IDs")], loc="upper left",
                      bbox_to_anchor=(-0.2, -0.03), frameon=False, fontsize=7, labelcolor=MUTED_COLOR,
                      handlelength=1.2, handleheight=1.2, borderaxespad=0)


def plot_library_size_by_run(targets, fdr_threshold, qvalue_column):
    """Lines: how large the MBR library grows as runs are added, counting every
    untagged precursor identified in that run or an earlier one.

    The runs are added in the order that grows the library fastest: first the
    one with the most IDs (MBR's reference run), then each time the one adding
    the most not yet in it, on *qvalue_column* (the library's q-value).  One
    line for the run-level IDs of *targets* (the first pass's combined
    targets, at their run-level q-value, Qvalue), one
    for those that also pass the global q-value, each labelled with its final
    size.  Returns the figure.
    """
    run_idxs = sorted(targets["run_idx"].unique().to_list())
    run_q, global_q = "Qvalue", "Global_Qvalue"
    ids_by_run = {}
    for column in (global_q, run_q):
        by_run = dict(targets.filter(pl.col(column) < fdr_threshold)
                      .group_by("run_idx").agg(pl.col("untag_prec").unique()).iter_rows())
        ids_by_run[column] = {r: set(by_run.get(r, [])) for r in run_idxs}
    order = _greedy_run_order(ids_by_run[qvalue_column])

    x = np.arange(1, len(order) + 1)
    fig, ax = plt.subplots(figsize=(_figure_width(len(order)), 4))
    finals = {}
    for column, color in ((global_q, BLUE), (run_q, LIGHT_BLUE)):
        seen, library_size = set(), []
        for r in order:
            seen |= ids_by_run[column][r]
            library_size.append(len(seen))
        finals[column] = library_size[-1]
        ax.plot(x, library_size, color=color, linewidth=2, marker="o" if len(order) <= 30 else None,
                markersize=5, markeredgecolor=SURFACE_COLOR, zorder=3 if column == global_q else 2,
                label=f"{column} < {fdr_threshold:g}")
    # Each line's final size beside its last point; the larger above, the smaller below
    for column, size in finals.items():
        above = size >= max(finals.values())
        ax.annotate(f"{size:,}", xy=(x[-1], size), xytext=(6, 3 if above else -3), textcoords="offset points",
                    ha="left", va="bottom" if above else "top", fontsize=8, color=MUTED_COLOR)

    _style_axes(ax, x)
    ax.set_xlim(0.4, len(order) + 0.9)  # room for the final sizes on the right
    ax.set_ylim(0, max(max(finals.values()), 1) * 1.08)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    step = math.ceil(len(order) / 30)  # at most about 30 run labels
    ax.set_xticks(x[::step], [str(r) for r in order[::step]])
    ax.set_xlabel("Run", color=MUTED_COLOR)
    ax.set_ylabel("Untagged Precursors", color=MUTED_COLOR)
    ax.set_title("MBR library size by run", loc="center", color=TEXT_COLOR)
    _legend_below(ax)
    return fig


def _greedy_run_order(ids_by_run):
    """The runs of *ids_by_run* ({run: set of IDs}) in the order that grows
    their union fastest: first the one with the most IDs, then each time the
    one adding the most not yet included.  Ties go to the lower run index."""
    remaining = {r: set(ids) for r, ids in ids_by_run.items()}
    order = []
    while remaining:
        best = max(sorted(remaining), key=lambda r: len(remaining[r]))
        added = remaining.pop(best)
        order.append(best)
        for ids in remaining.values():
            ids -= added
    return order


def plot_rt_alignment(rt, delta, kept, curve, name):
    """Two panels for one run: its RT difference to the reference with the
    LOWESS fit, and what is left of the difference after the correction.
    Returns the figure."""
    rt, delta = rt[kept], delta[kept]
    residual = delta - np.interp(rt, curve[:, 0], curve[:, 1])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, values, title in ((axes[0], delta, "Before"), (axes[1], residual, "After correction")):
        ax.scatter(rt, values, s=2, alpha=0.4, color=BLUE, linewidths=0)
        ax.axhline(0, color=MUTED_COLOR, linewidth=1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID_COLOR)
        ax.tick_params(colors=MUTED_COLOR, length=0)
        ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel(f"RT, {name}", color=MUTED_COLOR)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT_COLOR)
    axes[0].plot(curve[:, 0], curve[:, 1], color=ORANGE, linewidth=2, label="LOWESS fit")
    axes[0].set_ylabel("RT difference (reference - run)", color=MUTED_COLOR)
    axes[0].legend(loc="upper right", frameon=False, fontsize=9, labelcolor=MUTED_COLOR)
    fig.suptitle(f"RT alignment of {name} to the reference ({int(kept.sum()):,} shared precursors)",
                 x=0.01, ha="left", color=TEXT_COLOR)
    return fig


def _add_page(pdf, fig):
    # *fig* as the next page of *pdf*, then closed
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _figure_width(n_columns):
    # Wide enough that 90 runs stay readable, capped so a figure stays printable
    return min(16, max(6, 2 + 0.14 * n_columns))


def _legend_below(ax):
    # Below the plot, in one row in the order the entries were drawn, anchored
    # to the figure's bottom edge so it clears the x-axis label; when the axes'
    # labels reach past that edge, under them instead
    handles, _ = ax.get_legend_handles_labels()
    fig = ax.figure
    axes_bottom = ax.get_tightbbox(fig.canvas.get_renderer()).y0
    axes_bottom = fig.transFigure.inverted().transform((0, axes_bottom))[1]
    top = 0.0 if axes_bottom >= 0 else axes_bottom - 0.02
    legend = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, top),
                        ncol=len(handles), frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(MUTED_COLOR)


def _style_axes(ax, x):
    ax.set_xlim(min(x) - 0.6, max(x) + 0.6)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID_COLOR)
    ax.tick_params(colors=MUTED_COLOR, length=0)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
