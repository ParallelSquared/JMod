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

"""The proteins' q-values, on protein groups (protein_groups,
protein_group_maps): a run's (protein_fdr), in the run (protein_run_qvalues)
and in each channel against the decoy channel (protein_channel_qvalues); and
the experiment's (experiment_protein_fdr), every run's on one set of groups."""

import heapq

import numpy as np
import pandas as pd
import polars as pl

from src.fdr.fdr_channel import per_channel_qvalues
from src.fdr.model import estimate_pep, target_decoy_qvalues
from src.utils.errors import JModError
from src.utils.logger import logger


def protein_groups(protein, precursor, qvalue):
    """Protein groups by parsimony: a map from each protein string (its
    accessions, ";"-joined) to the name of its group (the group's accessions,
    sorted, ";"-joined).

    *protein*, *precursor* and *qvalue* are aligned: each precursor's protein
    string and q-value, one or more rows per precursor (its best q-value
    counts).  Accessions with the same precursors are one group.  The groups
    are taken greedily, the one with the most precursors not yet assigned
    first (ties: the lower best precursor q-value, then the name), and each
    precursor goes to the first group taken that contains it.  A group taken
    absorbs every other group left with exactly the same unassigned precursors:
    on what is left to explain they cannot be told apart (e.g. HRAS and KRAS
    once NRAS has its peptides shared with both).  A group whose precursors
    were all assigned before its turn explains nothing more and is dropped.
    All precursors of one string match the same accessions, so they always
    share a group.
    """
    string_precursors, best_q = {}, {}
    for string, prec, q in zip(protein, precursor, qvalue):
        string_precursors.setdefault(string, set()).add(prec)
        best_q[prec] = min(q, best_q.get(prec, np.inf))
    accession_precursors = {}
    for string, precs in string_precursors.items():
        for accession in string.split(";"):
            accession_precursors.setdefault(accession, set()).update(precs)

    # Accessions with the same precursors cannot be told apart: one group
    by_set = {}
    for accession, precs in accession_precursors.items():
        by_set.setdefault(frozenset(precs), []).append(accession)
    groups = [(";".join(sorted(accessions)), precs) for precs, accessions in by_set.items()]

    precursor_groups = {}
    for g, (_, precs) in enumerate(groups):
        for p in precs:
            precursor_groups.setdefault(p, []).append(g)

    def unassigned(g):
        return frozenset(p for p in groups[g][1] if p not in assigned)

    # Greedy cover; an entry whose count went stale is pushed back at its current one
    assigned = {}
    heap = [(-len(precs), min(best_q[p] for p in precs), name, g) for g, (name, precs) in enumerate(groups)]
    heapq.heapify(heap)
    while heap:
        count, q, name, g = heapq.heappop(heap)
        left = unassigned(g)
        if not left:
            continue
        if len(left) != -count:
            heapq.heappush(heap, (-len(left), q, name, g))
            continue
        # The groups left with the same precursors to explain join this one
        tied = {h for p in left for h in precursor_groups[p] if h != g and unassigned(h) == left}
        name = ";".join(sorted(a for h in (g, *tied) for a in groups[h][0].split(";")))
        for p in left:
            assigned[p] = name
    return {string: assigned[next(iter(precs))] for string, precs in string_precursors.items()}


def protein_fdr(ids, fdr_threshold, mode="restricted", method="separate", target_decoy_ratio=1.0):
    """*ids* (the run's quantified IDs) with the run's protein groups and their
    q-values: protein_group (assign_protein_groups), Protein_Qvalue
    (protein_run_qvalues, on the precursors' PEP: precursor_peps with
    *target_decoy_ratio*) and, where the channel FDR scored the run (a
    ChannelScore column: with a decoy channel), Protein_Channel_Qvalue
    (protein_channel_qvalues), all on the same groups.  *mode* is
    --protein_groups (assign_protein_groups), *method* --protein_fdr
    (protein_run_qvalues)."""
    logger.info("")
    logger.info("Computing Protein FDR")
    ids["run_chan"] = ids["file_name"].astype(str) + ids["channel"].astype(str)+ ids["silac_channel"].astype(str)
    ids = assign_protein_groups(ids, fdr_threshold, mode)
    ids["Protein_Qvalue"] = protein_run_qvalues(ids, fdr_threshold, method,
                                                precursor_peps(ids, target_decoy_ratio))
    n = ids.loc[ids["Protein_Qvalue"] < fdr_threshold, "protein_group"].nunique()
    logger.info(f"Protein groups at {fdr_threshold:.0%} FDR: {n}")
    if "ChannelScore" in ids.columns:
        logger.info("Computing Protein Channel FDR")
        ids["Protein_Channel_Qvalue"] = protein_channel_qvalues(ids)
    return ids


def protein_group_maps(df, fdr_threshold, mode="restricted"):
    """Each protein string's group, targets and decoys apart: {False: the
    targets' {string: group}, True: the decoys'}, from *df*'s precursors
    (untag_prec) at Qvalue < *fdr_threshold* -- each plex set's, or label-free
    each precursor's.  A string with no such precursor has no group.  *df* is
    one run's IDs, or every run's for the experiment's groups.  By *mode*
    (--protein_groups):
      - parsimony: the groups inferred from the strings (protein_groups).
      - restricted: each string less the accessions in no parsimony group, so
        a precursor shared by proteins that are both there is its own group
        (A, B and A;B), and one shared with a protein that is not joins the
        other's (A;C is A).
      - library: each string as written (the library's protein groups:
        spectral_fitting.protein_column)."""
    is_decoy = df["is_decoy"].to_numpy(dtype=bool)
    passing = ((df["Qvalue"] < fdr_threshold) & df["protein"].notna()).to_numpy()
    maps = {}
    for decoy in (False, True):
        side = df[passing & (is_decoy == decoy)]
        if mode == "library":
            mapping = {string: string for string in side["protein"].unique()}
        else:
            mapping = protein_groups(side["protein"], side["untag_prec"], side["Qvalue"])
        if mode == "restricted":
            present = {a for g in set(mapping.values()) for a in g.split(";")}
            mapping = {string: ";".join(sorted(a for a in string.split(";") if a in present))
                       for string in mapping}
        maps[decoy] = mapping
    return maps


def assign_protein_groups(df, fdr_threshold, mode="restricted", maps=None):
    """protein_group onto *df*: each row's protein string's group in *maps*
    (protein_group_maps; by default made from *df* with *fdr_threshold* and
    *mode*), a decoy row's in the decoys' map.  Null when the string has no
    group."""
    if maps is None:
        maps = protein_group_maps(df, fdr_threshold, mode)
    is_decoy = df["is_decoy"].to_numpy(dtype=bool)
    group = pd.Series(None, index=df.index, dtype=object)
    for decoy in (False, True):
        rows = is_decoy == decoy
        group[rows] = df.loc[rows, "protein"].map(maps[decoy])
    df["protein_group"] = group
    return df


def experiment_protein_fdr(ids, fdr_threshold, mode="restricted", maps=None, method="separate",
                           target_decoy_ratio=1.0):
    """Every run's IDs (*ids*, with run_idx; their library decoys and decoy
    channel rows too) on one set of protein groups, the experiment's: (ids,
    the groups' maps).

    The groups are protein_group_maps over every run's precursors at Qvalue <
    *fdr_threshold* together, or *maps* when given (an earlier pass's).  On
    them: Protein_Global_Qvalue, each group scored by its peptides over every
    run (protein_run_qvalues on all of them; each precursor's PEP fitted on its
    own run: precursor_peps with *target_decoy_ratio*); each run's Protein_Qvalue
    (protein_run_qvalues on the run); and with a channel FDR (ChannelScore)
    each run's Protein_Channel_Qvalue (protein_channel_qvalues on the run).
    *method* is --protein_fdr (protein_run_qvalues), for the global and the
    runs' q-values."""
    logger.info("")
    logger.info("Computing experiment Protein FDR")
    if maps is None:
        maps = protein_group_maps(ids, fdr_threshold, mode)
        ids = assign_protein_groups(ids, fdr_threshold, maps=maps)
    else:
        ids = assign_protein_groups(ids, fdr_threshold, maps=maps)
        ungrouped = ids.loc[(ids["Qvalue"] < fdr_threshold) & ids["protein"].notna()
                            & ids["protein_group"].isna(), "protein"].unique()
        if len(ungrouped):
            raise JModError(f"{len(ungrouped)} protein strings are in none of the given protein groups, "
                            f"e.g. {ungrouped[0]}")
    pep = precursor_peps(ids, target_decoy_ratio)
    global_q = protein_run_qvalues(ids, fdr_threshold, method, pep)
    run_q = pd.Series(np.nan, index=ids.index)
    channel_q = pd.Series(np.nan, index=ids.index) if "ChannelScore" in ids.columns else None
    for _, rows in ids.groupby("run_idx").groups.items():
        run = ids.loc[rows]
        run_q[rows] = protein_run_qvalues(run, fdr_threshold, method, pep[rows])
        if channel_q is not None:
            channel_q[rows] = protein_channel_qvalues(run)
    new = {"Protein_Qvalue": run_q, "Protein_Global_Qvalue": global_q}
    if channel_q is not None:
        new["Protein_Channel_Qvalue"] = channel_q
    ids = ids.assign(**new)
    n = ids.loc[ids["Protein_Global_Qvalue"] < fdr_threshold, "protein_group"].nunique()
    logger.info(f"Protein groups at {fdr_threshold:.0%} global FDR: {n}")
    return ids, maps


def precursor_peps(df, target_decoy_ratio=1.0):
    """Each row's PEP (model.estimate_pep on PredVal, targets against
    decoys), fitted over the plex sets of its run (run_idx, when *df* has
    more than one run) that have a PredVal, the decoy channel's rows left out,
    and scaled by *target_decoy_ratio*, as the q-values are, so that a run's
    noise is PEP 1; at most 1.  NaN for the rows not fitted.

    One point per plex set (untag_prec, is_decoy, time_channel), as Qvalue counts them: a
    set has a row per channel it was quantified in, and targets have more of
    them than decoys (MBR, 5plex: 4.8 against 2.8), so fitted on the rows the
    decoy share, and every PEP, would be too low."""
    pep = pd.Series(np.nan, index=df.index)
    fitted = df["PredVal"].notna().to_numpy().copy()
    if "is_decoy_channel" in df.columns:
        fitted &= ~df["is_decoy_channel"].fillna(False).to_numpy(dtype=bool)
    runs = df["run_idx"].to_numpy() if "run_idx" in df.columns else np.zeros(len(df))
    # a run's plex sets (fdr_plexset.SET_KEYS, but the run's file_name)
    keys = ["untag_prec", "is_decoy", *(["time_channel"] if "time_channel" in df.columns else [])]
    for run in np.unique(runs[fitted]):
        rows = np.flatnonzero(fitted & (runs == run))
        sets = df.iloc[rows].groupby(keys, sort=False, dropna=False).ngroup().to_numpy()
        first = np.unique(sets, return_index=True)[1]          # one row of each set, by set number
        values = estimate_pep(df["PredVal"].to_numpy(dtype=np.float64)[rows][first],
                              df["is_decoy"].to_numpy(dtype=bool)[rows][first])
        pep.iloc[rows] = np.clip(values[sets] * target_decoy_ratio, 0, 1)
    return pep


def protein_run_qvalues(df, fdr_threshold, method="separate", pep=None):
    """Protein_Qvalue for every row of *df* (the run's IDs, with protein_group:
    assign_protein_groups), the target groups ranked against the decoy groups.
    Each group is scored by how likely at least one of its peptides is right,
    1 - prod(PEP), over its precursors at Qvalue < *fdr_threshold*: a peptide
    (untag_seq) is its precursors' lowest PEP (*pep*, one per row of *df*;
    by default precursor_peps of *df*), and the peptides are taken as
    independent.  Ranked by -sum(log PEP), the same order; a peptide at PEP 0
    makes it infinite, and groups that tie there are one step.  The
    q-value of the row's group on the target rows; null on the decoy rows and
    rows with no group.  By *method* (--protein_fdr): separate ranks every
    group; picked first drops the groups that lose to the other side
    (picked_groups), and a target group that lost has no q-value.

    No target/decoy ratio in the q-value: a protein almost never loses every
    decoy, so target and decoy proteins are as many (whole library, rev_tag: 4
    of 26,446 target accessions without a decoy on the predicted 9plex
    library, 16 of 10,143 on a DIA-NN empirical one -- ratios 1.0002 and
    1.0016)."""
    is_decoy = df["is_decoy"].to_numpy(dtype=bool)
    pep = precursor_peps(df) if pep is None else pep
    passing = ((df["Qvalue"] < fdr_threshold).to_numpy() & df["protein_group"].notna().to_numpy())
    peptides = (df.loc[passing, ["is_decoy", "protein_group", "untag_seq"]]
                .assign(is_decoy=is_decoy[passing], pep=np.asarray(pep)[passing])
                .groupby(["is_decoy", "protein_group", "untag_seq"])["pep"].min())
    with np.errstate(divide="ignore"):
        scores = (-np.log(peptides)).groupby(["is_decoy", "protein_group"]).sum().rename("score").reset_index()
    if method == "picked":
        scores = scores[picked_groups(scores)]
    scores["q"] = target_decoy_qvalues(scores["score"].to_numpy(), scores["is_decoy"].to_numpy())
    target_q = scores[~scores["is_decoy"]].set_index("protein_group")["q"]
    return df["protein_group"].map(target_q).where(~is_decoy)


def picked_groups(scores):
    """Which of the groups in *scores* (is_decoy, protein_group, score: one
    row per group) picked protein group FDR keeps (The et al. 2022, pgT):
    going down the groups by score, targets and decoys together, a group is
    dropped when a better kept group of the other side has one of its
    proteins -- a decoy group's proteins are named as its targets'.  Without
    grouping this is picked protein FDR (Savitski et al. 2015): each protein
    against its own decoy, the better kept.  On a tie the decoy goes first."""
    order = scores.sort_values(["score", "is_decoy"], ascending=False, kind="stable")
    seen = {False: set(), True: set()}
    keep = pd.Series(False, index=scores.index)
    for i, decoy, group in zip(order.index, order["is_decoy"], order["protein_group"]):
        proteins = group.split(";")
        if not seen[not decoy].intersection(proteins):
            keep[i] = True
            seen[decoy].update(proteins)
    return keep


def protein_channel_qvalues(ids):
    """Protein_Channel_Qvalue for every row of the run's IDs: whether the row's
    protein group (protein_group, the run's: assign_protein_groups) is in the
    row's channel.

    Read off the ChannelScore the channel FDR put on *ids* (channel_qvalues):
    every precursor-channel it scored has one, the decoy channel's too.  Each
    (group, channel) is scored by the best ChannelScore of the group's
    target precursors in that channel, and each real channel's groups are
    ranked against the decoy channel's (per_channel_qvalues), as Channel_Qvalue
    ranks precursors.  A false call is the group missing from the channel or
    from the run: the decoy channel is the null for both.  So every group
    scored is ranked, not only those passing the run's Protein_Qvalue: one that
    is not in the run at all is a null in every channel, the decoy channel's
    included, and the two sides stay balanced.

    Returns one value per *ids* row, in its order and with its index: the
    q-value of its (group, channel), for the target rows; null for the
    library decoys, the decoy channel, a group or channel not scored, or when
    nothing was fitted.
    """
    nothing = pd.Series(np.nan, index=ids.index)
    if "ChannelScore" not in ids.columns or "protein_group" not in ids.columns:
        return nothing
    keys = ["protein_group", "channel"]
    scored = ids.loc[~ids["is_decoy"].to_numpy(dtype=bool) & ids["protein_group"].notna() & ids["ChannelScore"].notna(),
                     keys + ["is_decoy_channel", "ChannelScore"]]
    best = (pl.from_pandas(scored)
            .group_by(keys + ["is_decoy_channel"]).agg(pl.col("ChannelScore").max())
            .sort(keys))               # group_by's order is arbitrary: sorted, so the output's is fixed
    if best.height == 0:
        return nothing
    q = per_channel_qvalues(best["channel"].to_numpy(), best["ChannelScore"].to_numpy(),
                            best["is_decoy_channel"].to_numpy().astype(bool))
    table = best.select(keys).to_pandas().assign(Protein_Channel_Qvalue=q)
    table["channel"] = table["channel"].astype(ids["channel"].dtype)
    merged = ids[keys].merge(table, on=keys, how="left")    # left: the ids' rows, in their order
    q = merged["Protein_Channel_Qvalue"].to_numpy(dtype=float, copy=True)
    q[ids["is_decoy"].to_numpy(dtype=bool)] = np.nan
    return pd.Series(q, index=ids.index)
