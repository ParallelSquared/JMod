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

"""The proteins' q-values (protein_fdr): in the run (compute_protein_FDR)
and in each channel against the decoy channel (protein_channel_qvalues)."""

import numpy as np
import pandas as pd
import polars as pl

from src.fdr.fdr_channel import per_channel_qvalues
from src.fdr.model import target_decoy_qvalues
from src.utils.logger import logger


def compute_protein_FDR(df, target_decoy_ratio):
    """Protein_Qvalue onto *df*: each protein in the run, by its best PredVal at
    Qvalue < 0.01 -- its best plex set's, or label-free its best precursor's --
    against the library's decoy proteins."""
    logger.info("")
    logger.info("Computing Protein FDR")

    qvalue, score = "Qvalue", "PredVal"
    df["run_chan"] = df["file_name"].astype(str) + df["channel"].astype(str)+ df["silac_channel"].astype(str)
    df_seqchargeqvals = df[df[qvalue] < 0.01].copy().reset_index(drop=True) #filter
    df_seqchargeqvals["best_score"] = df_seqchargeqvals.groupby(["protein", "is_decoy"])[score].transform("max")
    df_seqchargeqvals = df_seqchargeqvals.drop_duplicates(subset=["protein", "is_decoy"]).reset_index(drop=True)

    # Each protein, target and decoy apart, ranked by its best set (or precursor)
    df_seqchargeqvals["Protein_Qvalue"] = target_decoy_qvalues(
        df_seqchargeqvals["best_score"].to_numpy(), df_seqchargeqvals["is_decoy"].to_numpy(), target_decoy_ratio)
    
    # Filter for non-decoy proteins and select distinct protein values
    df_seqchargeqvals_distinct = (
        df_seqchargeqvals[~df_seqchargeqvals["is_decoy"]]
        .drop_duplicates(subset=["protein"])
        [["protein", "Protein_Qvalue"]]
    )
    
    df = df.drop(columns=["Protein_Qvalue"], errors="ignore")
    df = df.merge(df_seqchargeqvals_distinct, on="protein", how="left")
    return df


def protein_fdr(ids, target_decoy_ratio):
    """*ids* (the run's quantified IDs) with Protein_Qvalue (compute_protein_FDR)
    and, where the channel FDR scored the run (a ChannelScore column: with a
    decoy channel), Protein_Channel_Qvalue (protein_channel_qvalues)."""
    ids = compute_protein_FDR(ids, target_decoy_ratio=target_decoy_ratio)
    if "ChannelScore" in ids.columns:
        logger.info("Computing Protein Channel FDR")
        ids["Protein_Channel_Qvalue"] = protein_channel_qvalues(ids)
    return ids


def protein_channel_qvalues(ids):
    """Protein_Channel_Qvalue for every row of the run's IDs: whether the row's
    protein is in the row's channel.

    Read off the ChannelScore the channel FDR put on *ids* (channel_qvalues):
    every precursor-channel it scored has one, the decoy channel's too.  Each
    (protein, channel) is scored by the best ChannelScore of the protein's
    target precursors in that channel, and each real channel's proteins are
    ranked against the decoy channel's (per_channel_qvalues), as Channel_Qvalue
    ranks precursors.  A false call is the protein missing from the channel or
    from the run: the decoy channel is the null for both.  So every protein
    scored is ranked, not only those passing the run's Protein_Qvalue: one that
    is not in the run at all is a null in every channel, the decoy channel's
    included, and the two sides stay balanced.

    Returns one value per *ids* row, in its order and with its index: the
    q-value of its (protein, channel), for the target rows; null for the
    library decoys (which share their target's protein name), the decoy
    channel, a protein or channel not scored, or when nothing was fitted.
    """
    nothing = pd.Series(np.nan, index=ids.index)
    if "ChannelScore" not in ids.columns or "protein" not in ids.columns:
        return nothing
    keys = ["protein", "channel"]
    scored = ids.loc[~ids["is_decoy"].to_numpy(dtype=bool) & ids["protein"].notna() & ids["ChannelScore"].notna(),
                     keys + ["is_decoy_channel", "ChannelScore"]]
    best = (pl.from_pandas(scored)
            .group_by(keys + ["is_decoy_channel"]).agg(pl.col("ChannelScore").max())
            .sort(keys))               # group_by's order is arbitrary; the estimator's ties keep the row order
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
