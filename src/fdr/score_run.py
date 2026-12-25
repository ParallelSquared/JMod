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

"""A run's scores and q-values, in the two steps around the MS1 quant:
score_ids (PredVal and Qvalue, of each plex set or each precursor) before it,
channel_fdr (Channel_Qvalue and ChannelScore) after, as the channel FDR reads
the quant.  The protein q-values follow it (fdr_protein.protein_fdr)."""

from src import constants
from src.fdr.fdr_precursor import score_precursors
from src.utils.logger import logger
from src.mass_tags import plex_channels


def _plex_set_scores(fdx, spectra, dc, target_decoy_ratio, results_folder, experiment, output_level):
    """(PredVal, Qvalue) of every row of *fdx*, its plex set's, by the plex-set
    model (fdr_plexset.run_plex_scoring), with its elution features: the
    run's per-scan coefficients (*dc*, get_large_prec's MainSearchRows, read
    here for fdx's precursors) on its DIA cycles."""
    from src.fdr.fdr_channel import ms2_cycles
    from src.fdr.fdr_plexset import run_plex_scoring
    scan_cycles = ms2_cycles([spectrum.scan_num for spectrum in spectra.ms2scans],
                             [spectrum.ms1window for spectrum in spectra.ms2scans])
    # dc is a reader, not a frame: every scan of every scored precursor --
    # targets, decoys and the decoy channel, which the model compares
    scan_coeffs = dc.frame_for(fdx)
    return run_plex_scoring(fdx, target_decoy_ratio, results_folder, experiment.fdr, output_level,
                            scan_coeffs=scan_coeffs, scan_cycles=scan_cycles)


def score_ids(fdc, spectra, dc, mass_tag, SILAC, target_decoy_ratio, results_folder, experiment, output_level):
    """*fdc* (the run's IDs, add_row_features') with PredVal and Qvalue.  *output_level* is the
    run's --output_level."""
    # The run's score and q-value, PredVal and Qvalue, which everything
    # downstream reads.  Multiplexed (2 or more channels: plex_channels) each
    # plex set is scored as a whole (fdr_plexset), and each of its rows gets the
    # set's; with one channel each precursor is scored on its own (score_precursors)
    n_channels = plex_channels(mass_tag, SILAC)
    if n_channels >= 2:
        logger.info(f"Scoring plex sets ({n_channels} channels)")
        fdx = fdc.reset_index(drop=True)
        fdx["PredVal"], fdx["Qvalue"] = _plex_set_scores(
            fdx, spectra, dc, target_decoy_ratio, results_folder, experiment, output_level)
    else:
        logger.info("Scoring precursors (1 channel)")
        fdx = score_precursors(fdc.reset_index(drop=True), target_decoy_ratio, output_level, experiment.fdr,
                               constants.score_model, folder=results_folder)
        fdx['PredVal'] = fdx['PredVal'].fillna(0)
        fdx['Qvalue'] = fdx['Qvalue'].fillna(1)
    return fdx


def channel_fdr(fdx_quant, channel_ids, fdc_list_cols, dc, spectra, library, mass_tag, results_folder,
                experiment, output_level):
    """*fdx_quant* (the quantified IDs) with Channel_Qvalue and ChannelScore, with
    a decoy channel (fdr_channel.run_channel_fdr; otherwise unchanged): each
    precursor-channel it scored gets its own, the decoy channel's a
    ChannelScore and no Channel_Qvalue, every other row null.  Into every
    output; nothing is filtered by it.  The channel FDR itself reads
    *channel_ids*: the IDs with quantify_ms1's MS1 pass that fits the decoy
    channel too, so the null has MS1 evidence like the real channels.  *dc*
    is the main-search scans quantify_ms1 read.  *output_level* is the run's --output_level."""
    # Before the list columns are merged back: the channel features read the
    # apex scan's fragments straight from polars, and ms1_quant's outputs
    from src.fdr.fdr_channel import channel_qvalues, run_channel_fdr
    channel_features = run_channel_fdr(channel_ids, fdc_list_cols, dc, spectra, library, mass_tag,
                                       results_folder, experiment.fdr, output_level=output_level)
    if channel_features is not None:
        fdx_quant["Channel_Qvalue"] = channel_qvalues(fdx_quant, channel_features)
        fdx_quant["ChannelScore"] = channel_qvalues(fdx_quant, channel_features, "ChannelScore")
    return fdx_quant
