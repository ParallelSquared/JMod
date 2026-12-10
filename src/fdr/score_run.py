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
channel_and_protein_fdr (the channel FDR and the protein q-values) after, as
the channel FDR reads the quant."""

from src import config
from src.fdr.fdr_precursor import score_precursors
from src.fdr.fdr_protein import compute_protein_FDR
from src.utils.logger import logger
from src.mass_tags import plex_channels


def _plex_set_scores(fdx, spectra, dc, fdc_list_cols, mass_tag, SILAC, target_decoy_ratio, results_folder):
    """(PredVal, Qvalue) of every row of *fdx*, its plex set's, by the plex-set
    model (fdr_plexset.run_plex_scoring), with its elution and fragment
    features: the run's per-scan coefficients (*dc*, get_large_prec's
    MainSearchRows, read here for fdx's precursors) on its DIA cycles, and the
    apex scans' fragments (*fdc_list_cols*), tagged by the mass tag or SILAC."""
    from src.fdr.fdr_channel import ms2_cycles
    from src.fdr.fdr_plexset import run_plex_scoring
    scan_cycles = ms2_cycles([spectrum.scan_num for spectrum in spectra.ms2scans],
                             [spectrum.ms1window for spectrum in spectra.ms2scans])
    # the label whose sites make a fragment channel-specific
    label = mass_tag if mass_tag is not None else SILAC
    # dc is a reader, not a frame: every scan of every scored precursor --
    # targets, decoys and the decoy channel, which the model compares
    scan_coeffs = dc.frame_for(fdx)
    return run_plex_scoring(fdx, target_decoy_ratio, results_folder, config.fdr_threshold,
                            scan_coeffs=scan_coeffs, scan_cycles=scan_cycles, list_cols=fdc_list_cols,
                            label_name=label.name if label is not None else None)


def score_ids(fdc, spectra, dc, fdc_list_cols, mass_tag, SILAC, target_decoy_ratio, results_folder):
    """*fdc* (the run's IDs, add_row_features') with PredVal and Qvalue."""
    # The run's score and q-value, PredVal and Qvalue, which everything
    # downstream reads.  Multiplexed (2 or more channels: plex_channels) each
    # plex set is scored as a whole (fdr_plexset), and each of its rows gets the
    # set's; with one channel each precursor is scored on its own (score_precursors)
    n_channels = plex_channels(mass_tag, SILAC)
    if n_channels >= 2:
        logger.info(f"Scoring plex sets ({n_channels} channels)")
        fdx = fdc.reset_index(drop=True)
        fdx["PredVal"], fdx["Qvalue"] = _plex_set_scores(
            fdx, spectra, dc, fdc_list_cols, mass_tag, SILAC, target_decoy_ratio, results_folder)
    else:
        logger.info("Scoring precursors (1 channel)")
        fdx = score_precursors(fdc.reset_index(drop=True), target_decoy_ratio, config.score_model,
                               config.fdr_threshold, folder=results_folder)
        fdx['PredVal'] = fdx['PredVal'].fillna(0)
        fdx['Qvalue'] = fdx['Qvalue'].fillna(1)
    return fdx


def channel_and_protein_fdr(fdx_quant, fdc_list_cols, dc, spectra, library, mass_tag, target_decoy_ratio,
                            results_folder):
    """*fdx_quant* (the quantified IDs) with Channel_Qvalue and ChannelScore
    (with a decoy channel), Protein_Qvalue, and Protein_Channel_Qvalue (with
    a decoy channel).  *dc* is the main-search scans quantify_ms1 read."""
    # Channel-level evidence, before the list columns are merged back: it reads
    # the apex scan's fragments straight from polars, and needs ms1_quant's
    # outputs, so it sits between the two
    from src.fdr.fdr_channel import channel_qvalues, run_channel_fdr
    from src.fdr.fdr_protein import protein_channel_qvalues
    channel_features = run_channel_fdr(fdx_quant, fdc_list_cols, dc, spectra, library, mass_tag,
                                       results_folder, config.fdr_threshold,
                                       plots=config.args.channel_fdr_plots, workers=config.args.threads)
    # Into every output; nothing is filtered by it.  Only with a decoy channel
    if channel_features is not None:
        fdx_quant["Channel_Qvalue"] = channel_qvalues(fdx_quant, channel_features)
        fdx_quant["ChannelScore"] = channel_qvalues(fdx_quant, channel_features, "ChannelScore")

    # The proteins: in the run, then (with the channel FDR) in each channel.
    # compute_protein_FDR's merge keeps the rows and their order
    fdx_quant = compute_protein_FDR(fdx_quant, target_decoy_ratio=target_decoy_ratio)
    if channel_features is not None:
        logger.info("Computing Protein Channel FDR")
        fdx_quant["Protein_Channel_Qvalue"] = protein_channel_qvalues(fdx_quant, channel_features)
    return fdx_quant
