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

"""JMod's fixed values: nothing changes them while JMod runs.

Read them from anywhere.  The options a user sets are not here: they come from
default_dict, through parse_options.setup.
"""

from types import MappingProxyType


RANDOM_SEED = 42

# The first search's m/z windows, in ppm (each +/-): it runs before anything
# about the run's mass accuracy is known, and fits the main search's MS1 and RT
# tolerances.  MS1 finds each match's precursor peak, MS2 matches its fragments.
# TODO: optimize the MS2 window.  There is no reason for it to be narrower than
# the MS1 one, which points to 20; but uncalibrated raw timsTOF ions sit on a
# 3-5 ppm TOF grid, so on a .d 10 may already be too wide.
first_search_ms1_ppm = 20
first_search_ms2_ppm = 10
### minimum ms1 tolerance; set to 0 to ignore
min_ms1_tol = 0#3e-6

# TODO: unit-bound default; check whether anything still reads it.  It reaches
# fit_to_lib in rt_alignment.fit_with_features with rt_filter=False.
rt_tol = 9
# Ion mobility, two distinct quantities (both half-widths; gates are |d| <= tol):
#   im_precision -- spread of a precursor's fragments about their own median.
#                   Gates fragment/MS1/quant peak matching, and sets band width.
#   im_accuracy  -- error of the library's predicted IM after alignment.
#                   Gates candidate admission only.
# Both are defaults only; MZRTfit refits them from the data.
# Fragment spread: how far a fragment's 1/K0 may sit from its precursor's and
# still count as co-mobile.  Refitted in MZRTfit as the 99% coverage of the
# Laplace core.  Consumers: _match_mz_im, the 2D (m/z, IM) binner, the MS1
# m/z-error gate, MS1 quant, and the MS2 band width (4 x this).
im_precision = 0.01
im_accuracy = 0.5

# The values fitted per run from these defaults (opt_rt_tol, opt_ms1_tol,
# opt_im_precision, opt_im_accuracy) live on RunState (src/models/run_state.py).

# How many spectra to fit RT alignment
n_most_intense = 400

rt_percentile = .95

max_num_prelim_search = 1e5


# Each ID's protein: the library's Protein.Ids (UniprotID: from ProteinID,
# UniprotID, Protein.Ids or ProteinId), every accession the precursor matches.
# JMod always infers its own protein groups from it (fdr.fdr_protein.protein_groups);
# a library's protein groups (ProteinGroup/Protein.Group) may already be
# inferred, as a DIA-NN empirical library's are, and are only a fallback
# (spectral_fitting.protein_column), or what --protein_groups library takes as they are.
protein_column = 'UniprotID'

## how many isotope pearsonR corr to collect
num_iso_r = 2

## how many isotope traces to collect
num_iso_ms1 = 6

## how much to offset the decoy prec mz
decoy_mz_offset = 0

### filters for picking spectra to fit
top_n = 10

# rf: Random Forest, lda: Linear Discriminant Analysis, xg: XgBoost
score_model = "xg"

tree_max_depth = 20


# The modification masses JMod knows.  Read-only: an experiment's
# --add_fixed_mod / --define_mod masses go into its own copy (Experiment.mods, spec_lib.mod_table)
diann_mods = MappingProxyType({
"UniMod:4" : 57.021464 ,
"Carbamidomethyl (C)" : 57.021464 ,
"Carbamidomethyl" : 57.021464 ,
"CAM" : 57.021464 ,
"+57" : 57.021464 ,
"+57.0" : 57.021464 ,
"UniMod:26" : 39.994915 ,
"PCm" : 39.994915 ,
"UniMod:5" : 43.005814 ,
"Carbamylation (KR)" : 43.005814 ,
"+43" : 43.005814 ,
"+43.0" : 43.005814 ,
"CRM" : 43.005814 ,
"UniMod:7" : 0.984016 ,
"Deamidation (NQ)" : 0.984016 ,
"Deamidation" : 0.984016 ,
"Dea" : 0.984016 ,
"+1" : 0.984016 ,
"+1.0" : 0.984016 ,
"UniMod:35" : 15.994915 ,
"Oxidation (M)" : 15.994915 ,
"Oxidation" : 15.994915 ,
"Oxi" : 15.994915 ,
"+16" : 15.994915 ,
"+16.0" : 15.994915 ,
"Oxi" : 15.994915 ,
"UniMod:1" : 42.010565 ,
"Acetyl (Protein N-term)" : 42.010565 ,
"+42" : 42.010565 ,
"+42.0" : 42.010565 ,
"UniMod:255" : 28.0313 ,
"AAR" : 28.0313 ,
"UniMod:254" : 26.01565 ,
"AAS" : 26.01565 ,
"UniMod:122" : 27.994915 ,
"Frm" : 27.994915 ,
"UniMod:1301" : 128.094963 ,
"+1K" : 128.094963 ,
"UniMod:1288" : 156.101111 ,
"+1R" : 156.101111 ,
"UniMod:27" : -18.010565 ,
"PGE" : -18.010565 ,
"UniMod:28" : -17.026549 ,
"PGQ" : -17.026549 ,
"UniMod:526" : -48.003371 ,
"DTM" : -48.003371 ,
"UniMod:325" : 31.989829 ,
"2Ox" : 31.989829 ,
"UniMod:342" : 15.010899 ,
"Amn" : 15.010899 ,
"UniMod:1290" : 114.042927 ,
"2CM" : 114.042927 ,
"UniMod:359" : 13.979265 ,
"PGP" : 13.979265 ,
"UniMod:30" : 21.981943 ,
"NaX" : 21.981943 ,
"UniMod:401" : -2.015650 ,
"-2H" : -2.015650 ,
"UniMod:528" : 14.999666 ,
"MDe" : 14.999666 ,
"UniMod:385" : -17.026549 ,
"dAm" : -17.026549 ,
"UniMod:23" : -18.010565 ,
"Dhy" : -18.010565 ,
"UniMod:129" : 125.896648 ,
"Iod" : 125.896648 ,
"Phosphorylation (ST)" : 79.966331 ,
"UniMod:21" : 79.966331 ,
"+80" : 79.966331 ,
"+80.0" : 79.966331 ,
"UniMod:259" : 8.014199, 
"Lys8" : 8.014199, 
"UniMod:267" : 10.008269, 
"Arg10" : 10.008269, 
"UniMod:268" : 6.013809, 
"UniMod:269" : 10.027228,
"C13-6":6.0201290268
})
