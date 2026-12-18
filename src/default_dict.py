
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

## Defines the defaults and other parameters for JMod. These are used to initialize JMod both when running from the command line
## and when running from GUI

#when changing default values, also think about changing Preset JSONS

"""
'name': {                         # Long flag without dashes
    'flags': ('-n', '--name'),    # Command line flags
    'default': default,           # Default Value
    'takes_value': Bool,          # True if the argument takes a value
    'in_GUI': Bool,               # True if the argument should be included in the GUI
    'type': '',                   # Type of the argument ('int', 'float', 'str') if takes_value is True, else ''
    'widget': '',                 # GUI widget type ('checkbutton', 'entry', 'dropdown') '' if not in GUI
    'tk_handle': None             # None. This is dynamically updated from run_jmod_from_GUI.py with the tk.IntVar, tk.StringVar, tk.BooleanVar, or ttk.Entry once it is initialized
    'special_upload': False       # False for all not in GUI and most in GUI. Function to add them to config_args_dict if needed that is passed the tk_handle for the current var and a mapping of default dict keys to their tk_handle
    'values': 'any'               # List of possible values ([] or 'any' or '+' or '+<x') if they are restricted by more than int, float, str, etc. 'any' if not restricted '+' is positive numbers only '+<x' is positive numbers less than or equal to x, and [] for any specific requirements
    }
"""  
default_dict = {
    'mzml': {
        'flags': ('-i', '--mzml'),  ## mzml is treated a bit specially in GUI due to running multiple files in a row so check if you change anything here
        'default': None,
        'takes_value': True,
        'multiple': True,  ## repeatable on the command line (-i a.mzML -i b.mzML) and a list in the config JSON
        'in_GUI': True,
        'type': 'str',
        'widget': 'entry',
        'tk_handle': None,
        'special_upload': False,  #mzml is special, but hard coded specially in GUI
        'values': 'any'
    },
    # A folder of data files (.mzML, .raw, .d) directly inside it.  config.setup
    # adds them to mzml; the configs JMod writes list the files, not the folder.
    'mzml_folder': {
        'flags': ('--mzml_folder',),
        'default': None,
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    # Fixed modifications added to, or removed from, every library entry when
    # the library is loaded: NAME,MASS,SITES or NAME,SITES (UniMod:N, or a
    # modification JMod knows).  SITES: n for the N-terminus, plus residues.
    # --add_fixed_mod skips sites that carry another modification, unless the
    # spec ends in ,stack.  --strip_mod NAME (or NAME,MASS) strips it everywhere
    'add_fixed_mod': {
        'flags': ('--add_fixed_mod',),
        'default': None,
        'takes_value': True,
        'multiple': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    # Variable modifications: every precursor also gets a copy for every
    # combination of 1 to --max_variable_mods of these sites (NAME,MASS,SITES
    # or NAME,SITES, then ,stack as for --add_fixed_mod)
    'add_variable_mod': {
        'flags': ('--add_variable_mod',),
        'default': None,
        'takes_value': True,
        'multiple': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'max_variable_mods': {
        'flags': ('--max_variable_mods',),
        'default': 1,
        'takes_value': True,
        'in_GUI': False,
        'type': 'int',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': '+'
    },
    'strip_mod': {
        'flags': ('--strip_mod',),
        'default': None,
        'takes_value': True,
        'multiple': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'diaPASEF': {
        'flags': ('-d', '--diaPASEF'),
        'default': False,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,  #diaPASEF is special, but hard coded specially in GUI because it relies on mzml
        'values': 'any'
    },
    'speclib': {  #hard coded a little because it is required to run JMod
        'flags': ('-l', '--speclib'),
        'default': None,
        'takes_value': True,
        'in_GUI': True,    
        'type': 'str',
        'widget': 'entry',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'atleast_m': {
        'flags': ('-m','--atleast_m'),
        'default': 3,
        'takes_value': True,
        'in_GUI': True,
        'type': 'int',
        'widget': 'dropdown',
        'tk_handle': None,
        'special_upload': False,
        'values': '+<10'
    },
    'apex_scan': {
        # Which of a precursor's MS2 scans is reported (its coeff, features and RT come from
        # that scan).  'pc1': the scan that scores best on the apex PC1 of ten match features
        # (quality_pca.py).  'coeff': the scan with the highest coefficient, as up to v2.0.0
        # and in the timePlex beta
        'flags': ('--apex_scan',),
        'default': 'pc1',
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': 'entry',
        'tk_handle': None,
        'special_upload': False,
        'values': ['pc1', 'coeff']
    },
    # Per-spectrum cap on candidates entering the fit: targets and decoys ranked
    # together by matched top-N ions, then matched fraction of library intensity.
    # Per channel: the search multiplies it by the plex size (tag channels, decoy
    # channel included, times SILAC channels, times timePlex time channels, the
    # tP_decoy channel included; spectral_fitting.plex_size), since each precursor
    # has a copy in every channel.  None = no cap.  100 from a sweep on the
    # uncentroided timsTOF 200 pg test on dev (precursors at 1% FDR / also in
    # DIA-NN): 1000 -> 12,781 / 10,488, 250 -> 13,750 / 10,871,
    # 100 -> 13,908 / 11,053.  Not yet validated on timePlex data.
    'max_candidates': {
        'flags': ('--max_candidates',),
        'default': 100,
        'takes_value': True,
        'in_GUI': False,
        'type': 'int',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'apex_jitter': {
        'flags': ('--apex_jitter',),
        'default': 0,
        'takes_value': True,
        'in_GUI': False,
        'type': 'int',
        'widget': 'dropdown',
        'tk_handle': None,
        'special_upload': False,
        'values': '+'
    },
    'free_apex': {
        'flags': ('--free_apex',),
        'default': False,
        'takes_value': False,
        'in_GUI': False,
        'type': 'bool',
        'widget': 'checkbox',
        'tk_handle': None,
        'special_upload': False,
        'values': "+"
    },
    'additional_scans': {
        'flags': ('--additional_scans',),
        'default': 0,
        'takes_value': True,
        'in_GUI': False,
        'type': 'int',
        'widget': 'dropdown',
        'tk_handle': None,
        'special_upload': False,
        'values': '+'
    },
    # plex_Area: the MS1 scans summed on either side of the apex
    'plex_area_scan_radius': {
        'flags': ('--plex_area_scan_radius',),
        'default': 1,
        'takes_value': True,
        'in_GUI': False,
        'type': 'int',
        'widget': 'dropdown',
        'tk_handle': None,
        'special_upload': False,
        'values': '+'
    },
    ## store_false: passing --rt_norm (or the readable alias --no_rt_norm)
    ## turns the correction OFF, the same convention as --unfiltered_quant.
    ## MS2 quant restricted to fragments whose m/z differs between plexDIA
    ## channels. Under mTRAQ (rules "nK") a y-ion of an R-terminating peptide
    ## carries no tag, so all channels share that peak and the observed
    ## intensity is a superposition -- measured 99.6% of y-ions on JD0435, and
    ## R-terminating precursors are 46.9% of IDs, and they keep only ~36% of
    ## their library intensity in channel-resolved peaks.
    ## Validated against JMod's own coeff on K-terminating precursors, where
    ## nothing is superposed so the two must agree: r = 0.905 in log2. The gap
    ## from 1.0 is the joint deconvolution against co-isolated competitors,
    ## which this deliberately skips (it is what makes the refit ~1.5 min).
    ## store_false, as with --rt_norm.
    'ms2_channel_unique': {
        'flags': ('--ms2_channel_unique', '--no_ms2_channel_unique'),
        'default': True,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': 'checkbox',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    ## Move the channel-unique MS2 refit BEFORE scoring, ungated, and add the
    ## cross-channel empirical-library features.  This is what makes those
    ## columns usable as scoring features (a value that exists only for
    ## confident targets predicts the label) and lets the RT normalizer build
    ## its MS2 curve from the uncompressed quantity.  Measured on JD0413:
    ## +3.84% precursors at 1% FDR, ~3.2 min added to a 31.5 min search.
    ## store_false: passing --no_ms2_prescoring turns it OFF.
    'ms2_prescoring': {
        'flags': ('--ms2_prescoring', '--no_ms2_prescoring'),
        'default': True,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': 'checkbox',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    ## Report coeff_Area and coeff_ChannelUnique_Area: the MS2 coefficient
    ## summed over a window centred on the apex the whole plex group shares --
    ## the analogue of plex_Area.  Measured neutral on fold-change accuracy and
    ## slightly worse on precision than the single-scan values, and roughly
    ## doubles the pre-scoring stage, so it is separately switchable.
    ## store_false: passing --no_ms2_areas turns it OFF.
    'ms2_areas': {
        'flags': ('--ms2_areas', '--no_ms2_areas'),
        'default': True,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': 'checkbox',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    ## Chunks the pre-scoring pass joins the held-back fragment columns in.
    ## More chunks = lower peak memory, marginally more overhead.
    ## How the cross-channel library features treat fragments whose m/z is
    ## shared by two co-isolated channels of the same precursor (mTRAQ leaves
    ## an R-terminating peptide's y-ions superposed).
    ##   'proportional' (default) keeps them, dividing each peak among the
    ##      channels in proportion to the quants fitted on their UNIQUE
    ##      fragments.  The peptide's true fragment intensity cancels out of
    ##      that ratio, so no library value is needed.
    ##   'drop' is the previous behaviour: delete them and renormalise the
    ##      survivors (an R-terminating precursor then keeps ~36% of its
    ##      library intensity).
    ## Measured on JD0413_re: proportional gives 9,955 distinct precursors at
    ## 1% FDR against 9,902 for drop (+0.54%), with rows, best-channel and AUC
    ## all up.  One run, one seed, no error bar.
    'ms2_shared_frags': {
        'flags': ('--ms2_shared_frags',),
        'default': 'proportional',
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': 'dropdown',
        'tk_handle': None,
        'special_upload': False,
        'values': ['proportional', 'drop']
    },
    'ms2_prescoring_chunks': {
        'flags': ('--ms2_prescoring_chunks',),
        'default': 12,
        'takes_value': True,
        'in_GUI': False,
        'type': 'int',
        'widget': 'dropdown',
        'tk_handle': None,
        'special_upload': False,
        'values': '+'
    },
    # Worker processes for isotope generation (--iso).  Each is a separate
    # process with its own memory; capped at the number of CPUs.
    'iso_workers': {
        'flags': ('--iso_workers',),
        'default': 3,
        'takes_value': True,
        'in_GUI': False,
        'type': 'int',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': '+'
    },
    ## Only FDR-passing, non-decoy rows are refitted -- the refit re-reads the
    ## MS2 spectra and is the expensive part.
    'ms2_channel_unique_qvalue': {
        'flags': ('--ms2_channel_unique_qvalue',),
        'default': 0.01,
        'takes_value': True,
        'in_GUI': False,
        'type': 'float',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': '+'
    },
    ## Do not attempt the isotope correction when fewer than this many channels
    ## of the precursor were co-isolated. OFF (0) by default: stratified on
    ## JD0588 the correction looked harmful below 7 channels (0.651 -> 0.619
    ## against 0.756 -> 0.888 above it), but that rests on n=139, and switching
    ## it on costs 0.006 compression on the population that can actually be
    ## measured -- complete-sample-set precursors are channel-rich and sit above
    ## the threshold anyway. Available for data with many sparse groups.
    'ms2_channel_unique_min_siblings': {
        'flags': ('--ms2_channel_unique_min_siblings',),
        'default': 0, 'takes_value': True, 'in_GUI': False,
        'type': 'int', 'widget': 'entry', 'tk_handle': None,
        'special_upload': False, 'values': 'any'
    },
    ## Anchor the common apex with an intensity-weighted median of the
    ## channels' RTs instead of a plain median. A dim channel localises its
    ## apex badly, and on JD1187 the channels of one precursor disagree by a
    ## median of 0.33 min (p90 1.7) because each sits in its own 2.0 m/z window
    ## and the 250-window cycle is long. Measured there: precursors whose
    ## channels agree on RT quantify at 0.719 compression against 0.263 for
    ## those that do not -- the anchor dominates everything else on that file.
    'ms2_weighted_common_apex': {
        'flags': ('--ms2_weighted_common_apex',),
        'default': True, 'takes_value': False, 'in_GUI': False,
        'type': '', 'widget': '', 'tk_handle': None,
        'special_upload': False, 'values': 'any'
    },
    'ms2_area_adjacent_scans': {
        # Scans either side of the apex summed into the *_Area columns (and the
        # common-apex area).  1 measured best on JD1187 (median per-precursor
        # error 1.206 -> 1.122 at no cost in slope); 0 is better on wide-window
        # data like JD0588, where every extra scan hurts both metrics.  Exposed
        # because no single value serves both acquisition geometries.
        'flags': ('--ms2_area_adjacent_scans',),
        'default': 1, 'takes_value': True, 'in_GUI': False,
        'type': 'int', 'widget': 'entry', 'tk_handle': None,
        'special_upload': False, 'values': '+'
    },
    'ms2_fragment_purity_diag': {
        'flags': ('--ms2_fragment_purity_diag',),
        'default': False,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'ms2_channel_unique_isotope_n': {
        'flags': ('--ms2_channel_unique_isotope_n',),
        'default': 5,
        'takes_value': True,
        'in_GUI': False,
        'type': 'int',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': '+'
    },
    'rt_norm': {
        'flags': ('--rt_norm', '--no_rt_norm'),
        'default': True,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': 'checkbox',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'rt_norm_method': {
        'flags': ('--rt_norm_method',),
        'default': 'loess_cap',
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': 'dropdown',
        'tk_handle': None,
        'special_upload': False,
        'values': ['rolling_linear', 'rolling_median', 'rolling_mean', 'loess_n',
                   'rt_window', 'loess', 'tic', 'tic_rolling', 'none']
    },
    'rt_norm_window': {
        'flags': ('--rt_norm_window',),
        'default': 400,
        'takes_value': True,
        'in_GUI': False,
        'type': 'int',
        'widget': 'entry',
        'tk_handle': None,
        'special_upload': False,
        'values': '+'
    },
    'rt_norm_rt_window': {
        'flags': ('--rt_norm_rt_window',),
        'default': 2.0,
        'takes_value': True,
        'in_GUI': False,
        'type': 'float',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': '+'
    },
    'rt_norm_loess_frac': {
        'flags': ('--rt_norm_loess_frac',),
        'default': 0.05,
        'takes_value': True,
        'in_GUI': False,
        'type': 'float',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': '+<1'
    },
    'rt_norm_qvalue': {
        'flags': ('--rt_norm_qvalue',),
        'default': 0.05,
        'takes_value': True,
        'in_GUI': False,
        'type': 'float',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': '+<1'
    },
    'rt_norm_plex_agg': {
        'flags': ('--rt_norm_plex_agg',),
        'default': 'mean',
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': ['mean', 'geomean', 'median']
    },
    'rt_norm_top_frac': {
        'flags': ('--rt_norm_top_frac',),
        'default': 1.0,
        'takes_value': True,
        'in_GUI': False,
        'type': 'float',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': '+<1'
    },
    'rt_norm_min_span': {
        'flags': ('--rt_norm_min_span',),
        'default': 50,
        'takes_value': True,
        'in_GUI': False,
        'type': 'int',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': '+'
    },
    'rt_norm_min_prec': {
        'flags': ('--rt_norm_min_prec',),
        'default': 50,
        'takes_value': True,
        'in_GUI': False,
        'type': 'int',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': '+'
    },
    'rt_norm_two_stage': {
        'flags': ('--rt_norm_two_stage', '--no_rt_norm_two_stage'),
        'default': True,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'rt_norm_run_stage': {
        'flags': ('--rt_norm_run_stage',),
        'default': 'auto',
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': ['auto', 'always', 'never']
    },
    'rt_norm_mz_stage': {
        'flags': ('--rt_norm_mz_stage',),
        'default': False,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'rt_norm_stage_order': {
        'flags': ('--rt_norm_stage_order',),
        'default': 'unpaired_first',
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': ['unpaired_first', 'paired_first',
                   'unpaired_paired_unpaired']
    },
    'rt_norm_center_scope': {
        'flags': ('--rt_norm_center_scope',),
        'default': 'channel',
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': ['channel', 'global']
    },
    ## Floor on the quantity for a row to define the reference curve. JMod writes
    ## 0.001 into a trace position with no observed signal, so a bare > 0 test
    ## lets those placeholders set the local centre. Every row is still
    ## corrected; this only decides which rows are trusted to fit the curve.
    'rt_norm_min_intensity': {
        'flags': ('--rt_norm_min_intensity',),
        'default': 1.0,
        'takes_value': True,
        'in_GUI': False,
        'type': 'float',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': '+'
    },
    'rt_norm_inplace': {
        'flags': ('--rt_norm_inplace',),
        'default': False,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'no_rt_norm_plot': {
        'flags': ('--no_rt_norm_plot',),
        'default': False,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'threads': {
        'flags': ('-t', '--threads'),
        'default': 10,
        'takes_value': True,
        'in_GUI': False,
        'type': 'int',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': '+'
    },
    'ppm': {
        'flags': ('-p', '--ppm'),
        'default': 10,
        'takes_value': True,
        'in_GUI': True,
        'type': 'float',
        'widget': 'entry',
        'tk_handle': None,
        'special_upload': False,
        'values': '+'
    },
    'output_folder': {
        'flags': ('-o', '--output_folder'),
        'default': None,
        'takes_value': True,
        'in_GUI': True,
        'type': 'str',
        'widget': 'entry',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'ms2_align': {
        'flags': ('--ms2_align',),
        'default': False,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'timeplex': {  ##timeplex has some hard coded elements in GUI because it is determined indirectly
        'flags': ('--timeplex',),
        'default': False,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': '',
        'tk_handle': None,
        'special_upload': lambda handle, handles: int(handles['num_timeplex'].get()) > 1,
        'values': 'any'
    },
    'num_timeplex': {
        'flags': ('--num_timeplex',),
        'default': 0,
        'takes_value': True,
        'in_GUI': True,
        'type': 'int',
        'widget': 'dropdown',
        'tk_handle': None,
        'special_upload': False,
        'values': '+'
    },
    # Require a peptide's time channels to sit at least --minTimeOffset minutes
    # apart (first-search hits, fitted RT curves and the per-channel search RTs).
    # Off unless --reqminTimeOffset is given; --minTimeOffset alone does nothing.
    'reqminTimeOffset': {
        'flags': ('--reqminTimeOffset',),
        'default': False,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'minTimeOffset': {
        'flags': ('--minTimeOffset',),
        'default': 0.5,
        'takes_value': True,
        'in_GUI': False,
        'type': 'float',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': '+'
    },
    # The two wide CSV tables (outputs/all_IDs.csv, filtered_IDs.csv) are no longer written by default: they are several GB
    # on a multiplexed run and take minutes to write. The same tables, every column, are written as Parquet
    # (outputs/all_IDs.parquet, filtered_IDs_all_columns.parquet). --write_csv also writes the CSVs.
    'write_csv': {
        'flags': ('--write_csv',),
        'default': False,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    # Add MS1_FWHM (minutes) and MS1_FWHM_R2 columns: Gaussian fit to each confident
    # precursor's plex-fit MS1 elution profile. Computed after scoring/quant; changes nothing else.
    'ms1_fwhm': {
        'flags': ('--ms1_fwhm',),
        'default': False,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'ms2_ppm_shift': {
        # Constant MS2 mass recalibration (ppm): every MS2 peak m/z is multiplied by
        # (1 - shift * 1e-6) right after loading, before the first search. JD0407 needs
        # about +5.7 ppm (confident-target fragment errors centre there, not at 0).
        'flags': ('--ms2_ppm_shift',),
        'default': 0.0,
        'takes_value': True,
        'in_GUI': False,
        'type': 'float',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'lib_int_tune': {
        # Re-weight library fragment intensities by the systematic observed/library
        # bias measured on the first search (see src/lib_intensity_tune.py).
        'flags': ('--lib_int_tune',),
        'default': False,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'ms2_auto_calib': {
        # Measure the MS2 fragment m/z error (constant + RT / m/z / intensity trends,
        # each kept only if it generalises to held-out peptides) on the confident
        # first-search PSMs and correct every MS2 peak before the main search
        # (see src/ms2_calibration.py). Single-channel and timePlex paths.
        # On by default; --no_ms2_auto_calib turns it off.
        'flags': ('--ms2_auto_calib',),
        'off_flags': ('--no_ms2_auto_calib',),
        'default': True,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'ms1_tol_sd': {
        # MS1 tolerance = this many SDs of the first-search MS1 m/z error after the
        # RT / m/z / intensity corrections (narrow component of a zero-mean 2-GMM, with and without timePlex).
        # Was hard-coded 4. --ms1_ppm still overrides.
        'flags': ('--ms1_tol_sd',),
        'default': 4.0,
        'takes_value': True,
        'in_GUI': False,
        'type': 'float',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'ms1_tol_cov': {
        # >0: the MS1 tolerance is the single per-run window keeping this share of real
        # first-search MS1 matches (excess over a flat background), instead of 4 SD.
        # --ms1_ppm still overrides.
        'flags': ('--ms1_tol_cov',),
        'default': 0.0,
        'takes_value': True,
        'in_GUI': False,
        'type': 'float',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'ms2_tol_sd': {
        # With --ms2_auto_calib: MS2 fragment tolerance (--ppm) = this many SDs of the
        # calibrated fragment m/z error (narrow component of a zero-mean 2-GMM, as
        # for MS1). 0 keeps the fixed --ppm.
        'flags': ('--ms2_tol_sd',),
        'default': 0.0,
        'takes_value': True,
        'in_GUI': False,
        'type': 'float',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'ms2_tol_mode': {
        # 'fixed': one MS2 tolerance (--ppm) for every peak. 'intensity' (needs
        # --ms2_auto_calib): each observed MS2 peak gets its own window from its
        # intensity, learned on the confident first-search fragments per intensity bin as
        # --ms2_tol_core_k x the SD of the centroid error (--ms2_tol_core_k 0: the width keeping
        # --ms2_tol_cov of real matches) (src/ms2_calibration.py).
        # 'intensity_mz' also scales the window with fragment m/z (--ms2_tol_mz_beta).
        # 'auto' (default): 'intensity_mz' with --ms2_auto_calib, 'fixed' with --no_ms2_auto_calib
        # (resolved by config.resolve_auto_defaults).
        'flags': ('--ms2_tol_mode',),
        'default': 'auto',
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': 'dropdown',
        'tk_handle': None,
        'special_upload': False,
        'values': ['auto', 'fixed', 'intensity', 'intensity_mz']
    },
    'ms2_tol_mz_beta': {
        # --ms2_tol_mode intensity_mz: window scales with (fragment m/z / median m/z)^beta.
        # 0.5 = Orbitrap peak width in ppm ~ sqrt(m/z); fitted 0.56-0.70 on JD0424 in-run data.
        # 'auto': chosen per run on held-out peptides (fewest chance matches at the target
        # coverage), falling back to the analyser in the mzML header (TOF/Astral 0, Orbitrap 0.5).
        'flags': ('--ms2_tol_mz_beta',),
        'default': 'auto',
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'ms2_tol_cov': {
        # --ms2_tol_mode intensity: share of real fragment matches each window keeps.
        'flags': ('--ms2_tol_cov',),
        'default': 0.99,
        'takes_value': True,
        'in_GUI': False,
        'type': 'float',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'ms2_tol_core_k': {
        # --ms2_tol_mode intensity / intensity_mz: each per-peak window is k x the SD of the NARROW component
        # of a zero-mean narrow Gaussian + broad Gaussian + uniform fit to the calibrated fragment errors of
        # its intensity (x m/z) cell. The narrow component is the centroid error; the broad one is overlapping
        # and neighbouring peaks, which a coverage window would count as real (windows of 15-20 ppm at every
        # intensity, while the narrow SD falls from ~3 ppm for dim to ~0.5 ppm for bright fragments).
        # 0 = the previous rule: each window keeps --ms2_tol_cov of the excess over the chance background.
        'flags': ('--ms2_tol_core_k',),
        'default': 3.5,
        'takes_value': True,
        'in_GUI': False,
        'type': 'float',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'ms2_quant_peak_windows': {
        # --ms2_tol_mode intensity / intensity_mz: also use the per-peak windows in the MS2
        # quant extraction (ms2_unique_quant, ms2_xchannel_lib) and fragment correlations.
        # Off by default: dim peaks get the widest windows, so per-peak extraction adds
        # neighbouring signal to dim channels (JD0424 dim tercile +0.21 log2) and compresses
        # MS2 ratios (fc 0.976 -> 0.957, JD0434 0.951 -> 0.935) with no ID gain. Off, those
        # paths use the run's median per-peak window; the spectral fit keeps per-peak windows.
        'flags': ('--ms2_quant_peak_windows',),
        'default': False,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'ms2_tol_max_ppm': {
        # --ms2_tol_mode intensity / intensity_mz: ceiling (ppm) on the learned per-peak MS2 windows, after
        # calibration. The learned window can reach ~19-20 ppm on Astral / PSMtag runs (dim peaks get the widest).
        # Applies everywhere the windows are used: the spectral fit, the fragment index, peak merging and the
        # median window the quant extraction uses. Only windows above the ceiling change; every window that would
        # have been lower is unchanged. Default 15; 0 = no ceiling beyond the calibration's own range.
        'flags': ('--ms2_tol_max_ppm',),
        'default': 15.0,
        'takes_value': True,
        'in_GUI': False,
        'type': 'float',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'first_ms2_ppm': {
        # Fragment tolerance (+-ppm) of the first (alignment) search only; the main
        # search keeps --ppm. Was fixed at 10. 0 (default) = 20 with --ms2_auto_calib (the
        # calibration needs the wider window to see the uncorrected error), 10 with
        # --no_ms2_auto_calib (resolved by config.resolve_auto_defaults).
        'flags': ('--first_ms2_ppm',),
        'default': 0.0,
        'takes_value': True,
        'in_GUI': False,
        'type': 'float',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'iso': {
        'flags': ('--iso',),
        'default': False,
        'takes_value': False,
        'in_GUI': True,
        'type': '',
        'widget': 'checkbutton',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'unmatched': {
        'flags': ('--unmatched',),
        'default': 'c',
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': ['a', 'b', 'c']
    },
    'decoy': {
        'flags': ('--decoy',),
        'default': 'rev',
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': ['rev', 'rev_nc', 'shuffle']
    },
    'tag': {
        'flags': ('--tag',),
        'default': 'None',
        'takes_value': True,
        'in_GUI': True,
        'type': 'str',
        'widget': 'dropdown',
        'tk_handle': None,
        'special_upload': False,
        'values': None ## this will be set dynamically when the taglist is read into run_jmod_from_GUI. values does not affect command line reading
    },
    'channels': {  ## the tag's channels to search, e.g. 0,4 (all if not given). The GUI's tag channel checkboxes
        'flags': ('--channels',),
        'default': None,
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'decoy_channel': {  ## the tag channel left empty in the sample, searched as a null draw for the
                        ## channel-level FDR: auto (one step past the last channel searched), none,
                        ## or the name of a channel already being searched
        'flags': ('--decoy_channel',),
        'default': 'auto',
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'channel_fdr_plots': {  ## the channel FDR's plots (an ECDF of every channel feature in
                            ## channel_fdr/ECDF among them): all (every precursor together), an amino
                            ## acid such as K (the peptides ending in it and the rest side by side),
                            ## or off (none)
        'flags': ('--channel_fdr_plots',),
        'default': 'all',
        'const': 'all',
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'num_iso': {
        'flags': ('--num_iso',),
        'default': 2,
        'takes_value': True,
        'in_GUI': True,
        'type': 'int',
        'widget': 'dropdown',
        'tk_handle': None,
        'special_upload': False,
        'values': '+'
    },
    'split_win': {
        # Fit each MS2 scan jointly with the scan of the window directly above it (same
        # cycle), so a precursor whose isotope envelope straddles the two windows gets one
        # coefficient fitted to both (src/split_windows.py).  Needs --iso.
        'flags': ('--split_win',),
        'default': False,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': 'checkbutton',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'split_min_frac': {
        # --split_win: a precursor's window-above part is modelled when that window
        # isolates at least this fraction of its isotope envelope
        'flags': ('--split_min_frac',),
        'default': 0.1,
        'takes_value': True,
        'in_GUI': False,
        'type': 'float',
        'widget': 'entry',
        'tk_handle': None,
        'special_upload': False,
        'values': '+<1'
    },
    'split_max_dt': {
        # --split_win: the window above is fitted jointly only when its scan was acquired
        # within this many seconds of this one.  Default 10 s = always the nearest scan of the
        # window above, even when an interleaved method acquires it half a cycle later
        'flags': ('--split_max_dt',),
        'default': 10.0,
        'takes_value': True,
        'in_GUI': False,
        'type': 'float',
        'widget': 'entry',
        'tk_handle': None,
        'special_upload': False,
        'values': '+'
    },
    'split_transmission': {
        # --split_win: 'measure' fits this run's window transmission edges from MS1 isotope
        # clusters and their unfragmented isotopologues in MS2 (falls back to the box when the
        # fit fails its checks); 'box' uses the nominal isolation window
        'flags': ('--split_transmission',),
        'default': 'measure',
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': 'entry',
        'tk_handle': None,
        'special_upload': False,
        'values': ['measure', 'box']
    },
    'ms1_envelope': {
        # MS1 isotope-envelope features (M0..M3 vs the theoretical envelope, nearest MS1
        # scan and neighbours) as extra scoring features (src/ms1_envelope.py)
        'flags': ('--ms1_envelope',),
        'default': False,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': 'checkbutton',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'ms1_envelope_scans': {
        # --ms1_envelope: MS1 scans either side of the nearest one
        'flags': ('--ms1_envelope_scans',),
        'default': 2,
        'takes_value': True,
        'in_GUI': False,
        'type': 'int',
        'widget': 'entry',
        'tk_handle': None,
        'special_upload': False,
        'values': '+'
    },
    'lib_frac': {
        'flags': ('--lib_frac',),
        'default': 0.5,
        'takes_value': True,
        'in_GUI': True,
        'type': 'float',
        'widget': 'entry',
        'tk_handle': None,
        'special_upload': False,
        'values': '+<1'
    },
    'plexDIA': { ##plexDIA has some hard coded elements in GUI because it is determined indirectly
        'flags': ('--plexDIA',),
        'default': False,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': '',
        'tk_handle': None,
        'special_upload': lambda handle, handles: (int(handles['num_timeplex'].get()) > 1 or handles['tag'].get() != "None"),
        'values': 'any'
    },
    'SILAC': {
        'flags': ('--SILAC',),
        'default': None,
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'use_emp_rt': {
        'flags': ('--use_emp_rt',),
        'default': False,
        'takes_value': False,
        'in_GUI': True,
        'type': '',
        'widget': 'checkbutton',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'decoy_rt': {
        # parent (default): decoys search at their parent target's RT. shuffle: at the RT of a random
        # target, so a decoy is not pinned onto a present parent's elution (see run_jmod).
        'flags': ('--decoy_rt',),
        'default': 'parent',
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'tP_decoy_channel': {
        # timePlex: add a tP_decoy time channel one channel-spacing before time channel 0 (nothing elutes
        # there). Its rows are training negatives that look like "present in other channels, absent here",
        # never siblings of real rows, excluded from the q-value and dropped after scoring; the share that
        # still clears the 1% cut is logged as the tP_decoy rate (src/tP_decoy.py).
        # On by default (timePlex only); --no_tP_decoy_channel turns it off, and with it
        # --sibling_scores and --implied_rt_features.
        'flags': ('--tP_decoy_channel',),
        'off_flags': ('--no_tP_decoy_channel',),
        'default': True,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'tP_decoy_weight': {
        # timePlex with --tP_decoy_channel: training weight of each tP_decoy target row. 'auto' = the number of real
        # time channels, so the one decoy channel keeps the same share of the training in a 3-timePlex as in a
        # 10-timePlex; a number sets it, 1 = one row one vote (the behaviour before 11/28/2026). Offline on JD0483
        # (3-timePlex), 3 vs 1: IDs -1.1%, yeast IDs in the human-only channel -9%, tP_decoy rate 2.8 -> 2.1%;
        # no cost in training time.
        'flags': ('--tP_decoy_weight',),
        'default': 'auto',
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'tP_decoy_placement': {
        # How the tP_decoy time channel is set up. 'ch0' (default, as before): channel 0's RT minus the ch0->ch1 gap,
        # with channel 0's RT window and RT spread. 'mean': channel 0's RT minus the MEAN gap between adjacent real
        # channels, with the mean RT window and mean RT spread of the real channels, so it copies no single channel.
        # Use with --raw_rt_error_features off, otherwise the scoring model can tell the decoy channel by its scale.
        'flags': ('--tP_decoy_placement',),
        'default': 'ch0',
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'raw_rt_error_features': {
        # 'on' (default, as before): the scoring model sees the RT error in minutes (rt_error, sq_rt_error) as well as
        # the RT error divided by its time channel's spread. 'off': only the scaled ones. Raw and scaled together tell
        # the model which time channel a row is from (12/14/2026: with the tP_decoy channel on channel 0's scale, the
        # model punished RT error in time channel 0 only). Only applied when the scaled inputs exist.
        'flags': ('--raw_rt_error_features',),
        'default': 'on',
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'abs_rt_features': {
        # Whether the scoring model may see where in the run a row elutes. 'on' (default): as before. 'off_second':
        # the absolute retention-time inputs (predicted RT, library RT) are left out of the second, sibling-informed
        # scoring pass only. 'off': left out of every pass. RT errors and RT differences always stay. Reason
        # (12/13/2026, Astral 9-plex x 3-timePlex): with the tP_decoy channel the second pass held time channel 0
        # back only over the retention-time range the decoy channel covers.
        'flags': ('--abs_rt_features',),
        'default': 'on',
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'implied_rt_features': {
        # timePlex: in a second scoring pass, measure the row's own channel (MS2 fragment projection and MS1 M0)
        # at the RT its first-pass-confident sibling channels imply, plus its RT residual relative to them
        # (src/timeplex_implied.py). Siblings give only a retention time, never an abundance. Needs
        # --tP_decoy_channel. On by default; --no_implied_rt_features turns it off.
        'flags': ('--implied_rt_features',),
        'off_flags': ('--no_implied_rt_features',),
        'default': True,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'ms1_apex_features': {
        # any mode: MS1 elution evidence at every row's own apex (M0 prominence over the flanks and its
        # co-elution with the top-8 library fragments) as scoring features (src/timeplex_implied.py).
        # On by default; --no_ms1_apex_features turns it off.
        'flags': ('--ms1_apex_features',),
        'off_flags': ('--no_ms1_apex_features',),
        'default': True,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'ms1_isotope_features': {
        # any mode, with --ms1_apex_features and/or --implied_rt_features: the MS1 isotope envelope where those
        # features look (the row's own apex; on timePlex also the sibling-implied RT) -- M+1/M+2 co-elution with
        # M0, the M+1 ratio against the averagine expectation, and a peak one neutron lighter (wrong M0).
        # About +0.75% IDs offline on two timePlex runs, ~30 s per search (src/timeplex_implied.py).
        # On by default; --no_ms1_isotope_features turns it off.
        'flags': ('--ms1_isotope_features',),
        'off_flags': ('--no_ms1_isotope_features',),
        'default': True,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'feature_rt_windows': {
        # Time windows of the MS1 apex / isotope features and the implied-RT features (src/timeplex_implied.py).
        # 'auto': set in each run from the median chromatographic peak width (FWHM) the first search measured in
        # each time channel -- centre +-0.6 FWHM, flanks 1.5-3 FWHM, profile +-1.5 FWHM -- with floors in scan
        # intervals and, at a sibling-implied RT, a centre at least as wide as the measured spread of
        # own-minus-sibling RT error. The log states the values used. 'fixed': 0.06 / 0.15-0.30 / 0.15 min in
        # every run, as before 11/29/2026 (right only for peaks ~0.1 min wide).
        'flags': ('--feature_rt_windows',),
        'default': 'auto',
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': 'entry',
        'tk_handle': None,
        'special_upload': False,
        'values': ['auto', 'fixed']
    },
    'sibling_scores': {
        # timePlex: a second scoring pass adding, for each row, the precursor's best first-pass score in its
        # other time channels, how many are confident and how many exist. Needs --tP_decoy_channel (without
        # it these features propagate IDs into channels where the precursor is absent).
        # On by default; --no_sibling_scores turns it off.
        'flags': ('--sibling_scores',),
        'off_flags': ('--no_sibling_scores',),
        'default': True,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'predict_decoys': {
        'flags': ('--predict_decoys',),
        'default': False,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': 'checkbutton',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    # Match between runs: search every file again against a library of the
    # first pass's IDs, with RTs aligned across runs
    'mbr': {
        'flags': ('--mbr',),
        'default': False,
        'takes_value': False,
        'in_GUI': True,
        'type': '',
        'widget': 'checkbutton',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'make_library': {
        'flags': ('--make_library',),
        'default': None,
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    # A spectral library: report its modifications and the problems loading it
    # would raise (with the --tag given), then stop.  Nothing is searched.
    'inspect_library': {
        'flags': ('--inspect_library',),
        'default': None,
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'combine_results': {
        'flags': ('--combine_results',),
        'default': None,
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'unfiltered_quant': {
        'flags': ('--unfiltered_quant',),
        'default': True,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'user_rt_tol': {
        'flags': ('--user_rt_tol',),
        'default': False,
        'takes_value': False,
        'in_GUI': True,
        'type': '',
        'widget': 'checkbutton',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'rt_tol': {
        'flags': ('--rt_tol',),
        'default': 0.5,
        'takes_value': True,
        'in_GUI': True,
        'type': 'float',
        'widget': 'entry',
        'tk_handle': None,
        'special_upload': lambda handle, handles: (float(handle.get()) if handles['user_rt_tol'].get() else 0.5),
        'values': '+'
    },
    # Older config JSONs hold no_ms1_req instead (config.translate_old_keys)
    'require_ms1': {
        'flags': ('--require_ms1',),
        'default': False,
        'takes_value': False,
        'in_GUI': True,
        'type': '',
        'widget': 'checkbutton',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'ms1_ppm': {
        'flags': ('--ms1_ppm',),
        'default': 0,
        'takes_value': True,
        'in_GUI': True,
        'type': 'float',
        'widget': 'entry',
        'tk_handle': None,
        'special_upload': False,
        'values': '+'
    },
    'rawfilereader_path': {  ##hardcoded in GUI because it comes from appdata settings
        'flags': ('--rawfilereader_path',),
        'default': None,
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'bruker_sdk_path': {  ##hardcoded in GUI because it comes from appdata settings
        'flags': ('--bruker_sdk_path',),
        'default': None,
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'config_json': {
        'flags': ('--config_json',),
        'default': None,
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'test_mode': {
        'flags': ('--test_mode',),
        'default': False,
        'takes_value': False,
        'in_GUI': False,
        'type': '',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': 'any'
    },
    'test_rt_min': {
        'flags': ('--test_rt_min',),
        'default': 0,
        'takes_value': True,
        'in_GUI': False,
        'type': 'float',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': '+'
    },
    'test_rt_max': {
        'flags': ('--test_rt_max',),
        'default': 10,
        'takes_value': True,
        'in_GUI': False,
        'type': 'float',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': '+'
    },
    'test_mz_min': {
        'flags': ('--test_mz_min',),
        'default': 400,
        'takes_value': True,
        'in_GUI': False,
        'type': 'float',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': '+'
    },
    'test_mz_max': {
        'flags': ('--test_mz_max',),
        'default': 800,
        'takes_value': True,
        'in_GUI': False,
        'type': 'float',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': '+'
    }
}