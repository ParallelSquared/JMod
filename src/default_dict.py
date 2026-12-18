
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
    # The mass of a modification the library has but JMod does not know:
    # NAME,MASS.  Only the mass: the library is left as it is
    'define_mod': {
        'flags': ('--define_mod',),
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
    # TODO: -d/--diaPASEF does nothing: nothing reads config.args.diaPASEF.
    # timsTOF/diaPASEF handling keys off .d input instead.  Remove it.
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
    # TODO: misnamed -- the minimum number of a candidate's top-N library fragments
    # that must match.  It was applied as "> atleast_m" in spectral_fitting but
    # ">= atleast_m" in fragment_index; rename (e.g. min_topn_matched) and make every
    # use the same "at least" comparison.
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
    # Per-spectrum cap on candidates entering the fit: targets and decoys ranked
    # together by matched top-N ions, then matched fraction of library intensity.
    # Per channel: the search multiplies it by the plex size (tag channels, decoy
    # channel included, times SILAC channels; spectral_fitting.plex_size), since
    # each precursor has a copy in every channel.  A flat 100 on the 9plex cost
    # 9.5% of IDs (230,838 vs 252,868 uncapped) and let the decoy channel take
    # slots from the real ones.  None = no cap.  100 from a sweep on the
    # uncentroided timsTOF 200 pg test
    # (precursors at 1% FDR / also in DIA-NN): 1000 -> 12,781 / 10,488,
    # 250 -> 13,750 / 10,871, 100 -> 13,908 / 11,053.  Fewer weak candidates per
    # spectrum give cleaner coefficients and goodness-of-fit for the real ones.
    # TODO: optimize this automatically per run (e.g. from the first search, or a
    # quick sweep on a subset of spectra) instead of a fixed value: the best cap
    # depends on the data (centroided spectra hit 1000 in 2% of spectra,
    # uncentroided in 27%), the library and the load.  Below 250 the share of IDs
    # not in DIA-NN rose (17.9% -> ~20.5%), so whatever chooses it needs an
    # FDR check (entrapment), not just the ID count.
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
    'protein_groups': {  ## how IDs are rolled up to protein groups (fdr.fdr_protein.assign_protein_groups):
                         ## parsimony (inferred from Protein.Ids), restricted (each Protein.Ids string,
                         ## less the proteins parsimony leaves out), or library (the library's
                         ## protein groups as written, as DIA-NN's --no-prot-inf)
        'flags': ('--protein_groups',),
        'default': 'restricted',
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': ['parsimony', 'restricted', 'library']
    },
    # TODO: --protein_fdr, --mbr_protein_fdr and --mbr_reuse_protein_groups are
    # here to evaluate picked protein FDR and MBR group reuse
    # (protein_inference_plan.md): once entrapment-tested, keep what wins as
    # the only behaviour and remove all three
    'protein_fdr': {  ## how protein q-values rank target groups against decoy groups
                      ## (fdr.fdr_protein.protein_run_qvalues): separate (all of them), or
                      ## picked (a group drops when a better group of the other side has
                      ## one of its proteins: picked protein group FDR, The et al. 2022)
        'flags': ('--protein_fdr',),
        'default': 'separate',
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': ['separate', 'picked']
    },
    'mbr_protein_fdr': {  ## --protein_fdr for the match-between-runs pass; unset, --protein_fdr's
        'flags': ('--mbr_protein_fdr',),
        'default': None,
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': ['separate', 'picked']
    },
    'mbr_reuse_protein_groups': {  ## the match-between-runs pass's combined output takes the first
                                   ## pass's experiment protein groups, decoys through their targets'
                                   ## groups, instead of inferring its own
        'flags': ('--mbr_reuse_protein_groups',),
        'default': False,
        'takes_value': False,
        'in_GUI': False,
        'type': 'bool',
        'widget': 'checkbox',
        'tk_handle': None,
        'special_upload': False,
        'values': "+"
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
    # Worker processes for isotope generation (--iso).  Each is a separate
    # process with its own memory; capped at the number of CPUs.
    ##TODO fold into -t/--threads like the rest of JMod's parallelism; a separate
    # worker count for one stage (and processes, not threads) is out of step with them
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
    ##TODO --threads is read nowhere; wire it to something (e.g. main_search's n_threads) or remove it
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
    ##TODO -p reads as "processes"; give the MS2 tolerance an unambiguous flag (e.g.
    # --ms2_ppm, no one-letter form).  On .d input it only sets the first-search
    # tolerance: run_jmod.py replaces it with the fitted MS1 tolerance afterwards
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
    # Local folder for files written and read back mid-run (src/utils/temp_dir.py).
    # None: the system temporary folder
    'temp_dir': {
        'flags': ('--temp_dir',),
        'default': None,
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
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
    # TODO: --unmatched does nothing (it only labelled the precursor scoring's old
    # ModelScore.png, since removed).  The unmatched-fragment handling is fixed at type "c" (a
    # zero-intensity penalty row per unmatched library fragment, in
    # spectral_fitting._assemble_coo_jit); "a" and "b" no longer exist.  Remove it.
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
        # rev_tag: reversed with tagged positions (and the C-terminus) fixed, so
        # every b/y ion carries the same number of tags in target and decoy.
        # Without a tag nothing is anchored and it gives the same decoys as rev.
        'default': 'rev_tag',
        'takes_value': True,
        'in_GUI': False,
        'type': 'str',
        'widget': '',
        'tk_handle': None,
        'special_upload': False,
        'values': ['rev', 'rev_nc', 'rev_tag', 'shuffle']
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