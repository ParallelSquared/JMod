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

import argparse
import datetime
import json
import os
from src.default_dict import default_dict
import sys

from src.utils.errors import JModError

def _add_arguments(parser, suppress_defaults=False):
    """Add every option in default_dict to *parser*.

    With *suppress_defaults*, options not given on the command line are left out
    of the result entirely, so parsing yields only what was actually typed.
    """
    for key, value in default_dict.items():
        default = argparse.SUPPRESS if suppress_defaults else value['default']
        if value['takes_value'] is False and value.get('off_flags'):
            # default-on switch: its own flag is still accepted (no-op, so older commands keep working) and
            # 'off_flags' (--no_<name>) turn it off
            parser.add_argument(*value['flags'], dest=key, action='store_true', default=default)
            parser.add_argument(*value['off_flags'], dest=key, action='store_false', default=default)
        elif value['takes_value'] is False:
            parser.add_argument(*value['flags'], action='store_true' if value['default'] is False else 'store_false',
                                default=default)
        elif value.get('const') is not None:
            # The value is optional: the flag alone gives *const*
            parser.add_argument(*value['flags'], nargs='?', const=value['const'], default=default, type=str)
        elif value.get('multiple', False):
            # Repeatable flag: each use appends, giving a list (None if never given)
            parser.add_argument(*value['flags'], action='append', default=default, type=str)
        else:
            parser.add_argument(*value['flags'], default=default, type=int if value['type'] == 'int' else float if value['type'] == 'float' else str)


parser = argparse.ArgumentParser(
                    prog='Jmod',
                    description='What the program does',
                    epilog='Text at the bottom of help')
_add_arguments(parser)

# The same options without defaults: parsing the command line with it gives only
# the options actually typed, which override the config JSON (load_config_from_json)
_given_parser = argparse.ArgumentParser(add_help=False)
_add_arguments(_given_parser, suppress_defaults=True)

if any("ipykernel_launcher" in arg or "jupyter" in arg or "pytest" in arg for arg in sys.argv):
    # running inside Jupyter → pass empty list
    args = parser.parse_args([])
    cli_args = {}
else:
    args = parser.parse_args()
    cli_args = vars(_given_parser.parse_args())
#if __name__ == "__main__":
#    args = parser.parse_args()
#else:
#    # When imported, create args with defaults
#    args = argparse.Namespace()
#    # Set all the default values here

# args.use_rt=True
# args.use_features=True
# logger.info(args)

RANDOM_SEED = 42

ran_from_GUI = False


ms1_ppm = 20
ms1_tol = ms1_ppm*10**(-6)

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
im_merge_tol = 0.005
rt_width = 1.5


top_n_pasef = 10
atleast_m_pasef = 3

max_window_offset = None


chunksize = 10
batch_size = 1000


# rt_filtering = False
# feature_filtering = False

# How many spectra to fit RT alignment
n_most_intense = 400
n_most_intense_features = 10000

rt_percentile = .95

# The values fitted per run from these defaults (opt_rt_tol, opt_ms1_tol,
# opt_im_precision, opt_im_accuracy) live on RunState (src/models/run_state.py), not
# here, so one run's fit can never leak into the next.

max_num_prelim_search = 1e5


# protein_column = 'protein_name'
protein_column = 'protein_group'


### the minimum number of IDs necessary for fine-tuning
FT_minimum = 1e3

### minimum ms1 tolerance; set to 0 to ignore
min_ms1_tol = 0#3e-6

min_iso_intensity = 1e-3 ## derived empirically

## how many isotope pearsonR corr to collect
num_iso_r = 2

## how many isotope traces to collect
num_iso_ms1 = 6

## how much to offset the decoy prec mz
decoy_mz_offset = 0


### moving average window MS1 trace
smoothing_window = 3

## min number of scans???


### test
test_var = "test_1"

### filters for picking spectra to fit
top_n = 10
"""
3 fit_types:
    a: All summed unmatched intensities are fit to a single zero intensity "obs peak"
    b: Summed unmatched intensities of each precursor are fit to their own zero intensity "obs peak"
    c: Each unmatched peak is fit to its own zero intensity "obs peak"

"""


score_model = "xg"
"""
3 options:
    rf: Random Forest
    lda: Linear Discriminant Analyisis
    xg: XgBoost
"""

tree_max_depth = 20

fdr_threshold = 0.01


#############################################


diann_mods = {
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
};

# diann_mods as shipped.  --add_fixed_mod / --strip_mod add their masses to
# diann_mods for one experiment; setup() restores it first.  Modules import
# the dict itself, so it is changed in place, never rebound
_BUILTIN_DIANN_MODS = dict(diann_mods)


# Held so the limiter is not garbage collected -- threadpoolctl restores the
# original limits when the object is released, which would undo the cap.
_BLAS_LIMITER = None


def limit_blas_threads():
    """Pool initializer: pin the calling worker's BLAS to a single thread.

    Each spawned worker loads its own OpenBLAS, which by default sizes its
    thread pool to the machine's core count and allocates per-thread buffers.
    With N workers on an N-core box that is N*N BLAS threads and their buffers
    sharing one machine.

    Scoped to workers on purpose: the parent is untouched, so threaded BLAS
    stays available for the main search and everything downstream of it.

    Setting OPENBLAS_NUM_THREADS would be too late here -- BLAS is already
    loaded by the time an initializer runs -- so reconfigure it at runtime.
    """
    global _BLAS_LIMITER
    from threadpoolctl import threadpool_limits
    _BLAS_LIMITER = threadpool_limits(limits=1)


# Function to load configuration from JSON
# Warnings from the last config JSON loaded, for the experiment log (written after the JSON is loaded)
config_warnings = []


def translate_old_keys(config_data, json_path):
    """Rename, in place, keys of *config_data* that older config JSONs hold, and
    return a warning for each.

    no_ms1_req is now require_ms1.  Until commit c395306 (Oct 26 2026)
    no_ms1_req was true unless --no_ms1_req was passed, and true required an MS1
    peak: it is read with that meaning, which a JSON saved since then reverses.
    """
    warnings = []
    if "no_ms1_req" in config_data:
        value = bool(config_data.pop("no_ms1_req"))
        config_data.setdefault("require_ms1", value)
        warnings.append(f"Config loaded has no_ms1_req = {value}. This is deprecated. Reading as require_ms1 = {value}")
        if datetime.datetime.fromtimestamp(os.path.getmtime(json_path)) >= datetime.datetime(2026, 10, 26):
            warnings.append("Config modified after October 26, 2026 and is likely to have the incorrect require_ms1 flag")
    return warnings


def resolve_auto_defaults():
    """Options whose default follows other options (see default_dict). Called by setup() once the command line
    and any config JSON are applied, before config.json is written, so the written config holds the resolved values."""
    calib = bool(getattr(args, "ms2_auto_calib", False))
    if str(getattr(args, "ms2_tol_mode", "fixed")).lower() == "auto":
        args.ms2_tol_mode = "intensity_mz" if calib else "fixed"
    if not float(getattr(args, "first_ms2_ppm", 10.0) or 0.0) > 0:
        args.first_ms2_ppm = 20.0 if calib else 10.0
    # the sibling-informed second pass is only error-controlled with the tP_decoy channel
    if not getattr(args, "tP_decoy_channel", False):
        args.sibling_scores = False
        args.implied_rt_features = False
    # the isotope-envelope features are measured by the MS1 apex / implied-RT passes: nothing to do without them
    if not (getattr(args, "ms1_apex_features", False) or getattr(args, "implied_rt_features", False)):
        args.ms1_isotope_features = False


def load_config_from_json(json_path):
    """Load configuration parameters from a JSON file.

    Options typed on the command line win over the JSON, which wins over the
    defaults.  Raises JModError when the file cannot be opened or parsed, so a
    bad config stops the run instead of silently leaving the defaults in place.
    """
    try:
        with open(json_path, 'r') as f:
            config_data = json.load(f)
    except json.JSONDecodeError as e:
        hint = ""
        if "escape" in str(e):
            hint = ("\nA backslash in a JSON string starts an escape sequence: write Windows "
                    "paths with forward slashes (C:/Users/...) or doubled backslashes "
                    "(C:\\\\Users\\\\...).")
        raise JModError(f"Could not read config JSON {json_path}: {e}{hint}") from e
    except OSError as e:
        raise JModError(f"Could not open config JSON {json_path}: {e}") from e

    config_warnings[:] = translate_old_keys(config_data, json_path)

    # Update args with values from JSON. Downstream code reads
    # ``config.args.X`` directly, so there is no module-level alias to
    # re-sync — mutating the Namespace is enough.
    # config_json in a JSON JMod wrote is where *that* run was loaded from, not a setting
    for key, value in config_data.items():
        if hasattr(args, key) and key != "config_json":
            setattr(args, key, value)

    # Set additional config variables if present
    if 'additional_config' in config_data:
        for key, value in config_data['additional_config'].items():
            if key in globals() and not key.startswith('__'):
                globals()[key] = value

    # Options typed on the command line win over the JSON.  The data files count
    # as one setting: -i or --mzml_folder typed replace the JSON's files and folder
    if "mzml" in cli_args or "mzml_folder" in cli_args:
        args.mzml = None
        args.mzml_folder = None
    for key, value in cli_args.items():
        setattr(args, key, value)


def setup(GUI_config_json=None):
    """Settle the configuration for an experiment.

    Loads the config JSON (the GUI's, or --config_json) under any options typed
    on the command line, derives the values that follow from others, and checks
    the inputs are there.  Afterwards args.mzml is a list of paths and
    args.speclib uses forward slashes.
    """
    if GUI_config_json:
        args.config_json = GUI_config_json

    # Load the JSON configuration, once.  A file that cannot be read raises.
    if args.config_json:
        load_config_from_json(args.config_json)

    # Options whose default follows other options (--ms2_tol_mode auto, --first_ms2_ppm 0, the tP_decoy switches)
    resolve_auto_defaults()

    # A previous experiment in this process may have added modifications
    diann_mods.clear()
    diann_mods.update(_BUILTIN_DIANN_MODS)

    # A mass tag or a SILAC label in use means plexDIA: there are channels to
    # propagate IDs across.  No label may be None, empty, or "None" (the tag's default)
    no_label = [None, "", "None"]
    if args.tag not in no_label or args.SILAC not in no_label:
        args.plexDIA = True

    # TODO: validate all args values against default_dict['values'] lists here
    if not args.speclib:
        raise JModError("No spectral library given: set speclib in the config JSON "
                        "or pass -l / --speclib")

    # One path (a JSON string) or several (a JSON list, or -i given repeatedly).
    # Left as given: each run's path is written into its results.
    if args.mzml is None:
        args.mzml = []
    elif not isinstance(args.mzml, list):
        args.mzml = [args.mzml]

    # A folder's data files join the list.  The folder stays in args for the
    # log, but the configs JMod writes leave it out: they list the files, so
    # rerunning one cannot pick up files added to the folder since
    if args.mzml_folder:
        args.mzml += [f for f in _data_files_in(args.mzml_folder) if f not in args.mzml]

    if not args.mzml:
        raise JModError("No data files given: set mzml in the config JSON (one path or a "
                        "list of paths), pass -i once per file, or pass --mzml_folder")
    args.speclib = args.speclib.replace("\\", "/")


def _data_files_in(folder):
    """The mass spec data files directly in *folder*, sorted by name.

    .mzML and .raw files and .d folders, matched in any case; subfolders are
    not searched.  Raises JModError when the folder is missing or has none.
    """
    if not os.path.isdir(folder):
        raise JModError(f"Data folder not found: {folder}")
    found = []
    for name in sorted(os.listdir(folder)):
        path = folder.rstrip("/\\") + "/" + name
        extension = os.path.splitext(name)[1].lower()
        if (extension == ".d" and os.path.isdir(path)) or \
                (extension in (".mzml", ".raw") and os.path.isfile(path)):
            found.append(path)
    if not found:
        raise JModError(f"No .mzML, .raw or .d data files found in {folder}")
    return found
        