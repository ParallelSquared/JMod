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
from src import constants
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
        if value['takes_value'] is False:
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

# args.mzml = "/Volumes/Lab/Quant/CC20170118_SAM_Specter_Ecolidigest_DIA_01.mzML"
# args.speclib = "/Volumes/Lab/Quant/SpecLibs/EcoliSpPrositLib.msp.tsv"
# args.mzml = "/Users/kevinmcdonnell/Programming/Data/2023_10_05_lf-dia_375pg_ce24.mzml"
# args.use_rt=True
# args.use_features=True
# args.mzml = "/Users/kevinmcdonnell/Programming/Data/2023_08_28_LF-DIA_E480.mzML"
# args.speclib = "/Users/kevinmcdonnell/Programming/Data/SpecLibs/BrukerHumanPrositLib.msp.tsv"
# args.speclib = "/Users/kevinmcdonnell/Programming/Data/SpecLibs/s6Thermo_prosit.msp.tsv"
# args.speclib = "/Users/kevinmcdonnell/Programming/Data/SpecLibs/HBthermo_PrositFrags.tsv"
# args.speclib = "/Users/kevinmcdonnell/Programming/Data/SpecLibs/Human_Bruker_Library_PrositFrags.tsv"
# args.speclib = "/Users/kevinmcdonnell/Programming/Data/SpecLibs/ecoli_hb_thermo_prosit.tsv"
# args.speclib = "/Users/kevinmcdonnell/Programming/Data/SpecLibs/HBthermo_PrositPepsNCE27.msp.tsv"
# args.speclib = "/Users/kevinmcdonnell/Programming/Data/SpecLibs/HBthermo_PrositPepsNCE39.msp.tsv"
# args.speclib = "/Users/kevinmcdonnell/Programming/Data/SpecLibs/HBthermo_PrositPepsNCE45.msp.tsv"
# args.speclib = "/Users/kevinmcdonnell/Programming/Data/SpecLibs/HBthermo_PrositPepsNCE51.msp.tsv"
# logger.info(args)

# Set while JMod runs.  These move onto the Experiment object next; the fixed
# values are in src/constants.py.

ran_from_GUI = False

# rt_alignment sets it before each search that reads it
n_most_intense_features = 10000

# The modification masses this experiment knows: constants.diann_mods, plus
# what --add_fixed_mod / --define_mod add (spec_lib.resolve_mod_edits).
# setup() restores it first.  Modules import the dict itself, so it is changed
# in place, never rebound
diann_mods = dict(constants.diann_mods)


# Function to load configuration from JSON
# Warnings from the last config JSON loaded, for the experiment log (written after the JSON is loaded)
config_warnings = []


def translate_old_keys(config_data, json_path):
    """Rename, in place, keys of *config_data* that older config JSONs hold, and
    return a warning for each.

    no_ms1_req is now require_ms1.  Until commit c395306 (Oct 26 2026)
    no_ms1_req was true unless --no_ms1_req was passed, and true required an MS1
    peak: it is read with that meaning, which a JSON saved since then reverses.
    additional_config, which set config.py's module values, is no longer read.
    """
    warnings = []
    if "additional_config" in config_data:
        ignored = ", ".join(config_data.pop("additional_config") or {})
        warnings.append(f"Config loaded has additional_config ({ignored}). It is no longer read and is ignored")
    if "no_ms1_req" in config_data:
        value = bool(config_data.pop("no_ms1_req"))
        config_data.setdefault("require_ms1", value)
        warnings.append(f"Config loaded has no_ms1_req = {value}. This is deprecated. Reading as require_ms1 = {value}")
        if datetime.datetime.fromtimestamp(os.path.getmtime(json_path)) >= datetime.datetime(2026, 10, 26):
            warnings.append("Config modified after October 26, 2026 and is likely to have the incorrect require_ms1 flag")
    return warnings


# Keys of a config JSON that are not loaded: its own source, and the vendor SDK
# paths (this computer's are in data/settings.json, or typed on the command line)
NOT_LOADED_FROM_JSON = ("config_json", "rawfilereader_path", "bruker_sdk_path")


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
    # config_json in a JSON JMod wrote is where *that* run was loaded from, and
    # the SDK paths are where *that* computer had them: not settings for this one
    for key, value in config_data.items():
        if hasattr(args, key) and key not in NOT_LOADED_FROM_JSON:
            setattr(args, key, value)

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

    # A previous experiment in this process may have added modifications
    diann_mods.clear()
    diann_mods.update(constants.diann_mods)

    # TODO: validate all args values against default_dict['values'] lists here,
    # then drop the one-off --protein_groups check in run_jmod.check_library_proteins
    if not args.speclib:
        raise JModError("No spectral library given: set speclib in the config JSON "
                        "or pass -l / --speclib")
    args.fdr = float(args.fdr)
    # A fraction: q-values below it pass (1 keeps every ID with q < 1)
    if not 0 < args.fdr <= 1:
        raise JModError(f"--fdr must be above 0 and at most 1 (0.01 is 1% FDR), not {args.fdr:g}")
    if str(args.output_level) not in ("1", "2", "3"):
        raise JModError(f"--output_level must be 1, 2 or 3, not {args.output_level}")
    args.output_level = int(args.output_level)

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


def full_output():
    """Whether each run writes its full tables too (all_precursors_full.parquet,
    search_candidates.parquet): --output_level 2 or 3."""
    return int(args.output_level) >= 2


def debug():
    """Whether each run writes its debug files and diagnostic figures, into
    <run>/debug/: --output_level 3."""
    return int(args.output_level) >= 3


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
        