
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

# Update imports to relative imports
import src.config as config
from collections import deque
import numpy as np
import os
import time
import tqdm
import pandas as pd
import json
import gc
import glob
import subprocess
import sys
import sysconfig
import platform
import shutil

from src import _version
from src.utils.io import file_reader, bruker_d
from src.utils.set_seeds import set_seeds
from src.utils.numba_threads import prime_type_cache
from src.models.spec_lib import spec_lib
from src.spectral_fitting import fit_to_lib2, hits_to_arrow, protein_column
from src.rt_alignment import MZRTfit, MZRTfit_timeplex, aligned_library_im
from src.utils.misc_functions import datestamped
from src.utils import temp_dir
import polars as pl
import pyarrow.parquet as pq
from src.utils.io.read_output import apex_prior_scales, get_large_prec, get_parquet_schema
from src.utils.io.write_results import report_id_counts, write_results
from src import iso_functions as iso_f
from src.mass_tags import tag_library, available_tags, set_config_tag, resolve_decoy_channel
from src.utils.parse_peptides import tag_site_residues
from src.row_features import add_row_features
from src.fdr.fdr_protein import protein_fdr
from src.fdr.score_run import channel_fdr, score_ids
from src.ms1_quant import add_ms1_quality, quantify_ms1
from src.utils.gui_utils import load_settings, save_settings
from src.models.run_state import RunState
from src.default_dict import default_dict
from src.utils.errors import JModError, report_error, mark_run_failed
from src.multi_run import (combine_runs, first_pass_decoy_ids, latest_protein_groups, library_untag_prec,
                           mbr_decoys, mbr_library_rts, mbr_targets)

from src.utils.logger import logger, set_log_filepath


def main(GUI_config_json=None):
    """Run JMod on every mass spec file in the configuration, or with
    --make_library only build an earlier experiment's MBR library, with
    --combine_results only combine its runs again, or with --inspect_library
    only report a library's modifications."""
    try:
        # Before any worker thread calls numba (see numba_threads)
        prime_type_cache()
        if config.args.inspect_library:
            run_inspect_library(config.args.inspect_library)
        elif config.args.make_library:
            run_make_library(config.args.make_library)
        elif config.args.combine_results:
            run_combine_results(config.args.combine_results)
        else:
            run_experiment(GUI_config_json)
    except Exception as e:
        report_error(e, "JMod stopped")


def run_experiment(GUI_config_json=None):
    """Set up the experiment, build the library once, and run every mass spec file.

    With --mbr every file is searched twice: a first pass against the input
    library, written to first_pass/, then the final pass against a
    match-between-runs library built from the first pass's IDs.
    """
    config.setup(GUI_config_json)
    experiment_dir = _start_experiment_log()
    _write_experiment_config(experiment_dir)
    # Files written and read back mid-run go here, on local disk, not in the
    # output folder (see src/utils/temp_dir.py)
    temp_folder = temp_dir.start(config.args.temp_dir, experiment_dir)
    try:
        _run_experiment_files(experiment_dir, temp_folder)
    finally:
        temp_dir.remove(temp_folder)


def _run_experiment_files(experiment_dir, temp_folder):
    """run_experiment after the experiment folder and its temp folder exist."""
    run_files = config.args.mzml

    bruker_sdk_path = _prepare_readers(run_files)
    set_seeds(config.RANDOM_SEED)
    mass_tag, SILAC = resolve_tags()
    mod_edits = spec_lib.resolve_mod_edits(config.args.add_fixed_mod, config.args.strip_mod,
                                           config.args.add_variable_mod, config.args.max_variable_mods,
                                           config.args.define_mod)
    mbr = _use_mbr(run_files)
    # With MBR the first pass is not the final result, so it goes in first_pass/
    first_pass_dir = os.path.join(experiment_dir, "first_pass") if mbr else None

    #### Build the library once.
    spectrumLibrary, mass_tag = build_library(config.args.speclib, os.path.join(temp_folder, "library_mmap"),
                                              mass_tag, SILAC, mod_edits)
    # The global q-value counts targets and decoys like the per-run one, over
    # the whole library
    target_decoy_ratio = spectrumLibrary.target_decoy_ratio
    if mbr:
        logger.info("")
        logger.info("First pass", extra={"highlight": True})
    completed_run_folders = search_runs(run_files, spectrumLibrary, mass_tag, SILAC,
                                        bruker_sdk_path, first_pass_dir or experiment_dir, temp_folder)
    del spectrumLibrary
    gc.collect()
    combined_ids = _combine(completed_run_folders, first_pass_dir or experiment_dir, target_decoy_ratio)

    if mbr:
        if combined_ids is None:
            logger.warning("No run completed the first pass; skipping match between runs")
        else:
            _match_between_runs(combined_ids, completed_run_folders, run_files, experiment_dir, mass_tag,
                                SILAC, mod_edits,
                                bruker_sdk_path, temp_folder)

    logger.info("")
    logger.info(f"Output at {os.path.abspath(experiment_dir)}", extra={"highlight": True})


def search_runs(run_files, spectrumLibrary, mass_tag, SILAC, bruker_sdk_path, results_parent, temp_folder):
    """Search, score and quantify every data file against *spectrumLibrary*.

    A run that fails is reported and its folder marked, and the next one
    starts.  The results folders go in *results_parent* (the experiment
    folder, or first_pass/), their temp files in *temp_folder*.  Returns
    {run index: results folder} for the runs that completed.
    """
    failed_runs = []
    completed_run_folders = {}
    for run_idx, run_file in enumerate(run_files, start=1):
        logger.info("")
        logger.info(f"Run {run_idx} of {len(run_files)}", extra={"highlight": True})
        logger.info(run_file, extra={"highlight": True})
        runState = RunState()
        runState.file_name = run_file
        try:
            process_run(runState, spectrumLibrary, mass_tag, SILAC, bruker_sdk_path, results_parent,
                        temp_folder)
        except Exception as e:
            report_error(e, f"Run {run_idx} of {len(run_files)} failed ({run_file})")
            mark_run_failed(getattr(runState, "results_folder", None))
            failed_runs.append(run_file)
        else:
            logger.info(f"Run {run_idx} of {len(run_files)} finished")
            completed_run_folders[run_idx] = runState.results_folder
        # A failed run's spectra are only released once its traceback is gone
        gc.collect()

    logger.info("")
    logger.info(f"{len(run_files) - len(failed_runs)} of {len(run_files)} files completed successfully",
                extra={"highlight": True})
    if failed_runs:
        logger.error(f"{len(failed_runs)} run(s) failed, see above: {', '.join(failed_runs)}")
    return completed_run_folders


def _combine(completed_run_folders, parent_dir, target_decoy_ratio, mbr_pass=False):
    """combine_runs over the completed runs, in *parent_dir* (the experiment
    folder for the *mbr_pass*).  Returns the combined table, or None when no
    run completed."""
    if len(completed_run_folders) >= 1:
        return combine_runs(completed_run_folders, parent_dir, target_decoy_ratio, config.fdr_threshold,
                            **_protein_options(parent_dir, mbr_pass))
    return None


def _protein_options(experiment_dir, mbr_pass):
    """combine_runs' protein options: --protein_groups, and --protein_fdr, or
    for the match-between-runs pass --mbr_protein_fdr when set, with
    --mbr_reuse_protein_groups the first pass's groups (first_pass/ in
    *experiment_dir*).  Raises when they are to be reused but are not there."""
    method = (config.args.mbr_protein_fdr or config.args.protein_fdr) if mbr_pass else config.args.protein_fdr
    groups_from = None
    if mbr_pass and config.args.mbr_reuse_protein_groups:
        first_pass_dir = os.path.join(experiment_dir, "first_pass")
        groups_from = latest_protein_groups(first_pass_dir)
        if groups_from is None:
            raise JModError(f"--mbr_reuse_protein_groups: no protein_groups.parquet in {first_pass_dir}")
    return dict(protein_mode=config.args.protein_groups, protein_method=method, protein_groups_from=groups_from)


def _use_mbr(run_files):
    """Whether to match between runs: --mbr, with two or more data files."""
    if not config.args.mbr:
        return False
    if len(run_files) < 2:
        logger.warning("--mbr needs two or more data files; skipping match between runs")
        return False
    return True


def _match_between_runs(combined_ids, first_pass_runs, run_files, experiment_dir, mass_tag, SILAC, mod_edits,
                        bruker_sdk_path, temp_folder):
    """The final pass: search every file again, against a library of the first
    pass's IDs (*combined_ids*) with their RTs aligned across runs.

    The library and its plots go in mbr_library/; the runs' results take the
    normal names, as without MBR.
    """
    logger.info("")
    logger.info("Match between runs: building the library from the first pass's IDs",
                extra={"highlight": True})
    mbr_dir = datestamped(os.path.join(experiment_dir, "mbr_library"))
    os.makedirs(mbr_dir)
    spectrumLibrary, mass_tag = build_mbr_library(combined_ids, first_pass_runs, mbr_dir, SILAC, mod_edits,
                                                  os.path.join(temp_folder, "mbr_library_mmap"))
    target_decoy_ratio = spectrumLibrary.target_decoy_ratio

    # The library's RTs are now empirical: RT prediction has nothing to add
    config.args.use_emp_rt = True
    config.args.protein_fdr = config.args.mbr_protein_fdr or config.args.protein_fdr
    logger.info("")
    logger.info("Final pass, against the MBR library (use_emp_rt set)", extra={"highlight": True})
    completed_run_folders = search_runs(run_files, spectrumLibrary, mass_tag, SILAC, bruker_sdk_path,
                                        experiment_dir, temp_folder)
    del spectrumLibrary
    gc.collect()
    _combine(completed_run_folders, experiment_dir, target_decoy_ratio, mbr_pass=True)


def run_make_library(experiment_dir):
    """--make_library: build the match-between-runs library of an experiment
    that has already run, without searching anything.

    The settings are the experiment's (its JMod_config.json, or a run's
    outputs/config.json for experiments from before that was written), under
    any options typed on the command line, e.g. -l for a library that has
    moved.  The IDs are its combined_filtered_IDs.parquet (see _experiment_ids),
    which is made from the run folders first if the experiment has none.  The
    library goes in <experiment_dir>/mbr_library/, as with --mbr; one run gives
    a library of its own IDs at their RTs.
    """
    if not os.path.isdir(experiment_dir):
        raise JModError(f"Experiment folder not found: {experiment_dir}")
    run_folders = _completed_run_folders(experiment_dir)
    config.args.config_json = _experiment_settings_json(experiment_dir, run_folders)
    config.setup()
    # The library is only read after the runs are combined and aligned: check
    # it is there before any of that
    if not os.path.isfile(config.args.speclib):
        raise JModError(f"Spectral library not found: {config.args.speclib} (resolved to "
                        f"{os.path.abspath(config.args.speclib)}), from {config.args.config_json}. "
                        f"If it has moved, pass its current path with -l")

    mbr_dir = datestamped(os.path.join(experiment_dir, "mbr_library"))
    os.makedirs(mbr_dir)
    set_log_filepath(os.path.join(mbr_dir, "JMod_log.log"))
    logger.info(f"Match between runs for {os.path.abspath(experiment_dir)}")
    logger.info(f"Settings from {config.args.config_json}")
    for warning in config.config_warnings:
        logger.warning(warning)
    logger.info(f"Library: {config.args.speclib}")
    logger.info(f"{len(run_folders)} completed run(s)")

    mass_tag, SILAC = resolve_tags()
    mod_edits = spec_lib.resolve_mod_edits(config.args.add_fixed_mod, config.args.strip_mod,
                                           config.args.add_variable_mod, config.args.max_variable_mods,
                                           config.args.define_mod)
    combined_ids = _experiment_ids(experiment_dir, run_folders)
    write_mbr_library(combined_ids, run_folders, mbr_dir, mass_tag, SILAC, mod_edits)
    logger.info("")
    logger.info(f"Search with it: -l {os.path.abspath(os.path.join(mbr_dir, 'mbrlib.parquet'))} --use_emp_rt")


def run_inspect_library(lib_file):
    """--inspect_library: log *lib_file*'s modifications, what the
    --strip_mod / --add_fixed_mod / --add_variable_mod given would do to them,
    and what would stop JMod loading it with the --tag given.  Reads the
    library only; no folder or log file is made."""
    mass_tag, _ = resolve_tags()
    edits = spec_lib.parse_mod_edits(config.args.add_fixed_mod, config.args.strip_mod,
                                     config.args.add_variable_mod, config.args.max_variable_mods,
                                     config.args.define_mod)
    for line in spec_lib.format_library_report(spec_lib.inspect_library(lib_file, mass_tag, edits)):
        logger.info(line)


def run_combine_results(experiment_dir):
    """--combine_results: combine an experiment's finished runs again, without
    searching anything or reading the library: combined_filtered_IDs.parquet
    and experiment_results/ (combine_runs), each datestamped beside any
    earlier ones.

    The runs are found and the library's target/decoy ratio read as for
    --make_library.  The log is a JMod_log.log in *experiment_dir*,
    datestamped beside the experiment's own.
    """
    if not os.path.isdir(experiment_dir):
        raise JModError(f"Experiment folder not found: {experiment_dir}")
    run_folders = _completed_run_folders(experiment_dir)
    set_log_filepath(datestamped(os.path.join(experiment_dir, "JMod_log.log")))
    logger.info(f"Combining the results of {os.path.abspath(experiment_dir)}", extra={"highlight": True})
    logger.info(f"{len(run_folders)} completed run(s)")
    combine_runs(run_folders, experiment_dir, _library_target_decoy_ratio(run_folders), config.fdr_threshold,
                 **_protein_options(experiment_dir, _is_mbr_experiment(experiment_dir)))
    logger.info("")
    logger.info(f"Output at {os.path.abspath(experiment_dir)}", extra={"highlight": True})


def _completed_run_folders(experiment_dir):
    """The experiment's completed runs, {run index: results folder}.

    The folders directly in *experiment_dir* holding a run's results
    (outputs/all_IDs_filtered.parquet), leaving out failed runs, numbered in
    the order of the experiment's data files (JMod_config.json's mzml), and
    otherwise by folder name.
    """
    folders = [os.path.join(experiment_dir, name) for name in sorted(os.listdir(experiment_dir))
               if not name.startswith("run_failed_")
               and os.path.isfile(os.path.join(experiment_dir, name, "outputs", "all_IDs_filtered.parquet"))]
    if not folders:
        raise JModError(f"No completed runs in {experiment_dir}: no folder in it has "
                        f"outputs/all_IDs_filtered.parquet")

    data_files = []
    experiment_json = os.path.join(experiment_dir, "JMod_config.json")
    if os.path.isfile(experiment_json):
        with open(experiment_json) as f:
            data_files = json.load(f).get("mzml") or []
        if isinstance(data_files, str):
            data_files = [data_files]

    def position(folder):
        # A run's own config.json names its data file
        run_json = os.path.join(folder, "outputs", "config.json")
        data_file = None
        if os.path.isfile(run_json):
            with open(run_json) as f:
                data_file = json.load(f).get("mzml")
        return data_files.index(data_file) if data_file in data_files else len(data_files)

    return {run_idx: folder for run_idx, folder in enumerate(sorted(folders, key=position), start=1)}


def _experiment_settings_json(experiment_dir, run_folders):
    """The JSON holding the experiment's settings: its JMod_config.json, or, for
    experiments from before that was written, its first run's outputs/config.json
    (the same settings, naming that run's data file)."""
    experiment_json = os.path.join(experiment_dir, "JMod_config.json")
    if os.path.isfile(experiment_json):
        return experiment_json
    run_json = os.path.join(run_folders[min(run_folders)], "outputs", "config.json")
    if os.path.isfile(run_json):
        return run_json
    raise JModError(f"No settings found for {experiment_dir}: neither JMod_config.json nor "
                    f"{run_json} exists")


def _experiment_ids(experiment_dir, run_folders):
    """The experiment's combined IDs: its combined_filtered_IDs.parquet, or, when
    it has none, combine_runs over its runs, which writes it."""
    combined_path = os.path.join(experiment_dir, "combined_filtered_IDs.parquet")
    if os.path.isfile(combined_path):
        logger.info(f"IDs from {os.path.abspath(combined_path)}")
        return pl.read_parquet(combined_path)
    logger.info("No combined IDs yet: combining the runs first")
    return combine_runs(run_folders, experiment_dir, _library_target_decoy_ratio(run_folders),
                        config.fdr_threshold, **_protein_options(experiment_dir, _is_mbr_experiment(experiment_dir)))


def _is_mbr_experiment(experiment_dir):
    """Whether the experiment matched between runs: its runs are then the
    final pass's, beside first_pass/."""
    return os.path.isdir(os.path.join(experiment_dir, "first_pass"))


def _library_target_decoy_ratio(run_folders):
    """The library's target/decoy ratio, for the global q-value, from the runs'
    outputs/params.txt.

    Runs from before the multi-run changes recorded the whole library's under
    Config; later runs record their own under Run, counted over the entries
    that run can select, and their mean stands in for the library's.
    """
    library_ratio, run_ratios = None, []
    for folder in run_folders.values():
        params_path = os.path.join(folder, "outputs", "params.txt")
        if not os.path.isfile(params_path):
            continue
        section = None
        with open(params_path) as f:
            for line in f:
                line = line.strip()
                if line in ("Args", "Config", "Run"):
                    section = line
                elif line.startswith("target_decoy_ratio:"):
                    value = float(line.split(":", 1)[1])
                    if section == "Config" and library_ratio is None:
                        library_ratio = value
                    elif section == "Run":
                        run_ratios.append(value)
    if library_ratio is not None:
        logger.info(f"Library target/decoy ratio {library_ratio:.4f}, from the runs' params.txt")
        return library_ratio
    if run_ratios:
        ratio = float(np.mean(run_ratios))
        logger.warning(f"The runs' params.txt have no library target/decoy ratio; using the mean of "
                       f"the runs' own, {ratio:.4f}, for the global q-value")
        return ratio
    raise JModError("No target/decoy ratio in the runs' outputs/params.txt, which the global "
                    "q-value needs to combine the runs")


def _prepare_readers(run_files):
    """Load the vendor libraries the data files need, once for the experiment.

    Thermo's RawFileReader when any file is a .raw.  For any .d, the Bruker SDK
    path: a CLI arg wins and is persisted, otherwise the stored setting is used.
    It is only needed for a .d with no peaks.parquet yet, where it supplies the
    calibration for centroiding.  Returns the Bruker SDK path, or None.
    """
    # TODO: handle the Thermo and Bruker paths the same way.  Thermo's CLI-vs-
    # settings logic is inline here, saves a CLI path to settings.json before it
    # is validated, and a missing path only fails as Path(None) inside
    # load_rawfilereader; Bruker's goes through resolve_bruker_setting, which
    # validates before saving.  Add a resolve_rawfilereader_setting like it, with
    # the same "required" error.  The one real difference stays: Thermo's .NET
    # DLLs load into this process, while Bruker's library runs in a subprocess
    # per .d, so its path is returned and passed down to each run.
    if any(f.lower().endswith(".raw") for f in run_files):
        settings = load_settings()

        if config.args.rawfilereader_path is not None:
            reader_path = config.args.rawfilereader_path
            settings["rawfilereader_path"] = reader_path
            save_settings(settings)
        else:
            reader_path = settings["rawfilereader_path"]

        file_reader.load_rawfilereader(reader_path)

    if any(f.rstrip("/").lower().endswith(".d") for f in run_files):
        sdk_path = bruker_d.resolve_bruker_setting(config.args.bruker_sdk_path)
        # .d data is always read raw with Bruker's calibration, so the SDK is
        # required (on macOS its Windows library runs under Wine).
        if sdk_path is None:
            bruker_d._fail_bruker("Reading .d data needs the Bruker timsdata SDK")
        return sdk_path
    return None


def _is_empty_or_missing(folder):
    return not os.path.exists(folder) or (os.path.isdir(folder) and not os.listdir(folder))


def experiment_folder(wanted):
    """Where an experiment given the output folder *wanted* goes, and why if not there:
      - *wanted* missing or empty: *wanted* itself (a folder named for the experiment);
      - holding a previous JMod experiment (its log or config): a datestamped sibling,
        <wanted>_<datestamp>, so experiments never mix;
      - holding anything else (Downloads, the data's folder): <wanted>/JMod_Results,
        datestamped if that already holds something.
    Returns (folder, reason or None)."""
    if _is_empty_or_missing(wanted):
        return wanted, None
    previous = [os.path.join(glob.escape(wanted), name) for name in ("JMod_log*.log", "JMod_config*.json")]
    if any(glob.glob(pattern) for pattern in previous):
        return datestamped(wanted), f"{wanted} holds a previous experiment"
    inside = os.path.join(wanted, "JMod_Results")
    return (inside if _is_empty_or_missing(inside) else datestamped(inside)), f"{wanted} already holds other files"


def _start_experiment_log():
    """Create the experiment folder, open the log there, and record the configuration.

    Everything the experiment makes goes in one folder: the log, the
    configuration, the runs' results folders, experiment_results/ and, as
    needed, first_pass/, mbr_library/ and a memory-mapped library.  Where, from
    the output folder (-o, or the GUI's), or the first data file's folder when
    there is none: see experiment_folder.  Returns it.
    """
    if config.args.output_folder is not None:
        wanted = config.args.output_folder
    else:
        wanted = os.path.dirname(config.args.mzml[0].replace("\\","/")) or "."
    experiment_dir, why = experiment_folder(os.path.abspath(wanted))
    os.makedirs(experiment_dir, exist_ok=True)

    logfile_path = datestamped(os.path.join(experiment_dir, "JMod_log.log"))
    set_log_filepath(logfile_path)
    _log_jmod_version(experiment_dir)
    _log_python()
    if why:
        logger.info(f"{why}: this experiment writing to {experiment_dir}")

    if config.ran_from_GUI:
        logger.info(f"Loaded configuration from GUI")
    elif config.args.config_json:
        logger.info(f"Loaded configuration from {config.args.config_json}")
        overrides = {k: v for k, v in config.cli_args.items() if k != "config_json"}
        if overrides:
            logger.info(f"Command-line options overriding the config JSON: {overrides}")
    for warning in config.config_warnings:
        logger.warning(warning)

    # Log the configuration that will be used
    logger.info("Using configuration:")
    logger.debug(config.args)
    logger.info("")
    if config.args.mzml_folder:
        logger.info(f"Data files found in {config.args.mzml_folder}")
    logger.info(f"{len(config.args.mzml)} file(s) to run")
    logger.info(f"Log writing to {os.path.abspath(logfile_path)}")
    return experiment_dir


# JMod's own checkout, where git is asked which JMod this is
_JMOD_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Written by the GUI as it is used, not code: not an uncommitted change
_NOT_CODE = ":(exclude)data/settings.json"


def _git(*args):
    """git *args*'s output in JMod's checkout, or None without git or a checkout."""
    try:
        done = subprocess.run(["git", *args], cwd=_JMOD_DIR, capture_output=True,
                              encoding="utf-8", errors="replace", timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def _log_python():
    """Log the Python version, and warn when the GIL is on: threads then run one
    at a time.  On a free-threaded build an imported extension that does not
    declare free-threading support turns the GIL back on for the whole process."""
    logger.info(f"Python {platform.python_version()}")
    if not sys._is_gil_enabled():
        return
    if sysconfig.get_config_var("Py_GIL_DISABLED"):
        logger.warning("GIL re-enabled by an imported extension: threads will not run in parallel (set PYTHON_GIL=0 to override)")
    else:
        logger.warning("Not a free-threaded Python build: threads will not run in parallel")


def _log_jmod_version(experiment_dir):
    """Log which JMod this is: git describe's version first, then, off main, the
    branch and the commit.  With uncommitted changes, the version ends -dirty,
    the changed files are listed, and the diff from the commit is saved as
    JMod_uncommitted.diff in *experiment_dir* (git apply it to the commit for
    this code).  Untracked files are listed but not in the diff.

    Without a git checkout of JMod itself (a zip download, perhaps unzipped
    inside some other repository), the version and commit a GitHub download was
    made from (src/_version.py; a download doesn't record its branch), or else
    unknown."""
    top_level = _git("rev-parse", "--show-toplevel")
    same_dir = lambda path: os.path.normcase(os.path.abspath(path))
    if top_level is None or same_dir(top_level.strip()) != same_dir(_JMOD_DIR):
        if _version.COMMIT.startswith("$Format"):
            logger.info("JMod version unknown (not a git checkout or a GitHub download)")
        else:
            described = "" if _version.DESCRIBE.startswith("$Format") else _version.DESCRIBE.strip()
            logger.info(f"JMod {described or _version.COMMIT[:7]}")
            logger.info(f"Downloaded copy of commit {_version.COMMIT}: local changes cannot be checked")
        return
    commit = _git("rev-parse", "HEAD") or "unknown"
    changed = _git("status", "--porcelain", "--", ".", _NOT_CODE) or ""
    version = (_git("describe", "--tags", "--always") or "").strip() + ("-dirty" if changed.strip() else "")
    branch = (_git("rev-parse", "--abbrev-ref", "HEAD") or "unknown").strip()
    logger.info(f"JMod {version}")
    if branch != "main":
        logger.info(f"Branch {branch}, commit {commit.strip()}")
    if not changed.strip():
        return
    logger.info(f"Uncommitted changes: {', '.join(line[3:] for line in changed.splitlines())}")
    diff_path = datestamped(os.path.join(experiment_dir, "JMod_uncommitted.diff"))
    with open(diff_path, "w", encoding="utf-8", newline="") as f:
        f.write(_git("diff", "HEAD", "--binary", "--", ".", _NOT_CODE) or "")
    logger.info(f"Their diff from commit {commit.strip()[:7]} written to {os.path.abspath(diff_path)}")


def _write_experiment_config(experiment_dir):
    """Record the experiment's configuration, with every data file, next to its log.
    Datestamped if the name is taken, so an earlier experiment's record is kept.

    --mzml_folder is left out: its files are already in mzml, and keeping it
    would make a rerun from this record pick up files added to it since.
    """
    json_path = datestamped(os.path.join(experiment_dir, "JMod_config.json"))
    with open(json_path, "w") as f:
        json.dump(_config_record(), f, indent=4)
    logger.info(f"Configuration written to {os.path.abspath(json_path)}")


# The options naming files or folders, made absolute in the configs JMod writes
_PATH_OPTIONS = ("mzml", "speclib", "output_folder", "temp_dir", "rawfilereader_path", "bruker_sdk_path",
                 "config_json")


def _config_record(**changes):
    """config.args with *changes* and no --mzml_folder, for a config JSON: its
    paths absolute (against the working directory, as the run used them) and
    with forward slashes, so the JSON reruns from anywhere."""
    record = dict(vars(config.args), mzml_folder=None, **changes)
    absolute = lambda path: os.path.abspath(path).replace("\\", "/")
    for key in _PATH_OPTIONS:
        if isinstance(record.get(key), list):
            record[key] = [absolute(p) for p in record[key]]
        elif record.get(key):
            record[key] = absolute(record[key])
    return record


def process_run(runState, spectrumLibrary, mass_tag, SILAC, bruker_sdk_path, results_parent,
                temp_folder):
    """Search, score and quantify one data file against the shared library.

    Everything made here belongs to this run and is released when it returns:
    the spectra, the run's calibration (RunState, rt_mz, the window mask) and,
    on timeplex, the per-channel copy of the library.  The shared library is
    only read.  *runState* arrives holding the run's file_name; the results
    folder and the fitted values are added to it here.  The results folder
    goes in *results_parent* (see _create_results_folder).  The run's temp
    files go in a folder of its own in *temp_folder*, deleted when the run
    ends, finished or failed.
    """
    # Every run starts from the same seed, so its results do not depend on its
    # position in the list
    set_seeds(config.RANDOM_SEED)
    mzml_file = runState.file_name.replace("\\","/")
    if not os.path.exists(mzml_file):
        raise JModError(f"Data file not found: {runState.file_name}")

    runState.results_folder = _create_results_folder(mzml_file, results_parent)
    _write_run_config(runState)
    logger.info(f"Results will be saved to {os.path.abspath(runState.results_folder)}")
    run_temp_folder = temp_dir.run_folder(temp_folder, runState.results_folder)
    try:
        _search_run(runState, mzml_file, spectrumLibrary, mass_tag, SILAC, bruker_sdk_path,
                    run_temp_folder)
    finally:
        temp_dir.remove(run_temp_folder)


def _search_run(runState, mzml_file, spectrumLibrary, mass_tag, SILAC, bruker_sdk_path,
                run_temp_folder):
    """process_run once the results folder and the run's temp folder exist."""
    DIAspectra = _load_spectra(mzml_file, bruker_sdk_path)

    funcs, target_iRT, rt_models_data, im_cal, elution_fwhm, vote_sigma = first_search(
        DIAspectra, spectrumLibrary, mass_tag, SILAC, runState.results_folder, runState)

    # On timeplex this is a per-channel copy of the library; otherwise it is the
    # shared library itself - unchanged (calibration is in rt_mz, there is also in_window mask).
    # The shared library stays untouched for the next run.
    searchLibrary, rt_mz, in_window = calibrate_library(
        spectrumLibrary, funcs, target_iRT, rt_models_data, im_cal,
        DIAspectra.ms2scans, runState)
    del funcs, target_iRT, rt_models_data, im_cal

    decoylib_search_path = main_search(DIAspectra, searchLibrary, rt_mz, in_window,
                                       runState.results_folder, run_temp_folder, runState)
    del rt_mz, in_window
    gc.collect()

    score_and_report(decoylib_search_path, DIAspectra, searchLibrary,
                     mass_tag, SILAC, elution_fwhm, vote_sigma, runState)
    del searchLibrary, DIAspectra
    gc.collect()


def _load_features(mzml_file):
    """Dinosaur/biosaur2 MS1 features for the timeplex first search.

    Reads <file>.features.tsv next to the data file, running biosaur2 to make it
    when it is missing.  Returns None when --use_features is off.
    """
    if not config.args.use_features:
        logger.info("Not using features")
        return None
    spec_file_name = mzml_file.split("/")[-1].rsplit(".",1)[0]
    feature_path = os.path.dirname(mzml_file)+"/"+spec_file_name+".features.tsv" #TODO this breaks if you run from cd
    if not os.path.exists(feature_path):
        logger.info("Dinosaur feature file not found, running biosaur2")
        subprocess.run(["biosaur2", mzml_file], check=True)
    logger.info("Loading Dinosaur features")
    return pd.read_csv(feature_path,delimiter="\t")


def _create_results_folder(mzml_file, results_parent):
    """Create the run's results folder and its subfolders; return its path.

    <data file>_results, in *results_parent* (the experiment folder, or an
    MBR experiment's first_pass/), with a datestamp added if the name is taken.
    """
    spec_file_name = mzml_file.split("/")[-1].rsplit(".",1)[0]
    os.makedirs(results_parent, exist_ok=True)
    results_folder_path = datestamped(os.path.join(results_parent, spec_file_name + "_results"))


    if not os.path.exists(results_folder_path):
        try:
            os.mkdir(results_folder_path)
            os.mkdir(os.path.join(results_folder_path, "first_search"))
            os.mkdir(os.path.join(results_folder_path, "first_search/fine_tuning"))
            os.mkdir(os.path.join(results_folder_path, "scoring"))
            os.mkdir(os.path.join(results_folder_path, "outputs"))
        except FileNotFoundError as e:
            if not os.path.exists(os.path.dirname(results_folder_path)):
                raise JModError(f"Error Creating Results Folder. Parent path does not exist.\nPath: {os.path.dirname(results_folder_path)}") from e
            if "[WinError 3]" in str(e) or "[WinError 206]" in str(e):
                raise JModError("Path Length Error. To enable long paths, use win+R and type regedit. Navigate to HKEY_LOCAL_MACHINE\ SYSTEM\CurrentControlSet\Control\FileSystem. Set LongPathsEnabled to 1 and restart computer.") from e
            raise JModError(f"Error Creating Results Folder. Please check the path is valid.\nPath: {results_folder_path}\nError: \n{str(e)}") from e
        except Exception as e:
            raise JModError(f"Error Creating Results Folder. Please check the path is valid.\nPath: {results_folder_path}\nError: \n{str(e)}") from e


    if len(results_folder_path) >= 225:  ##if results path is long, check to make sure putting things in it wont break (i.e. windows with long paths enabled or different OS)
        try:
            test_path = os.path.join(results_folder_path, "a" * 250 + ".txt")
            with open(test_path, "w") as f:
                f.write("test")
            os.remove(test_path)
        except FileNotFoundError as e:
            if "[WinError 3]" in str(e) or "[WinError 206]" in str(e):
                raise JModError("Path Length Error. To enable long paths, use win+R and type regedit. Navigate to HKEY_LOCAL_MACHINE\ SYSTEM\CurrentControlSet\Control\FileSystem. Set LongPathsEnabled to 1 and restart computer.") from e
            raise JModError(f"Error Creating Results Folder. Please check the path is valid.\nPath: {results_folder_path}\nError:\n{str(e)}") from e
        except Exception as e:
            raise JModError(f"Error Creating Results Folder. Please check the path is valid.\nPath: {results_folder_path}\nError:\n{str(e)}") from e
    return results_folder_path


def _write_run_config(runState):
    # This run's record of the configuration, naming only its own data file
    # (and no --mzml_folder, whose files mzml already lists)
    json_path = os.path.join(runState.results_folder, "outputs/config.json")
    with open(json_path, "w") as f:
        json.dump(_config_record(mzml=runState.file_name), f, indent=4)


def _load_spectra(mzml_file, bruker_sdk_path):
    """Load the run's spectra; with --test_mode, keep only the test RT/m/z range."""
    DIAspectra=file_reader.loadSpectra(mzml_file, bruker_sdk_path=bruker_sdk_path)

    if config.args.test_mode:
        logger.info(f"Running in test mode with RT range: {config.args.test_rt_min}-{config.args.test_rt_max}, m/z range: {config.args.test_mz_min}-{config.args.test_mz_max}")

        # Filter MS2 scans based on retention time and precursor m/z
        filtered_ms2_scans = []
        for scan in DIAspectra.ms2scans:
            if (config.args.test_rt_min <= scan.RT <= config.args.test_rt_max and
                config.args.test_mz_min <= scan.prec_mz <= config.args.test_mz_max):
                filtered_ms2_scans.append(scan)

        logger.info(f"Selected {len(filtered_ms2_scans)} out of {len(DIAspectra.ms2scans)} MS2 scans for test mode")
        DIAspectra.ms2scans = filtered_ms2_scans
        del filtered_ms2_scans
    return DIAspectra


def resolve_tags():
    """Look up the mass tag and SILAC label named in the configuration.

    Returns (mass_tag, SILAC); each is None when not in use.  Also sets
    config.tag / config.SILAC, which other modules read.  Raises when a name is
    given that is not an available tag.
    """
    ## TODO Running SILAC + a Tag without an untagged library is probably not currently functional
    if config.args.SILAC:
        # Find the tag object based on the tag name
        if config.args.SILAC in available_tags:
            config.SILAC = available_tags[config.args.SILAC]
            logger.info(f"Using SILAC: {config.SILAC.name} - {config.SILAC.n_channels} channels")
            SILAC = config.SILAC
        else:
            if config.args.SILAC != "None":
                raise JModError(f"SILAC '{config.args.SILAC}' not found in available tags: "
                                f"{list(available_tags.keys())}")
            SILAC = None
            config.SILAC = None
    else:
        SILAC = None
        config.SILAC = None

    mass_tag = config.tag = set_config_tag(available_tags, config.args.tag, config.args.channels)
    if mass_tag:
        logger.info(f"Using tag: {mass_tag.name} - channels {', '.join(mass_tag.channel_names)}")

    return mass_tag, SILAC


def build_library(lib_file, memmap_dir, mass_tag, SILAC, mod_edits):
    """Load the spectral library and build the target + decoy search library:
    load_library, then prepare_library.

    Returns (the frozen library, the mass tag).  The tag comes back because the
    decoy channel is resolved here: it is a channel JMod invents, so it is added
    once load_library has matched a pre-tagged library's own channel against the
    tag, and before prepare_library tags every entry with it.
    """
    targets, library_tag_bool, source_channel = load_library(lib_file, mass_tag, mod_edits)
    mass_tag = config.tag = resolve_decoy_channel(mass_tag, config.args.decoy_channel)
    return prepare_library(targets, memmap_dir, mass_tag, SILAC, library_tag_bool, source_channel), mass_tag


def build_mbr_library(combined_ids, first_pass_runs, mbr_dir, SILAC, mod_edits, memmap_dir):
    """The match-between-runs search library, from the first pass's IDs.

    The input library's entries for the precursors the first pass identified,
    with their RTs aligned across runs (multi_run.mbr_library_rts), go through
    the same decoys, tagging and isotopes as the first pass's library.  The
    entries are also written to <mbr_dir>/mbrlib.parquet, next to the
    alignment plots.

    Returns (the frozen library, the mass tag), as build_library does.  The
    library is read again here, so the tag is taken fresh from the settings:
    the first pass's tag carries the decoy channel JMod invented, which no
    library can be tagged with, and whose name may be a real channel's.  The
    decoy channel is then made again, on the fresh tag, before the entries are
    tagged.
    """
    mass_tag = set_config_tag(available_tags, config.args.tag, config.args.channels)
    mbr_lib_path = write_mbr_library(combined_ids, first_pass_runs, mbr_dir, mass_tag, SILAC, mod_edits)
    # The second pass searches the library as written, its first-pass decoys
    # kept; its modifications are already the edited ones
    targets, library_tag_bool, source_channel = load_library(mbr_lib_path, mass_tag, None, keep_decoys=True)
    mass_tag = config.tag = resolve_decoy_channel(mass_tag, config.args.decoy_channel)
    return prepare_library(targets, memmap_dir, mass_tag, SILAC, library_tag_bool, source_channel), mass_tag


def write_mbr_library(combined_ids, first_pass_runs, mbr_dir, mass_tag, SILAC, mod_edits):
    """Write the match-between-runs library to <mbr_dir>/mbrlib.parquet,
    next to the alignment plots, and return its path: the input library's
    entries for the precursors in *combined_ids*, and the decoys the first
    pass's runs (*first_pass_runs*, {run index: results folder}) identified
    as well (marked in its Decoy column), each with its RT aligned across
    runs (mbr_library_rts).  Searched, it gets decoys only for the targets
    whose decoy is not among them (prepare_library).
    """
    library_rts = mbr_library_rts(combined_ids, config.fdr_threshold, mbr_dir,
                                  decoy_ids=first_pass_decoy_ids(first_pass_runs, config.fdr_threshold))
    targets, library_tag_bool, source_channel = load_library(config.args.speclib, mass_tag, mod_edits)
    untag_prec = library_untag_prec(targets, mass_tag, SILAC)
    library = mbr_targets(targets, library_rts.filter(~pl.col("is_decoy")), mass_tag, SILAC, untag_prec)
    made = mbr_decoys(targets, library_rts.filter(pl.col("is_decoy")), mass_tag, SILAC, config.args.decoy,
                      *_decoy_tag_args(mass_tag, library_tag_bool), untag_prec=untag_prec)
    del targets
    if made is not None:
        library = library.with_decoys(made, np.full(len(made), -1, dtype=np.int64))
        logger.info(f"MBR library: {len(made):,} first-pass decoys")
    mbr_lib_path = os.path.join(mbr_dir, "mbrlib.parquet")
    library.to_diann_df().write_parquet(mbr_lib_path)
    logger.info(f"MBR library written to {os.path.abspath(mbr_lib_path)}")
    return mbr_lib_path


def load_library(lib_file, mass_tag, mod_edits, keep_decoys=False):
    """Load the spectral library's targets as the file has them: no decoys
    (unless *keep_decoys*: the match-between-runs library's), no
    tagging.  Entries that differ only in I and L are merged into one, with the
    proteins of all of them (SpectrumLibraryStore.merge_il_twins).

    A pre-tagged library's tag is relabelled to the closest channel of
    *mass_tag*.  Returns (targets, library_tag_bool, source_channel): whether
    the file is tagged, and the channel its entries now carry (None unless it
    is tagged and a mass tag is in use).  *mod_edits* (resolve_mod_edits) are
    applied first.  A library with a modification JMod has no mass for, and no
    mass tag in use, raises.
    """
    spectrumLibrary, library_tag_bool, source_channel_mass, library_tag_name = \
        spec_lib.loadSpecLib(lib_file, mod_edits, keep_decoys)
    # Only a mass tag explains a modification JMod has no mass for.  Without
    # one, decoys would give it no mass and the first search fails on it
    if library_tag_bool and not mass_tag:
        raise JModError(f"The spectral library contains a modification JMod has no mass for "
                        f"({library_tag_name}). If it is the library's mass tag, choose that tag (--tag). "
                        f"Otherwise give its mass with --define_mod {library_tag_name},MASS, "
                        f"or remove it with --strip_mod {library_tag_name},MASS")

    spectrumLibrary, n_merged, n_sets = spectrumLibrary.merge_il_twins()
    if n_merged:
        logger.info(f"Merged {n_merged:,} library precursors that differ only in I/L into {n_sets:,}")

    if config.args.test_mode:
        # Pre-filter the library to speed up processing
        # Note: This is a rough filter that will be refined after RT alignment
        filtered_library = {}
        # TODO: rt_tolerance is unused (only read in the commented-out filter below)
        rt_tolerance = config.rt_tol * 2  # Use a wider tolerance initially
        mz_tolerance = (config.args.ppm * 1e-6) * 2
        
        for key, entry in spectrumLibrary.items():
            #if (config.args.test_rt_min - rt_tolerance <= entry["iRT"] <= config.args.test_rt_max + rt_tolerance and
            #    config.args.test_mz_min - mz_tolerance*entry["prec_mz"] <= entry["prec_mz"] <= config.args.test_mz_max + mz_tolerance*entry["prec_mz"]):
            if (config.args.test_mz_min - mz_tolerance*entry["prec_mz"] <= entry["prec_mz"] <= config.args.test_mz_max + mz_tolerance*entry["prec_mz"]):
                filtered_library[key] = entry
        
        logger.info(f"Pre-filtered library to {len(filtered_library)} out of {len(spectrumLibrary)} entries for test mode")
        spectrumLibrary = filtered_library

    # A pre-tagged library: its tag becomes the closest channel of mass_tag
    if mass_tag and library_tag_bool:
        source_channel, mass_diff, warning = spec_lib.match_tag_channel(
            mass_tag, library_tag_name, source_channel_mass)
        logger.info(f"Tag found in library: {source_channel}. (mass difference: {mass_diff:.6f} Da)")
        if warning:
            logger.warning(warning)
        spectrumLibrary.relabel_tag(library_tag_name, source_channel)
        spec_lib.check_nterm_tags(spectrumLibrary.mod_seq, mass_tag)
    else:
        source_channel = None
    return spectrumLibrary, library_tag_bool, source_channel


def check_library_proteins(spectrumLibrary):
    """Protein inference needs each entry's proteins: the library's
    Protein.Ids, or else its protein groups, with a warning
    (spectral_fitting.protein_column).  With --protein_groups library, its
    protein groups.  Raises when it has none, or on an unknown --protein_groups,
    --protein_fdr or --mbr_protein_fdr."""
    # TODO: remove once config validates every option against default_dict's
    # 'values' (the TODO in config.py), which covers these
    for option in ("protein_groups", "protein_fdr", "mbr_protein_fdr"):
        value, allowed = getattr(config.args, option), default_dict[option]["values"]
        if value is not None and value not in allowed:
            raise JModError(f"--{option} {value}: must be one of {', '.join(allowed)}")
    proteins = protein_column(spectrumLibrary)
    if config.args.protein_groups == "library":
        # TODO: log what the library's protein groups actually are, so the run
        # documents it: warn when they are the same strings as its Protein.Ids
        # (no grouping applied when the library was made, so "library" is raw
        # accession strings), and when the loader filled them from ProteinId
        # (library_store._LIBRARY_COLUMN_ALIASES) because the library has no
        # ProteinGroup/Protein.Group column
        if proteins is None:
            raise JModError("The library has no protein groups: --protein_groups library takes them from the library")
        logger.info("Protein groups from the library")
        return
    if proteins is None:
        raise JModError("The library has no Protein.Ids or protein groups: protein inference needs one")
    if proteins is spectrumLibrary.protein_group and config.protein_column != "protein_group":
        logger.warning("No Protein.Ids in the library: using its protein groups, which look already inferred")


def _decoy_tag_args(mass_tag, library_tag_bool):
    """create_decoy_lib's tag and tag_sites: a tagged library's tag, or for an
    untagged one, tagged after its decoys, the residues the tag will label,
    which rev_tag keeps in place as it keeps a tagged library's tags."""
    if library_tag_bool:
        return mass_tag, ""
    return None, tag_site_residues(mass_tag)


def prepare_library(spectrumLibrary, memmap_dir, mass_tag, SILAC, library_tag_bool, source_channel):
    """Build the frozen target + decoy search library from load_library's targets.

    Adds decoys, tags every entry with *mass_tag* and *SILAC* (from
    resolve_tags), expands isotopes (--iso) or finalizes the spectra, sets
    top_n, and freezes the result.  Nothing here depends on a run, and nothing
    after it writes to the library: per-run changes live in
    calibrate_library's return values.  Large non-iso libraries are
    memory-mapped in *memmap_dir*, in the local temp folder.
    """
    check_library_proteins(spectrumLibrary)

    ######################################################
    #### Generate decoys (before tagging/isotopes so they apply to both)
    logger.info("Creating Decoy Library")
    lib_gen_tag, tag_sites = _decoy_tag_args(mass_tag, library_tag_bool)
    spectrumLibrary = spec_lib.create_decoy_lib(spectrumLibrary, rules=config.args.decoy, tag=lib_gen_tag,
                                                tag_sites=tag_sites)
    logger.info(f"Combined library: {spectrumLibrary.n_targets} targets, "
                f"{spectrumLibrary.n_decoys} decoys")

    ######################################################
    #### Tagging #####

    if mass_tag:
        spectrumLibrary = tag_library(spectrumLibrary, mass_tag, source_channel=source_channel)
    if SILAC:
        spectrumLibrary = tag_library(spectrumLibrary, SILAC)
    if mass_tag or SILAC:
        logger.info(f"Tagged library: {spectrumLibrary.n_targets} targets, "
                    f"{spectrumLibrary.n_decoys} decoys")

    ######################################################
    #### Isotopes (after tagging: the tag changes each fragment's composition)
    # TODO: make the library's in-memory layout the same with and without --iso.
    # Only the non-iso branch memory-maps the large arrays (finalize_spectra,
    # above 100M fragments); iso_library_multi rebuilds them in RAM, so the same
    # library behaves differently depending on --iso, which makes problems hard
    # to reproduce.  Either memory-map after iso_library_multi too, or not at all.
    if config.args.iso:
        # iso_library_multi rebuilds spectra from frags and discards the
        # sort permutation -- it is the finalizer on iso runs.  The frags stay
        # monoisotopic, and first_search reads them back through
        # monoisotopic_targets()
        spectrumLibrary = iso_f.iso_library_multi(spectrumLibrary,
                                                  tag=mass_tag,
                                                  n_iso=config.args.num_iso,
                                                  n_workers=config.args.iso_workers)
    else:
        # Large libraries: back the six big fragment/spectrum arrays with
        # read-only memory maps so cold pages evict to SSD instead of
        # churning the memory compressor
        spectrumLibrary.finalize_spectra(memmap_dir=memmap_dir)

    spectrumLibrary.bulk_set_top_n(config.top_n)
    spectrumLibrary.freeze()
    logger.info("Finished Library Setup")

    return spectrumLibrary


def first_search(DIAspectra, spectrumLibrary, mass_tag, SILAC, results_folder_path, runState):
    """Fit this run's calibration.

    Searches the monoisotopic target spectra to fit the RT, precursor m/z and
    IM alignments and each target's aligned iRT, then re-bands the MS2 spectra
    on the fitted IM precision.  Reads the library but does not change it;
    calibrate_library applies the result.  Sets the fitted tolerances on *runState*
    (opt_rt_tol, opt_ms1_tol, opt_im_precision, opt_im_accuracy).

    Returns (funcs, target_iRT, rt_models_data, im_cal, elution_fwhm, vote_sigma).
    ``funcs`` starts with the RT spline (one per time channel on timeplex) and
    the m/z function; ``target_iRT`` holds the aligned iRT of every target,
    indexed like the library; ``rt_models_data`` is None unless decoy RTs are
    to be predicted; ``im_cal`` is the run's IMCalibration, or None when the
    data has no ion mobility.
    """
    ######################################################
    #### RT/MZ Alignment (initial search uses monoisotopic target entries only) #####

    target_view = spectrumLibrary.monoisotopic_targets()

    if config.args.timeplex:
        # Only the timeplex first search uses MS1 features: it starts from them
        dino_features = _load_features(runState.file_name.replace("\\","/"))
        funcs, updated_targets, elution_fwhm = MZRTfit_timeplex(DIAspectra, target_view, dino_features, (config.args.ppm * 1e-6), results_folder=results_folder_path,
                                        ms2=config.args.ms2_align, runState=runState)
        del dino_features
        # Timeplex path doesn't compute elution SD yet — use the historical default.
        vote_sigma = 1.0
        rt_models_data = None
        im_cal = None

    else:
        # MZRTfit takes MS1 features but no longer uses them
        funcs, updated_targets, rt_models_data, elution_fwhm, vote_sigma, im_cal = MZRTfit(
            DIAspectra, target_view, None, (config.args.ppm * 1e-6),
            results_folder=results_folder_path,
            ms2=config.args.ms2_align, mass_tag=mass_tag, SILAC=SILAC,
            return_rt_models=config.args.predict_decoys, runState=runState,
        )

    del target_view

    # The aligned iRT of every target; the first search ran on the targets in
    # library order, so its iRT column lines up with the library's targets
    target_iRT = updated_targets.iRT
    del updated_targets

    ## Re-band MS2 on the fitted IM precision.  The bands built at load time use
    ## a hardcoded width, chosen before anything about this run's mobility
    ## resolution was known; the preliminary search has now fitted the precision,
    ## so redraw them to match.  Width is 4 x precision -- the band spans
    ## +/-2*precision, deliberately wider than the match gate so a precursor's
    ## mobility profile stays inside one spectrum rather than being split across
    ## bands; the tight gating happens later, within the band.  No-op on non-IM
    ## data (reband_ms2 self-guards on the retained un-banded peaks, which only
    ## the .d path stores).
    ## Nothing may hold a reference to the old band list across this call:
    ## reband_ms2 clears DIAspectra.ms2scans, and an alias would keep every old
    ## band spectrum alive while the new, larger set is allocated -- on a large .d
    ## that is an extra ~18 GB held for no reason.
    if DIAspectra.has_ion_mobility:
        bruker_d.reband_ms2(DIAspectra, 4.0 * runState.opt_im_precision)

    return funcs, target_iRT, rt_models_data, im_cal, elution_fwhm, vote_sigma


def decoy_iRT(library_iRT, target_iRT, parent_idx, n_targets):
    """Per-run iRT of every entry: the targets' aligned *target_iRT*, and each
    decoy with a target its target's, moved by the decoy's own library RT
    less its target's.  A decoy made here has its target's library RT, so it
    takes its target's aligned RT exactly; a match-between-runs library's
    first-pass decoy keeps the RT it was identified at, moved as its target
    is.  Decoys with no target keep their library RT."""
    iRT = np.array(library_iRT, dtype=np.float64, copy=True)
    iRT[:n_targets] = target_iRT
    decoys = np.arange(n_targets, len(iRT))
    parents = np.asarray(parent_idx)[n_targets:]
    linked = parents >= 0
    d, p = decoys[linked], parents[linked]
    iRT[d] = iRT[p] + (np.asarray(library_iRT, dtype=np.float64)[d] - np.asarray(library_iRT, dtype=np.float64)[p])
    return iRT


def calibrate_library(spectrumLibrary, funcs, target_iRT, rt_models_data, im_cal, ms2scans, runState):
    """Map the frozen library into this run's coordinates.

    Every per-run change to what the search sees of the library happens here,
    and none of it is written back into the library:

    - iRT: the aligned iRT of each target, copied to its decoys, or predicted
      for them with --predict_decoys.  Only used to build rt_mz.
    - rt_mz: each entry's RT, precursor m/z and 1/K0 (predicted via *im_cal*)
      in this run's observed coordinates.
    - in_window: the entries some isolation window of this run can select;
      main_search leaves the rest out of the fragment index.
    - runState.target_decoy_ratio: targets over decoys among those entries.

    Timeplex searches the library once per time channel, so on that path the
    returned library is a new per-channel store, not the one passed in.

    Returns (spectrumLibrary, rt_mz, in_window).
    """
    n_entries = len(spectrumLibrary)
    n_targets = spectrumLibrary.n_targets

    iRT = decoy_iRT(spectrumLibrary.iRT, target_iRT, spectrumLibrary.parent_idx, n_targets)

    if config.args.timeplex:
        rt_spls,mz_func = funcs[:2]

        plex_lib = {}
        rt_mz = []
        for idx in range(len(rt_spls)):
            for key in spectrumLibrary:
                plex_lib[key+(idx,)] = spectrumLibrary[key]
            rt_mz.append(np.column_stack([rt_spls[idx](iRT), mz_func(spectrumLibrary.prec_mz, iRT)]))
        rt_mz = np.concatenate(rt_mz)
        # Column 2 as in the standard path.  This path replicates the library once
        # per plex, so the aligned IM has to be tiled to match row-for-row.
        _plex_im = aligned_library_im(spectrumLibrary, im_cal)
        rt_mz = np.column_stack([rt_mz, np.tile(_plex_im, len(rt_spls))])

        from src.models.spec_lib.library_store import SpectrumLibraryStore
        search_library = SpectrumLibraryStore.from_dict(plex_lib)
        del plex_lib

    else:
        # Predict independent RTs for decoy sequences.  These must be the
        # modified sequences: targets above are scored on mod_seq, and scoring
        # decoys on the stripped sequence instead would shift them as a group
        # and bias the FDR estimate.
        if config.args.predict_decoys and rt_models_data is not None:
            decoy_seqs = [spectrumLibrary.mod_seq[i] for i in range(n_targets, n_entries)]
            logger.info(f"Predicting RTs for {len(decoy_seqs)} decoy sequences")
            predicted_rts = rt_models_data.predict_seqs(decoy_seqs)
            if predicted_rts is not None:
                iRT[n_targets:n_targets + len(predicted_rts)] = predicted_rts
            del rt_models_data
        elif config.args.predict_decoys:
            logger.warning("Decoy RT prediction requested but no RT models available (using empirical RT?)")

        rt_spl,mz_func = funcs[:2]
        # Build rt_mz for ALL entries (target + decoy).  The RT and m/z
        # alignments are interpolators, applied to every entry at once
        rt_mz = np.column_stack([rt_spl(iRT), mz_func(spectrumLibrary.prec_mz, iRT)])
        # Column 2: each entry's predicted 1/K0 (see aligned_library_im; decoys
        # take their parent's).  All-NaN only on data without ion mobility.
        rt_mz = np.column_stack([rt_mz, aligned_library_im(spectrumLibrary, im_cal)])
        # Apply decoy m/z offset to decoy entries
        rt_mz[n_targets:, 1] -= config.decoy_mz_offset
        # This run's RT order for the fragment data, so the entries a
        # spectrum's RT window selects sit together in memory
        if spectrumLibrary.reorder_spectra(rt_mz[:, 0]):
            logger.info("Library spectra ordered by retention time")
        search_library = spectrumLibrary

    del iRT

    # # TODO: --ms2_align is broken and needs fixing.  MZRTfit stopped returning
    # # the MS2 m/z function in 1d252a01 (its return is commented out), so
    # # funcs[2] raises IndexError.  Restoring it is not enough: get_spectrum
    # # returns a fresh np.stack, so the assignment below writes into a temporary
    # # copy and changes nothing, and on iso runs the expanded spectra come from
    # # frags, which it never touches.
    if config.args.ms2_align:
        logger.warning("MS2 Align in not currently supported. --ms2_align ignored")
        # ms2_func = funcs[2]
        # for key in list(search_library):
        #     search_library[key]["spectrum"][:,0] = ms2_func(search_library[key]["spectrum"][:,0])

    # Precursors no isolation window of this run can select are never
    # candidates.  Tested on the calibrated m/z, so each tag channel and decoy
    # is judged on its own m/z.
    # TODO: prune the library to the runs' windows before prepare_library
    # builds it.  This filter runs after decoys, tagging, finalize and top_n
    # have covered every precursor; on a full 5plex entrapment library 51%
    # (71.3M of 139.6M) were outside every window, and setup ran out of memory
    # on 9plex.  Read the windows of every run file first without loading
    # peaks (.raw: GetScanEvents + CreateFilterFromScanEvent, GetMass +/-
    # GetIsolationWidth/2 as get_vals_raw; mzML: isolationWindow cvParams
    # only; .d: DiaFrameMsMsWindows in analysis.tdf), take their union, and
    # drop each tag channel and decoy outside it during tagging, before its
    # fragment arrays are built.  Share one window helper with get_vals_raw /
    # get_vals so both filters read windows the same way.  The m/z here is
    # uncalibrated, so widen the margin beyond in_windows' 50 ppm to cover the
    # calibration shift; this filter stays, so results are unchanged.  Note
    # it changes the global q-value: spectrumLibrary.target_decoy_ratio
    # (_run_experiment_files) would count only precursors some window can select.
    in_window = spec_lib.in_windows(rt_mz[:, 1], ms2scans)
    _n_out = int((~in_window).sum())
    if _n_out:
        logger.info(f"Window filter: {_n_out:,} of {len(in_window):,} library "
                    f"precursors are outside every isolation window of this run")

    # FDR's target/decoy ratio, over the entries this run can select.  Timeplex
    # rows repeat the library once per channel at the same m/z, so the first
    # n_entries rows stand for every channel.
    _in = in_window[:n_entries]
    n_t = int(_in[:n_targets].sum())
    n_d = int(_in[n_targets:].sum())
    runState.target_decoy_ratio = n_t / n_d if n_d else float('inf')
    logger.info(f"Searchable: {n_t} targets, {n_d} decoys "
                f"(ratio={runState.target_decoy_ratio:.4f})")

    return search_library, rt_mz, in_window


def main_search(DIAspectra, spectrumLibrary, rt_mz, in_window, results_folder_path, batch_folder,
                runState):
    """Fit every MS2 spectrum against the calibrated library.

    Builds the fragment index, writes the search parameters to the results
    folder, fits the spectra in batches (``<batch_folder>/decoylibsearch_coeffs_batch<i>.parquet``,
    in the run's local temp folder; merged after scoring by ``merge_main_search``).
    Returns the batch paths, in the order they are read as one table.
    """
    logger.info("")
    logger.info("Starting Main Search")

    # On a .d, the MS2 tolerance is the fitted MS1 tolerance for everything after
    # the first search (fragment index, fits, scoring-time fragment correlations
    # all read config.args.ppm).  Other inputs keep --ppm.
    # TODO: calculate the MS2 tolerance from the first-search fragment errors
    # instead of borrowing the MS1 one, for every input type, and drop this gate.
    # TODO: this overwrites --ppm unconditionally, so on .d input a user-set MS2
    # tolerance (--ppm 15) is silently ignored; only --ms1_ppm reaches MS2, and it
    # sets MS1 too.  Let an explicit --ppm win here (config.cli_args holds the
    # typed options), or at least warn that it is ignored.
    if runState.file_name.rstrip("/\\").lower().endswith(".d"):
        config.args.ppm = round(float(runState.opt_ms1_tol) * 1e6, 5)
        logger.info(f"MS2 tolerance set to the MS1 tolerance: {config.args.ppm} ppm")

    spectra_to_fit = DIAspectra.ms2scans
    # Timeplex's per-channel library keys hold the time channel, which no
    # library array does; otherwise fit_to_lib2 names each row from the
    # library's mod_seq and prec_z (137M key tuples were ~13 GB on a full
    # entrapment library)
    all_keys = list(spectrumLibrary) if config.args.timeplex else None

    # Build fragment index (single unified index for targets + decoys)
    if not config.args.timeplex:
        from src.fragment_index import FragmentIndex
        logger.info("Building fragment ion index")
        # Entries outside this run's isolation windows are left out
        frag_index = FragmentIndex.build(spectrumLibrary, rt_mz, config.args.ppm, include=in_window,
                                         n_threads=min(10, os.cpu_count() or 1))
        logger.info("Fragment index built")
    else:
        frag_index = None

    ######################################################
    ### Write search params to file
    param_file = results_folder_path + "/outputs/params.txt"
    with open(param_file,"w+") as write_file:
        write_file.writelines("Args\n")
        for key,item in vars(config.args).items():
            write_file.writelines(f"{key}: {item}\n")
        
        config_exclude = ["diann_mods","argparse", "parser","args"]
        write_file.writelines("\nConfig\n")
        for key,item in config.__dict__.items():
            if key[:2] != "__" and key not in config_exclude:
                write_file.writelines(f"{key}: {item}\n")

        write_file.writelines("\nRun\n")
        for key,item in runState.as_dict().items():
            write_file.writelines(f"{key}: {item}\n")
    
    # with open(results_folder_path+"/dlib","wb") as dill_file:
    #     dlib = dill.dump(decoy_lib,dill_file)   
    
    ######################################################
    ### Start the search
    # write dia spectra meta data
    ms2scans_info = [[i.prec_mz,i.RT,i.scan_num,*i.ms1window] for i in spectra_to_fit]
    # ms2_info_path = results_folder_path+"/ms2scans.csv"
    # write_to_csv(ms2scans_info,ms2_info_path)
    
    ## process in batches
    # TODO: when the batch count becomes variable, return the batch paths below in
    # batch-index order instead of sorted(glob): the text sort puts batch10 before
    # batch2, and downstream row order (__parquet_row) must follow spectrum/RT order.
    num_batches = 10
    num_per_batch = int(np.ceil(len(spectra_to_fit)/num_batches))

    from concurrent.futures import ThreadPoolExecutor

    # Measured on the 9plex speed-test file: 4 threads is fastest (2.34x one
    # thread), 5 the same, more is slower -- the solver's own scaling, not
    # Python, is the limit now.  With 3 it was 2.06x.  Capped at 10.
    n_threads = min(10, os.cpu_count() or 1)
    logger.info(f"Using {n_threads} threads for main search")

    # Precompute MS1 RT array once (shared across all threads, read-only)
    _ms1_rt = np.array([s.RT for s in DIAspectra.ms1scans])

    # Precompute IM-bin MS1 lookup if IM data is present
    if len(DIAspectra.ms1scans) > 0 and DIAspectra.ms1scans[0].im_lo is not None:
        from collections import defaultdict
        _im_bin_ms1_tmp = defaultdict(lambda: ([], []))
        for i, s in enumerate(DIAspectra.ms1scans):
            _im_bin_ms1_tmp[(s.im_lo, s.im_hi)][0].append(s.RT)
            _im_bin_ms1_tmp[(s.im_lo, s.im_hi)][1].append(i)
        _im_bin_ms1 = {}
        for key, (rts, idxs) in _im_bin_ms1_tmp.items():
            rt_arr = np.array(rts)
            idx_arr = np.array(idxs, dtype=int)
            order = np.argsort(rt_arr)
            _im_bin_ms1[key] = (rt_arr[order], idx_arr[order])
        logger.info(f"Built IM-bin MS1 lookup with {len(_im_bin_ms1)} bins")
    else:
        _im_bin_ms1 = None

    _pl_schema = get_parquet_schema(timeplex=config.args.timeplex)
    _pa_schema = pl.DataFrame(schema=_pl_schema).to_arrow().schema
    # Results buffered before each write, and so the rows of each Parquet row
    # group (one write_table call is one row group).  Apex selection reads these
    # batches back a few columns at a time, one request per row group per column:
    # at 1000 rows a 10 ng 9plex batch held ~4,700 row groups and read at a few
    # MB/s over SMB.  ~100-300 MB held per write.
    _BUFFER_SIZE = 100_000

    # Fits submitted ahead of the one being drained.  Bounds how many results are
    # held at once while keeping every thread fed.
    _IN_FLIGHT = 32 * n_threads

    # The IM candidate gate is on whenever the data has ion mobility: MZRTfit
    # either calibrated IM prediction or stopped the run.  Timeplex has no IM
    # calibration yet, so it has no gate.
    if DIAspectra.has_ion_mobility and not config.args.timeplex:
        if not np.isfinite(rt_mz[:, 2]).any():
            raise JModError("Ion mobility data, but no library entry has a predicted IM")
        _im_accuracy = runState.opt_im_accuracy
    else:
        _im_accuracy = None

    # Constant across every spectrum and every batch, so build the kwargs once.
    _fit_kwargs = dict(library=spectrumLibrary,
                       rt_mz=rt_mz,
                       all_keys=all_keys,
                       dino_features=None,
                       rt_filter=True,
                       rt_tol=runState.opt_rt_tol,
                       ms1_tol=runState.opt_ms1_tol,
                       im_tol=runState.opt_im_precision,
                       im_accuracy=_im_accuracy,
                       file_name=runState.file_name,
                       mz_tol=(config.args.ppm * 1e-6),
                       ms1_spectra=DIAspectra.ms1scans,
                       decoy=True,
                       output_folder=results_folder_path,
                       frag_index=frag_index,
                       ms1_rt=_ms1_rt,
                       im_bin_ms1=_im_bin_ms1,
                       proteins=protein_column(spectrumLibrary))

    for batch_idx in range(num_batches):
        start_time = time.time()
        batch_spectra = spectra_to_fit[batch_idx*num_per_batch:(batch_idx+1)*num_per_batch]

        logger.info(f"Fitting batch {batch_idx+1} of {num_batches}")

        batch_parquet_path = os.path.join(batch_folder, f"decoylibsearch_coeffs_batch{batch_idx}.parquet")
        n_results = 0

        # TODO: test snappy (pyarrow's default, used here) against zstd for these
        # batches and the merged file: on one 15 min 200 pg 5plex batch, zstd was
        # ~37% smaller.  Check write/read time too, locally and over SMB.
        with pq.ParquetWriter(batch_parquet_path, _pa_schema) as writer:
            buffer = []           # SpectrumHits, one per spectrum with results
            n_buffered = 0
            with ThreadPoolExecutor(max_workers=n_threads) as pool, \
                    tqdm.tqdm(total=len(batch_spectra)) as bar:
                # Sliding window: keep up to _IN_FLIGHT fits submitted and drain the
                # oldest by submission order, so the pool always has queued work.
                inflight = deque()
                _next = 0
                while _next < len(batch_spectra) or inflight:
                    while _next < len(batch_spectra) and len(inflight) < _IN_FLIGHT:
                        inflight.append(pool.submit(fit_to_lib2, batch_spectra[_next], **_fit_kwargs))
                        _next += 1
                    hits = inflight.popleft().result()
                    bar.update(1)
                    if hits is not None:
                        buffer.append(hits)
                        n_buffered += len(hits.coeff)
                        n_results += len(hits.coeff)
                        if n_buffered >= _BUFFER_SIZE:
                            writer.write_table(hits_to_arrow(buffer, _pa_schema))
                            buffer.clear()
                            n_buffered = 0

            # Flush remaining buffered results
            if buffer:
                writer.write_table(hits_to_arrow(buffer, _pa_schema))
                buffer.clear()
        logger.info(f"Fit {len(batch_spectra)} spectra in {(round(time.time()-start_time))//60} mins and {(round(time.time()-start_time))%60} sec")
        logger.info(f"Batch {batch_idx+1}: {n_results} results written")

    # Free large objects no longer needed after search (keep spectrumLibrary
    # alive for the fragment correlation features, row_features.add_row_features).
    # _fit_kwargs holds the frag index too, so it has to go for the index to.
    del _fit_kwargs, frag_index, _ms1_rt, _im_bin_ms1, spectra_to_fit, all_keys
    gc.collect()

    # The batches in sorted path order, the order the former merge concatenated
    # them, so row numbers are unchanged; read as one table, by RT chunk
    # (read_output.get_large_prec), never all at once.
    import glob as _glob
    return sorted(_glob.glob(os.path.join(batch_folder, "decoylibsearch_coeffs_batch*.parquet")))


def score_and_report(decoylib_search_path, DIAspectra, spectrumLibrary,
                     mass_tag, SILAC, elution_fwhm, vote_sigma, runState):
    """Select apex scans, score and FDR-filter, quantify, and write the reports.

    *decoylib_search_path* is the main search's batch parquets, read as one
    table; the run's fitted tolerances and target/decoy ratio come from
    *runState*.  Each step is its own module's: the apex scans
    (get_large_prec), the per-row columns (row_features), the run-level score
    and q-value (fdr.score_run.score_ids), the MS1 quant (ms1_quant), the
    channel FDR (fdr.score_run.channel_fdr), the protein FDR
    (fdr.fdr_protein.protein_fdr), the filtered IDs' MS1_quality (ms1_quant), the ID counts and the ID tables
    (utils.io.write_results).
    """
    logger.info("")
    logger.info("Selecting apex scans and scoring")
    results_folder = runState.results_folder
    timeplex = config.args.timeplex
    rt_tol, im_tol, ratio = runState.opt_rt_tol, runState.opt_im_precision, runState.target_decoy_ratio
    rt_sigma, im_scale = apex_prior_scales(rt_tol, elution_fwhm, getattr(runState, "opt_im_accuracy", None))
    # TODO: pandas PerformanceWarning "DataFrame is highly fragmented" on real
    # runs.  Each step below adds its columns to *ids* one at a time (one new
    # block each) and nothing consolidates the frame between steps, so it passes
    # pandas' 100-block limit by channel_fdr and every later column insert warns
    # (score_run.channel_fdr, fdr_protein.protein_fdr, ms1_quant.add_ms1_quality).
    # The old protein FDR ended in a merge, which happened to make a fresh frame;
    # protein_fdr keeps the index (no merge), so the later inserts warn too now.
    # Fix at the source: each step builds its columns together and adds them
    # once (assign / concat), not a copy() at each step.
    large_prec, ids, scans, list_cols = get_large_prec(decoylib_search_path, rt_tol, timeplex=timeplex,
                                                       rt_sigma=rt_sigma, im_scale=im_scale)
    ids = add_row_features(ids, list_cols, DIAspectra, spectrumLibrary, mass_tag, SILAC, timeplex,
                           elution_fwhm, im_tol)
    ids = score_ids(ids, DIAspectra, scans, mass_tag, SILAC, ratio, results_folder)
    ids, scans, channel_ids = quantify_ms1(ids, large_prec, scans, mass_tag, SILAC, DIAspectra,
                                           runState.opt_ms1_tol, rt_tol, im_tol, timeplex, vote_sigma=vote_sigma)
    ids = channel_fdr(ids, channel_ids, list_cols, scans, DIAspectra, spectrumLibrary, mass_tag, results_folder)
    del channel_ids
    ids = protein_fdr(ids, config.fdr_threshold, mode=config.args.protein_groups, method=config.args.protein_fdr,
                      target_decoy_ratio=ratio)
    ids = add_ms1_quality(ids)
    report_id_counts(ids, results_folder)
    write_results(ids, list_cols, results_folder)
    merge_main_search(decoylib_search_path,
                      os.path.join(runState.results_folder, "outputs", "decoylibsearch_coeffs.parquet"))


# TODO: this rewrites the whole main search output once more at the end of every
# run, and copies it to the output folder (10-20 GB on a 10 ng 9plex, slow on an
# SMB share), only to give one file that nothing in JMod reads.  Find a layout
# that is one file without the rewrite, or drop the file.
def merge_main_search(batch_files, merged_path):
    """Stream the main search's batch parquets, in order, into one file, then
    copy it to ``merged_path`` in the results folder.

    Runs after scoring, which reads the batches.  The merge is written in the
    batches' folder (the run's local temp folder), one row group at a time, and
    each batch is deleted once it is in, so local disk never holds more than
    the batches did.  The copy goes beside ``merged_path`` and is renamed, so an
    interrupted copy leaves no partial file under the final name.
    """
    logger.info("Merging main search output")
    local_path = os.path.join(os.path.dirname(batch_files[0]), os.path.basename(merged_path))
    # Every batch is closed before it is deleted: Windows can't delete a file
    # that is still open
    with pq.ParquetFile(batch_files[0]) as first:
        schema = first.schema_arrow
    with pq.ParquetWriter(local_path, schema) as writer:
        for f in batch_files:
            with pq.ParquetFile(f) as pf:
                for i in range(pf.metadata.num_row_groups):
                    writer.write_table(pf.read_row_group(i))
            os.remove(f)
    logger.info(f"Copying main search output to {merged_path}")
    tmp_path = merged_path + ".partial"
    shutil.copyfile(local_path, tmp_path)
    os.replace(tmp_path, merged_path)
    os.remove(local_path)
