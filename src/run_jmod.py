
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
import numpy as np
import os
import time
import tqdm
import pandas as pd
import json
import gc
import glob
import subprocess

from src import _version
from src.utils.io import file_reader
from src.utils.set_seeds import set_seeds
from src.models.spec_lib import spec_lib
from src.spectral_fitting import fit_to_lib2
from src.rt_alignment import MZRTfit, MZRTfit_timeplex, aligned_library_im
from src.rt_alignment import (RT_PER_CHANNEL_TOL, correct_ms1_peaks_by_intensity,
                              enforce_min_channel_offset_matrix, min_time_offset)
from src.utils.misc_functions import datestamped
import polars as pl
import pyarrow.parquet as pq
from src.utils.io.read_output import get_parquet_schema
from src import iso_functions as iso_f
from src.mass_tags import tag_library, available_tags, set_config_tag, resolve_decoy_channel
from src.fdr_analysis import process_data
from src.finetune_funs import predict_decoy_rts
from src.utils.gui_utils import load_settings, save_settings
from src.models.run_state import RunState
from src.utils.errors import JModError, report_error, mark_run_failed
from src.multi_run import combine_runs, mbr_library_rts, mbr_targets

from src.logger import logger, set_log_filepath


def main(GUI_config_json=None):
    """Run JMod on every mass spec file in the configuration, or with
    --make_library only build an earlier experiment's MBR library, with
    --combine_results only combine its runs again, or with --inspect_library
    only report a library's modifications."""
    try:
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
    run_files = config.args.mzml

    bruker_sdk_path = _prepare_readers(run_files)
    set_seeds(config.RANDOM_SEED)
    mass_tag, SILAC = resolve_tags()
    mod_edits = spec_lib.resolve_mod_edits(config.args.add_fixed_mod, config.args.strip_mod,
                                           config.args.add_variable_mod, config.args.max_variable_mods)
    mbr = _use_mbr(run_files)
    # With MBR the first pass is not the final result, so it goes in first_pass/
    first_pass_dir = os.path.join(experiment_dir, "first_pass") if mbr else None

    #### Build the library once.
    spectrumLibrary, mass_tag = build_library(config.args.speclib, experiment_dir, mass_tag, SILAC, mod_edits)
    # The global q-value counts targets and decoys like the per-run one, over
    # the whole library
    target_decoy_ratio = spectrumLibrary.target_decoy_ratio
    if mbr:
        logger.info("")
        logger.info("First pass", extra={"highlight": True})
    completed_run_folders = search_runs(run_files, spectrumLibrary, mass_tag, SILAC,
                                        bruker_sdk_path, first_pass_dir or experiment_dir)
    del spectrumLibrary
    gc.collect()
    combined_ids = _combine(completed_run_folders, first_pass_dir or experiment_dir, target_decoy_ratio)

    if mbr:
        if combined_ids is None:
            logger.warning("No run completed the first pass; skipping match between runs")
        else:
            _match_between_runs(combined_ids, run_files, experiment_dir, mass_tag, SILAC, mod_edits,
                                bruker_sdk_path)

    logger.info("")
    logger.info(f"Output at {os.path.abspath(experiment_dir)}", extra={"highlight": True})


def search_runs(run_files, spectrumLibrary, mass_tag, SILAC, bruker_sdk_path, results_parent):
    """Search, score and quantify every data file against *spectrumLibrary*.

    A run that fails is reported and its folder marked, and the next one
    starts.  The results folders go in *results_parent* (the experiment
    folder, or first_pass/).  Returns {run index: results folder} for the
    runs that completed.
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
            process_run(runState, spectrumLibrary, mass_tag, SILAC, bruker_sdk_path, results_parent)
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


def _combine(completed_run_folders, parent_dir, target_decoy_ratio):
    """combine_runs over the completed runs, in *parent_dir*.  Returns the
    combined table, or None when no run completed."""
    if len(completed_run_folders) >= 1:
        return combine_runs(completed_run_folders, parent_dir, target_decoy_ratio, config.fdr_threshold)
    return None


def _use_mbr(run_files):
    """Whether to match between runs: --mbr, with two or more data files."""
    if not config.args.mbr:
        return False
    if len(run_files) < 2:
        logger.warning("--mbr needs two or more data files; skipping match between runs")
        return False
    return True


def _match_between_runs(combined_ids, run_files, experiment_dir, mass_tag, SILAC, mod_edits,
                        bruker_sdk_path):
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
    spectrumLibrary, mass_tag = build_mbr_library(combined_ids, mbr_dir, SILAC, mod_edits)
    target_decoy_ratio = spectrumLibrary.target_decoy_ratio

    # The library's RTs are now empirical: RT prediction has nothing to add
    config.args.use_emp_rt = True
    logger.info("")
    logger.info("Final pass, against the MBR library (use_emp_rt set)", extra={"highlight": True})
    completed_run_folders = search_runs(run_files, spectrumLibrary, mass_tag, SILAC, bruker_sdk_path,
                                        experiment_dir)
    del spectrumLibrary
    gc.collect()
    _combine(completed_run_folders, experiment_dir, target_decoy_ratio)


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
                                           config.args.add_variable_mod, config.args.max_variable_mods)
    combined_ids = _experiment_ids(experiment_dir, run_folders)
    write_mbr_library(combined_ids, mbr_dir, mass_tag, SILAC, mod_edits)
    logger.info("")
    logger.info(f"Search with it: -l {os.path.abspath(os.path.join(mbr_dir, 'mbrlib.parquet'))} --use_emp_rt")


def run_inspect_library(lib_file):
    """--inspect_library: log *lib_file*'s modifications, what the
    --strip_mod / --add_fixed_mod / --add_variable_mod given would do to them,
    and what would stop JMod loading it with the --tag given.  Reads the
    library only; no folder or log file is made."""
    mass_tag, _ = resolve_tags()
    edits = spec_lib.parse_mod_edits(config.args.add_fixed_mod, config.args.strip_mod,
                                     config.args.add_variable_mod, config.args.max_variable_mods)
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
    combine_runs(run_folders, experiment_dir, _library_target_decoy_ratio(run_folders), config.fdr_threshold)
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
                        config.fdr_threshold)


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
        return file_reader.resolve_bruker_setting(config.args.bruker_sdk_path)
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
_PATH_OPTIONS = ("mzml", "speclib", "output_folder", "rawfilereader_path", "bruker_sdk_path", "config_json")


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


def process_run(runState, spectrumLibrary, mass_tag, SILAC, bruker_sdk_path, results_parent):
    """Search, score and quantify one data file against the shared library.

    Everything made here belongs to this run and is released when it returns:
    the spectra, the run's calibration (RunState, rt_mz, the window mask) and,
    on timeplex, the per-channel copy of the library.  The shared library is
    only read.  *runState* arrives holding the run's file_name; the results
    folder and the fitted values are added to it here.  The results folder
    goes in *results_parent* (see _create_results_folder).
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
    DIAspectra = _load_spectra(mzml_file, bruker_sdk_path)

    # --ms2_auto_calib sets the MS2 tolerance (--ppm) from this run's own fragment
    # errors (calibrate_spectra); the next run starts again from the given value
    _given_ppm = config.args.ppm
    try:
        funcs, target_iRT, rt_models_data, im_spl, elution_fwhm, vote_sigma = first_search(
            DIAspectra, spectrumLibrary, mass_tag, SILAC, runState.results_folder, runState)

        # On timeplex this is a per-channel copy of the library; otherwise it is the
        # shared library itself - unchanged (calibration is in rt_mz, there is also in_window mask).
        # The shared library stays untouched for the next run.
        searchLibrary, rt_mz, in_window, rt_tol_row = calibrate_library(
            spectrumLibrary, funcs, target_iRT, rt_models_data, im_spl,
            DIAspectra.ms2scans, runState)

        # The observed peaks, corrected from what the first search measured
        calibrate_spectra(DIAspectra, funcs, spectrumLibrary, runState)
        del funcs, target_iRT, rt_models_data, im_spl

        decoylib_search_path = main_search(DIAspectra, searchLibrary, rt_mz, in_window,
                                           runState.results_folder, runState, mass_tag=mass_tag,
                                           rt_tol_row=rt_tol_row)
        del rt_mz, in_window, rt_tol_row
        gc.collect()

        score_and_report(decoylib_search_path, DIAspectra, searchLibrary,
                         mass_tag, SILAC, elution_fwhm, vote_sigma, runState)
        del searchLibrary, DIAspectra
        gc.collect()
    finally:
        config.args.ppm = _given_ppm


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

    # --ms2_ppm_shift: a constant MS2 m/z shift (superseded by --ms2_auto_calib)
    _ms2_shift = float(getattr(config.args, "ms2_ppm_shift", 0.0) or 0.0)
    if _ms2_shift != 0.0:
        for _s in DIAspectra.ms2scans:
            _s.mz = np.ascontiguousarray(np.asarray(_s.mz, dtype=np.float64) * (1.0 - _ms2_shift * 1e-6),
                                         dtype=_s.mz.dtype)
        logger.info(f"--ms2_ppm_shift: MS2 peak m/z recalibrated by {-_ms2_shift:+.2f} ppm "
                    f"({len(DIAspectra.ms2scans):,} scans)")

    if config.args.test_mode:
        logger.info(f"Running in test mode with RT range: {config.args.test_rt_min}-{config.args.test_rt_max}, m/z range: {config.args.test_mz_min}-{config.args.test_mz_max}")

        # Filter MS2 scans based on retention time and precursor m/z
        filtered_ms2_scans = []
        for scan in DIAspectra.ms2scans:
            if (config.args.test_rt_min <= scan.RT <= config.args.test_rt_max and
                config.args.test_mz_min <= scan.prec_mz <= config.args.test_mz_max):
                filtered_ms2_scans.append(scan)

        logger.info(f"Selected {len(filtered_ms2_scans)} out of {len(DIAspectra.ms2scans)} MS2 scans for test mode")
        # Keep the scan lookups (ms2_by_id, scan_pos, ms2_to_ms1_map) in step with the trimmed MS2 list:
        # --ms2_auto_calib and the cross-channel features index MS2 scans through them, and stale positions
        # raised IndexError (or pointed at the wrong scan) in test mode.
        _old_pos = {id(s): i for i, s in enumerate(DIAspectra.ms2scans)}
        _new_pos = {_old_pos[id(s)]: j for j, s in enumerate(filtered_ms2_scans)}
        DIAspectra.ms2scans = filtered_ms2_scans
        del filtered_ms2_scans
        if getattr(DIAspectra, "ms2_by_id", None) is not None:
            DIAspectra.ms2_by_id = {k: _new_pos[i] for k, i in DIAspectra.ms2_by_id.items() if i in _new_pos}
        if getattr(DIAspectra, "scan_pos", None) is not None:
            DIAspectra.scan_pos = {k: (v if v[0] != 2 else [2, _new_pos[v[1]]])
                                   for k, v in DIAspectra.scan_pos.items() if v[0] != 2 or v[1] in _new_pos}
        if hasattr(DIAspectra, "build_ms2_to_ms1_map"):
            DIAspectra.build_ms2_to_ms1_map()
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


def build_library(lib_file, work_dir, mass_tag, SILAC, mod_edits):
    """Load the spectral library and build the target + decoy search library:
    load_library, then prepare_library.

    Returns (the frozen library, the mass tag).  The tag comes back because the
    decoy channel is resolved here: it is a channel JMod invents, so it is added
    once load_library has matched a pre-tagged library's own channel against the
    tag, and before prepare_library tags every entry with it.
    """
    targets, library_tag_bool, source_channel = load_library(lib_file, mass_tag, mod_edits)
    mass_tag = config.tag = resolve_decoy_channel(mass_tag, config.args.decoy_channel)
    return prepare_library(targets, work_dir, mass_tag, SILAC, library_tag_bool, source_channel), mass_tag


def build_mbr_library(combined_ids, mbr_dir, SILAC, mod_edits):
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
    targets, library_tag_bool, source_channel = write_mbr_library(combined_ids, mbr_dir, mass_tag, SILAC,
                                                                  mod_edits)
    mass_tag = config.tag = resolve_decoy_channel(mass_tag, config.args.decoy_channel)
    return prepare_library(targets, mbr_dir, mass_tag, SILAC, library_tag_bool, source_channel), mass_tag


def write_mbr_library(combined_ids, mbr_dir, mass_tag, SILAC, mod_edits):
    """The match-between-runs library's targets, before decoys and tagging:
    the input library's entries for the precursors in *combined_ids*, with
    their RTs aligned across runs.  Written to <mbr_dir>/mbrlib.parquet, next
    to the alignment plots.  Returns load_library's (targets,
    library_tag_bool, source_channel) for these entries.
    """
    library_rts = mbr_library_rts(combined_ids, config.fdr_threshold, mbr_dir)
    targets, library_tag_bool, source_channel = load_library(config.args.speclib, mass_tag, mod_edits)
    targets = mbr_targets(targets, library_rts, mass_tag, SILAC)
    mbr_lib_path = os.path.join(mbr_dir, "mbrlib.parquet")
    targets.to_diann_df().write_parquet(mbr_lib_path)
    logger.info(f"MBR library written to {os.path.abspath(mbr_lib_path)}")
    return targets, library_tag_bool, source_channel


def load_library(lib_file, mass_tag, mod_edits):
    """Load the spectral library's targets as the file has them: no decoys, no tagging.

    A pre-tagged library's tag is relabelled to the closest channel of
    *mass_tag*.  Returns (targets, library_tag_bool, source_channel): whether
    the file is tagged, and the channel its entries now carry (None unless it
    is tagged and a mass tag is in use).  *mod_edits* (resolve_mod_edits) are
    applied first.  A library with a modification JMod has no mass for, and no
    mass tag in use, raises.
    """
    spectrumLibrary, library_tag_bool, source_channel_mass, library_tag_name = \
        spec_lib.loadSpecLib(lib_file, mod_edits)
    # Only a mass tag explains a modification JMod has no mass for.  Without
    # one, decoys would give it no mass and the first search fails on it
    if library_tag_bool and not mass_tag:
        raise JModError(f"The spectral library contains a modification JMod has no mass for "
                        f"({library_tag_name}). If it is the library's mass tag, choose that tag (--tag). "
                        f"Otherwise give its mass with --add_fixed_mod {library_tag_name},MASS,SITES, "
                        f"or remove it with --strip_mod {library_tag_name},MASS,SITES")

    if config.args.test_mode:
        # Pre-filter the library to speed up processing
        # Note: This is a rough filter that will be refined after RT alignment
        # (the loop over entries used to build a plain dict, which has no relabel_tag;
        # subset the store instead)
        mz_tolerance = (config.args.ppm * 1e-6) * 2
        _pmz = np.asarray(spectrumLibrary.prec_mz, dtype=np.float64)
        _lo, _hi = _pmz, _pmz
        if mass_tag and not library_tag_bool:
            # An untagged library is tagged after this (prepare_library): filter on the m/z its
            # channels will have, not on the untagged m/z, which is below every one of them
            _lo, _hi = tagged_mz_range(spectrumLibrary.mod_seq, _pmz, spectrumLibrary.prec_z, mass_tag)
        _keep = (config.args.test_mz_min - mz_tolerance*_hi <= _hi) & (_lo <= config.args.test_mz_max + mz_tolerance*_lo)
        _n_all = len(_pmz)
        spectrumLibrary = spectrumLibrary.subset_entries(_keep)
        logger.info(f"Pre-filtered library to {int(_keep.sum())} out of {_n_all} entries for test mode")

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


def tagged_mz_range(mod_seqs, prec_mz, prec_z, mass_tag):
    """The lowest and highest precursor m/z each untagged library entry gets over the
    channels of *mass_tag* (one tag per site of its rules, as tag_library adds them)."""
    from src.mass_tags import get_tag_pos
    from src.utils.parse_peptides import parse_peptide, split_nterm
    n_sites = np.array([len(get_tag_pos(parse_peptide(split_nterm(s if isinstance(s, str) else "".join(s))[1]),
                                        mass_tag.rules)[0]) for s in mod_seqs], dtype=np.float64)
    masses = np.asarray(mass_tag.channel_masses, dtype=np.float64)
    z = np.asarray(prec_z, dtype=np.float64)
    prec_mz = np.asarray(prec_mz, dtype=np.float64)
    return prec_mz + n_sites * masses.min() / z, prec_mz + n_sites * masses.max() / z


def prepare_library(spectrumLibrary, work_dir, mass_tag, SILAC, library_tag_bool, source_channel):
    """Build the frozen target + decoy search library from load_library's targets.

    Adds decoys, tags every entry with *mass_tag* and *SILAC* (from
    resolve_tags), expands isotopes (--iso) or finalizes the spectra, sets
    top_n, and freezes the result.  Nothing here depends on a run, and nothing
    after it writes to the library: per-run changes live in
    calibrate_library's return values.  Large non-iso libraries are
    memory-mapped under *work_dir*.
    """
    ######################################################
    #### Generate decoys (before tagging/isotopes so they apply to both)
    logger.info("Creating Decoy Library")
    # if "diann_tagged" in lib_file_name:
    if library_tag_bool:
        lib_gen_tag = mass_tag
    else:
        lib_gen_tag = None
    spectrumLibrary = spec_lib.create_decoy_lib(spectrumLibrary, rules=config.args.decoy, tag=lib_gen_tag)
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
        spectrumLibrary.finalize_spectra(
            memmap_dir=os.path.join(work_dir, "library_mmap"))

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
    (opt_rt_tol, opt_ms1_tol, opt_im_precision, opt_im_accuracy), and what the
    later steps take from the first search: the confident PSMs for
    --ms2_auto_calib (ms2_calib_psms) and, on timeplex, each time channel's RT
    window and narrow sigma (rt_per_ch_boundary, rt_narrow_sigmas).

    Returns (funcs, target_iRT, rt_models_data, im_spl, elution_fwhm, vote_sigma).
    ``funcs`` is the RT model (one per time channel on timeplex: an iRT -> RT
    curve, or a {sequence: RT} dict where fine-tuning won), the m/z function and
    the intensity-dependent MS1 m/z error fit (or None); ``target_iRT`` holds the
    aligned iRT of every target,
    indexed like the library; ``rt_models_data`` is None unless decoy RTs are
    to be predicted; ``im_spl`` maps library IM to observed 1/K0, or is None
    when no IM alignment was fitted.
    """
    ######################################################
    #### RT/MZ Alignment (initial search uses monoisotopic target entries only) #####

    target_view = spectrumLibrary.monoisotopic_targets()

    # Set by the first search where they apply (see RunState)
    runState.ms2_calib_psms = None
    runState.rt_per_ch_boundary = None
    runState.rt_narrow_sigmas = None
    runState.peak_fwhm_by_channel = None
    runState.rt_tol_curves = None

    if getattr(config.args, "lib_int_tune", False):
        logger.warning("--lib_int_tune is not available in this version (the library is prepared "
                       "once, before any run is searched); ignored")

    if config.args.reqminTimeOffset and not (config.args.timeplex
                                             and config.args.num_timeplex >= 2):
        logger.warning("--reqminTimeOffset only applies to timePlex runs "
                       "(--timeplex --num_timeplex >= 2); ignored")
    elif not config.args.reqminTimeOffset and config.args.minTimeOffset != 0.5:
        logger.warning(f"--minTimeOffset {config.args.minTimeOffset} is ignored without "
                       f"--reqminTimeOffset")

    if config.args.timeplex:
        funcs, updated_targets, elution_fwhm = MZRTfit_timeplex(
            DIAspectra, target_view, (config.args.ppm * 1e-6), runState,
            results_folder=results_folder_path,
            ms2=config.args.ms2_align,
            mass_tag=mass_tag, SILAC=SILAC,
        )
        # Timeplex path doesn't compute elution SD yet — use the historical default.
        vote_sigma = 1.0
        rt_models_data = None
        im_spl = None

    else:
        # MZRTfit takes MS1 features but no longer uses them
        funcs, updated_targets, rt_models_data, elution_fwhm, vote_sigma, im_spl = MZRTfit(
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
        file_reader.reband_ms2(DIAspectra, 4.0 * runState.opt_im_precision)

    return funcs, target_iRT, rt_models_data, im_spl, elution_fwhm, vote_sigma


def calibrate_library(spectrumLibrary, funcs, target_iRT, rt_models_data, im_spl, ms2scans, runState):
    """Map the frozen library into this run's coordinates.

    Every per-run change to what the search sees of the library happens here,
    and none of it is written back into the library:

    - iRT: the aligned iRT of each target, copied to its decoys, or predicted
      for them with --predict_decoys.  Only used to build rt_mz.
    - rt_mz: each entry's RT, precursor m/z and 1/K0 (via *im_spl*) in this
      run's observed coordinates.
    - in_window: the entries some isolation window of this run can select;
      main_search leaves the rest out of the fragment index.
    - rt_tol_row: each row's own RT window, or None for the one window
      runState.opt_rt_tol.  On timeplex every time channel has its own window
      and opt_rt_tol becomes the widest (the coarse lookup).
    - runState.target_decoy_ratio: targets over decoys among those entries.

    Timeplex searches the library once per time channel, so on that path the
    returned library is a new per-channel store, not the one passed in.  With
    --tP_decoy_channel it has one more channel, the tP_decoy channel
    (src/tP_decoy.py), after the real ones.

    Returns (spectrumLibrary, rt_mz, in_window, rt_tol_row).
    """
    n_entries = len(spectrumLibrary)
    n_targets = spectrumLibrary.n_targets

    # Per-run iRT: the aligned targets, and each decoy its parent's value
    iRT = spectrumLibrary.iRT.copy()
    iRT[:n_targets] = target_iRT
    parents = spectrumLibrary.parent_idx[n_targets:]
    has_parent = parents >= 0
    iRT[n_targets:][has_parent] = iRT[parents[has_parent]]

    rt_tol_row = None    # one window (runState.opt_rt_tol) unless set below

    if config.args.timeplex:
        rt_spls,mz_func = funcs[:2]
        K = len(rt_spls)

        # Each entry's search RT in every time channel
        per_ch = _per_channel_rts(spectrumLibrary, rt_spls, iRT)

        # --decoy_rt shuffle: each decoy takes the per-channel search RTs of a randomly drawn target
        # instead of its parent's. Pinned to its parent, a decoy shares the parent's precursor m/z AND
        # elution, so when the parent is really present the decoy sits on its MS1 envelope and shared
        # fragments and scores above a typical false target (JD0483: top-1% decoys 2.6x enriched for
        # present parents; entrapment false targets reach that tail at 0.57x the decoy rate).
        if getattr(config.args, "decoy_rt", "parent") == "shuffle":
            _draw = np.random.default_rng(0).integers(0, n_targets, size=n_entries - n_targets)
            per_ch[n_targets:] = per_ch[_draw]
            iRT[n_targets:] = iRT[_draw]
            logger.info(f"--decoy_rt shuffle: {n_entries - n_targets:,} decoys given the search RTs of random targets")

        # --reqminTimeOffset: hold every entry's channels >= minTimeOffset apart. The
        # empirical curves are already separated in MZRTfit_timeplex; this also covers
        # channels that chose the fine-tuned {seq: RT} model.
        _mto = min_time_offset()
        if _mto is not None:
            per_ch, _n_fixed = enforce_min_channel_offset_matrix(
                iRT, per_ch, _mto, trend_rows=slice(0, n_targets))
            logger.info(f"minTimeOffset {_mto:g} min: search RTs moved per channel "
                        f"{_n_fixed} of {n_entries:,} entries; min adjacent gap now "
                        f"{np.nanmin(np.diff(per_ch, axis=1)):.3f} min")

        # --tP_decoy_channel: a tP_decoy time channel one channel-spacing BEFORE channel 0. Nothing elutes there, so
        # every hit in it is false (see src/tP_decoy.py). --tP_decoy_placement ch0 (default): channel 0's curve minus
        # the ch0->ch1 gap, with channel 0's RT window and spread. 'mean': minus the mean gap between adjacent real
        # channels, with the real channels' mean RT window and mean spread, so it copies no single channel.
        if getattr(config.args, "tP_decoy_channel", False) and K >= 2:
            from src.tP_decoy import place_tP_decoy_channel
            _mean = str(getattr(config.args, "tP_decoy_placement", "ch0") or "ch0").strip().lower() == "mean"
            per_ch, _gap, runState.rt_per_ch_boundary, runState.rt_narrow_sigmas = place_tP_decoy_channel(
                per_ch, runState.rt_per_ch_boundary, runState.rt_narrow_sigmas, mean=_mean)
            K += 1
            logger.info(f"--tP_decoy_channel: tP_decoy time channel {K - 1} at channel 0 minus "
                        + (f"the mean gap between adjacent channels (median {np.nanmedian(_gap):.2f} min), RT window "
                           f"and spread = mean of the real channels" if _mean else
                           f"the local ch0->ch1 gap (median {np.nanmedian(_gap):.2f} min)"))

        plex_lib = {}
        rt_mz = []
        _lib_mz = mz_func(spectrumLibrary.prec_mz, iRT)
        for idx in range(K):
            for key in spectrumLibrary:
                plex_lib[key+(idx,)] = spectrumLibrary[key]
            rt_mz.append(np.column_stack([per_ch[:, idx], _lib_mz]))
        rt_mz = np.concatenate(rt_mz)
        # Column 2 as in the standard path.  This path replicates the library once
        # per plex, so the aligned IM has to be tiled to match row-for-row.
        _plex_im = aligned_library_im(spectrumLibrary, im_spl)
        rt_mz = np.column_stack([rt_mz, np.tile(_plex_im, K)])

        # Per-channel RT windows. rt_mz is stacked channel-block by channel-block
        # (n_entries rows each), so a row's channel is row // n_entries and the tolerance
        # array is just each channel's boundary repeated over its own block.
        _pcb = runState.rt_per_ch_boundary
        if RT_PER_CHANNEL_TOL and _pcb and len(_pcb) == K:
            rt_tol_row = np.repeat(np.asarray(_pcb, dtype=float), n_entries)
            runState.opt_rt_tol = round(float(max(_pcb)), 5)   # coarse superset for lookup
            logger.info(f"Per-channel RT tolerance ON: {[round(b,3) for b in _pcb]} "
                        f"(coarse lookup window {runState.opt_rt_tol:.3f})")
        # JMOD_RT_TOL_DYNAMIC: each entry's window at its own predicted RT in that channel
        _curves = runState.rt_tol_curves
        if _curves is not None and len(_curves) == K:
            rt_tol_row = np.concatenate([np.interp(per_ch[:, k], _curves[k][0], _curves[k][1]) for k in range(K)])
            runState.opt_rt_tol = float(np.nanmax(rt_tol_row))
            logger.info(f"JMOD_RT_TOL_DYNAMIC: per-entry windows {np.nanpercentile(rt_tol_row, 5):.3f}-"
                        f"{np.nanpercentile(rt_tol_row, 95):.3f} min (5-95%), coarse lookup {runState.opt_rt_tol:.3f}")
        del per_ch, _lib_mz

        from src.models.spec_lib.library_store import SpectrumLibraryStore
        search_library = SpectrumLibraryStore.from_dict(plex_lib)
        del plex_lib

    else:
        if getattr(config.args, "decoy_rt", "parent") == "shuffle":
            _draw = np.random.default_rng(0).integers(0, n_targets, size=n_entries - n_targets)
            iRT[n_targets:] = iRT[_draw]
            logger.info(f"--decoy_rt shuffle: {len(_draw):,} decoys given the iRT of random targets")

        # Predict independent RTs for decoy sequences using CNN
        if config.args.predict_decoys and rt_models_data is not None:
            models, convertor = rt_models_data
            decoy_seqs = [spectrumLibrary.seq[i] for i in range(n_targets, n_entries)]
            predicted_rts = predict_decoy_rts(decoy_seqs, models, convertor)
            if predicted_rts is not None:
                iRT[n_targets:n_targets + len(predicted_rts)] = predicted_rts
            del models, convertor
        elif config.args.predict_decoys:
            logger.warning("Decoy RT prediction requested but no RT models available (using empirical RT?)")

        rt_spl,mz_func = funcs[:2]
        # Build rt_mz for ALL entries (target + decoy).  The RT and m/z
        # alignments are interpolators, applied to every entry at once
        rt_mz = np.column_stack([rt_spl(iRT), mz_func(spectrumLibrary.prec_mz, iRT)])
        # Column 2: the library's IM mapped onto observed 1/K0 by the alignment.
        # Left all-NaN when the library carries no IM or the alignment did not
        # fit, which leaves every downstream IM gate inert.  Decoys keep their
        # parent's IM unchanged -- unlike m/z there is no decoy offset, since
        # shifting it would reject decoys systematically and break FDR.
        rt_mz = np.column_stack([rt_mz, aligned_library_im(spectrumLibrary, im_spl)])
        # Apply decoy m/z offset to decoy entries
        rt_mz[n_targets:, 1] -= config.decoy_mz_offset
        search_library = spectrumLibrary
        _curves = runState.rt_tol_curves
        if _curves is not None and len(_curves) == 1:
            rt_tol_row = np.interp(rt_mz[:, 0], _curves[0][0], _curves[0][1])
            runState.opt_rt_tol = float(np.nanmax(rt_tol_row))
            logger.info(f"JMOD_RT_TOL_DYNAMIC: per-entry windows {np.nanpercentile(rt_tol_row, 5):.3f}-"
                        f"{np.nanpercentile(rt_tol_row, 95):.3f} min (5-95%), coarse lookup {runState.opt_rt_tol:.3f}")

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

    return search_library, rt_mz, in_window, rt_tol_row


def _per_channel_rts(spectrumLibrary, rt_spls, iRT):
    """Each library entry's search RT in every time channel, as (entries, channels).

    The empirical-vs-fine-tuned choice is made PER TIME CHANNEL, so *rt_spls* can
    be mixed: an iRT -> RT curve is evaluated on *iRT* (where each decoy already
    carries its parent's value), and a {sequence: RT} dict is looked up by the
    target's sequence, each decoy taking its parent target's RT.  Either way
    decoys stay co-located with their targets for FDR.
    """
    n_entries = len(spectrumLibrary)
    n_targets = spectrumLibrary.n_targets
    parents = spectrumLibrary.parent_idx[n_targets:]
    has_parent = parents >= 0
    per_ch = np.full((n_entries, len(rt_spls)), np.nan)
    target_seqs = None
    for k, rt_model in enumerate(rt_spls):
        if callable(rt_model):
            per_ch[:, k] = rt_model(iRT)
        else:
            if target_seqs is None:
                target_seqs = [spectrumLibrary.seq[i] for i in range(n_targets)]
            per_ch[:n_targets, k] = [rt_model[seq] for seq in target_seqs]
            per_ch[n_targets:, k][has_parent] = per_ch[parents[has_parent], k]
    return per_ch


def calibrate_spectra(DIAspectra, funcs, spectrumLibrary, runState):
    """Correct this run's observed peaks from what the first search measured.

    - MS1: the intensity-dependent m/z error (the third of *funcs*) is removed
      from every MS1 peak.
    - MS2 (--ms2_auto_calib): the fragment m/z error is measured on the
      confident first-search PSMs and every MS2 peak is moved by it
      (src/ms2_calibration.py).  With --ms2_tol_mode intensity / intensity_mz the
      per-peak windows it learns go to runState.ms2_tol_curve, for the spectral
      fit, and --ppm becomes their median for every single-tolerance use in this
      run (process_run restores it afterwards).

    Sets runState.ms2_tol_curve and runState.ms2_merge_ppm (None without
    per-peak windows) and releases runState.ms2_calib_psms.
    """
    ## Remove intensity-dependent m/z error from observed MS1 peaks
    if len(funcs) > 2 and funcs[2] is not None:
        correct_ms1_peaks_by_intensity(DIAspectra.ms1scans, funcs[2])

    runState.ms2_tol_curve = None          # per-peak windows (--ms2_tol_mode intensity / intensity_mz)
    runState.ms2_merge_ppm = None
    psms = runState.ms2_calib_psms
    runState.ms2_calib_psms = None
    _mode = getattr(config.args, "ms2_tol_mode", "fixed")
    if not getattr(config.args, "ms2_auto_calib", False):
        if _mode != "fixed":
            logger.warning("--ms2_tol_mode intensity / intensity_mz needs --ms2_auto_calib; using fixed --ppm")
        return
    if DIAspectra.has_ion_mobility:
        logger.info("--ms2_auto_calib is not available for ion-mobility data: MS2 left uncalibrated, fixed --ppm")
        return
    if psms is None:
        logger.warning("--ms2_auto_calib: no first-search PSMs kept; MS2 left uncalibrated")
        return

    from src.ms2_calibration import calibrate_ms2, annotate_peak_windows
    _cal = calibrate_ms2(DIAspectra, psms, spectrumLibrary, runState.results_folder,
                         tol_cov=float(getattr(config.args, "ms2_tol_cov", 0.99)),
                         tol_mz_beta=((lambda b: b if str(b).lower() == "auto" else float(b))(
                                          getattr(config.args, "ms2_tol_mz_beta", 0.5))
                                      if _mode == "intensity_mz" else None),
                         spectra_path=runState.file_name.replace("\\","/"),
                         core_k=float(getattr(config.args, "ms2_tol_core_k", 3.5) or 0.0))
    del psms
    _k = float(getattr(config.args, "ms2_tol_sd", 0.0) or 0.0)
    if _k > 0 and _cal is not None and np.isfinite(getattr(_cal, "tol_sigma", np.nan)):
        logger.info(f"--ms2_tol_sd {_k:g}: MS2 tolerance {config.args.ppm:g} -> "
                    f"{_k * _cal.tol_sigma:.2f} ppm ({_k:g} x {_cal.tol_sigma:.2f})")
        config.args.ppm = _k * _cal.tol_sigma
    if _mode not in ("intensity", "intensity_mz"):
        return
    if _cal is None or getattr(_cal, "tol_curve", None) is None:
        logger.warning(f"--ms2_tol_mode {_mode}: no tolerance curve learned; using fixed --ppm")
        return

    _c = _cal.tol_curve
    _cap = float(getattr(config.args, "ms2_tol_max_ppm", 0.0) or 0.0)
    if _cap > 0:
        # --ms2_tol_max_ppm: no per-peak window wider than the ceiling (x knots, window at m_ref, m_ref, beta,
        # floor, cap); every use below clips to the curve's own cap, so lowering it caps them all
        _xs, _ws, _mref, _beta, _wmin, _wmax = _c
        logger.info(f"--ms2_tol_max_ppm {_cap:g}: learned per-peak windows {np.min(_ws):.2f}-{np.max(_ws):.2f} ppm, "
                    f"cap {_wmax:.1f} -> {min(_wmax, _cap):.1f}")
        _c = (_xs, _ws, _mref, _beta, min(_wmin, _cap), min(_wmax, _cap))   # final window only; knots kept
    _c = runState.ms2_tol_curve = _c
    logger.info(f"--ms2_tol_mode {_mode}: per-peak MS2 windows {_c[1].min():.2f}-{_c[1].max():.2f} ppm"
                + (f" at m/z {_c[2]:.0f}, x (m/z / {_c[2]:.0f})^{_c[3]:g}" if _c[3] else "")
                + f", clipped to [{_c[4]:g}, {_c[5]:.1f}]")

    # Per-peak windows: nothing below keeps a fixed 10 ppm. Peaks are merged at the
    # narrowest learned window (two centroids closer than that are not separable); the
    # spectral fit gives every peak its own window; the quant extraction and the
    # fragment correlations, and any other single-tolerance use (--ppm), get the
    # median per-peak window.
    runState.ms2_merge_ppm = float(max(np.min(_c[1]) * ((150.0 / _c[2]) ** _c[3] if _c[3] else 1.0), _c[4]))
    _med = annotate_peak_windows(DIAspectra.ms2scans, _c)
    _quant_pp = bool(getattr(config.args, "ms2_quant_peak_windows", False))
    if not _quant_pp:
        # quant extraction uses the median window (see default_dict)
        for _sc in DIAspectra.ms2scans:
            _sc.tol_ppm = None
    logger.info(f"--ms2_tol_mode {_mode}: peaks merged at {runState.ms2_merge_ppm:.2f} ppm; "
                f"per-peak windows in the spectral fit (median {_med:.2f} ppm over "
                f"{len(DIAspectra.ms2scans):,} MS2 scans); MS2 quant extraction "
                f"{'per-peak' if _quant_pp else f'at the median {_med:.2f} ppm'}; "
                f"--ppm {config.args.ppm:g} -> {_med:.2f} for any single-tolerance use")
    config.args.ppm = _med


def main_search(DIAspectra, spectrumLibrary, rt_mz, in_window, results_folder_path, runState, mass_tag=None,
                rt_tol_row=None):
    """Fit every MS2 spectrum against the calibrated library.

    *rt_tol_row* is each library row's own RT window (calibrate_library), or
    None for the one window runState.opt_rt_tol.

    Builds the fragment index, writes the search parameters, fits the spectra
    in batches, and merges the batch parquets into
    ``outputs/decoylibsearch_coeffs.parquet``.  Returns that path.
    """
    logger.info("")
    logger.info("Starting Main Search")

    spectra_to_fit = DIAspectra.ms2scans
    all_keys = list(spectrumLibrary)

    # Build fragment index (single unified index for targets + decoys)
    if not config.args.timeplex:
        from src.fragment_index import FragmentIndex
        logger.info("Building fragment ion index")
        # with per-peak windows the index pre-filter uses the widest one (a superset);
        # the fit then applies each peak's own window and re-checks the fragment count
        _idx_ppm = config.args.ppm
        if runState.ms2_tol_curve is not None:
            _c = runState.ms2_tol_curve
            _wmax = float(np.max(_c[1])) * ((2500.0 / _c[2]) ** _c[3] if _c[3] else 1.0)
            _idx_ppm = min(_wmax, _c[5])          # widest learned window, no fixed floor
        # Entries outside this run's isolation windows are left out
        frag_index = FragmentIndex.build(spectrumLibrary, rt_mz, _idx_ppm, include=in_window,
                                         n_threads=min(10, os.cpu_count() or 1))
        logger.info("Fragment index built")
        mz_lookup = None
    else:
        frag_index = None
        # no fragment index with timePlex: find each scan's candidates through the entries
        # sorted by precursor m/z instead of comparing the whole library (same candidates)
        from src.mz_lookup import PrecursorMzLookup
        mz_lookup = PrecursorMzLookup(rt_mz)
        logger.info(f"Precursor m/z lookup built for {len(rt_mz):,} library entries")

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
    num_batches = 10
    num_per_batch = int(np.ceil(len(spectra_to_fit)/num_batches))

    from concurrent.futures import ThreadPoolExecutor

    # ``--threads`` (default 10). fit_to_lib2 is numpy-bound and releases the
    # GIL, so this scales close to linearly -- past runs logged 2.6-2.85
    # effective cores at n_threads=3. Cap at cpu_count to avoid oversubscribing.
    n_threads = max(1, min(int(config.args.threads), os.cpu_count() or 1))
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

    _ms1_env_on = bool(getattr(config.args, "ms1_envelope", False))
    _pl_schema = get_parquet_schema(timeplex=config.args.timeplex, ms1_env=_ms1_env_on)
    _pa_schema = pl.DataFrame(schema=_pl_schema).to_arrow().schema
    _BUFFER_SIZE = 10000  # results to buffer before flushing to disk

    # Spectra submitted per chunk.  Bounds how many results are held at once.
    _CHUNK = 100

    # The IM candidate gate needs an aligned library IM; without one the IM
    # column of rt_mz is all NaN and the gate stays off
    _im_accuracy = runState.opt_im_accuracy if np.isfinite(rt_mz[:, 2]).any() else None

    # --split_win: per-run window templates and the window-above scan of each MS2 scan
    split_ctx = None
    runState.split_win = None      # for the reporting step: the windows and their transmission
    if getattr(config.args, "split_win", False):
        if DIAspectra.has_ion_mobility:
            logger.warning("--split_win is not supported for ion-mobility data. Running without it.")
        elif not config.args.iso:
            logger.warning("--split_win needs --iso. Running without it.")
        else:
            from src import split_windows
            trans = None
            if getattr(config.args, "split_transmission", "measure") == "measure":
                trans, _info = split_windows.measure_transmission(DIAspectra.ms1scans, spectra_to_fit)
                if trans is None:
                    logger.warning(f"--split_win: window transmission not measured ({_info}); using the nominal box")
                else:
                    logger.info(f"--split_win: measured window transmission: {_info}")
            split_ctx = split_windows.build_templates(spectrumLibrary, rt_mz, spectra_to_fit,
                                                      DIAspectra.ms1scans, mass_tag,
                                                      float(config.args.split_min_frac), trans=trans)
            if split_ctx is not None:
                split_windows.attach_neighbours(split_ctx, spectra_to_fit,
                                                float(config.args.split_max_dt))
                runState.split_win = {"grid": np.column_stack([split_ctx.grid_lo, split_ctx.grid_hi]),
                                      "trans": trans}

    # --ms1_envelope: theoretical M0..M3 per library entry for the MS1 envelope features
    ms1_env = None
    if _ms1_env_on:
        from src import ms1_envelope
        _t0 = time.time()
        ms1_env = ms1_envelope.precursor_envelopes(spectrumLibrary, mass_tag)
        logger.info(f"--ms1_envelope: theoretical envelopes for {len(ms1_env):,} entries in {time.time() - _t0:.0f}s; "
                    f"features from the nearest MS1 scan and {int(config.args.ms1_envelope_scans)} either side")

    # Constant across every spectrum and every batch, so build the kwargs once.
    _fit_kwargs = dict(library=spectrumLibrary,
                       split_ctx=split_ctx,
                       ms1_env=ms1_env,
                       ms1_env_nb=int(getattr(config.args, "ms1_envelope_scans", 2)),
                       rt_mz=rt_mz,
                       all_keys=all_keys,
                       dino_features=None,
                       rt_filter=True,
                       rt_tol=runState.opt_rt_tol,
                       rt_tol_row=rt_tol_row,
                       ms2_tol_curve=runState.ms2_tol_curve,
                       ms2_merge_ppm=runState.ms2_merge_ppm,
                       ms1_tol=runState.opt_ms1_tol,
                       im_tol=runState.opt_im_precision,
                       im_accuracy=_im_accuracy,
                       file_name=runState.file_name,
                       mz_tol=(config.args.ppm * 1e-6),
                       ms1_spectra=DIAspectra.ms1scans,
                       return_frags=False,
                       decoy=True,
                       output_folder=results_folder_path,
                       frag_index=frag_index,
                       mz_lookup=mz_lookup,
                       ms1_rt=_ms1_rt,
                       im_bin_ms1=_im_bin_ms1)

    # Measure CPU utilization across the search to assess GIL contention
    import psutil as _psutil
    _search_proc = _psutil.Process(os.getpid())
    _search_proc.cpu_percent()  # prime the measurement
    _search_wall_t0 = time.time()

    for batch_idx in range(num_batches):
        start_time = time.time()
        batch_spectra = spectra_to_fit[batch_idx*num_per_batch:(batch_idx+1)*num_per_batch]

        logger.info(f"Fitting batch {batch_idx+1} of {num_batches}")

        batch_parquet_path = results_folder_path + f"/decoylibsearch_coeffs_batch{batch_idx}.parquet"
        n_results = 0

        # ``with`` guarantees ``writer.close()`` even when a worker crashes or
        # a network write fails — otherwise the OS handle (and the server-side
        # SMB/NFS oplock on network mounts like Synology) leaks and the file
        # stays "Resource busy" until the next mount cycle.
        with pq.ParquetWriter(batch_parquet_path, _pa_schema) as writer:
            buffer = []
            # Submit in chunks and drain each before submitting the next.
            # Holding every future for the whole batch (the previous dict, keyed
            # by an index nothing read) kept each completed future -- and so its
            # result rows -- alive until the batch ended, so flushing ``buffer``
            # freed nothing and peak memory grew with the task count.  ~190k
            # tasks was enough to exhaust the machine.
            with ThreadPoolExecutor(max_workers=n_threads) as pool, \
                    tqdm.tqdm(total=len(batch_spectra)) as bar:
                for _start in range(0, len(batch_spectra), _CHUNK):
                    futures = [pool.submit(fit_to_lib2, dia_spec, **_fit_kwargs)
                               for dia_spec in batch_spectra[_start:_start + _CHUNK]]
                    # Drain in submission order, not completion order, so rows are
                    # written in spectrum order every run.  Scoring depends on row
                    # order (apex_pc1 ties, CV folds), so completion order made
                    # repeat runs of the same file give different IDs.
                    for f in futures:
                        result = f.result()
                        bar.update(1)
                        if result:
                            buffer.extend(result)
                            n_results += len(result)
                            if len(buffer) >= _BUFFER_SIZE:
                                _col_data = {col: [row[i] for row in buffer]
                                             for i, col in enumerate(_pl_schema)}
                                writer.write_table(pl.DataFrame(_col_data, schema=_pl_schema).to_arrow())
                                buffer.clear()
                    futures.clear()

            # Flush remaining buffered results
            if buffer:
                _col_data = {col: [row[i] for row in buffer]
                             for i, col in enumerate(_pl_schema)}
                writer.write_table(pl.DataFrame(_col_data, schema=_pl_schema).to_arrow())
                buffer.clear()
        logger.info(f"Fit {len(batch_spectra)} spectra in {(round(time.time()-start_time))//60} mins and {(round(time.time()-start_time))%60} sec")
        logger.info(f"Batch {batch_idx+1}: {n_results} results written")

    # Report CPU utilization for GIL contention assessment
    _search_wall = time.time() - _search_wall_t0
    _search_cpu = _search_proc.cpu_percent()
    logger.info(f"[CPU] Search wall time: {_search_wall:.1f}s, "
                f"CPU: {_search_cpu:.0f}%, "
                f"Effective cores: {_search_cpu/100:.1f}/{n_threads}")

    # Free large objects no longer needed after search (keep spectrumLibrary
    # alive for fragment correlation features computed inside process_data).
    # _fit_kwargs holds the frag index too, so it has to go for the index to.
    del _fit_kwargs, frag_index, mz_lookup, _ms1_rt, _im_bin_ms1, spectra_to_fit, all_keys, split_ctx, ms1_env
    gc.collect()

    # Merge batch parquets into single file (streaming, one batch at a time)
    import glob as _glob
    batch_files = sorted(_glob.glob(results_folder_path + "/decoylibsearch_coeffs_batch*.parquet"))
    decoylib_search_path = results_folder_path + "/outputs/decoylibsearch_coeffs.parquet"
    merge_writer = None
    _merge_expected = _merge_recovered = 0
    _merge_lost = []
    try:
        for bf in batch_files:
            # Read row-group-wise: a single batch file can hold >10M rows with
            # nested fragment lists, and pq.read_table would materialise all of
            # it at once — the same blow-up the search loop just avoided.
            reader = pq.ParquetFile(bf)
            schema = reader.schema_arrow
            n_row_groups = reader.metadata.num_row_groups
            _merge_expected += reader.metadata.num_rows
            reader.close()
            del reader
            if merge_writer is None:
                merge_writer = pq.ParquetWriter(decoylib_search_path, schema)
            # A batch that matched nothing still writes a valid parquet carrying
            # the schema, but with zero row groups — and iter_batches raises
            # OSError on it rather than yielding nothing. The tail batch does
            # this legitimately whenever its slice has no hits.
            for rg_idx in range(n_row_groups):
                # One row group at a time, each read through a fresh handle:
                # a corrupt page on the SMB mount (seen as "Corrupt snappy
                # compressed data") then costs one row group instead of the
                # whole search, and the re-open sidesteps a bad page the
                # client may have cached. Re-reading is cheap next to re-searching.
                table = None
                for _attempt in range(3):
                    try:
                        _rg_reader = pq.ParquetFile(bf)
                        try:
                            table = _rg_reader.read_row_group(rg_idx)
                        finally:
                            _rg_reader.close()
                        break
                    except Exception as _err:
                        _last_err = _err
                if table is None:
                    _merge_lost.append((os.path.basename(bf), rg_idx))
                    logger.error(f"Merge: unreadable row group {rg_idx} in "
                                 f"{os.path.basename(bf)} ({type(_last_err).__name__}: "
                                 f"{_last_err}); skipping it and keeping the batch files")
                    continue
                merge_writer.write_table(table)
                _merge_recovered += table.num_rows
                del table
    finally:
        # Guarantee close even on read/write failure mid-merge — same Synology
        # oplock leak story as the batch writer above.
        if merge_writer is not None:
            merge_writer.close()
    if _merge_lost:
        # Never delete the only copy of rows we failed to read: scoring downstream
        # is still worth running on what survived — as long as the shortfall is on
        # the record.
        logger.error(f"Merge recovered {_merge_recovered}/{_merge_expected} rows; "
                     f"{len(_merge_lost)} row groups lost. Batch parquets kept in "
                     f"{results_folder_path}.")
    else:
        for bf in batch_files:
            os.remove(bf)

    return decoylib_search_path


def score_and_report(decoylib_search_path, DIAspectra, spectrumLibrary,
                     mass_tag, SILAC, elution_fwhm, vote_sigma, runState):
    """Select apex scans, score and FDR-filter, quantify, and write the reports."""
    logger.info("")
    logger.info("Selecting apex scans and scoring")
    process_data(file=decoylib_search_path,
                 spectra=DIAspectra,
                 library=spectrumLibrary,
                 mass_tag=mass_tag,
                 SILAC=SILAC,
                 timeplex=config.args.timeplex,
                 elution_fwhm=elution_fwhm,
                 vote_sigma=vote_sigma,
                 ms1_tol=runState.opt_ms1_tol,
                 rt_tol=runState.opt_rt_tol,
                 im_tol=runState.opt_im_precision,
                 target_decoy_ratio=runState.target_decoy_ratio,
                 rt_narrow_sigmas=runState.rt_narrow_sigmas,
                 peak_fwhm=runState.peak_fwhm_by_channel,
                 split_win=runState.split_win)
