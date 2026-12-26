import json
import logging
import os
from types import SimpleNamespace

import pytest

from src.config import parse_options
import src.run_jmod as run_jmod
from src.utils.errors import JModError
import numpy as np
import pandas as pd
import polars as pl
import types
from src.utils.io.read_output import MainSearchFiles, MainSearchRows
from tests.models.test_experiment import default_experiment, options
from src.config.default_dict import default_dict
from src.mass_tags import available_tags, set_config_tag, tag_library
from src.models.experiment import make_experiment
from src.models.spec_lib.library_store import SpectrumLibraryStore
from src.utils.chem import mass
from src.utils.misc_functions import frag_to_peak


def command_line(typed):
    """*typed* (options by name) as a command line: each by its first flag in
    default_dict, a list once per value, True as the flag alone, None not at all."""
    argv = []
    for name, value in typed.items():
        flag = default_dict[name]["flags"][0]
        for one in (value if isinstance(value, list) else [value]):
            if one is True:
                argv.append(flag)
            elif one is not None:
                argv += [flag, str(one)]
    return argv


@pytest.fixture
def command(tmp_path):
    """The options typed for main() over two data files, by name; a test
    changes them before calling main."""
    return {"mzml": ["a.mzML", "b.mzML"], "speclib": "lib.tsv",
            "output_folder": str(tmp_path / "experiment"),   # made by main()
            "temp_dir": str(tmp_path / "temp")}


@pytest.fixture
def experiment(monkeypatch, command, combined):
    """run_jmod, its main() run on the command line *command* gives, with the
    library build stubbed out.

    Each test supplies its own process_run.
    """
    main = run_jmod.main
    monkeypatch.setattr(run_jmod, "main", lambda: main(command_line(command)))
    monkeypatch.setattr(run_jmod, "set_log_filepath", lambda path: None)
    monkeypatch.setattr(run_jmod, "_log_jmod_version", lambda experiment_dir: None)
    monkeypatch.setattr(run_jmod, "build_library", lambda *args: SimpleNamespace(target_decoy_ratio=1.0))
    return run_jmod


@pytest.fixture
def combined(monkeypatch):
    """The calls main() makes to combine_runs, recorded instead of run: the
    stubbed runs write no outputs to combine."""
    calls = []

    def combine_runs(*args, **kwargs):
        calls.append(args)
        return "combined IDs"  # stands in for the combined table

    monkeypatch.setattr(run_jmod, "combine_runs", combine_runs)
    return calls


def _finish(runState):
    """What a process_run that completes leaves on runState."""
    runState.results_folder = runState.file_name + "_results"


def _errors(records):
    return [r for r in records if r.levelno >= logging.ERROR]


class TestErrorHandling:
    def test_all_runs_succeeding_logs_no_errors(self, experiment, monkeypatch, app_log):
        ran = []

        def process_run(experiment, runState, *rest):
            ran.append(runState.file_name)
            _finish(runState)

        monkeypatch.setattr(experiment, "process_run", process_run)
        experiment.main()
        assert ran == ["a.mzML", "b.mzML"]
        assert _errors(app_log) == []

    def test_failed_run_does_not_stop_the_next_one(self, experiment, monkeypatch):
        ran = []

        def process_run(experiment, runState, *rest):
            ran.append(runState.file_name)
            if runState.file_name == "a.mzML":
                raise JModError("bad file")
            _finish(runState)

        monkeypatch.setattr(experiment, "process_run", process_run)
        experiment.main()
        assert ran == ["a.mzML", "b.mzML"]

    def test_failed_run_folder_is_renamed(self, experiment, monkeypatch, tmp_path):
        def process_run(experiment, runState, *rest):
            folder = tmp_path / (runState.file_name + "_results")
            folder.mkdir()
            runState.results_folder = str(folder)
            if runState.file_name == "a.mzML":
                raise JModError("bad file")

        monkeypatch.setattr(experiment, "process_run", process_run)
        experiment.main()
        assert (tmp_path / "run_failed_a.mzML_results").is_dir()
        assert not (tmp_path / "a.mzML_results").exists()
        assert (tmp_path / "b.mzML_results").is_dir()  # the run that succeeded keeps its name

    def test_failed_run_is_logged_with_its_file(self, experiment, monkeypatch, app_log):
        def process_run(experiment, runState, *rest):
            if runState.file_name == "a.mzML":
                raise JModError("bad file")
            _finish(runState)

        monkeypatch.setattr(experiment, "process_run", process_run)
        experiment.main()
        assert any("Run 1 of 2 failed (a.mzML): bad file" in r.getMessage()
                   for r in _errors(app_log))

    def test_missing_data_file_is_a_user_error(self, tmp_path):
        runState = run_jmod.RunState()
        runState.file_name = str(tmp_path / "missing.mzML")
        with pytest.raises(JModError, match="Data file not found"):
            run_jmod.process_run(default_experiment(temp_folder=str(tmp_path / "temp")), runState, None,
                                 str(tmp_path / "experiment"))
        assert list(tmp_path.iterdir()) == []  # fails before any results folder is made

    def test_error_outside_the_runs_stops_the_experiment(self, experiment, monkeypatch, app_log):
        def build_library(*args):
            raise JModError("bad library")

        ran = []
        monkeypatch.setattr(experiment, "build_library", build_library)
        monkeypatch.setattr(experiment, "process_run", lambda experiment, runState, *rest: ran.append(runState))
        experiment.main()
        assert ran == []
        assert any("JMod stopped: bad library" in r.getMessage() for r in _errors(app_log))


class TestExperimentFolder:
    def test_everything_goes_in_the_output_folder(self, experiment, monkeypatch, tmp_path):
        parents = []

        def process_run(experiment, runState, *rest):
            parents.append(rest[-1])
            _finish(runState)

        monkeypatch.setattr(experiment, "process_run", process_run)
        experiment.main()
        assert parents == [str(tmp_path / "experiment")] * 2  # the runs' results folders go in it
        assert (tmp_path / "experiment" / "JMod_config.json").is_file()

    def test_a_missing_output_folder_is_made_with_its_parents(self, experiment, command, monkeypatch, tmp_path):
        command["output_folder"] = str(tmp_path / "new" / "my_experiment")
        monkeypatch.setattr(experiment, "process_run", lambda experiment, runState, *rest: _finish(runState))
        experiment.main()
        assert (tmp_path / "new" / "my_experiment" / "JMod_config.json").is_file()

    def test_an_empty_output_folder_is_used_as_it_is(self, experiment, monkeypatch, tmp_path):
        (tmp_path / "experiment").mkdir()
        monkeypatch.setattr(experiment, "process_run", lambda experiment, runState, *rest: _finish(runState))
        experiment.main()
        assert (tmp_path / "experiment" / "JMod_config.json").is_file()
        assert list(tmp_path.glob("experiment_*")) == []

    def test_a_folder_with_a_previous_experiment_gets_a_datestamped_sibling(self, experiment, monkeypatch, tmp_path,
                                                                             app_log):
        (tmp_path / "experiment").mkdir()
        (tmp_path / "experiment" / "JMod_config.json").write_text("earlier experiment")
        monkeypatch.setattr(experiment, "process_run", lambda experiment, runState, *rest: _finish(runState))
        experiment.main()
        assert (tmp_path / "experiment" / "JMod_config.json").read_text() == "earlier experiment"
        (sibling,) = tmp_path.glob("experiment_*")  # datestamped
        assert (sibling / "JMod_config.json").is_file()
        assert any(f"holds a previous experiment: this experiment writing to {sibling}" in r.getMessage()
                   for r in app_log)

    def test_a_folder_with_other_files_gets_jmod_results_inside(self, experiment, monkeypatch, tmp_path):
        (tmp_path / "experiment").mkdir()
        (tmp_path / "experiment" / "notes.txt").write_text("not an experiment")
        monkeypatch.setattr(experiment, "process_run", lambda experiment, runState, *rest: _finish(runState))
        experiment.main()
        assert (tmp_path / "experiment" / "JMod_Results" / "JMod_config.json").is_file()

    def test_a_taken_jmod_results_inside_is_datestamped(self, experiment, monkeypatch, tmp_path):
        (tmp_path / "experiment" / "JMod_Results").mkdir(parents=True)
        (tmp_path / "experiment" / "JMod_Results" / "JMod_config.json").write_text("earlier experiment")
        monkeypatch.setattr(experiment, "process_run", lambda experiment, runState, *rest: _finish(runState))
        experiment.main()
        (stamped,) = (tmp_path / "experiment").glob("JMod_Results_*")
        assert (stamped / "JMod_config.json").is_file()

    def test_without_an_output_folder_jmod_results_goes_in_the_data_files_folder(self, experiment, command,
                                                                                 monkeypatch, tmp_path):
        data = tmp_path / "data"
        data.mkdir()
        (data / "a.mzML").write_text("")
        command["output_folder"] = None
        command["mzml"] = [str(data / "a.mzML")]
        monkeypatch.setattr(experiment, "process_run", lambda experiment, runState, *rest: _finish(runState))
        experiment.main()
        assert (data / "JMod_Results" / "JMod_config.json").is_file()


class TestExperimentLog:
    """The log is open before the experiment is made, so it has what
    make_experiment logs and raises."""

    @pytest.fixture
    def log(self, experiment, monkeypatch, tmp_path):
        """main() run with its log written; returns the log's text."""
        from src.utils.logger import logger, set_log_filepath
        monkeypatch.setattr(run_jmod, "set_log_filepath", set_log_filepath)
        monkeypatch.setattr(run_jmod, "process_run", lambda experiment, runState, *rest: _finish(runState))
        handlers = list(logger.handlers)

        def run():
            experiment.main()
            return (tmp_path / "experiment" / "JMod_log.log").read_text()

        yield run
        for handler in [h for h in logger.handlers if h not in handlers]:
            logger.removeHandler(handler)
            handler.close()

    def test_the_decoy_channel_is_logged(self, log, command):
        command["tag"] = "PSMtag_5plex"
        assert "Decoy channel: PSMtag_5plex-" in log()

    def test_a_dropped_decoy_channel_is_logged(self, log, command):
        command.update(tag="PSMtag_5plex", channels="0,4", decoy_channel="4")
        assert "Searching PSMtag_5plex-0 alone, without a decoy channel" in log()

    def test_a_tag_that_is_not_available_is_logged(self, log, command):
        command["tag"] = "not_a_tag"
        assert "JMod stopped: Tag 'not_a_tag' not in available tags" in log()


class TestExperimentConfig:
    def test_config_lists_every_data_file_by_its_absolute_path(self, experiment, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        searched = []
        monkeypatch.setattr(experiment, "process_run",
                            lambda experiment, runState, *rest: searched.append(runState.file_name) or _finish(runState))
        experiment.main()
        written = json.loads((tmp_path / "experiment" / "JMod_config.json").read_text())
        here = tmp_path.as_posix()
        assert written["mzml"] == [f"{here}/a.mzML", f"{here}/b.mzML"]
        assert written["speclib"] == f"{here}/lib.tsv"
        assert searched == ["a.mzML", "b.mzML"]  # the runs themselves use them as given

    def test_each_runs_config_names_its_file_by_its_absolute_path(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        runState = SimpleNamespace(file_name="a.mzML", results_folder=str(tmp_path))
        run_jmod._write_run_config(default_experiment(speclib="../lib.tsv"), runState)
        written = json.loads((tmp_path / "config.json").read_text())   # at the top of the run folder
        assert written["mzml"] == f"{tmp_path.as_posix()}/a.mzML"
        assert written["speclib"] == f"{tmp_path.parent.as_posix()}/lib.tsv"

    def test_folder_is_recorded_as_its_files(self, experiment, command, monkeypatch, tmp_path):
        folder = tmp_path / "data"
        folder.mkdir()
        (folder / "c.mzML").write_text("")
        command["mzml_folder"] = str(folder)
        monkeypatch.setattr(experiment, "process_run", lambda experiment, runState, *rest: _finish(runState))
        experiment.main()
        written = json.loads((tmp_path / "experiment" / "JMod_config.json").read_text())
        assert written["mzml"][2] == f"{folder.as_posix()}/c.mzML"
        assert written["mzml_folder"] is None


class TestJModVersion:
    @staticmethod
    def _git(answers, top_level=run_jmod._JMOD_DIR):
        # A stand-in for git in a checkout at *top_level*: each command's output
        # by its first argument (or first two), None as without git
        answers = {"rev-parse --show-toplevel": top_level, "rev-parse HEAD": "abc1234def\n",
                   "rev-parse --abbrev-ref": "Multi-Run\n", **answers}
        return lambda *args: answers.get(" ".join(args[:2]), answers.get(args[0]))

    @staticmethod
    def _messages(app_log):
        return [r.getMessage() for r in app_log]

    def test_without_git_or_a_download_the_version_is_unknown(self, monkeypatch, tmp_path, app_log):
        monkeypatch.setattr(run_jmod, "_git", lambda *args: None)
        monkeypatch.setattr(run_jmod, "_version", SimpleNamespace(COMMIT="$Format:%H$", DESCRIBE="$Format:%(describe:tags)$"))
        run_jmod._log_jmod_version(str(tmp_path))
        assert any("JMod version unknown" in m for m in self._messages(app_log))

    def test_a_download_inside_another_repository_logs_its_own_commit(self, monkeypatch, tmp_path, app_log):
        # git answers for the outer repository, which is not JMod's
        monkeypatch.setattr(run_jmod, "_git", self._git({"status": " M analysis.py\n"}, top_level=str(tmp_path)))
        monkeypatch.setattr(run_jmod, "_version", SimpleNamespace(COMMIT="f00d" * 10, DESCRIBE="v2.0.0-5-gf00df00"))
        run_jmod._log_jmod_version(str(tmp_path))
        assert self._messages(app_log)[-2:] == ["JMod v2.0.0-5-gf00df00",
                                                f"Downloaded copy of commit {'f00d' * 10}: local changes cannot be checked"]
        assert list(tmp_path.iterdir()) == []  # no diff of the outer repository

    def test_off_main_the_version_comes_first_then_the_branch_and_commit(self, monkeypatch, tmp_path, app_log):
        monkeypatch.setattr(run_jmod, "_git", self._git({"status": "", "describe": "v2.0.0-3-gabc1234\n"}))
        run_jmod._log_jmod_version(str(tmp_path))
        assert self._messages(app_log)[-2:] == ["JMod v2.0.0-3-gabc1234", "Branch Multi-Run, commit abc1234def"]
        assert list(tmp_path.iterdir()) == []   # clean: no diff

    def test_on_main_only_the_version_is_logged(self, monkeypatch, tmp_path, app_log):
        monkeypatch.setattr(run_jmod, "_git", self._git({"status": "", "describe": "v2.1.0\n",
                                                         "rev-parse --abbrev-ref": "main\n"}))
        run_jmod._log_jmod_version(str(tmp_path))
        messages = self._messages(app_log)
        assert messages[-1] == "JMod v2.1.0"
        assert not any("commit" in m.lower() for m in messages)

    def test_uncommitted_changes_are_listed_and_their_diff_saved(self, monkeypatch, tmp_path, app_log):
        monkeypatch.setattr(run_jmod, "_git", self._git({
            "status": " M src/a.py\n?? src/new.py\n", "describe": "v2.0.0\n",
            "diff": "diff --git a/src/a.py b/src/a.py\n"}))
        run_jmod._log_jmod_version(str(tmp_path))
        messages = [r.getMessage() for r in app_log]
        assert any("JMod v2.0.0-dirty" in m for m in messages)
        assert any("Uncommitted changes: src/a.py, src/new.py" in m for m in messages)
        assert (tmp_path / "JMod_uncommitted.diff").read_text() == "diff --git a/src/a.py b/src/a.py\n"


class TestCombinedResults:
    def test_completed_runs_are_combined(self, experiment, monkeypatch, combined):
        def process_run(experiment, runState, *rest):
            if runState.file_name == "a.mzML":
                raise JModError("bad file")
            _finish(runState)

        monkeypatch.setattr(experiment, "process_run", process_run)
        experiment.main()
        ((run_folders, _, target_decoy_ratio, _),) = combined
        assert run_folders == {2: "b.mzML_results"}  # the failed run 1 is left out
        assert target_decoy_ratio == 1.0

    def test_nothing_is_combined_when_every_run_fails(self, experiment, monkeypatch, combined):
        def process_run(experiment, runState, *rest):
            raise JModError("bad file")

        monkeypatch.setattr(experiment, "process_run", process_run)
        experiment.main()
        assert combined == []


class TestMatchBetweenRuns:
    @pytest.fixture
    def mbr_experiment(self, experiment, command, monkeypatch):
        """The two-file experiment with --mbr, recording each run's results
        parent and use_emp_rt, and the input to build_mbr_library."""
        command["mbr"] = True
        runs, mbr_inputs = [], []

        def process_run(experiment, runState, *rest):
            runs.append((runState.file_name, rest[-1], experiment.use_emp_rt))
            _finish(runState)

        def build_mbr_library(experiment, combined_ids, first_pass_runs, *rest):
            mbr_inputs.append((combined_ids, experiment.experiment_dir))
            return SimpleNamespace(target_decoy_ratio=1.0)

        monkeypatch.setattr(experiment, "process_run", process_run)
        monkeypatch.setattr(experiment, "build_mbr_library", build_mbr_library)
        return SimpleNamespace(runs=runs, mbr_inputs=mbr_inputs)

    def test_first_pass_goes_in_first_pass_and_the_final_pass_keeps_normal_names(
            self, experiment, mbr_experiment, combined, tmp_path):
        experiment.main()
        experiment_dir = str(tmp_path / "experiment")
        first_pass = os.path.join(experiment_dir, "first_pass")
        assert mbr_experiment.runs == [("a.mzML", first_pass, False), ("b.mzML", first_pass, False),
                                       ("a.mzML", experiment_dir, True), ("b.mzML", experiment_dir, True)]
        assert [args[1] for args in combined] == [first_pass, experiment_dir]
        # built from the first pass, into the experiment folder itself
        assert mbr_experiment.mbr_inputs == [("combined IDs", experiment_dir)]
        assert not (tmp_path / "experiment" / "mbr_library").exists()

    def test_the_mbr_library_is_built_with_a_tag_that_has_no_decoy_channel(self, experiment, monkeypatch):
        """The MBR pass reads the input library again, so it is read with the tag
        without the channel JMod invented, which no library is tagged with; the
        entries are then tagged with the tag that has it."""
        from src.models.experiment import make_experiment
        made = make_experiment(options(tag="PSMtag_5plex", channels="0,4,8,12", decoy_channel="auto"), "dir")

        read_with, tagged_with = [], []
        monkeypatch.setattr(experiment, "write_mbr_library",
                            lambda experiment, combined_ids, runs: "path")
        monkeypatch.setattr(experiment, "load_library",
                            lambda path, mass_tag, *rest, **kw: read_with.append(mass_tag) or (None, False, None))
        monkeypatch.setattr(experiment, "prepare_library",
                            lambda experiment, *rest: tagged_with.append(experiment.mass_tag))
        experiment.build_mbr_library(made, "ids", {}, "memmap_dir")

        assert read_with[0].decoy_channel is None
        assert read_with[0].channel_names == ["0", "4", "8", "12"]
        assert "PSMtag_5plex-16" in read_with[0].mass_dict       # the tag's own 16, not the decoy
        assert tagged_with[0].decoy_channel == "16"              # the tag with the decoy channel
        assert tagged_with[0].channel_names == ["0", "4", "8", "12", "16"]

    def test_the_mbr_librarys_entries_are_read_with_a_tag_that_has_no_decoy_channel(self, monkeypatch):
        """write_mbr_library reads the input library as build_library does."""
        from src.models.experiment import make_experiment
        made = make_experiment(options(tag="PSMtag_5plex", channels="0,4,8,12", decoy_channel="auto"), "dir")
        read_with = []

        def load_library(path, mass_tag, mod_edits, mods):
            read_with.append((mass_tag, mod_edits, mods))
            raise JModError("read")                              # the rest needs a library

        monkeypatch.setattr(run_jmod, "first_pass_decoy_ids", lambda runs, fdr: None)
        monkeypatch.setattr(run_jmod, "_mbr_library_rts", lambda experiment, ids, decoy_ids: None)
        monkeypatch.setattr(run_jmod, "load_library", load_library)
        with pytest.raises(JModError, match="read"):
            run_jmod.write_mbr_library(made, "ids", {})
        ((mass_tag, mod_edits, mods),) = read_with
        assert mass_tag is made.mass_tag_without_decoy and mass_tag.decoy_channel is None
        assert mod_edits is made.mod_edits and mods is made.mods

    def test_single_file_skips_mbr(self, experiment, command, mbr_experiment, monkeypatch, app_log, tmp_path):
        command["mzml"] = ["a.mzML"]
        experiment.main()
        assert mbr_experiment.runs == [("a.mzML", str(tmp_path / "experiment"), False)]
        assert any("skipping match between runs" in r.getMessage() for r in app_log)


@pytest.fixture(params=["new", "old"])
def finished(request, monkeypatch, tmp_path, combined):
    """A finished experiment's folder with runs a and b, for --make_library and
    --combine_results; the library step recorded instead of run.  Tests add
    the experiment's files.  Its runs are written as JMod writes them now, and
    as older JMod did, into each run's outputs/ folder with a longer params.txt."""
    monkeypatch.setattr(run_jmod, "set_log_filepath", lambda path: None)
    monkeypatch.setattr(run_jmod, "_log_jmod_version", lambda experiment_dir: None)
    library_inputs = []
    monkeypatch.setattr(run_jmod, "write_mbr_library",
                        lambda experiment, ids, runs: library_inputs.append((ids, experiment.speclib))
                        or os.path.join(experiment.experiment_dir, run_jmod.MBR_LIBRARY))
    experiment_dir = tmp_path / "experiment"
    library = tmp_path / "lib.tsv"
    library.write_text("")  # only its existence is checked; loading it is stubbed
    for run in ("a", "b"):
        folder = experiment_dir / f"{run}_results"
        if request.param == "old":
            folder = folder / "outputs"
            ids, params = "all_IDs_filtered.parquet", "Args\nppm: 10\n\nConfig\ntarget_decoy_ratio: 0.95\n"
        else:
            ids, params = "all_precursors.parquet", f"file_name: {run}.mzML\ntarget_decoy_ratio: 0.95\n"
        folder.mkdir(parents=True)
        (folder / ids).write_text("")  # combine_runs is stubbed
        (folder / "config.json").write_text(json.dumps({"speclib": str(library), "mzml": f"{run}.mzML"}))
        (folder / "params.txt").write_text(params)
    return SimpleNamespace(dir=experiment_dir, library=library, library_inputs=library_inputs,
                           combined=combined)


class TestMbrPlots:
    """The MBR library's RT alignment plots: pages of mbr.pdf in the experiment
    folder at --output_level 3, and not drawn at all below it."""

    @pytest.fixture
    def drawn(self, monkeypatch):
        calls = []

        def mbr_library_rts(ids, fdr, pdf=None, decoy_ids=None):
            calls.append(pdf is not None)
            if pdf is not None:
                import matplotlib.pyplot as plt
                fig = plt.figure()
                pdf.savefig(fig)
                plt.close(fig)
            return "rts"

        monkeypatch.setattr(run_jmod, "mbr_library_rts", mbr_library_rts)
        return calls

    def test_not_drawn_below_output_level_3(self, drawn, tmp_path):
        experiment = default_experiment(experiment_dir=str(tmp_path), output_level=1)
        assert run_jmod._mbr_library_rts(experiment, "ids", None) == "rts"
        assert drawn == [False] and os.listdir(tmp_path) == []

    def test_at_output_level_3_they_are_mbr_pdf(self, drawn, tmp_path):
        experiment = default_experiment(experiment_dir=str(tmp_path), output_level=3)
        assert run_jmod._mbr_library_rts(experiment, "ids", None) == "rts"
        assert drawn == [True] and os.listdir(tmp_path) == [run_jmod.MBR_PLOTS]

    def test_an_earlier_one_is_kept(self, drawn, tmp_path):
        (tmp_path / run_jmod.MBR_PLOTS).write_text("earlier")
        run_jmod._mbr_library_rts(default_experiment(experiment_dir=str(tmp_path), output_level=3), "ids", None)
        assert (tmp_path / run_jmod.MBR_PLOTS).read_text() == "earlier"
        assert len(list(tmp_path.glob("mbr_*.pdf"))) == 1


def _make_library(experiment_dir, *argv):
    """run_make_library for --make_library *experiment_dir*, and *argv* typed too."""
    run_jmod.run_make_library(*parse_options.parse_args(["--make_library", str(experiment_dir), *argv]))


class TestMakeLibrary:
    """--make_library builds a finished experiment's MBR library, without searching."""

    def test_the_experiments_combined_ids_are_used(self, finished, monkeypatch):
        import polars as pl
        ids = pl.DataFrame({"untag_prec": ["AAA_2"], "run_idx": [1]})
        ids.write_parquet(finished.dir / "combined_filtered_IDs.parquet")
        run_jmod.main(["--make_library", str(finished.dir)])
        assert finished.combined == []  # nothing recombined
        assert [i.equals(ids) for i, _ in finished.library_inputs] == [True]
        assert not (finished.dir / "mbr_library").exists()  # the library goes in the experiment folder

    def test_an_older_experiment_is_combined_first_from_its_runs(self, finished):
        # No JMod_config.json and no experiment report: the settings are a run's,
        # the runs go by name, and the ratio is the library's from params.txt
        _make_library(finished.dir)
        (run_folders, experiment_dir, ratio, _), = finished.combined
        assert run_folders == {1: str(finished.dir / "a_results"), 2: str(finished.dir / "b_results")}
        assert (experiment_dir, ratio) == (str(finished.dir), 0.95)
        assert finished.library_inputs == [("combined IDs", str(finished.library).replace("\\", "/"))]

    def test_runs_are_numbered_in_the_order_of_the_data_files(self, finished):
        (finished.dir / "JMod_config.json").write_text(json.dumps({"speclib": str(finished.library),
                                                                  "mzml": ["b.mzML", "a.mzML"]}))
        _make_library(finished.dir)
        (run_folders, *_), = finished.combined
        assert run_folders == {1: str(finished.dir / "b_results"), 2: str(finished.dir / "a_results")}

    def test_a_moved_library_is_given_on_the_command_line(self, finished, tmp_path):
        moved = tmp_path / "moved.tsv"
        moved.write_text("")
        _make_library(finished.dir, "-l", str(moved))
        assert [speclib for _, speclib in finished.library_inputs] == [str(moved).replace("\\", "/")]

    def test_a_missing_library_stops_before_anything_is_combined(self, finished):
        finished.library.unlink()
        with pytest.raises(JModError, match="Spectral library not found"):
            _make_library(finished.dir)
        assert finished.combined == [] and not (finished.dir / "mbr_library").exists()


class TestProcessRunReport:
    """process_run ends every run, finished or failed, with its report page."""

    def _run(self, monkeypatch, tmp_path, search):
        written = []
        monkeypatch.setattr(run_jmod, "_search_run", search)
        monkeypatch.setattr(run_jmod, "_write_run_config", lambda experiment, runState: None)
        monkeypatch.setattr(run_jmod.run_report, "write_run_report",
                            lambda runState, finished: written.append((runState.results_folder, finished)))
        data = tmp_path / "a.mzML"
        data.write_text("")
        runState = run_jmod.RunState()
        runState.file_name = str(data)
        return runState, written

    def test_a_finished_run(self, monkeypatch, tmp_path):
        runState, written = self._run(monkeypatch, tmp_path, lambda *args: None)
        run_jmod.process_run(default_experiment(temp_folder=str(tmp_path / "tmp")), runState, None,
                             str(tmp_path / "out"))
        assert written == [(runState.results_folder, True)]

    def test_a_failed_run_still_gets_one(self, monkeypatch, tmp_path):
        def search(*args):
            raise JModError("stopped")
        runState, written = self._run(monkeypatch, tmp_path, search)
        with pytest.raises(JModError, match="stopped"):
            run_jmod.process_run(default_experiment(temp_folder=str(tmp_path / "tmp")), runState, None,
                                 str(tmp_path / "out"))
        assert written == [(runState.results_folder, False)]


class TestCreateResultsFolder:
    def test_unexplained_folder_error_is_raised(self, monkeypatch, tmp_path):
        # A FileNotFoundError that is neither a missing parent nor a long path
        def mkdir(*args):
            raise FileNotFoundError("something else")

        monkeypatch.setattr(run_jmod.os, "mkdir", mkdir)
        with pytest.raises(JModError, match="Error Creating Results Folder"):
            run_jmod._create_results_folder("data/a.mzML", str(tmp_path))

    def test_named_after_the_data_file_only(self, monkeypatch, tmp_path):
        folder = run_jmod._create_results_folder("data/a.mzML", str(tmp_path))
        assert os.path.basename(folder) == "a_results"


class TestCombineResults:
    """--combine_results combines a finished experiment's runs again, without the library."""

    def test_the_runs_are_combined_again_even_with_combined_ids(self, finished, monkeypatch):
        (finished.dir / "combined_filtered_IDs.parquet").write_text("an earlier combination")
        run_jmod.main(["--combine_results", str(finished.dir)])
        (run_folders, experiment_dir, ratio, _), = finished.combined
        assert run_folders == {1: str(finished.dir / "a_results"), 2: str(finished.dir / "b_results")}
        assert (experiment_dir, ratio) == (str(finished.dir), 0.95)

    def test_no_library_is_read_or_made(self, finished):
        finished.library.unlink()  # the library the runs were searched with is not needed
        run_jmod.run_combine_results(parse_options.parse_args(["--combine_results", str(finished.dir)])[0])
        assert len(finished.combined) == 1
        assert finished.library_inputs == [] and not (finished.dir / "mbr_library").exists()


class TestLoadLibrary:
    def test_an_unknown_modification_without_a_tag_raises(self, monkeypatch):
        monkeypatch.setattr(run_jmod.spec_lib, "loadSpecLib",
                            lambda lib_file, mods, mod_edits, keep_decoys: (None, True, 150.0, "Foo"))
        with pytest.raises(JModError, match=r"no mass for \(Foo\).*--define_mod Foo,MASS"):
            run_jmod.load_library("lib.tsv", None, None, {})


class TestPretaggedLibrary:
    """A library labelled with one channel of a tag, searched with other channels
    of it: the library's channel (searched or not) is found, and the library is
    relabelled to the channels searched."""
    TAG = "PSMtag_9plex"
    PEPTIDES = ["PEPTIDEK", "ELVISLIVESK", "AAGGSSDDK"]

    @classmethod
    def _untagged(cls):
        """A new untagged library of three peptides (tag_library consumes its input)."""
        entries = {}
        for seq in cls.PEPTIDES:
            frags = {"y3_1": [350.2, 1.0], "b2_1": [200.1, 0.5], "y4_1": [450.3, 0.7]}
            spectrum, ordered_frags = frag_to_peak(frags, return_frags=True)
            prec_mz = (mass.fast_mass(seq) + 2 * 1.00727647) / 2
            entries[(seq, 2.0)] = {"mod_seq": seq, "seq": seq, "prec_mz": prec_mz, "prec_z": 2.0, "iRT": 10.0,
                                   "frags": frags, "spectrum": spectrum, "ordered_frags": ordered_frags,
                                   "UniprotID": "P1", "protein_group": "P1"}
        return SpectrumLibraryStore.from_dict(entries)

    @classmethod
    def _labelled_with_channel_0(cls, tmp_path):
        """The path of a library as someone would have made it, labelled with channel 0 only."""
        library = tag_library(cls._untagged(), set_config_tag(available_tags, cls.TAG, "0"))
        path = tmp_path / "lib_d0.parquet"
        library.to_diann_df().write_parquet(path)
        return str(path)

    @classmethod
    def _searched(cls, monkeypatch, tmp_path, channels):
        """The searched library for *channels* of the tag, built as run_experiment builds it."""
        library_path = cls._labelled_with_channel_0(tmp_path)
        experiment = make_experiment(options(tag=cls.TAG, channels=channels, decoy_channel="auto"))
        targets, tagged, source_channel = run_jmod.load_library(library_path, experiment.mass_tag_without_decoy, None,
                                                                experiment.mods)
        searched = run_jmod.prepare_library(experiment, targets, str(tmp_path / "mmap"), tagged, source_channel)
        return experiment, tagged, source_channel, searched

    @classmethod
    def _by_channel(cls, library, channel):
        """{untagged sequence: prec_mz} of the library's targets carrying *channel*."""
        marker = f"({cls.TAG}-{channel})"
        return {seq.replace(marker, ""): mz
                for seq, mz in zip(library.mod_seq[:library.n_targets], library.prec_mz[:library.n_targets])
                if marker in seq}

    def test_the_librarys_channel_is_found_though_it_is_not_searched(self, monkeypatch, tmp_path):
        _, tagged, source_channel, _ = self._searched(monkeypatch, tmp_path, "2")
        assert tagged and source_channel == f"{self.TAG}-0"

    def test_searching_channel_2_only_gives_the_channel_2_library(self, monkeypatch, tmp_path):
        experiment, _, _, searched = self._searched(monkeypatch, tmp_path, "2")
        assert experiment.mass_tag.channel_names == ["2"] and experiment.mass_tag.decoy_channel is None
        reference = tag_library(self._untagged(), set_config_tag(available_tags, self.TAG, "2"))
        got, expected = self._by_channel(searched, "2"), self._by_channel(reference, "2")
        assert set(got) == set(expected) == set(self.PEPTIDES)
        # not exact: the library was tagged with channel 0, and stored in float32
        assert [got[seq] for seq in self.PEPTIDES] == pytest.approx([expected[seq] for seq in self.PEPTIDES], abs=1e-3)
        assert not self._by_channel(searched, "0")               # the library's own channel is not searched

    def test_two_channels_neither_the_librarys_each_get_every_peptide(self, monkeypatch, tmp_path):
        experiment, _, _, searched = self._searched(monkeypatch, tmp_path, "2,6")
        reference = tag_library(self._untagged(), set_config_tag(available_tags, self.TAG, "2,6"))
        for channel in ("2", "6"):
            got, expected = self._by_channel(searched, channel), self._by_channel(reference, channel)
            assert set(got) == set(self.PEPTIDES)
            assert [got[seq] for seq in self.PEPTIDES] == pytest.approx([expected[seq] for seq in self.PEPTIDES],
                                                                        abs=1e-3)
        # the decoy channel is searched like the others: a channel the library does not carry
        assert experiment.mass_tag.decoy_channel == "10" and set(self._by_channel(searched, "10")) == set(self.PEPTIDES)

    def test_a_tag_far_from_every_channel_is_refused(self, monkeypatch, tmp_path):
        """A library tagged with something that is not this tag: its mass is no channel's."""
        library_path = self._labelled_with_channel_0(tmp_path)
        experiment = make_experiment(options(tag="mTRAQ", channels=None))
        with pytest.raises(JModError, match="it is not this tag"):
            run_jmod.load_library(library_path, experiment.mass_tag_without_decoy, None, experiment.mods)


class TestInspectLibrary:
    def test_the_report_is_logged(self, monkeypatch, app_log):
        from tests.models.spec_lib.test_library_store import FIXTURE_DIR
        run_jmod.main(["--inspect_library", os.path.join(FIXTURE_DIR, "library_edgecases.tsv")])
        messages = [r.getMessage() for r in app_log]
        assert any(m.startswith("Modification") for m in messages)
        assert not _errors(app_log)


class TestHitsToArrow:
    """hits_to_arrow must give the table main_search wrote when fit_to_lib2
    returned rows: a polars frame built from those rows."""

    @staticmethod
    def _hits(timeplex):
        import numpy as np
        from src.spectral_fitting import SpectrumHits
        hits = []
        for s, n in enumerate((3, 1, 2)):
            seg = np.array([0, 2, 2, 5][:n + 1]) if n > 1 else np.array([0, 0])  # includes empty segments
            m = int(seg[-1])
            hits.append(SpectrumHits(
                coeff=np.array([np.nan, 0.1, 3.3][:n]) * (s + 1),
                spec_id=10 + s, ms1_spec_id=20 + s,
                seq=[f"PEP{s}{k}" for k in range(n)],
                z=np.array([2.0, 3.0, 1.0][:n]),
                time_channel=np.array([0.0, 4.0, 8.0][:n]) if timeplex else None,
                window_mz=500.25 + s, rt=12.5 + s,
                prec_im=np.array([np.nan, 0.9, 1.1][:n]),
                features=np.arange(n * 26, dtype=np.float64).reshape(n, 26) / 7 + 1e-40,
                frag_codes=np.arange(m, dtype=np.int32),
                frag_errors=np.linspace(-1e-5, 1e-5, m), frag_mz=np.linspace(100, 900, m),
                frag_int=np.linspace(0, 1, m), obs_int=np.linspace(5, 9, m),
                frag_offsets=seg,
                unique_frag_mz=np.linspace(100, 200, m), unique_obs_int=np.linspace(1, 2, m),
                unique_offsets=seg,
                file_name="run.mzML",
                protein=["NA", None, "P1"][:n] if s != 1 else ["NA"],
                is_decoy=np.arange(n) >= 1))
        return hits

    @staticmethod
    def _rows(hits):
        rows = []
        for h in hits:
            for k in range(len(h.coeff)):
                a, b = h.frag_offsets[k], h.frag_offsets[k + 1]
                ua, ub = h.unique_offsets[k], h.unique_offsets[k + 1]
                rows.append([h.coeff[k], h.spec_id, h.ms1_spec_id, h.seq[k], h.z[k]]
                            + ([h.time_channel[k]] if h.time_channel is not None else [])
                            + [h.window_mz, h.rt, h.prec_im[k], *h.features[k],
                               h.frag_codes[a:b], h.frag_errors[a:b], h.frag_mz[a:b], h.frag_int[a:b],
                               h.obs_int[a:b], h.unique_frag_mz[ua:ub], h.unique_obs_int[ua:ub],
                               h.file_name, h.protein[k], bool(h.is_decoy[k])])
        return rows

    @pytest.mark.parametrize("timeplex", [False, True])
    def test_matches_polars_construction_from_rows(self, timeplex):
        import io
        import polars as pl
        import pyarrow.parquet as pq
        from src.spectral_fitting import hits_to_arrow
        from src.utils.io.read_output import get_parquet_schema
        schema = get_parquet_schema(timeplex=timeplex)
        pa_schema = pl.DataFrame(schema=schema).to_arrow().schema
        hits = self._hits(timeplex)
        rows = self._rows(hits)

        # Compared as the Parquet main_search writes, not as in-memory Arrow:
        # polars sets the unused padding bits of a validity bitmap, pyarrow
        # does not, and only the in-memory bytes differ for that
        def parquet_bytes(table):
            sink = io.BytesIO()
            pq.write_table(table, sink)
            return sink.getvalue()

        expected = pl.DataFrame({c: [row[i] for row in rows] for i, c in enumerate(schema)},
                                schema=schema).to_arrow()
        assert parquet_bytes(hits_to_arrow(hits, pa_schema)) == parquet_bytes(expected)


def test_merge_main_search_concatenates_batches_in_order_and_deletes_them(tmp_path):
    """The batches, in the run's temp folder, end up merged in the results
    folder, and nothing is left behind in the temp folder."""
    import polars as pl
    import pyarrow.parquet as pq
    temp = tmp_path / "temp"
    results = tmp_path / "results"
    temp.mkdir()
    results.mkdir()
    batches = []
    for b in range(3):
        f = temp / f"decoylibsearch_coeffs_batch{b}.parquet"
        # an empty batch (no hits), and batches of several row groups
        df = pl.DataFrame({"spec_id": list(range(10 * b, 10 * b + 4 * b)),
                           "frag_mz": [[1.0, 2.0]] * (4 * b)},
                          schema={"spec_id": pl.Int64, "frag_mz": pl.List(pl.Float64)})
        df.write_parquet(f, row_group_size=3)
        batches.append(str(f))
    merged = results / run_jmod.SEARCH_CANDIDATES
    run_jmod.merge_main_search(batches, str(merged))
    out = pl.read_parquet(merged)
    assert out["spec_id"].to_list() == [10, 11, 12, 13, 20, 21, 22, 23, 24, 25, 26, 27]
    assert out["frag_mz"].to_list()[0] == [1.0, 2.0]
    assert pq.ParquetFile(merged).metadata.num_row_groups == 5  # 3+1 and 3+3+2, as written
    assert list(temp.iterdir()) == []
    assert not os.path.exists(str(merged) + ".partial")


# ---- score_and_report ----


def _score_and_report(monkeypatch, search_file, spectra, library, mass_tag=None, full_output=True):
    """run_jmod.score_and_report on *search_file*, as process_run calls it, the
    run's folder two levels up from it, by default at --output_level 2 (so
    all_precursors_full.parquet too).  The tests stub get_large_prec; merging the
    batches back is not what they test: it is recorded instead, and the list of
    its calls returned."""
    from src import run_jmod
    merged = []
    monkeypatch.setattr(run_jmod, "merge_main_search", lambda *args: merged.append(args))
    run_state = types.SimpleNamespace(results_folder=os.path.dirname(os.path.dirname(str(search_file))),
                                      opt_ms1_tol=20e-6, opt_ms2_tol=10e-6, opt_rt_tol=1.0, opt_im_precision=0.01,
                                      opt_im_accuracy=None, target_decoy_ratio=1.0)
    experiment = default_experiment(output_level=2 if full_output else 1, mass_tag=mass_tag)
    run_jmod.score_and_report(experiment, run_state, [str(search_file)], spectra, library, None, 1.0)
    return merged


@pytest.mark.parametrize("full_output", [True, False])
def test_score_and_report_creates_output_files(tmp_path, monkeypatch, full_output):
    dummy_file = tmp_path / "input.mzML"
    dummy_file.write_text("dummy")  # create file

    spectra = None
    library = None

    # get_large_prec's four outputs: the kept rows (one per precursor), their list
    # columns, and the main-search rows MS1 quant reads, over a real batch parquet
    fdc = pd.DataFrame({
        "seq": ["AAAA", "BBBB"],
        "z": [2.0, 2.0],
        "rt": [10.0, 20.0],
        "mz": [500.0, 600.0],
        "rt_error": [0.1, -0.2],
        "mz_error": [5, -10],
        "gof_stats": [0.1, 0.2],
        "scribe_scores": [1, 2],
        "max_matched_residuals": [0.5, 0.8],
        "manhattan_distances": [5, 6],
        "frac_lib_int": [1, 1],
        "file_name": ["f", "f"],
        "time_channel": [0, 0],
        "silac_channel": [np.nan, np.nan],
        "is_decoy": [False, False],
        "stripped_seq": ["AAAA", "BBBB"],
        "__fdc_idx": [0, 1],
    })
    fdc_list_cols = pl.DataFrame({
        "__fdc_idx": [0, 1],
        "frag_errors": [[1.0, 2.0], [2.0, 3.0]],
        "frag_mz": [[100.0, 200.0], [150.0]],
        "frag_int": [[1.0, 2.0], [3.0]],
    })
    batch = tmp_path / "decoylibsearch_coeffs_batch0.parquet"
    dc_cols = ["seq", "z", "coeff", "rt", "Ms1_spec_id", "spec_id"]
    pl.DataFrame({"seq": ["AAAA", "BBBB"], "z": [2.0, 2.0], "coeff": [1.0, 2.0], "rt": [10.0, 20.0],
                  "Ms1_spec_id": [1, 2], "spec_id": [1, 2]}).write_parquet(batch)
    dc = MainSearchRows(MainSearchFiles([str(batch)]), dc_cols, ["seq", "z"])
    monkeypatch.setattr("src.run_jmod.get_large_prec",
                        lambda *args, **kwargs: (None, fdc, dc, fdc_list_cols))

    monkeypatch.setattr("src.fdr.score_run.score_precursors",
                        lambda fdc, *args, **kwargs: fdc.assign(
                            PredVal=[0.5, 0.7],
                            Qvalue=[0.01, 0.02],
                        ))

    monkeypatch.setattr("src.ms1_quant.ms1_quant",
                        lambda experiment, runState, dat, *args, **kwargs: dat.assign(
                            plex_Area=[100.0, 0.0], plex_bg=[5.0, 5.0],
                            plex_snr=[20.0, 0.0], plexfitMS1_p=[0.9, 0.1],
                            # no MS1 fit window
                            plexfittrace_spec_all=[None, None],
                            plexfittrace_all=[None, None], ms1_apex_scan=[0, 0]))

    monkeypatch.setattr("src.fdr.fdr_protein.assign_protein_groups",
                        lambda df, *args: df.assign(protein="P12345", protein_group="P12345"))
    monkeypatch.setattr("src.fdr.fdr_protein.protein_run_qvalues",
                        lambda df, *args: pd.Series(1.0, index=df.index))

    merged = _score_and_report(monkeypatch, dummy_file, spectra, library, full_output=full_output)

    for fname in ["all_precursors.parquet", "filtered_IDs.parquet"]:
        assert (tmp_path.parent / fname).exists()
    # Label-free: each precursor's own PredVal and Qvalue
    written = pd.read_parquet(tmp_path.parent / "all_precursors.parquet")
    assert written["Qvalue"].tolist() == [0.01, 0.02] and written["PredVal"].tolist() == [0.5, 0.7]
    # The main search's candidates only with full output
    if not full_output:
        assert merged == []
        return
    assert [os.path.basename(args[1]) for args in merged] == [run_jmod.SEARCH_CANDIDATES]
    # all_precursors_full.parquet has every column the ID tables have, and the rest: gauss_r2_joint,
    # and MS1_quality (NaN outside the filtered IDs)
    every_row = pd.read_parquet(tmp_path.parent / "all_precursors_full.parquet")
    for table in ("all_precursors.parquet", "filtered_IDs.parquet"):
        columns = pd.read_parquet(tmp_path.parent / table).columns
        assert "MS1_quality" in columns and set(columns) <= set(every_row.columns)
    assert "gauss_r2_joint" in every_row.columns


def test_score_and_report_flags_and_filters_the_decoy_channel(tmp_path, monkeypatch):
    """The tag's empty channel is scored like any other, so it is in
    all_precursors with is_decoy_channel set, but it is never an identification:
    out of the filtered IDs, which is what the combined results and the MBR
    library are built from."""
    from src.mass_tags import available_tags

    mass_tag = available_tags["PSMtag_5plex"].select_channels(["0", "4"]).with_decoy_channel()
    assert mass_tag.decoy_channel == "8"
    seqs = [f"(PSMtag_5plex-{c})AAAA" for c in (0, 8)] + [f"(PSMtag_5plex-{c})BBBB" for c in (0, 8)]

    dummy_file = tmp_path / "input.mzML"
    dummy_file.write_text("dummy")

    # get_large_prec's four outputs, the main-search rows over a real batch parquet
    fdc = pd.DataFrame({
        "seq": seqs,
        "z": [2.0] * 4,
        "rt": [10.0] * 4,
        "mz": [500.0] * 4,
        "rt_error": [0.1] * 4,
        "mz_error": [5] * 4,
        "gof_stats": [0.1] * 4,
        "scribe_scores": [1] * 4,
        "max_matched_residuals": [0.5] * 4,
        "manhattan_distances": [5] * 4,
        "frac_lib_int": [1] * 4,
        "file_name": ["f"] * 4,
        "time_channel": [0] * 4,
        "silac_channel": [np.nan] * 4,
        "is_decoy": [False] * 4,
        "stripped_seq": ["AAAA", "AAAA", "BBBB", "BBBB"],
        "__fdc_idx": [0, 1, 2, 3],
    })
    fdc_list_cols = pl.DataFrame({
        "__fdc_idx": [0, 1, 2, 3],
        "frag_errors": [[1.0, 2.0]] * 4,
        "frag_mz": [[200.0, 300.0]] * 4,
        "frag_int": [[1.0, 2.0]] * 4,
    })
    batch = tmp_path / "decoylibsearch_coeffs_batch0.parquet"
    dc_cols = ["seq", "z", "coeff", "rt", "Ms1_spec_id", "spec_id"]
    pl.DataFrame({"seq": seqs, "z": [2.0] * 4, "coeff": [1.0] * 4, "rt": [10.0] * 4,
                  "Ms1_spec_id": [1] * 4, "spec_id": [1] * 4}).write_parquet(batch)
    dc = MainSearchRows(MainSearchFiles([str(batch)]), dc_cols, ["seq", "z"])
    monkeypatch.setattr("src.run_jmod.get_large_prec",
                        lambda *args, **kwargs: (None, fdc, dc, fdc_list_cols))
    # A 2-channel tag: the plex sets are scored, every row (the decoy channel's
    # too) getting its set's PredVal and Qvalue.  The scoring needs spectra; not
    # what this tests
    monkeypatch.setattr("src.fdr.score_run._plex_set_scores",
                        lambda rows, *args, **kwargs: (pd.Series(0.9, index=rows.index),
                                                       pd.Series(0.001, index=rows.index)))
    monkeypatch.setattr("src.ms1_quant.ms1_quant",
                        lambda experiment, runState, dat, *args, **kwargs: dat.assign(
                            plex_Area=100.0, plex_bg=5.0, plex_snr=20.0,
                            plexfitMS1_p=0.9, plexfittrace_spec_all=None,
                            plexfittrace_all=None, ms1_apex_scan=0))
    # The channel FDR needs spectra; not what this tests
    monkeypatch.setattr("src.fdr.fdr_channel.run_channel_fdr", lambda *args, **kwargs: None)
    monkeypatch.setattr("src.fdr.fdr_protein.assign_protein_groups",
                        lambda df, *args: df.assign(protein="P12345", protein_group="P12345"))
    monkeypatch.setattr("src.fdr.fdr_protein.protein_run_qvalues",
                        lambda df, *args: pd.Series(1.0, index=df.index))

    _score_and_report(monkeypatch, dummy_file, None, None, mass_tag=mass_tag)

    all_ids = pd.read_parquet(tmp_path.parent / "all_precursors_full.parquet")
    assert dict(zip(all_ids["channel"], all_ids["is_decoy_channel"])) == {0: False, 8: True}
    filtered = pd.read_parquet(tmp_path.parent / "filtered_IDs.parquet")
    assert filtered["channel"].tolist() == [0, 0]
    assert "is_decoy_channel" in pd.read_parquet(tmp_path.parent / "all_precursors.parquet").columns


def test_score_and_report_gives_the_channel_fdr_the_decoy_channel_fit(tmp_path, monkeypatch):
    """With a decoy channel, MS1 quant runs twice: the run's quant (real channels
    only) into the outputs, and a pass with the decoy channel fitted into the
    channel FDR's IDs, so the decoy channel has MS1 evidence there."""
    from src.mass_tags import available_tags
    mass_tag = available_tags["PSMtag_5plex"].select_channels(["0", "4"]).with_decoy_channel()
    seqs = [f"(PSMtag_5plex-{c})AAAA" for c in (0, 4, 8)]
    dummy_file = tmp_path / "input.mzML"
    dummy_file.write_text("dummy")
    fdc = pd.DataFrame({
        "seq": seqs, "z": [2.0] * 3, "rt": [10.0] * 3, "mz": [500.0, 502.0, 504.0], "rt_error": [0.1] * 3,
        "mz_error": [5] * 3, "gof_stats": [0.1] * 3, "scribe_scores": [1] * 3, "max_matched_residuals": [0.5] * 3,
        "manhattan_distances": [5] * 3, "frac_lib_int": [1] * 3, "file_name": ["f"] * 3, "time_channel": [0] * 3,
        "silac_channel": [np.nan] * 3, "is_decoy": [False] * 3, "stripped_seq": ["AAAA"] * 3, "__fdc_idx": [0, 1, 2],
    })
    fdc_list_cols = pl.DataFrame({"__fdc_idx": [0, 1, 2], "frag_errors": [[1.0, 2.0]] * 3,
                                  "frag_mz": [[200.0, 300.0]] * 3, "frag_int": [[1.0, 2.0]] * 3})
    batch = tmp_path / "decoylibsearch_coeffs_batch0.parquet"
    pl.DataFrame({"seq": seqs, "z": [2.0] * 3, "coeff": [1.0] * 3, "rt": [10.0] * 3,
                  "Ms1_spec_id": [1] * 3, "spec_id": [1] * 3}).write_parquet(batch)
    dc = MainSearchRows(MainSearchFiles([str(batch)]), ["seq", "z", "coeff", "rt", "Ms1_spec_id", "spec_id"],
                        ["seq", "z"])
    monkeypatch.setattr("src.run_jmod.get_large_prec", lambda *args, **kwargs: (None, fdc, dc, fdc_list_cols))
    monkeypatch.setattr("src.fdr.score_run._plex_set_scores",
                        lambda rows, *args, **kwargs: (pd.Series(0.9, index=rows.index),
                                                       pd.Series(0.001, index=rows.index)))
    calls = []

    def quant(experiment, runState, dat, *args, with_decoy_channel=False, **kwargs):
        calls.append(with_decoy_channel)
        # the decoy channel has a fit only in the pass that fits it
        p = [0.9, 0.8, 0.4 if with_decoy_channel else 0.0]
        return dat.assign(plex_Area=100.0, plex_bg=5.0, plex_snr=20.0, plexfitMS1=1.0, plexfitMS1_p=p,
                          plexfittrace_spec_all=None, plexfittrace_all=None, ms1_apex_scan=0)

    seen = {}

    def run_channel_fdr(ids, *args, **kwargs):
        seen["ids"] = ids.copy()

    monkeypatch.setattr("src.ms1_quant.ms1_quant", quant)
    monkeypatch.setattr("src.fdr.fdr_channel.run_channel_fdr", run_channel_fdr)
    monkeypatch.setattr("src.fdr.fdr_protein.assign_protein_groups",
                        lambda df, *args: df.assign(protein="P12345", protein_group="P12345"))
    monkeypatch.setattr("src.fdr.fdr_protein.protein_run_qvalues",
                        lambda df, *args: pd.Series(1.0, index=df.index))

    _score_and_report(monkeypatch, dummy_file, None, None, mass_tag=mass_tag)

    assert calls == [False, True]
    by_channel = dict(zip(seen["ids"]["channel"], seen["ids"]["plexfitMS1_p"]))
    assert by_channel == {0: 0.9, 4: 0.8, 8: 0.4}
    written = pd.read_parquet(tmp_path.parent / "all_precursors_full.parquet")
    assert dict(zip(written["channel"], written["plexfitMS1_p"])) == {0: 0.9, 4: 0.8, 8: 0.0}


def test_score_and_report_plexset_scoring_reads_the_main_search_rows(tmp_path, monkeypatch):
    """With 2 or more real channels the plex sets are scored, and the elution
    features read the per-scan coefficients.  get_large_prec hands
    those over as a MainSearchRows reader, not a frame: score_and_report must
    read them for the scored precursors (it once passed the reader on, and every
    tagged run failed in channel_traces).  The real set_features runs here; only
    the model fit is replaced."""
    from types import SimpleNamespace
    from src.fdr import fdr_plexset
    from src.mass_tags import available_tags

    mass_tag = available_tags["PSMtag_5plex"].select_channels(["0", "4"]).with_decoy_channel()
    seqs = [f"(PSMtag_5plex-{c})AAAA" for c in (0, 4, 8)]

    dummy_file = tmp_path / "input.mzML"
    dummy_file.write_text("dummy")
    fdc = pd.DataFrame({
        "seq": seqs, "z": [2.0] * 3, "rt": [10.0] * 3, "mz": [500.0, 502.0, 504.0],
        "rt_error": [0.1] * 3, "mz_error": [5] * 3, "gof_stats": [0.1, 0.2, 0.3],
        "scribe_scores": [1, 2, 3], "max_matched_residuals": [0.5] * 3, "manhattan_distances": [5] * 3,
        "frac_lib_int": [1] * 3, "file_name": ["f"] * 3, "time_channel": [0] * 3,
        "silac_channel": [np.nan] * 3, "is_decoy": [False] * 3, "stripped_seq": ["AAAA"] * 3,
        "hyperscore": [10.0, 8.0, 5.0], "__fdc_idx": [0, 1, 2],
    })
    fdc_list_cols = pl.DataFrame({"__fdc_idx": [0, 1, 2], "frag_errors": [[1.0, 2.0]] * 3,
                                  "frag_mz": [[200.0, 300.0]] * 3, "frag_int": [[1.0, 2.0]] * 3})
    # every channel seen in the 4 scans of one window: DIA cycles 0-3
    batch = tmp_path / "decoylibsearch_coeffs_batch0.parquet"
    pl.DataFrame({"seq": [s for s in seqs for _ in range(4)], "z": [2.0] * 12,
                  "coeff": [1.0, 3.0, 2.0, 1.0] * 3, "rt": [10.0] * 12, "Ms1_spec_id": [0] * 12,
                  "spec_id": [1, 2, 3, 4] * 3}).write_parquet(batch)
    dc = MainSearchRows(MainSearchFiles([str(batch)]), ["seq", "z", "coeff", "rt", "Ms1_spec_id", "spec_id"],
                        ["seq", "z"])
    spectra = SimpleNamespace(ms2scans=[SimpleNamespace(scan_num=n, ms1window=[499.0, 501.0]) for n in (1, 2, 3, 4)],
                              ms1scans=[])
    monkeypatch.setattr("src.run_jmod.get_large_prec",
                        lambda *args, **kwargs: (None, fdc, dc, fdc_list_cols))
    monkeypatch.setattr("src.fragment_correlation.compute_fragment_correlations",
                        lambda fdc=None, **kwargs: pd.DataFrame(index=range(len(fdc))))
    seen = {}

    def scoring(rows, target_decoy_ratio, results_folder, fdr_threshold, output_level, scan_coeffs=None,
                scan_cycles=None):
        seen["scan_coeffs"] = scan_coeffs
        seen["features"] = fdr_plexset.set_features(rows, scan_coeffs, scan_cycles)
        return pd.Series(0.9, index=rows.index), pd.Series(0.001, index=rows.index)

    monkeypatch.setattr(fdr_plexset, "run_plex_scoring", scoring)
    monkeypatch.setattr("src.ms1_quant.ms1_quant",
                        lambda experiment, runState, dat, *args, **kwargs: dat.assign(
                            plex_Area=100.0, plex_bg=5.0, plex_snr=20.0,
                            plexfitMS1_p=0.9, plexfittrace_spec_all=None,
                            plexfittrace_all=None, ms1_apex_scan=0))
    monkeypatch.setattr("src.fdr.fdr_channel.run_channel_fdr", lambda *args, **kwargs: None)
    monkeypatch.setattr("src.fdr.fdr_protein.assign_protein_groups",
                        lambda df, *args: df.assign(protein="P12345", protein_group="P12345"))
    monkeypatch.setattr("src.fdr.fdr_protein.protein_run_qvalues",
                        lambda df, *args: pd.Series(1.0, index=df.index))

    _score_and_report(monkeypatch, dummy_file, spectra, None, mass_tag=mass_tag)

    # every scan of every scored precursor, the decoy channel's too
    assert isinstance(seen["scan_coeffs"], pl.DataFrame)
    assert seen["scan_coeffs"].height == 12
    assert seen["features"]["elution_cycles"].to_list() == [4]
    filtered = pd.read_parquet(tmp_path.parent / "filtered_IDs.parquet")
    assert filtered["channel"].tolist() == [0, 4]
    # the plex set's PredVal and Qvalue, in every channel; nothing else at the set level
    assert filtered["PredVal"].tolist() == [0.9, 0.9] and filtered["Qvalue"].tolist() == [0.001, 0.001]
    assert not {"PlexSetScore", "PlexSet_Qvalue", "untag_prec_Qvalue"} & set(filtered.columns)


class TestCheckLibraryProteins:
    """Protein inference needs the library's Protein.Ids; its protein groups
    are a fallback, with a warning; neither fails."""

    @staticmethod
    def _store(**proteins):
        from src.models.spec_lib.library_store import SpectrumLibraryStore
        from src.utils.misc_functions import frag_to_peak
        frags = {"y3_1": [350.2, 1.0], "b2_1": [200.1, 0.5]}
        spectrum, ordered_frags = frag_to_peak(frags, return_frags=True)
        return SpectrumLibraryStore.from_dict({("PEPK", 2.0): {
            "mod_seq": "PEPK", "seq": "PEPK", "prec_mz": 300.0, "prec_z": 2.0, "iRT": 10.0,
            "frags": frags, "spectrum": spectrum, "ordered_frags": ordered_frags, **proteins}})

    def test_protein_ids(self, app_log):
        from src import run_jmod
        run_jmod.check_library_proteins(self._store(UniprotID="P1;P2", protein_group="P1"), "restricted")
        assert not [r for r in app_log if r.levelname == "WARNING"]

    def test_protein_groups_with_a_warning(self, app_log):
        from src import run_jmod
        run_jmod.check_library_proteins(self._store(protein_group="P1"), "restricted")
        assert any("protein groups" in r.getMessage() for r in app_log if r.levelname == "WARNING")

    def test_library_mode_takes_the_protein_groups(self, monkeypatch, app_log):
        from src import run_jmod
        from src.spectral_fitting import protein_column
        from src.utils.errors import JModError
        store = self._store(UniprotID="P1;P2", protein_group="P1")
        run_jmod.check_library_proteins(store, "library")
        assert protein_column(store, "library") is store.protein_group
        assert not [r for r in app_log if r.levelname == "WARNING"]
        ids_only = self._store(UniprotID="P1;P2")           # no protein groups: its Protein.Ids
        run_jmod.check_library_proteins(ids_only, "library")
        assert protein_column(ids_only, "library") is ids_only.uniprot_id
        with pytest.raises(JModError):                      # neither
            run_jmod.check_library_proteins(self._store(), "library")

    def test_an_unknown_mode_fails(self):
        from src import run_jmod
        from src.utils.errors import JModError
        with pytest.raises(JModError):
            run_jmod.check_library_proteins(self._store(UniprotID="P1"), "razor")

    def test_neither_fails(self):
        from src import run_jmod
        from src.utils.errors import JModError
        with pytest.raises(JModError):
            run_jmod.check_library_proteins(self._store(), "restricted")


class TestDecoyIrt:
    """Each run's iRT for the library's decoys: a decoy moves with its target."""

    def test_a_decoy_made_from_its_target_takes_its_targets_aligned_rt_exactly(self):
        library_iRT = np.array([0.1, 7.3, 0.1, 7.3])
        iRT = run_jmod.decoy_iRT(library_iRT, np.array([0.2999, 8.123]), np.array([-1, -1, 0, 1]), 2)
        assert iRT.tolist() == [0.2999, 8.123, 0.2999, 8.123]

    def test_a_first_pass_decoy_keeps_its_own_rt_moved_as_its_target_is(self):
        iRT = run_jmod.decoy_iRT(np.array([10.0, 12.5]), np.array([11.0]), np.array([-1, 0]), 1)
        assert iRT.tolist() == pytest.approx([11.0, 13.5])

    def test_a_decoy_with_no_target_keeps_its_library_rt(self):
        iRT = run_jmod.decoy_iRT(np.array([10.0, 33.0]), np.array([11.0]), np.array([-1, -1]), 1)
        assert iRT.tolist() == [11.0, 33.0]
