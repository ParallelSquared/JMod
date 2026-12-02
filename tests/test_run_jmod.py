import json
import logging
import os
from types import SimpleNamespace

import pytest

import src.config as config
import src.run_jmod as run_jmod
from src.utils.errors import JModError


@pytest.fixture
def experiment(monkeypatch, tmp_path, combined):
    """main() over two data files, with the library build stubbed out.

    Each test supplies its own process_run.
    """
    monkeypatch.setattr(config.args, "mzml", ["a.mzML", "b.mzML"])
    monkeypatch.setattr(config.args, "speclib", "lib.tsv")
    monkeypatch.setattr(config.args, "output_folder", str(tmp_path / "experiment"))   # made by main()
    monkeypatch.setattr(config.args, "temp_dir", str(tmp_path / "temp"))
    monkeypatch.setattr(config.args, "config_json", None)
    monkeypatch.setattr(config.args, "plexDIA", config.args.plexDIA)  # main may set it
    monkeypatch.setattr(run_jmod, "set_log_filepath", lambda path: None)
    monkeypatch.setattr(run_jmod, "_log_jmod_version", lambda experiment_dir: None)
    monkeypatch.setattr(run_jmod, "resolve_tags", lambda: (None, None))
    monkeypatch.setattr(run_jmod, "build_library",
                        lambda *args: (SimpleNamespace(target_decoy_ratio=1.0), None))
    return run_jmod


@pytest.fixture
def combined(monkeypatch):
    """The calls main() makes to combine_runs, recorded instead of run: the
    stubbed runs write no outputs to combine."""
    calls = []

    def combine_runs(*args):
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

        def process_run(runState, *rest):
            ran.append(runState.file_name)
            _finish(runState)

        monkeypatch.setattr(experiment, "process_run", process_run)
        experiment.main()
        assert ran == ["a.mzML", "b.mzML"]
        assert _errors(app_log) == []

    def test_failed_run_does_not_stop_the_next_one(self, experiment, monkeypatch):
        ran = []

        def process_run(runState, *rest):
            ran.append(runState.file_name)
            if runState.file_name == "a.mzML":
                raise JModError("bad file")
            _finish(runState)

        monkeypatch.setattr(experiment, "process_run", process_run)
        experiment.main()
        assert ran == ["a.mzML", "b.mzML"]

    def test_failed_run_folder_is_renamed(self, experiment, monkeypatch, tmp_path):
        def process_run(runState, *rest):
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
        def process_run(runState, *rest):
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
            run_jmod.process_run(runState, None, None, None, None, str(tmp_path / "experiment"),
                                 str(tmp_path / "temp"))
        assert list(tmp_path.iterdir()) == []  # fails before any results folder is made

    def test_error_outside_the_runs_stops_the_experiment(self, experiment, monkeypatch, app_log):
        def build_library(*args):
            raise JModError("bad library")

        ran = []
        monkeypatch.setattr(experiment, "build_library", build_library)
        monkeypatch.setattr(experiment, "process_run", lambda runState, *rest: ran.append(runState))
        experiment.main()
        assert ran == []
        assert any("JMod stopped: bad library" in r.getMessage() for r in _errors(app_log))


class TestExperimentFolder:
    def test_everything_goes_in_the_output_folder(self, experiment, monkeypatch, tmp_path):
        parents = []

        def process_run(runState, *rest):
            parents.append(rest[-2])
            _finish(runState)

        monkeypatch.setattr(experiment, "process_run", process_run)
        experiment.main()
        assert parents == [str(tmp_path / "experiment")] * 2  # the runs' results folders go in it
        assert (tmp_path / "experiment" / "JMod_config.json").is_file()

    def test_a_missing_output_folder_is_made_with_its_parents(self, experiment, monkeypatch, tmp_path):
        monkeypatch.setattr(config.args, "output_folder", str(tmp_path / "new" / "my_experiment"))
        monkeypatch.setattr(experiment, "process_run", lambda runState, *rest: _finish(runState))
        experiment.main()
        assert (tmp_path / "new" / "my_experiment" / "JMod_config.json").is_file()

    def test_an_empty_output_folder_is_used_as_it_is(self, experiment, monkeypatch, tmp_path):
        (tmp_path / "experiment").mkdir()
        monkeypatch.setattr(experiment, "process_run", lambda runState, *rest: _finish(runState))
        experiment.main()
        assert (tmp_path / "experiment" / "JMod_config.json").is_file()
        assert list(tmp_path.glob("experiment_*")) == []

    def test_a_folder_with_a_previous_experiment_gets_a_datestamped_sibling(self, experiment, monkeypatch, tmp_path,
                                                                             app_log):
        (tmp_path / "experiment").mkdir()
        (tmp_path / "experiment" / "JMod_config.json").write_text("earlier experiment")
        monkeypatch.setattr(experiment, "process_run", lambda runState, *rest: _finish(runState))
        experiment.main()
        assert (tmp_path / "experiment" / "JMod_config.json").read_text() == "earlier experiment"
        (sibling,) = tmp_path.glob("experiment_*")  # datestamped
        assert (sibling / "JMod_config.json").is_file()
        assert any(f"holds a previous experiment: this experiment writing to {sibling}" in r.getMessage()
                   for r in app_log)

    def test_a_folder_with_other_files_gets_jmod_results_inside(self, experiment, monkeypatch, tmp_path):
        (tmp_path / "experiment").mkdir()
        (tmp_path / "experiment" / "notes.txt").write_text("not an experiment")
        monkeypatch.setattr(experiment, "process_run", lambda runState, *rest: _finish(runState))
        experiment.main()
        assert (tmp_path / "experiment" / "JMod_Results" / "JMod_config.json").is_file()

    def test_a_taken_jmod_results_inside_is_datestamped(self, experiment, monkeypatch, tmp_path):
        (tmp_path / "experiment" / "JMod_Results").mkdir(parents=True)
        (tmp_path / "experiment" / "JMod_Results" / "JMod_config.json").write_text("earlier experiment")
        monkeypatch.setattr(experiment, "process_run", lambda runState, *rest: _finish(runState))
        experiment.main()
        (stamped,) = (tmp_path / "experiment").glob("JMod_Results_*")
        assert (stamped / "JMod_config.json").is_file()

    def test_without_an_output_folder_jmod_results_goes_in_the_data_files_folder(self, experiment, monkeypatch,
                                                                                 tmp_path):
        data = tmp_path / "data"
        data.mkdir()
        (data / "a.mzML").write_text("")
        monkeypatch.setattr(config.args, "output_folder", None)
        monkeypatch.setattr(config.args, "mzml", [str(data / "a.mzML")])
        monkeypatch.setattr(experiment, "process_run", lambda runState, *rest: _finish(runState))
        experiment.main()
        assert (data / "JMod_Results" / "JMod_config.json").is_file()


class TestExperimentConfig:
    def test_config_lists_every_data_file_by_its_absolute_path(self, experiment, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(experiment, "process_run", lambda runState, *rest: _finish(runState))
        experiment.main()
        written = json.loads((tmp_path / "experiment" / "JMod_config.json").read_text())
        here = tmp_path.as_posix()
        assert written["mzml"] == [f"{here}/a.mzML", f"{here}/b.mzML"]
        assert written["speclib"] == f"{here}/lib.tsv"
        assert config.args.mzml == ["a.mzML", "b.mzML"]  # the run itself uses them as given

    def test_each_runs_config_names_its_file_by_its_absolute_path(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "outputs").mkdir()
        monkeypatch.setattr(config.args, "speclib", "../lib.tsv")
        runState = SimpleNamespace(file_name="a.mzML", results_folder=str(tmp_path))
        run_jmod._write_run_config(runState)
        written = json.loads((tmp_path / "outputs" / "config.json").read_text())
        assert written["mzml"] == f"{tmp_path.as_posix()}/a.mzML"
        assert written["speclib"] == f"{tmp_path.parent.as_posix()}/lib.tsv"

    def test_folder_is_recorded_as_its_files(self, experiment, monkeypatch, tmp_path):
        folder = tmp_path / "data"
        folder.mkdir()
        (folder / "c.mzML").write_text("")
        monkeypatch.setattr(config.args, "mzml_folder", str(folder))
        monkeypatch.setattr(experiment, "process_run", lambda runState, *rest: _finish(runState))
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
        def process_run(runState, *rest):
            if runState.file_name == "a.mzML":
                raise JModError("bad file")
            _finish(runState)

        monkeypatch.setattr(experiment, "process_run", process_run)
        experiment.main()
        ((run_folders, _, target_decoy_ratio, _),) = combined
        assert run_folders == {2: "b.mzML_results"}  # the failed run 1 is left out
        assert target_decoy_ratio == 1.0

    def test_nothing_is_combined_when_every_run_fails(self, experiment, monkeypatch, combined):
        def process_run(runState, *rest):
            raise JModError("bad file")

        monkeypatch.setattr(experiment, "process_run", process_run)
        experiment.main()
        assert combined == []


class TestMatchBetweenRuns:
    @pytest.fixture
    def mbr_experiment(self, experiment, monkeypatch):
        """The two-file experiment with --mbr, recording each run's results
        parent and use_emp_rt, and the input to build_mbr_library."""
        monkeypatch.setattr(config.args, "mbr", True)
        monkeypatch.setattr(config.args, "use_emp_rt", False)  # the final pass sets it
        runs, mbr_inputs = [], []

        def process_run(runState, *rest):
            runs.append((runState.file_name, rest[-2], config.args.use_emp_rt))
            _finish(runState)

        def build_mbr_library(combined_ids, *rest):
            mbr_inputs.append(combined_ids)
            return SimpleNamespace(target_decoy_ratio=1.0), None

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
        assert mbr_experiment.mbr_inputs == ["combined IDs"]  # built from the first pass
        assert (tmp_path / "experiment" / "mbr_library").is_dir()

    def test_the_mbr_library_is_built_with_a_tag_that_has_no_decoy_channel(self, experiment, monkeypatch):
        """The MBR pass reads the input library again, so its tag is taken fresh
        from the settings: the first pass's tag carries the channel JMod invented,
        which no library is tagged with.  The decoy channel is made again after."""
        monkeypatch.setattr(config.args, "tag", "PSMtag_5plex")
        monkeypatch.setattr(config.args, "channels", "0,4,8,12")
        monkeypatch.setattr(config.args, "decoy_channel", "auto")
        first_pass_tag = experiment.resolve_decoy_channel(
            experiment.set_config_tag(experiment.available_tags, "PSMtag_5plex", "0,4,8,12"), "auto")
        assert first_pass_tag.decoy_channel == "16"

        seen = []
        monkeypatch.setattr(experiment, "write_mbr_library",
                            lambda combined_ids, mbr_dir, mass_tag, *rest: (seen.append(mass_tag)
                                                                            or (None, False, None)))
        monkeypatch.setattr(experiment, "prepare_library", lambda *args: SimpleNamespace())
        _, mbr_tag = experiment.build_mbr_library("ids", "dir", None, None, "memmap_dir")

        assert seen[0].decoy_channel is None                    # fresh for the library read
        assert seen[0].channel_names == ["0", "4", "8", "12"]
        assert "PSMtag_5plex-16" in seen[0].mass_dict           # the tag's own 16, not the decoy
        assert mbr_tag.decoy_channel == "16"                    # remade for the tagging
        assert mbr_tag.mass_dict["PSMtag_5plex-16"] == pytest.approx(first_pass_tag.mass_dict["PSMtag_5plex-16"])

    def test_single_file_skips_mbr(self, experiment, mbr_experiment, monkeypatch, app_log, tmp_path):
        monkeypatch.setattr(config.args, "mzml", ["a.mzML"])
        experiment.main()
        assert mbr_experiment.runs == [("a.mzML", str(tmp_path / "experiment"), False)]
        assert any("skipping match between runs" in r.getMessage() for r in app_log)


@pytest.fixture
def finished(monkeypatch, tmp_path, combined):
    """A finished experiment's folder with runs a and b, for --make_library and
    --combine_results; the library step recorded instead of run.  Tests add
    the experiment's files."""
    for name in ("config_json", "speclib", "mzml", "make_library", "combine_results", "plexDIA"):
        monkeypatch.setattr(config.args, name, getattr(config.args, name))  # restored after
    monkeypatch.setattr(config, "cli_args", {})
    monkeypatch.setattr(run_jmod, "set_log_filepath", lambda path: None)
    monkeypatch.setattr(run_jmod, "_log_jmod_version", lambda experiment_dir: None)
    monkeypatch.setattr(run_jmod, "resolve_tags", lambda: (None, None))
    library_inputs = []
    monkeypatch.setattr(run_jmod, "write_mbr_library",
                        lambda ids, mbr_dir, *tags: library_inputs.append((ids, config.args.speclib)))
    experiment_dir = tmp_path / "experiment"
    library = tmp_path / "lib.tsv"
    library.write_text("")  # only its existence is checked; loading it is stubbed
    for run in ("a", "b"):
        outputs = experiment_dir / f"{run}_results" / "outputs"
        outputs.mkdir(parents=True)
        (outputs / "all_IDs_filtered.parquet").write_text("")  # combine_runs is stubbed
        (outputs / "config.json").write_text(json.dumps({"speclib": str(library), "mzml": f"{run}.mzML"}))
        (outputs / "params.txt").write_text("Args\nppm: 10\n\nConfig\ntarget_decoy_ratio: 0.95\n")
    return SimpleNamespace(dir=experiment_dir, library=library, library_inputs=library_inputs,
                           combined=combined)


class TestMakeLibrary:
    """--make_library builds a finished experiment's MBR library, without searching."""

    def test_the_experiments_combined_ids_are_used(self, finished, monkeypatch):
        import polars as pl
        ids = pl.DataFrame({"untag_prec": ["AAA_2"], "run_idx": [1]})
        ids.write_parquet(finished.dir / "combined_filtered_IDs.parquet")
        monkeypatch.setattr(config.args, "make_library", str(finished.dir))
        run_jmod.main()
        assert finished.combined == []  # nothing recombined
        assert [i.equals(ids) for i, _ in finished.library_inputs] == [True]
        assert (finished.dir / "mbr_library").is_dir()

    def test_an_older_experiment_is_combined_first_from_its_runs(self, finished):
        # No JMod_config.json and no experiment_results: the settings are a run's,
        # the runs go by name, and the ratio is the library's from params.txt
        run_jmod.run_make_library(str(finished.dir))
        (run_folders, experiment_dir, ratio, _), = finished.combined
        assert run_folders == {1: str(finished.dir / "a_results"), 2: str(finished.dir / "b_results")}
        assert (experiment_dir, ratio) == (str(finished.dir), 0.95)
        assert finished.library_inputs == [("combined IDs", str(finished.library).replace("\\", "/"))]

    def test_runs_are_numbered_in_the_order_of_the_data_files(self, finished):
        (finished.dir / "JMod_config.json").write_text(json.dumps({"speclib": str(finished.library),
                                                                  "mzml": ["b.mzML", "a.mzML"]}))
        run_jmod.run_make_library(str(finished.dir))
        (run_folders, *_), = finished.combined
        assert run_folders == {1: str(finished.dir / "b_results"), 2: str(finished.dir / "a_results")}

    def test_a_moved_library_is_given_on_the_command_line(self, finished, monkeypatch, tmp_path):
        moved = tmp_path / "moved.tsv"
        moved.write_text("")
        monkeypatch.setattr(config, "cli_args", {"speclib": str(moved)})
        run_jmod.run_make_library(str(finished.dir))
        assert [speclib for _, speclib in finished.library_inputs] == [str(moved).replace("\\", "/")]

    def test_a_missing_library_stops_before_anything_is_combined(self, finished):
        finished.library.unlink()
        with pytest.raises(JModError, match="Spectral library not found"):
            run_jmod.run_make_library(str(finished.dir))
        assert finished.combined == [] and not (finished.dir / "mbr_library").exists()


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
        monkeypatch.setattr(config.args, "combine_results", str(finished.dir))
        run_jmod.main()
        (run_folders, experiment_dir, ratio, _), = finished.combined
        assert run_folders == {1: str(finished.dir / "a_results"), 2: str(finished.dir / "b_results")}
        assert (experiment_dir, ratio) == (str(finished.dir), 0.95)

    def test_no_library_is_read_or_made(self, finished):
        finished.library.unlink()  # the library the runs were searched with is not needed
        run_jmod.run_combine_results(str(finished.dir))
        assert len(finished.combined) == 1
        assert finished.library_inputs == [] and not (finished.dir / "mbr_library").exists()


class TestLoadLibrary:
    def test_an_unknown_modification_without_a_tag_raises(self, monkeypatch):
        monkeypatch.setattr(run_jmod.spec_lib, "loadSpecLib",
                            lambda lib_file, mod_edits: (None, True, 150.0, "Foo"))
        with pytest.raises(JModError, match=r"no mass for \(Foo\).*--define_mod Foo,MASS"):
            run_jmod.load_library("lib.tsv", None, None)


class TestInspectLibrary:
    def test_the_report_is_logged(self, monkeypatch, app_log):
        from tests.models.spec_lib.test_library_snapshots import FIXTURE_DIR
        monkeypatch.setattr(config.args, "inspect_library", os.path.join(FIXTURE_DIR, "library_edgecases.tsv"))
        monkeypatch.setattr(config.args, "tag", "None")
        monkeypatch.setattr(config.args, "SILAC", None)
        run_jmod.main()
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
                features=np.arange(n * 30, dtype=np.float64).reshape(n, 30) / 7 + 1e-40,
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
    outputs = tmp_path / "results" / "outputs"
    temp.mkdir()
    outputs.mkdir(parents=True)
    batches = []
    for b in range(3):
        f = temp / f"decoylibsearch_coeffs_batch{b}.parquet"
        # an empty batch (no hits), and batches of several row groups
        df = pl.DataFrame({"spec_id": list(range(10 * b, 10 * b + 4 * b)),
                           "frag_mz": [[1.0, 2.0]] * (4 * b)},
                          schema={"spec_id": pl.Int64, "frag_mz": pl.List(pl.Float64)})
        df.write_parquet(f, row_group_size=3)
        batches.append(str(f))
    merged = outputs / "decoylibsearch_coeffs.parquet"
    run_jmod.merge_main_search(batches, str(merged))
    out = pl.read_parquet(merged)
    assert out["spec_id"].to_list() == [10, 11, 12, 13, 20, 21, 22, 23, 24, 25, 26, 27]
    assert out["frag_mz"].to_list()[0] == [1.0, 2.0]
    assert pq.ParquetFile(merged).metadata.num_row_groups == 5  # 3+1 and 3+3+2, as written
    assert list(temp.iterdir()) == []
    assert not os.path.exists(str(merged) + ".partial")
