import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from src.utils import temp_dir
from src.utils.errors import JModError


def _dead_pid():
    """The pid of a process that has exited."""
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def test_temp_root_is_a_folder_inside_the_one_given(tmp_path):
    assert temp_dir.temp_root(str(tmp_path)) == os.path.join(str(tmp_path), "jmod_temp")


def test_start_clears_leftovers_but_never_the_given_folder_or_its_other_contents(tmp_path):
    (tmp_path / "mine.txt").write_text("not JMod's")
    root = tmp_path / "jmod_temp"
    leftover = root / f"{_dead_pid()}_old_experiment" / "run_results"
    leftover.mkdir(parents=True)
    (leftover / "batch0.parquet").write_bytes(b"x" * 10)
    (root / "stray_file").write_text("x")

    folder = temp_dir.start(str(tmp_path), str(tmp_path / "out" / "experiment"))

    assert (tmp_path / "mine.txt").read_text() == "not JMod's"
    assert os.listdir(root) == [os.path.basename(folder)]
    assert os.path.basename(folder) == f"{os.getpid()}_experiment"


def test_start_keeps_the_folder_of_a_jmod_process_still_running(tmp_path):
    root = tmp_path / "jmod_temp"
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"]) as other:
        try:
            running = root / f"{other.pid}_other_experiment"
            running.mkdir(parents=True)
            temp_dir.start(str(tmp_path), str(tmp_path / "experiment"))
            assert running.is_dir()
        finally:
            other.kill()


def test_run_folder_starts_empty(tmp_path):
    stale = tmp_path / "x_results"
    stale.mkdir()
    (stale / "old").write_text("x")
    path = temp_dir.run_folder(str(tmp_path), "/somewhere/x_results")
    assert path == str(stale)
    assert os.listdir(path) == []


@pytest.fixture
def one_run(monkeypatch, tmp_path):
    """process_run on an existing data file, with the search stubbed out."""
    import src.run_jmod as run_jmod
    from tests.models.test_experiment import default_experiment
    data = tmp_path / "a.mzML"
    data.write_text("")
    monkeypatch.setattr(run_jmod, "_write_run_config", lambda experiment, runState: None)
    def run(search):
        monkeypatch.setattr(run_jmod, "_search_run", search)
        runState = run_jmod.RunState()
        runState.file_name = str(data)
        temp = tmp_path / "temp"
        temp.mkdir(exist_ok=True)
        run_jmod.process_run(default_experiment(temp_folder=str(temp)), runState, None, None, None, str(tmp_path / "out"))
        return temp

    return SimpleNamespace(run=run)


def test_a_runs_temp_folder_is_deleted_when_it_finishes(one_run):
    seen = []

    def search(runState, mzml_file, library, mass_tag, SILAC, sdk, run_temp_folder):
        seen.append(run_temp_folder)
        open(os.path.join(run_temp_folder, "batch0.parquet"), "w").close()

    temp = one_run.run(search)
    assert os.path.dirname(seen[0]) == str(temp)
    assert list(temp.iterdir()) == []


def test_a_runs_temp_folder_is_deleted_when_it_fails(one_run, tmp_path):
    def search(runState, mzml_file, library, mass_tag, SILAC, sdk, run_temp_folder):
        open(os.path.join(run_temp_folder, "batch0.parquet"), "w").close()
        raise JModError("failed mid-run")

    with pytest.raises(JModError):
        one_run.run(search)
    assert list((tmp_path / "temp").iterdir()) == []
