import os

import matplotlib.pyplot as plt
import pytest
from matplotlib.figure import Figure

from src.models.run_state import RunState
from src.utils import run_report
from src.utils.figures import FIGURE_DPI, PANEL_SIZE, panel, save_figure
from src.utils.run_report import (EXPERIMENT_REPORT, LAYOUT, RUN_REPORT, page_rows, write_experiment_report,
                                  write_run_report)


def _png(run, rel):
    """A figure at the report's panel size, saved as the run would, into *run*/*rel*."""
    path = os.path.join(run, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, ax = panel()
    ax.plot([0, 1], [0, 1])
    save_figure(path, fig)
    return path


def _layout_figures():
    return [s for _, slots, _ in LAYOUT for s in slots if s is not None]


def _run_state(run):
    state = RunState()
    state.file_name = "run.mzML"
    state.results_folder = str(run)
    return state


class TestLayout:
    def test_the_rows_in_order(self):
        assert [label for label, _, _ in LAYOUT] == ["Identifications", "RT alignment", "m/z alignment",
                                                    "Ion mobility", "Scoring", "Channel FDR"]
        assert all(len(slots) == run_report.COLUMNS for _, slots, _ in LAYOUT)

    def test_the_folders_and_names_are_those_the_figures_are_written_as(self):
        """A figure renamed where it is made, and not here, would drop off the page."""
        from src.fdr import report, report_channel
        from src.fdr.fdr_channel import FEATURE_FOLDER
        from src.utils.io import write_results as wr
        named = {f"{wr.ID_PLOT_FOLDER}/{wr.IDS_OVER_RT_PLOT}", f"{wr.ID_PLOT_FOLDER}/{wr.IDS_OVER_MZ_PLOT}",
                 f"{wr.ID_PLOT_FOLDER}/{wr.IDS_BY_LAST_AA_PLOT}", f"{wr.ID_PLOT_FOLDER}/{wr.IDS_BY_CHARGE_PLOT}",
                 f"{report.FOLDER}/{report.SCORE_PLOT}", f"{report.FOLDER}/{report.IMPORTANCE_PLOT}",
                 f"{FEATURE_FOLDER}/{report_channel.IDS_PLOT}", f"{FEATURE_FOLDER}/{report_channel.RETAINED_PLOT}",
                 f"{FEATURE_FOLDER}/{report_channel.SCORE_PLOT}", f"{FEATURE_FOLDER}/{report.IMPORTANCE_PLOT}"}
        assert named <= set(_layout_figures())


class TestWriteRunReport:
    def test_every_figure_placed_then_deleted(self, tmp_path):
        for rel in _layout_figures():
            _png(tmp_path, rel)
        (tmp_path / "first_search" / "firstSearch.tsv").write_text("kept")
        assert write_run_report(_run_state(tmp_path)) == str(tmp_path / RUN_REPORT)
        assert (tmp_path / RUN_REPORT).stat().st_size > 0
        assert not list(tmp_path.rglob("*.png"))
        # a folder emptied of its figures goes; one with other files stays
        assert not (tmp_path / "ids").exists() and not (tmp_path / "channel_fdr").exists()
        assert (tmp_path / "first_search" / "firstSearch.tsv").read_text() == "kept"
        assert not list(tmp_path.glob("*.part"))

    def test_a_failed_run_gets_a_page_of_what_it_made(self, tmp_path):
        """A run that stopped after its first search: its RT and m/z rows, and
        the rest each a line saying the run failed before it (not why a
        finished run would lack it)."""
        for rel in ["first_search/OriginalRTfit.png", "first_search/RTfit.png", "first_search/MZfit.png"]:
            _png(tmp_path, rel)
        state = _run_state(tmp_path)
        rows = page_rows(str(tmp_path), finished=False)
        shown = {label: full for label, _, _, full in rows}
        assert {note for *_, note, full in rows if not full} == {run_report.FAILED_NOTE}
        assert write_run_report(state, finished=False)
        assert shown == {"Identifications": False, "RT alignment": True, "m/z alignment": True,
                         "Ion mobility": False, "Scoring": False, "Channel FDR": False}
        assert not list(tmp_path.rglob("*.png"))

    def test_a_png_not_in_the_layout_is_kept_and_logged_but_not_debugs(self, tmp_path, monkeypatch):
        warnings = []
        monkeypatch.setattr(run_report.logger, "warning", warnings.append)
        _png(tmp_path, "first_search/RTfit.png")
        _png(tmp_path, "scoring/new_plot.png")
        _png(tmp_path, "debug/plots/Percentile_20.png")
        assert write_run_report(_run_state(tmp_path))
        assert (tmp_path / "scoring" / "new_plot.png").exists()
        assert (tmp_path / "debug" / "plots" / "Percentile_20.png").exists()
        assert len(warnings) == 1 and "scoring/new_plot.png" in warnings[0] and "debug" not in warnings[0]

    def test_a_failure_keeps_the_figures(self, tmp_path, monkeypatch):
        warnings = []
        monkeypatch.setattr(run_report.logger, "warning", warnings.append)
        monkeypatch.setattr(run_report, "_rgb", lambda png: (_ for _ in ()).throw(OSError("unreadable")))
        png = _png(tmp_path, "first_search/RTfit.png")
        assert write_run_report(_run_state(tmp_path)) is None
        assert os.path.exists(png) and not (tmp_path / RUN_REPORT).exists()
        assert not list(tmp_path.rglob("*.part"))
        assert len(warnings) == 1 and "unreadable" in warnings[0]

    def test_no_figures_still_a_page_of_notes(self, tmp_path):
        assert write_run_report(_run_state(tmp_path))
        assert not any(full for *_, full in page_rows(str(tmp_path)))


class TestFigurePanel:
    def test_pixel_for_pixel_and_centred(self, tmp_path):
        png = _png(tmp_path, "a/b.png")
        image = run_report._rgb(png)
        page = (10.0, 10.0)
        fig = Figure(figsize=page)
        run_report._figure_panel(fig, png, (1.0, 1.0), page)
        box = fig.axes[0].get_position()
        w, h = box.width * page[0], box.height * page[1]
        assert w == pytest.approx(image.shape[1] / FIGURE_DPI) and h == pytest.approx(image.shape[0] / FIGURE_DPI)
        # centred in the panel whose top left is (1, 1)
        assert box.x0 * page[0] - 1.0 == pytest.approx((PANEL_SIZE[0] - w) / 2)

    def test_a_bigger_figure_is_shrunk_to_the_panel(self, tmp_path):
        path = str(tmp_path / "big.png")
        fig = plt.figure(figsize=(10, 3))
        fig.add_subplot().plot([0, 1])
        save_figure(path, fig)
        page = (20.0, 10.0)
        page_fig = Figure(figsize=page)
        run_report._figure_panel(page_fig, path, (0.0, 0.0), page)
        assert page_fig.axes[0].get_position().width * page[0] == pytest.approx(PANEL_SIZE[0])


class TestExperimentReport:
    def _runs(self, tmp_path, n_runs=2):
        """*n_runs* run folders with their search QC pages."""
        runs = {}
        for i in range(1, n_runs + 1):
            run = tmp_path / f"file{i}_results"
            _png(run, "first_search/RTfit.png")
            assert write_run_report(_run_state(run))
            runs[i] = str(run)
        return runs

    def _outline(self, path):
        from pypdf import PdfReader
        reader = PdfReader(path)
        return len(reader.pages), [(item.title, reader.get_destination_page_number(item)) for item in reader.outline]

    def test_each_run_page_bookmarked_in_run_order(self, tmp_path):
        runs = self._runs(tmp_path)
        out = write_experiment_report(str(tmp_path), runs)
        assert out == str(tmp_path / EXPERIMENT_REPORT)
        assert self._outline(out) == (2, [("file1", 0), ("file2", 1)])

    def test_combined_again_it_is_datestamped_beside_the_first(self, tmp_path):
        """As --combine_results does: the run pages are kept, to put together again."""
        runs = self._runs(tmp_path)
        first = write_experiment_report(str(tmp_path), runs)
        assert all(os.path.isfile(os.path.join(run, RUN_REPORT)) for run in runs.values())
        second = write_experiment_report(str(tmp_path), runs)
        assert first != second and os.path.isfile(first) and os.path.isfile(second)
        assert self._outline(second) == self._outline(first)

    def test_a_run_without_its_page_is_left_out_and_logged(self, tmp_path, monkeypatch):
        warnings = []
        monkeypatch.setattr(run_report.logger, "warning", warnings.append)
        runs = self._runs(tmp_path)
        os.remove(os.path.join(runs[1], RUN_REPORT))
        out = write_experiment_report(str(tmp_path), runs)
        assert self._outline(out) == (1, [("file2", 0)])
        assert len(warnings) == 1 and "file1_results" in warnings[0]

    def test_no_run_page_no_report(self, tmp_path, monkeypatch):
        monkeypatch.setattr(run_report.logger, "warning", lambda message: None)
        assert write_experiment_report(str(tmp_path), {1: str(tmp_path / "file1_results")}) is None
        assert not (tmp_path / EXPERIMENT_REPORT).exists()


def test_the_gil_stays_off(tmp_path):
    """Writing a run's report and the experiment's loads no module that turns
    the GIL back on (lxml, by way of matplotlib's PDF backend; pypdf is pure
    Python), which would slow every later run."""
    import subprocess
    import sys
    import sysconfig
    # the folder goes in by the environment: JMod's config parses the command line
    code = ("import sys, os\n"
            "from src.models.run_state import RunState\n"
            "from src.utils.figures import panel, save_figure\n"
            "from src.utils.run_report import write_experiment_report, write_run_report\n"
            "root = os.environ['JMOD_TEST_ROOT']; run = os.path.join(root, 'file_results')\n"
            "os.makedirs(os.path.join(run, 'scoring'))\n"
            "fig, ax = panel(); ax.plot([0, 1])\n"
            "save_figure(os.path.join(run, 'scoring', 'score.png'), fig)\n"
            "state = RunState(); state.file_name = 'a.mzML'; state.results_folder = run\n"
            "assert write_run_report(state)\n"
            "assert write_experiment_report(root, {1: run})\n"
            "print(sys._is_gil_enabled(), 'lxml.etree' in sys.modules)\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          cwd=os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                          env=dict(os.environ, JMOD_TEST_ROOT=str(tmp_path)))
    assert done.returncode == 0, done.stderr
    gil, lxml = done.stdout.split()[-2:]
    assert lxml == "False"
    # off on the free-threaded build, as it started
    assert gil == str(not sysconfig.get_config_var("Py_GIL_DISABLED"))
