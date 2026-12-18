import matplotlib.pyplot as plt
from PIL import Image

from src.utils import figures
from src.utils.figures import (BLUE, CHANNEL_COLORS, DEBUG_FOLDER, FIGURE_DPI, GRID_COLOR, ORANGE, PANEL_SIZE,
                               channel_colors, channel_linestyles, debug_folder, panel, save_figure)


class TestSaveFigure:
    def test_written_at_the_dpi_and_closed(self, tmp_path):
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.plot([0, 1], [0, 1])
        save_figure(tmp_path / "a.png", fig)
        with Image.open(tmp_path / "a.png") as png:
            assert round(png.info["dpi"][0]) == FIGURE_DPI
            # cropped to what is drawn: no wider than the figure at FIGURE_DPI
            assert png.width <= 4 * FIGURE_DPI
        assert not plt.fignum_exists(fig.number)

    def test_the_current_figure_by_default(self, tmp_path):
        plt.subplots()
        plt.plot([0, 1], [1, 0])
        number = plt.gcf().number
        save_figure(str(tmp_path / "b.png"))
        assert (tmp_path / "b.png").exists() and not plt.fignum_exists(number)

    def test_an_unwritable_file_is_a_warning(self, tmp_path, monkeypatch):
        warnings = []
        monkeypatch.setattr(figures.logger, "warning", warnings.append)
        fig, _ = plt.subplots()
        save_figure(tmp_path / "missing" / "c.png", fig)
        assert len(warnings) == 1 and "c.png" in warnings[0]
        assert not plt.fignum_exists(fig.number)


class TestPanel:
    def test_the_report_panel_look(self):
        fig, ax = panel()
        assert tuple(fig.get_size_inches()) == PANEL_SIZE
        assert not ax.spines["top"].get_visible() and not ax.spines["right"].get_visible()
        assert ax.yaxis.get_gridlines()[0].get_visible() and not ax.xaxis.get_gridlines()[0].get_visible()
        assert ax.yaxis.get_gridlines()[0].get_color() == GRID_COLOR
        assert ax.get_axisbelow() is True
        # series without a colour take the palette in order, and it is the current figure
        first, = plt.plot([0, 1])
        second, = plt.plot([1, 0])
        assert (first.get_color(), second.get_color()) == (BLUE, ORANGE)
        assert plt.gcf() is fig
        plt.close(fig)

    def test_saved_whole_at_the_panel_size(self, tmp_path):
        """A panel is not cropped, so every panel of the report is the same size;
        any other figure is."""
        fig, ax = panel()
        ax.plot([0, 1], [0, 1])
        ax.set_title("A long title, kept inside the panel by its layout")
        save_figure(tmp_path / "panel.png", fig)
        with Image.open(tmp_path / "panel.png") as png:
            assert png.size == (round(PANEL_SIZE[0] * FIGURE_DPI), round(PANEL_SIZE[1] * FIGURE_DPI))
        other = plt.figure(figsize=PANEL_SIZE)
        other.add_subplot().plot([0, 1])
        save_figure(tmp_path / "other.png", other)
        with Image.open(tmp_path / "other.png") as png:
            assert png.size != (round(PANEL_SIZE[0] * FIGURE_DPI), round(PANEL_SIZE[1] * FIGURE_DPI))

    def test_gridlines_along_x_or_none(self):
        fig, ax = panel(grid="x")
        assert ax.xaxis.get_gridlines()[0].get_visible() and not ax.yaxis.get_gridlines()[0].get_visible()
        plt.close(fig)
        fig, ax = panel(grid=None)
        assert not ax.xaxis.get_gridlines()[0].get_visible() and not ax.yaxis.get_gridlines()[0].get_visible()
        plt.close(fig)


class TestDebugFolder:
    def test_debug_plots_in_the_run_folder_made(self, tmp_path):
        folder = debug_folder(str(tmp_path / "run"))
        assert folder == str(tmp_path / "run" / "debug" / "plots") == str(tmp_path / "run" / DEBUG_FOLDER)
        assert (tmp_path / "run" / "debug" / "plots").is_dir()
        assert debug_folder(str(tmp_path / "run")) == folder     # a second call: already there


class TestChannelColors:
    def test_one_colour_per_channel_in_order(self):
        assert channel_colors(3) == CHANNEL_COLORS[:3]
        assert channel_colors(11) == CHANNEL_COLORS[:11]               # an 11-channel tag
        assert len(set(channel_colors(len(CHANNEL_COLORS)))) == len(CHANNEL_COLORS)

    def test_more_channels_than_colours_start_again(self):
        assert channel_colors(15) == CHANNEL_COLORS + CHANNEL_COLORS[:3]

    def test_solid_until_the_colours_start_again_then_dashed(self):
        assert channel_linestyles(11) == ["-"] * 11
        assert channel_linestyles(15) == ["-"] * 12 + ["--"] * 3
        # every (colour, style) pair different up to 4 x 12 channels
        pairs = list(zip(channel_colors(48), channel_linestyles(48)))
        assert len(set(pairs)) == 48
