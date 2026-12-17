import matplotlib.pyplot as plt
from PIL import Image

from src.utils import figures
from src.utils.figures import BLUE, CHANNEL_COLORS, FIGURE_DPI, channel_colors, save_figure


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


class TestChannelColors:
    def test_one_colour_per_channel_in_order(self):
        assert channel_colors(3) == CHANNEL_COLORS[:3]
        assert channel_colors(11) == CHANNEL_COLORS[:11]               # an 11-channel tag
        assert len(set(channel_colors(len(CHANNEL_COLORS)))) == len(CHANNEL_COLORS)

    def test_more_channels_than_colours_are_all_blue(self):
        assert channel_colors(len(CHANNEL_COLORS) + 1) == [BLUE] * (len(CHANNEL_COLORS) + 1)
