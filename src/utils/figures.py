"""What the figures JMod writes share: the backend, the resolution, the colours,
and save_figure, which every figure is written through.

Importing this module selects matplotlib's Agg backend: JMod only writes
figures to files, never shows them, and Agg needs no display (a run in a
thread, a worker process or over SSH).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.logger import logger

# Every figure JMod writes is saved at this resolution
FIGURE_DPI = 150

# Chart colours, from a validated palette: blue and orange categorical slots,
# a lighter blue for the second part of a stack, the blue sequential ramp for
# heatmaps, and recessive greys for text, reference lines and gridlines
BLUE = "#2a78d6"
LIGHT_BLUE = "#9ec5f4"
DARK_BLUE = "#184f95"
ORANGE = "#eb6834"
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
TEXT_COLOR = "#0b0b0b"
MUTED_COLOR = "#52514e"
GRID_COLOR = "#e4e3df"
SURFACE_COLOR = "#ffffff"
# One colour per channel of a run, in this fixed order: the palette's eight
# categorical slots, then purple, wine, cyan and bronze for tags with more
# channels (an 11-channel tag is in use), each validated with the slots before
# it (adjacent pairs, light surface: CVD and normal-vision separation, lightness
# band, chroma floor).  The order is part of the validation: keep it
CHANNEL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
                  "#008300", "#4a3aa7", "#e34948", "#9b4dca", "#a0234e",
                  "#0aa2c0", "#7b5e00"]


def channel_colors(n):
    """The colours of *n* channels, in channel order: CHANNEL_COLORS's first
    *n*.  More channels than it has colours are all BLUE: a generated or
    repeated colour would claim an identity the reader cannot check, so the
    channel is told by its label instead."""
    return CHANNEL_COLORS[:n] if n <= len(CHANNEL_COLORS) else [BLUE] * n


def save_figure(path, fig=None):
    """*fig* (the current figure if None) into *path* at FIGURE_DPI, cropped to
    what is drawn, and closed.  A file that cannot be written (open in a viewer
    on Windows, say) is a warning, not an error: no figure is worth a run."""
    fig = plt.gcf() if fig is None else fig
    try:
        fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    except OSError as error:
        logger.warning(f"Could not write the figure {path} ({error})")
    finally:
        plt.close(fig)
