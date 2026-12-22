"""What the figures JMod writes share: the backend, the resolution, the colours,
panel, which every figure of the run's report is made with, save_figure, which
every figure is written through, and debug_folder, where the figures only
--output_level 3 makes go.

Importing this module selects matplotlib's Agg backend: JMod only writes
figures to files, never shows them, and Agg needs no display (a run in a
thread, a worker process or over SSH).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.logger import logger

# Every figure JMod writes is saved at this resolution
FIGURE_DPI = 150
# The shape of a panel in the run's report, 4:3 (inches): the figures that go
# in it are made at this size (panel)
PANEL_SIZE = (5.0, 3.75)
# The figures only --output_level 3 makes all go in <run>/DEBUG_FOLDER (debug_folder),
# apart from those every run makes; the debug files (feature tables, the first
# search's table and calibrations) in <run>/DEBUG_FILES (debug_files_folder)
DEBUG_FILES = "debug"
DEBUG_FOLDER = os.path.join(DEBUG_FILES, "plots")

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
    """The colours of *n* channels, in channel order: CHANNEL_COLORS in turn,
    starting again from the first after the last, so with more channels than
    colours the 13th shares the 1st's."""
    return [CHANNEL_COLORS[i % len(CHANNEL_COLORS)] for i in range(n)]


# A line plot's channels: solid while the colours are new, then a style per time
# channel_colors starts again, so two channels that share a colour still differ
CHANNEL_LINESTYLES = ["-", "--", ":", "-."]


def channel_linestyles(n):
    """The line styles of *n* channels, in channel order, to go with
    channel_colors: solid for the first len(CHANNEL_COLORS), dashed for the
    next, and so on through CHANNEL_LINESTYLES (and around again)."""
    return [CHANNEL_LINESTYLES[(i // len(CHANNEL_COLORS)) % len(CHANNEL_LINESTYLES)] for i in range(n)]


def save_figure(path, fig=None):
    """*fig* (the current figure if None) into *path* at FIGURE_DPI, and
    closed: a report panel (panel) whole, exactly PANEL_SIZE, so the panels of
    the run's report line up; any other figure cropped to what is drawn.  A
    file that cannot be written (open in a viewer on Windows, say) is a
    warning, not an error: no figure is worth a run."""
    fig = plt.gcf() if fig is None else fig
    try:
        fig.savefig(path, dpi=FIGURE_DPI, bbox_inches=None if getattr(fig, REPORT_PANEL, False) else "tight")
    except OSError as error:
        logger.warning(f"Could not write the figure {path} ({error})")
    finally:
        plt.close(fig)


def debug_folder(run_folder):
    """Where the --output_level 3 figures of the run in *run_folder* go:
    <run>/DEBUG_FOLDER, made if missing."""
    folder = os.path.join(run_folder, DEBUG_FOLDER)
    os.makedirs(folder, exist_ok=True)
    return folder


def debug_files_folder(run_folder):
    """Where the debug files of the run in *run_folder* go: <run>/DEBUG_FILES,
    made if missing."""
    folder = os.path.join(run_folder, DEBUG_FILES)
    os.makedirs(folder, exist_ok=True)
    return folder


# Set on a figure panel made: save_figure saves it whole, not cropped
REPORT_PANEL = "_jmod_report_panel"


def panel(grid="y", layout="constrained"):
    """(fig, ax): a new figure for the run's report, PANEL_SIZE, with the look
    every one shares: no top or right border, light gridlines along *grid*
    ("y", "x", "both", or None for none) behind the data, and the channel
    colours as its colour cycle, so a series drawn without a colour takes BLUE,
    then ORANGE, and so on.  The current figure, for pyplot calls after it.

    It is saved whole (save_figure), so what it draws must fit in it: its
    *layout* is constrained (labels and titles kept inside), or None for a plot
    that sets fixed margins itself (plot_feature_importance)."""
    fig, ax = plt.subplots(figsize=PANEL_SIZE, layout=layout)
    setattr(fig, REPORT_PANEL, True)
    ax.spines[["top", "right"]].set_visible(False)
    if grid is not None:
        ax.grid(axis=grid, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_prop_cycle(color=CHANNEL_COLORS)
    return fig, ax
