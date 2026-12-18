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

"""A run's report: one page, <run>/RUN_REPORT, written when the run ends.

The run's figures are saved as PNGs while it goes (save_figure), each made at
figures.PANEL_SIZE (figures.panel).  When the run ends, finished or failed,
write_run_report places them in a fixed grid, LAYOUT: a row per part of the
run, four panels to a row, each figure always in the same slot, so the pages of
two runs compare at a glance.  A slot whose figure the run
did not make is left blank; a row none of whose figures it made shrinks to a
line saying so (no ion mobility data, no decoy channel; on a failed run's page,
which says it failed, that the run stopped before it).  Each PNG goes in pixel
for pixel, so zooming in shows it as sharp as the PNG.

The figures placed are then deleted.  Only LAYOUT's figures go in: --debug's,
in debug/plots, never do, and a PNG LAYOUT does not name is kept and logged.  A
figure that should be on the page needs a slot here.

When the runs are combined (multi_run.combine_runs), write_experiment_report
puts the experiment's report together, <experiment>/EXPERIMENT_REPORT: every
run's page, bookmarked by run.  The run pages stay, so --combine_results can
put them together again.
"""
import os
import sys
from datetime import date

import numpy as np
from matplotlib.figure import Figure
from PIL import Image

from src.utils.figures import DEBUG_FOLDER, FIGURE_DPI, MUTED_COLOR, PANEL_SIZE, TEXT_COLOR
from src.utils.logger import logger
from src.utils.misc_functions import datestamped

RUN_REPORT = "search_qc_report.pdf"
EXPERIMENT_REPORT = "experiment_qc_report.pdf"

# (row, its four slots: a figure's path in the run folder, or None for an empty
# slot; what the row's note says when the run made none of them).  The
# folders and file names are those the modules writing them name (test_run_report
# checks them)
LAYOUT = [
    ("Identifications", ["ids/ids_over_rt.png", "ids/ids_over_mz.png",
                         "ids/ids_by_last_aa_over_rt.png", "ids/ids_by_charge.png"],
     "not made"),
    ("RT alignment", ["first_search/OriginalRTfit.png", "first_search/RTfit.png",
                      "first_search/RtResidual.png", "first_search/RTdiff.png"],
     "not made"),
    ("m/z alignment", ["first_search/MZrtfit.png", "first_search/MZfit.png",
                       "first_search/MZdiff.png", None],
     "not made"),
    ("Ion mobility", ["first_search/IMfit.png", "first_search/IMdiff.png",
                      "first_search/im_precision.png", None],
     "not made: no ion mobility data, or a timePlex search"),
    ("Scoring", ["scoring/score.png", "scoring/feature_importance.png", None, None],
     "not made"),
    # the channel score and feature importance under the scoring's own
    ("Channel FDR", ["channel_fdr/channel_score_by_channel.png", "channel_fdr/feature_importance.png",
                     "channel_fdr/ids_vs_channel_qvalue.png", "channel_fdr/ids_retained_at_channel_qvalue.png"],
     "not made: no decoy channel"),
]
COLUMNS = 4

# The page, in inches: margins, the title above the rows, the row labels to
# their left, the gap between two panels, and a row shrunk to its note
MARGIN = 0.4
TITLE = 0.8
LABEL = 0.5
GAP = 0.25
NOTE = 0.45


def write_run_report(runState, finished=True):
    """The run's report page into <results folder>/RUN_REPORT, and the figures
    it placed deleted.  Returns its path, or None when it could not be written:
    then a warning, and the PNGs are kept.  A failed run's too (not *finished*),
    with whatever it got to."""
    run_folder = runState.results_folder
    out = os.path.join(run_folder, RUN_REPORT)
    part = out + ".part"
    try:
        placed = _write_page(run_folder, part, finished)
        os.replace(part, out)
    except Exception as error:
        logger.warning(f"Could not write the run report {out} ({type(error).__name__}: {error}); "
                       f"its figures are kept")
        _discard(part)
        return None
    _delete(placed, run_folder)
    unplaced = sorted(os.path.relpath(png, run_folder).replace("\\", "/") for png in _pngs(run_folder))
    if unplaced:
        logger.warning(f"Figures not in the run report (no slot in run_report.LAYOUT), kept: {', '.join(unplaced)}")
    return out


FAILED_NOTE = "not made: the run failed before it"


def page_rows(run_folder, finished=True):
    """LAYOUT for the run in *run_folder*: [(row, its slots' paths (a figure's
    full path, or None), its note, whether it is shown in full)].  A row is
    shown when the run made any of its figures; else it is its note, or
    FAILED_NOTE if the run did not finish."""
    rows = []
    for label, slots, note in LAYOUT:
        note = note if finished else FAILED_NOTE
        paths = [os.path.join(run_folder, s) if s is not None else None for s in slots]
        rows.append((label, paths, note, any(p is not None and os.path.exists(p) for p in paths)))
    return rows


def _write_page(run_folder, out, finished=True):
    """The page into *out* (a PDF).  Returns the PNGs it placed."""
    rows = page_rows(run_folder, finished)
    panel_w, panel_h = PANEL_SIZE
    width = 2 * MARGIN + LABEL + COLUMNS * panel_w + (COLUMNS - 1) * GAP
    heights = [panel_h if shown else NOTE for *_, shown in rows]
    height = TITLE + MARGIN + sum(heights) + (len(rows) - 1) * GAP

    fig = Figure(figsize=(width, height))
    name = os.path.basename(os.path.normpath(run_folder)).removesuffix("_results")
    name += "" if finished else "  (run failed)"
    fig.text(0.5, 1 - (TITLE / 2) / height, name, ha="center", va="center", fontsize=18, color=TEXT_COLOR)
    fig.text(1 - MARGIN / width, MARGIN / 2 / height, f"JMod run report, {date.today():%Y-%m-%d}",
             ha="right", va="center", fontsize=8, color=MUTED_COLOR)
    placed = []
    top = TITLE
    for (label, paths, note, shown), row_h in zip(rows, heights):
        if not shown:
            fig.text((MARGIN + LABEL) / width, 1 - (top + row_h / 2) / height, f"{label}: {note}",
                     ha="left", va="center", fontsize=12, color=MUTED_COLOR, style="italic")
            top += row_h + GAP
            continue
        fig.text(MARGIN / width, 1 - (top + row_h / 2) / height, label, rotation=90,
                 ha="left", va="center", fontsize=13, color=MUTED_COLOR)
        for column, path in enumerate(paths):
            left = MARGIN + LABEL + column * (panel_w + GAP)
            if path is not None and os.path.exists(path):
                _figure_panel(fig, path, (left, top), (width, height))
                placed.append(path)
        top += row_h + GAP

    with _pdf_pages()(out) as pdf:
        pdf.savefig(fig)
    return placed


def write_experiment_report(experiment_dir, run_folders):
    """The experiment's report, <experiment_dir>/EXPERIMENT_REPORT (datestamped
    if one is there already, as combine_runs' other files are): every run's
    page (its RUN_REPORT; *run_folders* {run index: results folder}, in run
    order), each run bookmarked.  The run pages are kept.  Returns the report's
    path, or None (a warning) when it could not be written or no run has a page."""
    from pypdf import PdfReader, PdfWriter

    out = datestamped(os.path.join(experiment_dir, EXPERIMENT_REPORT))
    part = out + ".part"
    missing = []
    try:
        writer = PdfWriter()
        bookmarks = []
        for run_idx in sorted(run_folders):
            run_pdf = os.path.join(run_folders[run_idx], RUN_REPORT)
            if not os.path.isfile(run_pdf):
                missing.append(os.path.basename(os.path.normpath(run_folders[run_idx])))
                continue
            bookmarks.append((_run_name(run_folders[run_idx]), len(writer.pages)))
            for run_page in PdfReader(run_pdf).pages:
                writer.add_page(run_page)
        if not bookmarks:
            logger.warning(f"No experiment report: no run has a {RUN_REPORT}")
            return None
        for title, page_number in bookmarks:
            writer.add_outline_item(title, page_number)
        writer.page_mode = "/UseOutlines"
        with open(part, "wb") as f:
            writer.write(f)
        os.replace(part, out)
    except Exception as error:
        logger.warning(f"Could not write the experiment report {out} ({type(error).__name__}: {error})")
        _discard(part)
        return None
    if missing:
        logger.warning(f"Experiment report: no {RUN_REPORT} for {', '.join(missing)}, so not in it")
    return out


def _run_name(run_folder):
    return os.path.basename(os.path.normpath(run_folder)).removesuffix("_results")


def _figure_panel(fig, png, corner, page):
    """*png* in the panel whose top left is *corner* (inches from the page's top
    left), at its own size (FIGURE_DPI), smaller only if it is bigger than the
    panel, and centred in it."""
    image = _rgb(png)
    w, h = image.shape[1] / FIGURE_DPI, image.shape[0] / FIGURE_DPI
    scale = min(1.0, PANEL_SIZE[0] / w, PANEL_SIZE[1] / h)
    w, h = w * scale, h * scale
    left = corner[0] + (PANEL_SIZE[0] - w) / 2
    top = corner[1] + (PANEL_SIZE[1] - h) / 2
    ax = fig.add_axes((left / page[0], 1 - (top + h) / page[1], w / page[0], h / page[1]))
    ax.imshow(image, interpolation="none", aspect="auto")
    ax.set_axis_off()


def _pngs(folder):
    """Every PNG below *folder*, but those in --debug's folder."""
    debug = os.path.normpath(os.path.join(folder, DEBUG_FOLDER))
    found = []
    for root, dirs, files in os.walk(folder):
        if os.path.normpath(root).startswith(debug):
            continue
        found += [os.path.join(root, f) for f in files if f.lower().endswith(".png")]
    return found


def _pdf_pages():
    """matplotlib's PdfPages, its module imported without lxml.

    The PDF backend imports fontTools.subset, which imports lxml if it can, and
    lxml does not declare free-threading support: loading it turns the GIL back
    on for the rest of the process, every run after this one included.  fontTools
    only wants lxml to subset fonts with SVG glyphs, which matplotlib's are not,
    and does without it; so lxml is hidden while the backend is imported."""
    module = "matplotlib.backends.backend_pdf"
    if module not in sys.modules and "lxml" not in sys.modules:
        sys.modules["lxml"] = None              # makes "import lxml" an ImportError
        try:
            __import__(module)
        finally:
            del sys.modules["lxml"]
    from matplotlib.backends.backend_pdf import PdfPages
    return PdfPages


def _rgb(png):
    """*png* as an RGB array, any transparency flattened onto white."""
    with Image.open(png) as image:
        image.load()
        if image.mode in ("RGBA", "LA", "P"):
            image = image.convert("RGBA")
            flat = Image.new("RGB", image.size, "white")
            flat.paste(image, mask=image.getchannel("A"))
            image = flat
        return np.asarray(image.convert("RGB"))


def _delete(pngs, root):
    """*pngs*, then any folder below *root* they leave empty."""
    folders = set()
    for png in pngs:
        _discard(png)
        folders.add(os.path.dirname(png))
    # deepest first, so a folder emptied by its subfolder's removal goes too
    for folder in sorted(folders, key=len, reverse=True):
        while os.path.normpath(folder) != os.path.normpath(root):
            try:
                os.rmdir(folder)
            except OSError:
                break
            folder = os.path.dirname(folder)


def _discard(path):
    try:
        os.remove(path)
    except OSError:
        pass
