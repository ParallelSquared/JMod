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

"""What JPrism needs from the MS2 quant besides its fits file (--prepare_for_JPrism).

Each plex set ms2_quant fits, at the cycles of the fits file (its apex and
ms2_quant_fits.APEX_CYCLES each side), into the run's outputs/jprism/:
  sets.parquet        one row per set: its channels, windows, apex, and each
                      cycle's scans (SETS_SCHEMA)
  library.parquet     one row per library fragment a set uses: its channel,
                      name, m/z and intensity, the row it falls in and the
                      windows that row counts from (LIBRARY_SCHEMA)
  scan_peaks.parquet  every peak of every scan any set uses, by spec_id
                      (SCAN_PEAKS_SCHEMA)
A set's fits (observed values, designs, coefficients) are the fits file's.
spec_id is a scan's scan number; a window is ms2_quant.ScanLayout's (its index).
"""

import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.quant.ms2_quant_fits import APEX_CYCLES
from src.utils.frag_encoding import decode_frag_names, get_iso
from src.utils.logger import logger

FOLDER = "jprism"

SETS_SCHEMA = pa.schema([
    ("untag_prec", pa.string()),                   # the plex set
    ("z", pa.float64()),
    ("channels", pa.list_(pa.string())),           # each channel's seq (library's channel indexes it)
    ("apex_cycle", pa.int32()),                    # the MS1 voted apex's cycle
    ("apex_rt", pa.float64()),                     # the set's first window's scan RT there
    ("windows", pa.list_(pa.int32())),             # the set's windows
    ("window_lo", pa.list_(pa.float64())),         # their m/z bounds
    ("window_hi", pa.list_(pa.float64())),
    ("window_im_lo", pa.list_(pa.float64())),      # their IM bounds (NaN without)
    ("window_im_hi", pa.list_(pa.float64())),
    ("cycles", pa.list_(pa.int32())),              # apex - APEX_CYCLES .. + APEX_CYCLES, in the run
    ("offsets", pa.list_(pa.int32())),             # each one's offset from the apex
    ("spec_ids", pa.list_(pa.list_(pa.int64()))),  # cycles x windows: the scan (null: none)
])

LIBRARY_SCHEMA = pa.schema([
    ("untag_prec", pa.string()),
    ("z", pa.float64()),
    ("channel", pa.int32()),                       # into the set's channels
    ("frag_name", pa.string()),                    # e.g. b3_1_iso1
    ("frag_iso", pa.int32()),
    ("lib_mz", pa.float64()),
    ("lib_int", pa.float64()),
    ("row", pa.int32()),                           # the fit row it falls in (the fits file's)
    ("row_lo", pa.float64()),                      # that row's m/z range
    ("row_hi", pa.float64()),
    ("row_windows", pa.list_(pa.int32())),         # the windows the row's value is summed over
])

SCAN_PEAKS_SCHEMA = pa.schema([
    ("spec_id", pa.int64()),
    ("peak_idx", pa.int32()),                      # the peak's index in its scan
    ("mz", pa.float64()),
    ("intensity", pa.float64()),
    ("mobility", pa.float64()),                    # NaN without ion mobility
])


def _table(columns, schema):
    """A table of *schema* from its columns (lists or arrays, in its order)."""
    return pa.table([pa.array(c, type=f.type) for c, f in zip(columns, schema)], schema=schema)


class JPrismTables:
    """outputs/jprism/: a recorder of quantify_ms2's (each fitted set to fit_set,
    in its workers; what that keeps to add, in its loop; then write)."""
    name = "JPrism tables"

    def __init__(self, results_folder, ms2scans):
        """*ms2scans*: the run's MS2 scans (DIAspectra.ms2scans), for their peaks."""
        self.folder = os.path.join(results_folder, "outputs", FOLDER)
        self.ms2scans = ms2scans
        self.sets, self.library, self.scans = [], [], set()

    def fit_set(self, rows, d, apex, apex_fit, ctx):
        """The set's sets row, its library rows (columns, LIBRARY_SCHEMA's
        order) and the scans it uses (indices into the run's MS2 scans)."""
        layout, w0 = ctx.layout, int(d.windows[0])
        untag, z = str(rows["untag_prec"].iloc[0]), float(rows["z"].iloc[0])
        cycles, offsets, spec_ids, used = [], [], [], []
        for offset in range(-APEX_CYCLES, APEX_CYCLES + 1):
            cycle = apex + offset
            idx = [int(layout.scans[w][cycle]) if 0 <= cycle < len(layout.scans[w]) else -1 for w in d.windows]
            if max(idx) < 0:                       # past the run's start or end
                continue
            cycles.append(cycle)
            offsets.append(offset)
            spec_ids.append([int(ctx.ms2scans[i].scan_num) if i >= 0 else None for i in idx])
            used.extend(i for i in idx if i >= 0)
        rt = float(layout.rt[w0][apex])
        set_row = (untag, z, list(d.seqs), apex, rt, d.windows.astype(np.int32),
                   layout.lo[d.windows], layout.hi[d.windows], layout.im_lo[d.windows], layout.im_hi[d.windows],
                   cycles, offsets, spec_ids)

        n = d.frag_mz.size
        row_windows = [d.windows[d.row_windows[r]].astype(np.int32) for r in range(len(d.M))]
        library = ([untag] * n, np.full(n, z), d.frag_col.astype(np.int32), list(decode_frag_names(d.frag_code)),
                   get_iso(d.frag_code).astype(np.int32), d.frag_mz, d.frag_int, d.frag_row.astype(np.int32),
                   d.row_lo[d.frag_row], d.row_hi[d.frag_row], [row_windows[r] for r in d.frag_row])
        return set_row, library, used

    def add(self, kept):
        set_row, library, used = kept
        self.sets.append(set_row)
        self.library.append(library)
        self.scans.update(used)

    def write(self):
        """sets, library and scan_peaks (none fitted: empty tables)."""
        os.makedirs(self.folder, exist_ok=True)
        sets = list(zip(*self.sets)) if self.sets else [[] for _ in SETS_SCHEMA]
        pq.write_table(_table([list(c) for c in sets], SETS_SCHEMA), os.path.join(self.folder, "sets.parquet"))

        library = [[] for _ in LIBRARY_SCHEMA]
        for set_lib in self.library:
            for col, values in zip(library, set_lib):
                col.extend(values)
        pq.write_table(_table(library, LIBRARY_SCHEMA), os.path.join(self.folder, "library.parquet"))

        peaks = [[] for _ in SCAN_PEAKS_SCHEMA]
        scans = sorted(self.scans, key=lambda i: int(self.ms2scans[i].scan_num)) if self.scans else []
        for i in scans:
            s = self.ms2scans[i]
            mz = np.asarray(s.mz, dtype=float)
            mob = getattr(s, "mobility", None)
            peaks[0].append(np.full(mz.size, int(s.scan_num), dtype=np.int64))
            peaks[1].append(np.arange(mz.size, dtype=np.int32))
            peaks[2].append(mz)
            peaks[3].append(np.asarray(s.intens, dtype=float))
            peaks[4].append(np.full(mz.size, np.nan) if mob is None else np.asarray(mob, dtype=float))
        peaks = [np.concatenate(c) if c else [] for c in peaks]
        pq.write_table(_table(peaks, SCAN_PEAKS_SCHEMA), os.path.join(self.folder, "scan_peaks.parquet"))
        logger.info(f"MS2 quant: JPrism tables ({len(self.sets)} sets, {len(scans)} scans) written to {self.folder}")
