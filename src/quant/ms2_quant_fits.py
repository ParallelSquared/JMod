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

"""The MS2 quant's fits, for developing the quant (--write_ms2_quant_fits).

Each plex set ms2_quant fits is fitted again at APEX_CYCLES cycles each side of
its apex, the same way (ms2_quant.observed, ms2_quant.fit_cycle), and every fit
goes to the run's outputs/ms2_quant_fits.parquet (FIT_SCHEMA): one row per plex
set, fit (the channel-specific one, or an ion's) and cycle, offset 0 the apex
-- its rows' m/z, its design, each row's observed value and the coefficients.
The apex rows are the fits that give the quants in the run's IDs.
"""

import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.quant.ms2_quant import fit_cycle, observed
from src.utils.frag_encoding import decode_frag_name
from src.utils.logger import logger

APEX_CYCLES = 2               # the apex cycle and this many each side
FITS_FILE = "ms2_quant_fits.parquet"

FIT_SCHEMA = pa.schema([
    ("untag_prec", pa.string()),             # the plex set
    ("z", pa.float64()),
    ("fit", pa.string()),                    # "channel_specific", or the ion (b5_1, ...)
    ("offset", pa.int32()),                  # cycles from the apex (0: the apex)
    ("cycle", pa.int32()),                   # the DIA cycle (ms2_quant.ScanLayout's)
    ("rt", pa.float64()),                    # the set's first window's scan RT there
    ("channels", pa.list_(pa.string())),     # the fit's columns: each channel's seq
    ("row_mz", pa.list_(pa.float64())),      # each row's m/z (its range's centre)
    ("design_row", pa.list_(pa.int32())),    # the design's nonzero entries:
    ("design_col", pa.list_(pa.int32())),    #   row, channel (into row_mz,
    ("design_value", pa.list_(pa.float64())),  # channels), library intensity
    ("observed", pa.list_(pa.float64())),    # each row's observed value
    ("coeff", pa.list_(pa.float64())),       # each channel's NNLS coefficient
])


def _record(prefix, name, offset, cycle, rt, seqs, mz, A, y, coef):
    """One row of the file (FIT_SCHEMA's order): the design as its nonzero entries."""
    r, c = np.nonzero(A)
    return (*prefix, name, offset, cycle, rt, seqs, mz, r.astype(np.int32), c.astype(np.int32), A[r, c], y, coef)


class QuantFits:
    """The fits file: a recorder of quantify_ms2's (each fitted set to fit_set,
    in its workers; what that keeps to add, in its loop; then write)."""
    name = "fits file"

    def __init__(self, results_folder):
        self.path = os.path.join(results_folder, "outputs", FITS_FILE)
        self.records = []

    def fit_set(self, rows, d, apex, apex_fit, ctx):
        """The set's file rows (*rows*: its target rows of the run's IDs; *d*,
        *apex*, *apex_fit*: ms2_quant.quantify_set's), the apex's from its fit,
        the other cycles' fitted here; a cycle past the run's start or end left
        out."""
        w0 = int(d.windows[0])
        prefix = (str(rows["untag_prec"].iloc[0]), float(rows["z"].iloc[0]))
        row_mz = (d.row_lo + d.row_hi) / 2
        names = [decode_frag_name(u) for u in d.ion_codes]
        out = []
        for offset in range(-APEX_CYCLES, APEX_CYCLES + 1):
            cycle = apex + offset
            if offset == 0:
                y, cs, per_ion = apex_fit
            else:
                y = observed(d, cycle, ctx)
                if y is None:
                    continue
                cs, per_ion = fit_cycle(d, y)
            rt = float(ctx.layout.rt[w0][cycle]) if 0 <= cycle < len(ctx.layout.rt[w0]) else np.nan
            out.append(_record(prefix, "channel_specific", offset, cycle, rt, d.seqs, row_mz, d.M, y, cs))
            for name, (r, A), coef in zip(names, d.ions, per_ion):
                out.append(_record(prefix, name, offset, cycle, rt, d.seqs, row_mz[r], A, y[r], coef))
        return out

    def add(self, records):
        self.records.extend(records)

    def write(self):
        """The file, every set's rows (none: an empty file of FIT_SCHEMA)."""
        columns = list(zip(*self.records)) if self.records else [[] for _ in FIT_SCHEMA]
        table = pa.table([pa.array(list(c), type=f.type) for c, f in zip(columns, FIT_SCHEMA)],
                         schema=FIT_SCHEMA)
        pq.write_table(table, self.path)
        logger.info(f"MS2 quant: {len(self.records)} fits written to {self.path}")
