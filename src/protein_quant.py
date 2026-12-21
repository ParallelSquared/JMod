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

"""Protein quantities: MaxLFQ (Cox et al. 2014) of each protein group in each
sample (a run's channel), from its precursors' plex_Area (protein_quantities).

MaxLFQ: for each pair of samples sharing at least *min_shared* precursors, the
median log2 ratio over those precursors; the profile that best fits all those
ratios (least squares, per connected set of samples); then shifted so that its
summed intensity equals the summed precursor intensity over its samples.  A
sample with no ratio to any other sample, as a protein seen in one sample
only, gets no value."""

import numpy as np
import polars as pl
from numba import njit, prange

@njit(nogil=True)
def _maxlfq_one(matrix, min_shared):
    """MaxLFQ of one protein: *matrix* is its log2 precursor (rows) by sample
    (columns) intensities, NaN where missing.  Returns each sample's log2
    quantity, NaN where it has none."""
    n_prec, n_samples = matrix.shape
    out = np.full(n_samples, np.nan)
    if n_samples == 1:
        return out
    laplacian = np.zeros((n_samples, n_samples))
    rhs = np.zeros(n_samples)
    parent = np.arange(n_samples)
    diffs = np.empty(n_prec)
    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            n = 0
            for p in range(n_prec):
                a = matrix[p, i]
                b = matrix[p, j]
                if not (np.isnan(a) or np.isnan(b)):
                    diffs[n] = a - b
                    n += 1
            if n == 0 or n < min_shared:
                continue
            r = np.median(diffs[:n])
            laplacian[i, i] += 1.0
            laplacian[j, j] += 1.0
            laplacian[i, j] -= 1.0
            laplacian[j, i] -= 1.0
            rhs[i] += r
            rhs[j] -= r
            ri = i
            while parent[ri] != ri:
                ri = parent[ri]
            rj = j
            while parent[rj] != rj:
                rj = parent[rj]
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)

    roots = np.empty(n_samples, dtype=np.int64)
    for i in range(n_samples):
        r = i
        while parent[r] != r:
            r = parent[r]
        roots[i] = r
    for root in np.unique(roots):
        members = np.where(roots == root)[0]
        if len(members) < 2:
            continue
        m = len(members)
        a = np.zeros((m + 1, m))
        b = np.zeros(m + 1)
        for x in range(m):
            for y in range(m):
                a[x, y] = laplacian[members[x], members[y]]
            b[x] = rhs[members[x]]
            a[m, x] = 1.0
        profile = np.linalg.lstsq(a, b)[0]
        total = 0.0
        for x in range(m):
            for p in range(n_prec):
                v = matrix[p, members[x]]
                if not np.isnan(v):
                    total += 2.0 ** v
        shift = np.log2(total) - np.log2(np.sum(2.0 ** profile))
        for x in range(m):
            out[members[x]] = profile[x] + shift
    return out


@njit(nogil=True, parallel=True)
def _maxlfq_all(cell_start, prec_start, cell_of_row, prec_of_row, log2, min_shared):
    """_maxlfq_one for every protein, in parallel: protein k's rows are
    prec_start[k]:prec_start[k + 1], its (protein, sample) cells
    cell_start[k]:cell_start[k + 1]."""
    out = np.full(cell_start[-1], np.nan)
    for k in prange(len(cell_start) - 1):
        r0, r1 = prec_start[k], prec_start[k + 1]
        c0, c1 = cell_start[k], cell_start[k + 1]
        n_prec = 0
        for r in range(r0, r1):
            n_prec = max(n_prec, prec_of_row[r] + 1)
        matrix = np.full((n_prec, c1 - c0), np.nan)
        for r in range(r0, r1):
            matrix[prec_of_row[r], cell_of_row[r] - c0] = log2[r]
        out[c0:c1] = _maxlfq_one(matrix, min_shared)
    return out


def maxlfq(protein, sample, precursor, intensity, min_shared=1):
    """Long-format input: one row per (protein, sample, precursor), linear
    intensity > 0.  Returns (protein, sample, MaxLFQ linear), NaN where none."""
    rows = (
        pl.DataFrame({"protein": protein, "sample": sample, "precursor": precursor,
                      "log2": np.log2(np.asarray(intensity, dtype=np.float64))})
        .sort("protein", "sample", "precursor")
    )
    cells = rows.select("protein", "sample").unique(maintain_order=True)
    if rows.is_empty():
        return cells.with_columns(pl.lit(None, dtype=pl.Float64).alias("MaxLFQ"))
    rows = rows.join(cells.with_row_index("cell"), on=["protein", "sample"], how="left", maintain_order="left")
    rows = rows.with_columns(
        (pl.col("precursor").rank("dense").over("protein") - 1).cast(pl.Int64).alias("prec_idx"))
    prot_rows = rows["protein"].to_numpy()
    prot_cells = cells["protein"].to_numpy()
    starts_rows = np.flatnonzero(np.r_[True, prot_rows[1:] != prot_rows[:-1], True])
    starts_cells = np.flatnonzero(np.r_[True, prot_cells[1:] != prot_cells[:-1], True])
    values = _maxlfq_all(starts_cells.astype(np.int64), starts_rows.astype(np.int64),
                         rows["cell"].to_numpy().astype(np.int64), rows["prec_idx"].to_numpy(),
                         rows["log2"].to_numpy(), int(min_shared))
    return cells.with_columns(pl.Series("MaxLFQ", np.exp2(values)))


def protein_quantities(ids, fdr_threshold, sample_columns, min_shared=1):
    """Each protein group's MaxLFQ in each sample, from the combined IDs *ids*
    (multi_run.collect_results: targets at Qvalue below *fdr_threshold*, one
    row per untagged precursor per sample, with protein_group and plex_Area).
    A sample is a value of *sample_columns* (multi_run.combined_proteins: the
    run and its channels).  One row per protein group and sample:

      Protein_MaxLFQ          from the group's precursors in the sample
      Protein_Channel_MaxLFQ  from those also at Channel_Qvalue below
                              *fdr_threshold* (only with a channel FDR)

    A precursor (untag_prec) with no MS1 quantity (plex_Area 0 or missing)
    has no log ratio, and is left out.  *min_shared* is the precursors two
    samples must share for their ratio to count."""
    keys = list(sample_columns)
    rows = ids.filter(pl.col("protein_group").is_not_null() & (pl.col("plex_Area") > 0))
    samples = rows.select(keys).unique().sort(keys).with_row_index("_sample")
    rows = rows.join(samples, on=keys, how="left")
    levels = {"Protein_MaxLFQ": rows}
    if "Channel_Qvalue" in ids.columns:
        levels["Protein_Channel_MaxLFQ"] = rows.filter(pl.col("Channel_Qvalue") < fdr_threshold)
    out = None
    for name, level in levels.items():
        q = (maxlfq(level["protein_group"].to_numpy(), level["_sample"].to_numpy(), level["untag_prec"].to_numpy(),
                    level["plex_Area"].to_numpy(), min_shared)
             .rename({"protein": "protein_group", "sample": "_sample", "MaxLFQ": name})
             .with_columns(pl.col("_sample").cast(samples["_sample"].dtype)))
        out = q if out is None else out.join(q, on=["protein_group", "_sample"], how="full", coalesce=True)
    if out is None or out.is_empty():
        return pl.DataFrame(schema={"protein_group": pl.String, **{k: ids.schema[k] for k in keys},
                                    **{name: pl.Float64 for name in levels}})
    return out.join(samples, on="_sample", how="left").select("protein_group", *keys, *levels)
