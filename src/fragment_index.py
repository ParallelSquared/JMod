"""
Fragment ion index for fast candidate pre-filtering in DIA spectral fitting.

Builds a nominal-mass-binned index of fragment ions with u16 fractional m/z
encoding. Queries count fragment matches per precursor within a DIA isolation
window and RT tolerance, returning candidates with >= atleast_m matches.

Uses numba JIT compilation for the inner query loop to avoid Python overhead.
"""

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

import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit


@njit(inline='always')
def _searchsorted_left_f32(arr, lo, hi, val):
    """Binary search for leftmost insertion point of val in arr[lo:hi]."""
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] < val:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(inline='always')
def _searchsorted_right_f32(arr, lo, hi, val):
    """Binary search for rightmost insertion point of val in arr[lo:hi]."""
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] <= val:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(nogil=True)
def _query_all_partitions_jit(
        # DIA observed fragment m/z values
        dia_mz_array, mz_tol_ppm,
        # DIA isolation window bounds
        win_lo, win_hi,
        # Query parameters
        prec_rt, rt_tol, atleast_m,
        # Partition metadata (one entry per partition)
        part_rt_lo, part_rt_hi, part_n_precursors, part_min_nominal,
        # Fragment data — concatenated across partitions
        all_flat_prec_mz, all_flat_deficit, all_flat_prec_idx,
        flat_offsets,       # int64[n_partitions+1] — into fragment arrays
        # Bin metadata — concatenated across partitions
        all_bin_offsets, all_bin_lengths,
        bin_meta_offsets,   # int64[n_partitions+1] — into bin arrays
        # Precursor metadata — concatenated across partitions
        all_prec_global_idx, all_prec_rt, all_prec_im,
        prec_offsets,       # int64[n_partitions+1] — into precursor arrays
        # IM admission window: aligned library IM must fall inside it.
        # Pass (-inf, +inf) to disable.
        im_gate_lo, im_gate_hi,
        # Output buffer (pre-allocated, max possible size)
        out_indices):
    """Full query across all partitions in one nogil pass.

    Computes ion nominals, deficits, and tolerances internally to avoid
    GIL-holding numpy calls in the Python wrapper.

    Returns the number of results written to out_indices.
    """
    # Precompute per-ion nominal, deficit, tol (replaces 3 numpy calls in Python)
    n_ions = len(dia_mz_array)
    ion_nominals = np.empty(n_ions, dtype=np.int32)
    ion_deficits = np.empty(n_ions, dtype=np.int32)
    ion_tols = np.empty(n_ions, dtype=np.int32)
    ppm_factor = mz_tol_ppm * 1e-6 * 65536.0
    for i in range(n_ions):
        nom = int(np.floor(dia_mz_array[i]))
        ion_nominals[i] = nom
        ion_deficits[i] = int(np.round((dia_mz_array[i] - nom) * 65536.0))
        # np.ceil equivalent for positive values
        tol_f = nom * ppm_factor
        tol_i = int(tol_f)
        if tol_f > tol_i:
            tol_i += 1
        ion_tols[i] = tol_i

    n_partitions = len(part_rt_lo)
    rt_lo_bound = prec_rt - rt_tol
    rt_hi_bound = prec_rt + rt_tol
    n_results = 0

    for p in range(n_partitions):
        # Partition RT overlap check
        if part_rt_hi[p] < rt_lo_bound or part_rt_lo[p] > rt_hi_bound:
            continue

        # Skip empty partitions
        frag_start = flat_offsets[p]
        frag_end = flat_offsets[p + 1]
        if frag_start == frag_end:
            continue

        n_prec = part_n_precursors[p]
        min_nominal = part_min_nominal[p]
        prec_start = prec_offsets[p]

        # Bin arrays for this partition
        bin_start = bin_meta_offsets[p]
        bin_end = bin_meta_offsets[p + 1]
        n_bins = bin_end - bin_start

        # Fragment arrays for this partition (views via offset)
        p_flat_prec_mz = all_flat_prec_mz[frag_start:frag_end]
        p_flat_deficit = all_flat_deficit[frag_start:frag_end]
        p_flat_prec_idx = all_flat_prec_idx[frag_start:frag_end]
        p_bin_offsets = all_bin_offsets[bin_start:bin_end]
        p_bin_lengths = all_bin_lengths[bin_start:bin_end]

        # Zero counter for this partition (stack-allocated via array)
        counter = np.zeros(n_prec, dtype=np.int32)

        # ── Inner query loop (same logic as _query_partition_jit) ──
        for i in range(n_ions):
            nominal = ion_nominals[i]
            query_deficit = ion_deficits[i]
            tol_u16 = ion_tols[i]

            # Query primary nominal bin
            bin_idx = nominal - min_nominal
            if 0 <= bin_idx < n_bins:
                length = p_bin_lengths[bin_idx]
                if length > 0:
                    offset = p_bin_offsets[bin_idx]
                    lo = _searchsorted_left_f32(p_flat_prec_mz, offset, offset + length, win_lo)
                    hi = _searchsorted_right_f32(p_flat_prec_mz, offset, offset + length, win_hi)
                    for j in range(lo, hi):
                        diff = p_flat_deficit[j] - query_deficit
                        if diff < 0:
                            diff = -diff
                        if diff <= tol_u16:
                            counter[p_flat_prec_idx[j]] += 1

            # Handle 1 Da boundary wrapping — low side
            if query_deficit - tol_u16 < 0:
                wrapped_deficit = 65536 + (query_deficit - tol_u16)
                wrapped_tol = -(query_deficit - tol_u16)
                bin_idx_lo = (nominal - 1) - min_nominal
                if 0 <= bin_idx_lo < n_bins:
                    length = p_bin_lengths[bin_idx_lo]
                    if length > 0:
                        offset = p_bin_offsets[bin_idx_lo]
                        lo = _searchsorted_left_f32(p_flat_prec_mz, offset, offset + length, win_lo)
                        hi = _searchsorted_right_f32(p_flat_prec_mz, offset, offset + length, win_hi)
                        for j in range(lo, hi):
                            diff = p_flat_deficit[j] - wrapped_deficit
                            if diff < 0:
                                diff = -diff
                            if diff <= wrapped_tol:
                                counter[p_flat_prec_idx[j]] += 1

            # Handle 1 Da boundary wrapping — high side
            if query_deficit + tol_u16 > 65535:
                wrapped_deficit = (query_deficit + tol_u16) - 65536
                wrapped_tol = (query_deficit + tol_u16) - 65535
                bin_idx_hi = (nominal + 1) - min_nominal
                if 0 <= bin_idx_hi < n_bins:
                    length = p_bin_lengths[bin_idx_hi]
                    if length > 0:
                        offset = p_bin_offsets[bin_idx_hi]
                        lo = _searchsorted_left_f32(p_flat_prec_mz, offset, offset + length, win_lo)
                        hi = _searchsorted_right_f32(p_flat_prec_mz, offset, offset + length, win_hi)
                        for j in range(lo, hi):
                            diff = p_flat_deficit[j] - wrapped_deficit
                            if diff < 0:
                                diff = -diff
                            if diff <= wrapped_tol:
                                counter[p_flat_prec_idx[j]] += 1

        # ── Collect passing precursors with RT filter ──
        for k in range(n_prec):
            if counter[k] >= atleast_m:
                p_rt = all_prec_rt[prec_start + k]
                if p_rt - prec_rt < rt_tol and prec_rt - p_rt < rt_tol:
                    # IM admission: the library's aligned 1/K0 must be compatible
                    # with this spectrum's mobility band.  NaN means the library
                    # has no IM for this precursor, which is not a rejection.
                    p_im = all_prec_im[prec_start + k]
                    if p_im == p_im and (p_im < im_gate_lo or p_im > im_gate_hi):
                        continue
                    out_indices[n_results] = all_prec_global_idx[prec_start + k]
                    n_results += 1

    return n_results


# Per-thread scratch for query()'s output: sized to every precursor in the
# index, it is ~4 MB at a million precursors, and allocating it per spectrum
# goes to the OS each time.  One per search thread, grown when an index needs more.
_query_scratch = threading.local()


def _fill_partition(library, entries, frag_counts, prec_mzs, flat_prec_mz, flat_deficit, flat_prec_idx):
    """Index one partition's fragments into its slices of the flat arrays.

    *entries* are the partition's library entries in RT order, with
    *frag_counts* top-N fragments and precursor m/z *prec_mzs* each.  Its
    fragments are grouped by nominal mass and sorted by precursor m/z within
    each nominal mass, and written to *flat_prec_mz*, *flat_deficit* and
    *flat_prec_idx* (views the length of its fragments).  Returns its
    (min_nominal, bin_offsets, bin_lengths)."""
    if len(flat_prec_mz) == 0:
        return 0, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    _, frag_mz = library.top_n_frag_mz(entries)
    frag_prec_mz = np.repeat(prec_mzs, frag_counts)
    frag_prec_idx = np.repeat(np.arange(len(entries), dtype=np.int32), frag_counts)

    # Nominal mass and deficit (u16 fraction of the nominal mass)
    nominal = np.floor(frag_mz).astype(np.int32)
    deficit = np.round((frag_mz - nominal) * 65536).astype(np.int32)

    # Sort by nominal mass, then by prec_mz within each nominal
    sort_order = np.lexsort((frag_prec_mz, nominal))
    nominal = nominal[sort_order]
    flat_prec_mz[:] = frag_prec_mz[sort_order]
    flat_deficit[:] = deficit[sort_order]
    flat_prec_idx[:] = frag_prec_idx[sort_order]

    # Bin offsets and lengths, one bin per nominal mass from min to max;
    # an empty bin has offset 0
    min_nom = int(nominal[0])
    counts = np.bincount(nominal - min_nom).astype(np.int32)
    bin_offsets = np.zeros(len(counts), dtype=np.int32)
    np.cumsum(counts[:-1], out=bin_offsets[1:])
    bin_offsets[counts == 0] = 0
    return min_nom, bin_offsets, counts


class FragmentIndex:
    """Fragment ion index for fast candidate pre-filtering.

    Precursors are split into partitions of consecutive RT, each holding at
    most max_frags_per_partition fragments (unless one precursor has more).
    All partitions share flat arrays, with an offset table per kind:
      - fragments (flat_offsets): all_flat_prec_mz, all_flat_deficit,
        all_flat_prec_idx, grouped by nominal mass within a partition;
      - bins (bin_meta_offsets): all_bin_offsets, all_bin_lengths, one bin per
        nominal mass from the partition's part_min_nominal;
      - precursors (prec_offsets): all_prec_global_idx, all_prec_rt,
        all_prec_im, in RT order.
    """

    def __init__(self, mz_tol_ppm: float):
        self.mz_tol_ppm = mz_tol_ppm
        self.part_rt_lo = np.empty(0, dtype=np.float32)
        self.part_rt_hi = np.empty(0, dtype=np.float32)
        self.part_n_precursors = np.empty(0, dtype=np.int32)
        self.part_min_nominal = np.empty(0, dtype=np.int32)
        self.all_flat_prec_mz = np.empty(0, dtype=np.float32)
        self.all_flat_deficit = np.empty(0, dtype=np.int32)
        self.all_flat_prec_idx = np.empty(0, dtype=np.int32)
        self.flat_offsets = np.zeros(1, dtype=np.int64)
        self.all_bin_offsets = np.empty(0, dtype=np.int32)
        self.all_bin_lengths = np.empty(0, dtype=np.int32)
        self.bin_meta_offsets = np.zeros(1, dtype=np.int64)
        self.all_prec_global_idx = np.empty(0, dtype=np.uint32)
        self.all_prec_rt = np.empty(0, dtype=np.float32)
        self.all_prec_im = np.empty(0, dtype=np.float32)
        self.prec_offsets = np.zeros(1, dtype=np.int64)
        self._total_precursors = 0

    @classmethod
    def build(cls, library, rt_mz, mz_tol_ppm,
              max_frags_per_partition=312_000, include=None, n_threads=1):
        """Build a FragmentIndex from a spectrum library.

        Args:
            library: SpectrumLibraryStore — each entry's top-N fragments are indexed
                     (top_n_frag_mz).
            rt_mz: ndarray shape (len(library), 2 or 3), row i for library entry i —
                   col 0 = calibrated RT, col 1 = calibrated precursor m/z, optional
                   col 2 = library IM aligned onto observed 1/K0 (NaN where the
                   library has no IM). Any precursor m/z offsets (e.g. for decoys)
                   should be pre-applied; IM must NOT be offset for decoys.
            mz_tol_ppm: float — fragment m/z tolerance in ppm.
            max_frags_per_partition: int — max fragments per partition (~312K for L3 cache fit).
            include: optional bool array over the entries — precursors set False are
                     left out of the index and so can never be candidates. Returned
                     indices stay global.
            n_threads: int — partitions indexed at once.  Each writes its own
                     slices of the preallocated flat arrays.
        """
        idx = cls(mz_tol_ppm)

        # Sort by calibrated RT
        rt_order = np.argsort(rt_mz[:, 0])
        if include is not None:
            rt_order = rt_order[include[rt_order]]

        n = len(rt_order)
        if n == 0:
            return idx

        # Fragments per precursor (top_n only), in RT order
        frag_counts = library.top_n_lengths[rt_order].astype(np.int64)
        cumulative = np.cumsum(frag_counts)

        # Partitions: a new one starts at the first precursor that takes the
        # running fragment count past max_frags_per_partition
        partition_starts = [0]
        while True:
            last_cut = partition_starts[-1]
            before = cumulative[last_cut - 1] if last_cut > 0 else 0
            cut = int(np.searchsorted(cumulative, before + max_frags_per_partition, side='right'))
            if cut >= n:
                break
            partition_starts.append(max(cut, last_cut + 1))
        starts = np.array(partition_starts, dtype=np.int64)
        ends = np.append(starts[1:], n)

        # Precursors, in RT order: partition p holds rt_order[starts[p]:ends[p]]
        idx.prec_offsets = np.append(starts, n)
        idx.part_n_precursors = (ends - starts).astype(np.int32)
        idx.all_prec_global_idx = rt_order.astype(np.uint32)
        idx.all_prec_rt = rt_mz[rt_order, 0].astype(np.float32)
        if rt_mz.shape[1] > 2:
            idx.all_prec_im = rt_mz[rt_order, 2].astype(np.float32)
        else:
            idx.all_prec_im = np.full(n, np.nan, dtype=np.float32)
        # min/max, not first/last: a NaN RT sorts last and makes its partition's bounds NaN
        idx.part_rt_lo = np.minimum.reduceat(idx.all_prec_rt, starts)
        idx.part_rt_hi = np.maximum.reduceat(idx.all_prec_rt, starts)
        prec_mzs = rt_mz[rt_order, 1].astype(np.float32)

        # Fragments: partition p's are flat_offsets[p]:flat_offsets[p + 1]
        idx.flat_offsets = np.concatenate(([0], cumulative[ends - 1])).astype(np.int64)
        n_frags = int(idx.flat_offsets[-1])
        idx.all_flat_prec_mz = np.empty(n_frags, dtype=np.float32)
        idx.all_flat_deficit = np.empty(n_frags, dtype=np.int32)
        idx.all_flat_prec_idx = np.empty(n_frags, dtype=np.int32)

        def fill(p):
            s, e = starts[p], ends[p]
            lo, hi = idx.flat_offsets[p], idx.flat_offsets[p + 1]
            return _fill_partition(library, rt_order[s:e], frag_counts[s:e], prec_mzs[s:e],
                                   idx.all_flat_prec_mz[lo:hi], idx.all_flat_deficit[lo:hi],
                                   idx.all_flat_prec_idx[lo:hi])

        if n_threads > 1:
            with ThreadPoolExecutor(max_workers=n_threads) as pool:
                bins = list(pool.map(fill, range(len(starts))))
        else:
            bins = [fill(p) for p in range(len(starts))]

        # Bins: partition p's are bin_meta_offsets[p]:bin_meta_offsets[p + 1]
        idx.part_min_nominal = np.array([b[0] for b in bins], dtype=np.int32)
        idx.all_bin_offsets = np.concatenate([b[1] for b in bins]).astype(np.int32)
        idx.all_bin_lengths = np.concatenate([b[2] for b in bins]).astype(np.int32)
        idx.bin_meta_offsets = np.concatenate(([0], np.cumsum([len(b[1]) for b in bins]))).astype(np.int64)

        idx._total_precursors = n
        return idx

    def query(self, dia_mz_array, win_lo, win_hi, prec_rt, rt_tol, atleast_m,
              im_gate_lo=-np.inf, im_gate_hi=np.inf):
        """Return global indices of precursors with >= atleast_m fragment matches within RT window.

        Args:
            dia_mz_array: 1D array of observed ion m/z values from DIA spectrum.
            win_lo: float — lower bound of DIA isolation window (prec_mz - windowWidth/2).
            win_hi: float — upper bound of DIA isolation window (prec_mz + windowWidth/2).
            prec_rt: float — retention time of the DIA spectrum.
            rt_tol: float — RT tolerance for candidate filtering.
            atleast_m: int — minimum fragment match count.
            im_gate_lo/im_gate_hi: float — admission window for the aligned library IM
                (spectrum band widened by the library-IM accuracy). Defaults to
                (-inf, +inf), i.e. no IM constraint.

        Returns:
            np.ndarray of uint32 global indices into all_keys/rt_mz.
        """
        if self._total_precursors == 0:
            return np.empty(0, dtype=np.uint32)

        # Output buffer — worst case: all precursors pass
        out_indices = getattr(_query_scratch, "out", None)
        if out_indices is None or out_indices.shape[0] < self._total_precursors:
            out_indices = np.empty(self._total_precursors, dtype=np.uint32)
            _query_scratch.out = out_indices

        n_results = _query_all_partitions_jit(
            dia_mz_array, self.mz_tol_ppm,
            np.float32(win_lo), np.float32(win_hi),
            prec_rt, rt_tol, atleast_m,
            self.part_rt_lo, self.part_rt_hi, self.part_n_precursors, self.part_min_nominal,
            self.all_flat_prec_mz, self.all_flat_deficit, self.all_flat_prec_idx,
            self.flat_offsets,
            self.all_bin_offsets, self.all_bin_lengths,
            self.bin_meta_offsets,
            self.all_prec_global_idx, self.all_prec_rt, self.all_prec_im,
            self.prec_offsets,
            np.float32(im_gate_lo), np.float32(im_gate_hi),
            out_indices,
        )

        # A copy: the scratch is overwritten by this thread's next query
        return out_indices[:n_results].copy()
