"""Precursor m/z lookup for the main search when no fragment index is built (timePlex).

Without the fragment index, the candidates of an MS2 scan were found by comparing the m/z and
RT of every library entry with the scan's isolation window and RT window: one pass over the
whole library per lookup (four lookups per scan with --split_win).  On a 5.6-million-entry
9-plex x 3-time-channel library that is about 13 ms per lookup, a third of the main search.

PrecursorMzLookup keeps the entries sorted by precursor m/z, so a lookup is a binary search
followed by the same comparisons on the entries of that m/z range only.  The comparisons
applied are the original expressions, on the original values, and the result is returned in
ascending library order, as np.where gave it: the candidates are identical.
"""
import numpy as np


class PrecursorMzLookup:
    """Library entries sorted by precursor m/z (column 1 of rt_mz), with their RT (column 0)
    and, if present, ion mobility (column 2) in the same order.  rt_mz must not change after
    this is built."""

    # the m/z range is taken this much wider than asked (Th); the original comparison then
    # decides, so rounding (of a window expressed as centre and half width, or of window
    # edges compared with single-precision m/z) cannot drop an entry
    PAD = 0.01

    def __init__(self, rt_mz):
        rt_mz = np.asarray(rt_mz)
        mz = np.ascontiguousarray(rt_mz[:, 1])   # dtype kept: the comparisons must see the same values
        # NaN m/z sort to the end and are never inside a range, as they never passed a comparison
        self.order = np.argsort(mz, kind="stable").astype(np.int64)
        self.mz = np.ascontiguousarray(mz[self.order])
        self.rt = np.ascontiguousarray(rt_mz[self.order, 0])
        self.im = (np.ascontiguousarray(rt_mz[self.order, 2])
                   if rt_mz.shape[1] > 2 else None)
        self._n_finite = int(np.searchsorted(self.mz, np.inf, side="right")) if len(mz) else 0

    def span(self, lo, hi):
        """Positions [i0, i1) of the sorted arrays that hold every entry with lo <= m/z <= hi
        (a superset: PAD wider on both sides)."""
        i0 = int(np.searchsorted(self.mz[:self._n_finite], lo - self.PAD, side="left"))
        i1 = int(np.searchsorted(self.mz[:self._n_finite], hi + self.PAD, side="right"))
        return i0, max(i0, i1)

    def closed_window(self, lo, hi, prec_rt=None, rt_tol=None):
        """Library indices with lo <= m/z <= hi and, if prec_rt is given, |RT - prec_rt| < rt_tol;
        ascending.  Same as np.where((mz >= lo) & (mz <= hi) & (abs(rt - prec_rt) < rt_tol))[0]."""
        i0, i1 = self.span(lo, hi)
        m = self.mz[i0:i1]
        sel = (m >= lo) & (m <= hi)
        if prec_rt is not None:
            sel &= np.abs(self.rt[i0:i1] - prec_rt) < rt_tol
        return np.sort(self.order[i0:i1][sel])

    def centred_window(self, prec_mz, half_width, prec_rt=None, rt_tol=None,
                       im_lo=-np.inf, im_hi=np.inf):
        """Library indices with |m/z - prec_mz| < half_width and, if prec_rt is given,
        |RT - prec_rt| < rt_tol; with a finite im_lo also NaN mobility or im_lo <= IM <= im_hi;
        ascending.  Same as np.where of those comparisons over the whole library."""
        i0, i1 = self.span(prec_mz - half_width, prec_mz + half_width)
        sel = np.abs(self.mz[i0:i1] - prec_mz) < half_width
        if prec_rt is not None:
            sel = np.logical_and(sel, np.abs(self.rt[i0:i1] - prec_rt) < rt_tol)
        if np.isfinite(im_lo) and self.im is not None:
            _im = self.im[i0:i1]
            sel = np.logical_and(sel, np.isnan(_im) | ((_im >= im_lo) & (_im <= im_hi)))
        return np.sort(self.order[i0:i1][sel])
