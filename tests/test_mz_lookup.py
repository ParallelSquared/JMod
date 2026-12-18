"""The sorted precursor m/z lookup returns exactly the candidates of the whole-library comparison."""
import numpy as np
import pytest

from src.mz_lookup import PrecursorMzLookup


def _library(n=20000, seed=0, with_im=True, dtype=np.float64):
    rng = np.random.default_rng(seed)
    base = rng.uniform(400, 900, n // 4)
    mz = np.concatenate([base, base, base, np.round(base, 1)])      # repeated m/z, as in timePlex blocks
    rt = rng.uniform(0, 30, len(mz))
    cols = [rt, mz]
    if with_im:
        im = rng.uniform(0.6, 1.4, len(mz))
        im[rng.random(len(mz)) < 0.2] = np.nan
        cols.append(im)
    out = np.column_stack(cols).astype(dtype)
    out[rng.integers(0, len(mz), 5), 1] = np.nan                   # entries without an m/z
    return out


def _closed(rt_mz, lo, hi, prec_rt=None, rt_tol=None):
    sel = (rt_mz[:, 1] >= lo) & (rt_mz[:, 1] <= hi)
    if prec_rt is not None:
        sel &= np.abs(rt_mz[:, 0] - prec_rt) < rt_tol
    return np.where(sel)[0]


def _centred(rt_mz, prec_mz, width, prec_rt=None, rt_tol=None, im_lo=-np.inf, im_hi=np.inf):
    if prec_rt is not None:
        b = np.logical_and(np.abs(rt_mz[:, 1] - prec_mz) < (width / 2), np.abs(rt_mz[:, 0] - prec_rt) < rt_tol)
    else:
        b = np.abs(rt_mz[:, 1] - prec_mz) < (width / 2)
    if np.isfinite(im_lo):
        im = rt_mz[:, 2]
        b = np.logical_and(b, np.isnan(im) | ((im >= im_lo) & (im <= im_hi)))
    return np.where(b)[0]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_closed_window_matches_full_comparison(dtype):
    rt_mz = _library(dtype=dtype)
    lk = PrecursorMzLookup(rt_mz)
    rng = np.random.default_rng(1)
    edges = np.concatenate([rng.uniform(380, 920, 300), rt_mz[rng.integers(0, len(rt_mz), 100), 1]])
    edges = edges[np.isfinite(edges)]
    for lo in edges:                                               # window edges on library m/z values too
        for w in (0.0, 1.0, 2.1, 8.0):
            hi = lo + w
            prec_rt, tol = rng.uniform(0, 30), rng.uniform(0.1, 3)
            for args in ((), (prec_rt, tol)):
                got, want = lk.closed_window(lo, hi, *args), _closed(rt_mz, lo, hi, *args)
                assert got.dtype == want.dtype
                assert np.array_equal(got, want)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_centred_window_matches_full_comparison(dtype):
    rt_mz = _library(dtype=dtype)
    lk = PrecursorMzLookup(rt_mz)
    rng = np.random.default_rng(2)
    centres = np.concatenate([rng.uniform(380, 920, 300), rt_mz[rng.integers(0, len(rt_mz), 100), 1] + 1.0])
    centres = centres[np.isfinite(centres)]
    for c in centres:                                              # entries exactly half a width away
        for w in (2.0, 2.1, 8.0, 25.0):
            prec_rt, tol = rng.uniform(0, 30), rng.uniform(0.1, 3)
            lo = rng.uniform(0.6, 1.2)
            for kw in ({}, {"im_lo": lo, "im_hi": lo + 0.1}):
                for args in ((None, None), (prec_rt, tol)):
                    got = lk.centred_window(c, w / 2, *args, **kw)
                    assert np.array_equal(got, _centred(rt_mz, c, w, *args, **kw))


def test_empty_and_out_of_range():
    lk = PrecursorMzLookup(np.empty((0, 3)))
    assert len(lk.closed_window(400, 500)) == 0
    rt_mz = _library(n=400)
    lk = PrecursorMzLookup(rt_mz)
    assert len(lk.closed_window(100, 200)) == 0 and len(lk.closed_window(2000, 3000)) == 0
    assert len(lk.centred_window(1500, 1.0, 5.0, 1.0)) == 0
    assert np.array_equal(lk.closed_window(0, 5000), _closed(rt_mz, 0, 5000))


def test_no_mobility_column():
    rt_mz = _library(with_im=False)
    lk = PrecursorMzLookup(rt_mz)
    assert np.array_equal(lk.centred_window(650.0, 4.0, 12.0, 1.5), _centred(rt_mz, 650.0, 8.0, 12.0, 1.5))
