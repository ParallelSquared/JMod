"""lookup_ms1_data (all rows at once) gives the table of lookup_ms1_data_list (one row at a time)."""
import numpy as np
import polars as pl
import pytest

from src.preliminary_search import lookup_ms1_data, lookup_ms1_data_list
from src.utils.io.load_files import Spectrum


class _Scan:
    closest_peak = Spectrum.closest_peak

    def __init__(self, scan_num, mz, intens, mobility=None):
        self.scan_num, self.mz, self.intens, self.mobility = scan_num, mz, intens, mobility


class _Spectra:
    def __init__(self, n_ms1=40, n_ms2=600, seed=0, mobility=False, dtype=np.float32):
        rng = np.random.default_rng(seed)
        self.ms1scans = []
        for i in range(n_ms1):
            mz = np.sort(rng.uniform(400, 900, rng.integers(1, 400))).astype(dtype)
            mz[::7] = mz[::7].round(1)                         # values the targets can tie on
            mz = np.sort(mz)
            self.ms1scans.append(_Scan(1000 + 50 * i, mz, rng.uniform(1, 1e6, len(mz)).astype(dtype),
                                       rng.uniform(0.6, 1.4, len(mz)).astype(np.float32) if mobility else None))
        ms2_nums = rng.permutation(np.arange(5000, 5000 + n_ms2))
        self.ms2_by_id = {int(s): i for i, s in enumerate(ms2_nums)}
        self.ms2_to_ms1_map = rng.integers(0, n_ms1, n_ms2)

    get_nearest_ms1_for_scan = __import__("src.utils.io.load_files", fromlist=["SpectrumFile"]).SpectrumFile.get_nearest_ms1_for_scan


def _rows(sp, n=20000, seed=1, as_text=True):
    rng = np.random.default_rng(seed)
    scans = rng.choice(list(sp.ms2_by_id), n)
    mz = rng.uniform(380, 920, n)
    # targets exactly on peaks, and exactly halfway between two neighbouring peaks
    for j in range(0, n, 5):
        s = sp.ms1scans[sp.ms2_to_ms1_map[sp.ms2_by_id[int(scans[j])]]].mz
        k = rng.integers(0, len(s))
        mz[j] = float(s[k]) if (j // 5) % 2 or k == 0 else (float(s[k]) + float(s[k - 1])) / 2
    ids = [f"controllerType=0 controllerNumber=1 scan={s}" for s in scans] if as_text else scans.astype(np.int64)
    return pl.DataFrame({"spec_id": ids, "mz": mz})


@pytest.mark.parametrize("mobility", [False, True])
@pytest.mark.parametrize("as_text", [True, False])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_same_table(mobility, as_text, dtype):
    sp = _Spectra(mobility=mobility, dtype=dtype)
    df = _rows(sp, as_text=as_text)
    want = pl.DataFrame(lookup_ms1_data_list(df, sp))
    got = lookup_ms1_data(df, sp)
    assert got.schema == want.schema
    assert got.equals(want, null_equal=True)


def test_unknown_scan_and_bad_name_raise_as_before():
    sp = _Spectra()
    df = pl.DataFrame({"spec_id": ["scan=5000", "scan=1"], "mz": [500.0, 600.0]})
    with pytest.raises(KeyError):
        lookup_ms1_data(df, sp)
    df = pl.DataFrame({"spec_id": ["scan=5000", "no number"], "mz": [500.0, 600.0]})
    with pytest.raises(ValueError):
        lookup_ms1_data(df, sp)


def test_empty_table():
    sp = _Spectra()
    df = pl.DataFrame({"spec_id": pl.Series([], dtype=pl.Utf8), "mz": pl.Series([], dtype=pl.Float64)})
    assert lookup_ms1_data(df, sp).height == 0
