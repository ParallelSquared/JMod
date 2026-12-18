import os

import numpy as np

from src.fragment_index import FragmentIndex
from src.models.spec_lib.library_store import SpectrumLibraryStore

from tests.models.spec_lib.test_library_snapshots import FIXTURE_DIR


def _library():
    """Four-precursor library with an rt_mz that keeps every precursor apart in RT."""
    store = SpectrumLibraryStore.from_tsv(os.path.join(FIXTURE_DIR, "library_edgecases.tsv"))
    store.finalize_spectra()
    store.bulk_set_top_n(10)
    keys = list(store)
    rt_mz = np.column_stack([np.arange(len(keys)) * 10.0,
                             np.asarray(store.prec_mz, dtype=np.float64)])
    return store, keys, rt_mz


def _query_with_own_fragments(index, store, rt_mz, i):
    """Query the index with precursor i's own fragments, at its m/z and RT."""
    frag_mz = store.get_spectrum(i)[:, 0].astype(np.float64)
    mz, rt = rt_mz[i, 1], rt_mz[i, 0]
    return index.query(frag_mz, mz - 1.0, mz + 1.0, rt, 1.0, 1).tolist()


class TestBuildInclude:
    def test_without_include_every_precursor_is_indexed(self):
        store, keys, rt_mz = _library()
        index = FragmentIndex.build(store, rt_mz, 10)
        assert sorted(index.all_prec_global_idx.tolist()) == list(range(len(keys)))

    def test_excluded_precursors_are_left_out(self):
        store, keys, rt_mz = _library()
        include = np.array([True, False, True, False])
        index = FragmentIndex.build(store, rt_mz, 10, include=include)
        assert sorted(index.all_prec_global_idx.tolist()) == [0, 2]

    def test_query_returns_library_index_of_included_precursor(self):
        # With 0 and 1 excluded, precursor 2 is the first one indexed; the query
        # must still report it as 2, its position in the library
        store, keys, rt_mz = _library()
        include = np.array([False, False, True, True])
        index = FragmentIndex.build(store, rt_mz, 10, include=include)
        assert _query_with_own_fragments(index, store, rt_mz, 2) == [2]

    def test_query_never_returns_excluded_precursor(self):
        store, keys, rt_mz = _library()
        include = np.array([False, True, True, True])
        index = FragmentIndex.build(store, rt_mz, 10, include=include)
        assert 0 not in _query_with_own_fragments(index, store, rt_mz, 0)

    def test_all_excluded_gives_empty_index(self):
        store, keys, rt_mz = _library()
        include = np.zeros(len(keys), dtype=bool)
        index = FragmentIndex.build(store, rt_mz, 10, include=include)
        assert _query_with_own_fragments(index, store, rt_mz, 0) == []


class TestBuildFromFlatArrays:
    """build reads each entry's top-N fragments from the store's flat arrays
    (top_n_frag_mz), each partition on its own, on n_threads threads."""

    @staticmethod
    def _store(finalize):
        store = SpectrumLibraryStore.from_tsv(os.path.join(FIXTURE_DIR, "library_edgecases.tsv"))
        if finalize:
            store.finalize_spectra()
        store.bulk_set_top_n(3)
        return store

    def test_top_n_frag_mz_matches_each_entry(self):
        for finalize in (True, False):
            store = self._store(finalize)
            idx = np.array([3, 0, 2, 1])
            lengths, mz = store.top_n_frag_mz(idx)
            expected = [store.get_spectrum(i)[store.get_top_n(i), 0] for i in idx]
            assert lengths.tolist() == [len(e) for e in expected]
            assert mz.tolist() == np.concatenate(expected).tolist()

    def test_threads_give_the_same_index(self):
        store, keys, rt_mz = _library()
        whole = FragmentIndex.build(store, rt_mz, 10, max_frags_per_partition=5)
        threaded = FragmentIndex.build(store, rt_mz, 10, max_frags_per_partition=5, n_threads=4)
        assert len(whole.part_n_precursors) > 1
        for field in ("all_flat_prec_mz", "all_flat_deficit", "all_flat_prec_idx", "flat_offsets",
                      "all_bin_offsets", "all_bin_lengths", "bin_meta_offsets", "all_prec_global_idx",
                      "all_prec_rt", "all_prec_im", "prec_offsets", "part_rt_lo", "part_rt_hi",
                      "part_n_precursors", "part_min_nominal"):
            a, b = getattr(whole, field), getattr(threaded, field)
            assert a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind == 'f')

    def test_partitions_hold_at_most_the_limit_unless_one_precursor_exceeds_it(self):
        store, keys, rt_mz = _library()
        index = FragmentIndex.build(store, rt_mz, 10, max_frags_per_partition=3)
        sizes = np.diff(index.flat_offsets)
        assert len(sizes) > 1
        assert all(size <= 3 or n == 1 for size, n in zip(sizes, index.part_n_precursors))
        assert sorted(index.all_prec_global_idx.tolist()) == list(range(len(keys)))


class TestTimeplexStackedRows:
    """timePlex search library: one row per (peptide, time channel), stacked channel by
    channel (row k * n + i is peptide i in channel k, with channel k's RT), as
    calibrate_library builds it.  The index sees each row with its own RT."""

    K = 3
    GAP = 100.0   # minutes between time channels: far wider than any query window

    def _stacked(self):
        store, keys, rt_mz = _library()
        n = len(keys)
        plex_lib = {}
        for k in range(self.K):
            for key in keys:
                plex_lib[key + (k,)] = store[key]
        stacked = SpectrumLibraryStore.from_dict(plex_lib)
        rt_mz_k = np.concatenate([np.column_stack([rt_mz[:, 0] + k * self.GAP, rt_mz[:, 1]])
                                  for k in range(self.K)])
        return stacked, rt_mz_k, n

    def _query(self, index, stacked, rt_mz_k, i, rt, rt_tol):
        frag_mz = stacked.get_spectrum(i)[:, 0].astype(np.float64)
        mz = rt_mz_k[i, 1]
        return index.query(frag_mz, mz - 1.0, mz + 1.0, rt, rt_tol, 1).tolist()

    def test_every_channel_copy_is_indexed(self):
        stacked, rt_mz_k, n = self._stacked()
        index = FragmentIndex.build(stacked, rt_mz_k, 10)
        assert sorted(index.all_prec_global_idx.tolist()) == list(range(self.K * n))

    def test_query_at_a_channels_rt_returns_that_channels_row(self):
        stacked, rt_mz_k, n = self._stacked()
        index = FragmentIndex.build(stacked, rt_mz_k, 10, n_threads=2)
        for i in range(n):
            for k in range(self.K):
                hits = self._query(index, stacked, rt_mz_k, i, rt_mz_k[k * n + i, 0], 1.0)
                assert k * n + i in hits
                assert not any(h % n == i and h // n != k for h in hits)

    def test_window_spanning_channels_returns_every_copy_inside_it(self):
        stacked, rt_mz_k, n = self._stacked()
        index = FragmentIndex.build(stacked, rt_mz_k, 10)
        # centred between channels 0 and 1, wide enough for both, not channel 2
        rt = rt_mz_k[0, 0] + self.GAP / 2
        hits = self._query(index, stacked, rt_mz_k, 0, rt, self.GAP / 2 + 1.0)
        assert {0, n}.issubset(hits)
        assert 2 * n not in hits
