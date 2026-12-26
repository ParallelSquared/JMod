import os

import numpy as np

from src.fragment_index import FragmentIndex
from src.models.spec_lib.library_store import SpectrumLibraryStore

from tests.models.spec_lib.test_library_store import FIXTURE_DIR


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


class TestQueryScratch:
    def test_result_survives_the_next_query(self):
        # query() reuses a per-thread output buffer; what it returned must not
        # change when the same thread queries again
        store, keys, rt_mz = _library()
        index = FragmentIndex.build(store, rt_mz, 10)
        frag_mz = store.get_spectrum(0)[:, 0].astype(np.float64)
        first = index.query(frag_mz, rt_mz[0, 1] - 1.0, rt_mz[0, 1] + 1.0, rt_mz[0, 0], 1.0, 1)
        kept = first.copy()
        frag_mz = store.get_spectrum(3)[:, 0].astype(np.float64)
        index.query(frag_mz, rt_mz[3, 1] - 1.0, rt_mz[3, 1] + 1.0, rt_mz[3, 0], 1.0, 1)
        assert first.tolist() == kept.tolist() == [0]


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


class TestAfterReorderSpectra:
    """A run reorders the library's spectrum data by its calibrated RT
    (sort_spectra_by_rt) before building the index: the index must come out the
    same as from the library as loaded, and still name each precursor by its
    library index."""

    @staticmethod
    def _library_and_rt_mz():
        from src.config.constants import diann_mods as MODS
        from src.models.spec_lib import spec_lib
        store = spec_lib.create_decoy_lib(
            SpectrumLibraryStore.from_tsv(os.path.join(FIXTURE_DIR, "library_edgecases.tsv")),
            rules="rev", mods=MODS)
        store.finalize_spectra()
        store.bulk_set_top_n(10)
        n = len(store.spectrum_offsets)
        # an RT order unlike the library's, so the reorder moves every part
        rt = np.random.default_rng(0).permutation(n) * 10.0
        rt_mz = np.column_stack([rt, np.asarray(store.prec_mz, dtype=np.float64)])
        return store.freeze(), rt_mz

    def test_index_and_queries_match_the_unreordered_library(self):
        loaded, rt_mz = self._library_and_rt_mz()
        reordered, _ = self._library_and_rt_mz()
        n = len(rt_mz)
        before = FragmentIndex.build(loaded, rt_mz, 10)
        before_frag_mz = loaded.top_n_frag_mz(np.arange(n))
        assert reordered.sort_spectra_by_rt(rt_mz[:, 0])
        assert not np.array_equal(reordered.spectrum_offsets, loaded.spectrum_offsets)
        after = FragmentIndex.build(reordered, rt_mz, 10)

        for got, want in zip(reordered.top_n_frag_mz(np.arange(n)), before_frag_mz):
            assert got.tobytes() == want.tobytes()
        for field, value in vars(before).items():
            if isinstance(value, np.ndarray):
                assert getattr(after, field).tobytes() == value.tobytes(), field
        for i in range(n):
            hits = _query_with_own_fragments(after, reordered, rt_mz, i)
            assert i in hits
            assert hits == _query_with_own_fragments(before, loaded, rt_mz, i)
