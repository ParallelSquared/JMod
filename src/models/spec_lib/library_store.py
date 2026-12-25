#  Copyright (c) 2026. Parallel Squared Technology Institute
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

import numpy as np
from numba import njit
from collections import Counter
import os
from src.utils.errors import JModError
from src.utils.frag_encoding import encode_frag_name, encode_frag_names, encode_frag_columns, decode_frag_names
import re


# ---------------------------------------------------------------------------
# Field name constants — used by _EntryView to route reads/writes
# ---------------------------------------------------------------------------
_SCALAR_STR_FIELDS = frozenset({
    'mod_seq', 'seq', 'protein_group', 'protein_name', 'genes', 'UniprotID',
})
_SCALAR_FLOAT_FIELDS = frozenset({
    'prec_mz', 'prec_z', 'iRT', 'IonMob',
})
_ALL_SCALAR_FIELDS = _SCALAR_STR_FIELDS | _SCALAR_FLOAT_FIELDS

# The 20 canonical amino acids.  Anything else is dropped at load: B/X/Z have
# no mass, and U/O/J have one but the RT/IM models (JRIF) cannot represent them.
_STANDARD_RESIDUES = frozenset("ACDEFGHIKLMNPQRSTVWY")

# Version stamp for the .npz binary cache. Bump whenever parsing semantics
# change so stale caches are re-parsed instead of silently loaded.
# 6: both the N-term semantics change and the dtype narrowing shipped as 5
# 7: U/O/J dropped from the accepted residues
# 8: precursors in library retention time order (was first appearance)
STORE_VERSION = 8


class StaleStoreCacheError(ValueError):
    """Raised by :meth:`SpectrumLibraryStore.load` when the .npz cache was
    written by a different (or unstamped) parser version."""


# Most a reorder keeps in its ring buffer, in elements (256 MB of float32);
# an entry that moves further is copied aside as it is read (the stash)
_REORDER_RING_LIMIT = 1 << 26


@njit(nogil=True, cache=False)
def _reorder_walk(offsets, lengths, order, src_order, base, cap, lagging):
    """Step through a reorder as _reorder_segments_jit does, reading the old
    data a whole entry at a time in *src_order* (the entries by old offset).

    Returns (the furthest any entry's old data starts behind the read position
    when the entry is written, how many entries with data lag more than
    *cap*), and fills *lagging*, when it is long enough, with those entries."""
    r = base
    w = base
    j = 0
    worst = 0
    n_lagging = 0
    for i in range(len(order)):
        e = order[i]
        start = offsets[e]
        n = np.int64(lengths[e])
        end = max(start + n, w + n)
        while r < end:
            se = src_order[j]
            r = offsets[se] + np.int64(lengths[se])
            j += 1
        if r - start > worst:
            worst = r - start
        if n > 0 and r - start > cap:
            if n_lagging < len(lagging):
                lagging[n_lagging] = e
            n_lagging += 1
        w += n
    return worst, n_lagging


@njit(nogil=True, cache=False)
def _reorder_segments_jit(arr, offsets, lengths, order, src_order, base, ring,
                          stash_starts, stash_at, stash):
    """Rewrite *arr*'s entries, contiguous from *base*, in *order*, in place.

    The read position r runs ahead through the old data, an entry at a time
    in *src_order*, copying it into *ring* (element p at p % len(ring), a
    power of two); each entry is written at w once r has passed both its old
    data and the place it goes, so nothing is overwritten before it is read.
    Entries that fall further behind than the ring holds (_reorder_walk) are
    also copied into *stash* as they are read: *stash_starts* are their old
    offsets, sorted, and *stash_at* where each begins in *stash*."""
    mask = len(ring) - 1
    r = base
    w = base
    j = 0
    q = 0
    for i in range(len(order)):
        e = order[i]
        start = offsets[e]
        n = np.int64(lengths[e])
        end = max(start + n, w + n)
        while r < end:
            se = src_order[j]
            s0 = offsets[se]
            sn = np.int64(lengths[se])
            for k in range(sn):
                ring[(s0 + k) & mask] = arr[s0 + k]
            while q < len(stash_starts) and stash_starts[q] < s0:
                q += 1
            if sn > 0 and q < len(stash_starts) and stash_starts[q] == s0:
                at = stash_at[q]
                for k in range(sn):
                    stash[at + k] = arr[s0 + k]
            r = s0 + sn
            j += 1
        s = np.searchsorted(stash_starts, start)
        if n > 0 and s < len(stash_starts) and stash_starts[s] == start:
            at = stash_at[s]
            for k in range(n):
                arr[w + k] = stash[at + k]
        else:
            for k in range(n):
                arr[w + k] = ring[(start + k) & mask]
        w += n


def _reorder_plan(offsets, lengths, order, src_order, base, ring_limit=_REORDER_RING_LIMIT):
    """The ring length and stash (_reorder_segments_jit) for a reorder: a ring
    long enough for every entry, up to *ring_limit*, and the rest stashed.
    Returns (ring length, stash_starts, stash_at, stash length)."""
    none = np.empty(0, dtype=np.int64)
    worst, _ = _reorder_walk(offsets, lengths, order, src_order, base, np.int64(1 << 62), none)
    cap = min(1 << (max(int(worst), 1) - 1).bit_length(), ring_limit)
    _, n_lagging = _reorder_walk(offsets, lengths, order, src_order, base, np.int64(cap), none)
    lagging = np.empty(n_lagging, dtype=np.int64)
    if n_lagging:
        _reorder_walk(offsets, lengths, order, src_order, base, np.int64(cap), lagging)
    starts = offsets[lagging]
    by_start = np.argsort(starts)
    stash_lengths = lengths[lagging][by_start].astype(np.int64)
    stash_at = np.concatenate(([0], np.cumsum(stash_lengths)[:-1])).astype(np.int64) if n_lagging else none
    return cap, starts[by_start], stash_at, int(stash_lengths.sum())


def _segment_gather(offsets, lengths):
    """Positions of the segments at *offsets* with *lengths*, one after another."""
    lengths = np.asarray(lengths, dtype=np.int64)
    if not len(lengths):
        return np.empty(0, dtype=np.int64)
    starts = np.concatenate(([0], np.cumsum(lengths[:-1])))
    return (np.repeat(np.asarray(offsets, dtype=np.int64) - starts, lengths)
            + np.arange(int(lengths.sum()), dtype=np.int64))


def _reorder_part(offsets, lengths, arrays, order, a, b, ring_limit=_REORDER_RING_LIMIT):
    """sort_spectra_by_rt for one part (entries a to b) of one set of arrays
    sharing *offsets* and *lengths*.  Returns whether anything moved."""
    part_offsets = offsets[a:b]
    src_order = a + np.argsort(part_offsets, kind="stable")
    if np.array_equal(order, src_order):
        return False
    part_lengths = lengths[a:b].astype(np.int64)
    total = int(part_lengths.sum())
    if total == 0:
        return False
    base = int(part_offsets.min())
    if int((part_offsets + part_lengths).max()) - base != total:
        raise RuntimeError("Library spectra are not contiguous; cannot reorder them in place")
    offsets_i64 = np.ascontiguousarray(offsets, dtype=np.int64)
    order = np.ascontiguousarray(order, dtype=np.int64)
    src_order = np.ascontiguousarray(src_order, dtype=np.int64)
    cap, stash_starts, stash_at, stash_len = _reorder_plan(
        offsets_i64, lengths, order, src_order, base, ring_limit)
    for arr in arrays:
        frozen = not arr.flags.writeable      # freeze() made it read-only
        arr.flags.writeable = True
        _reorder_segments_jit(arr, offsets_i64, lengths, order, src_order, base,
                              np.empty(cap, dtype=arr.dtype), stash_starts, stash_at,
                              np.empty(stash_len, dtype=arr.dtype))
        if isinstance(arr, np.memmap):
            arr.flush()
        arr.flags.writeable = not frozen
    new = np.empty(b - a, dtype=offsets.dtype)
    new[order - a] = base + np.concatenate(([0], np.cumsum(part_lengths[order - a][:-1])))
    frozen = not offsets.flags.writeable
    offsets.flags.writeable = True
    offsets[a:b] = new
    offsets.flags.writeable = not frozen
    return True


def _source_stamp(source):
    """(size in bytes, modification time in whole seconds) of the library file
    *source*.  Whole seconds: SMB and FAT keep coarser times than local disks,
    and the same file must give the same stamp from every computer."""
    st = os.stat(source)
    return st.st_size, int(st.st_mtime)


def check_store_cache(data, path, source):
    """Raise StaleStoreCacheError unless *data*, the members of the binary
    cache *path* (an open npz or a dict of its arrays), was written by this
    parser version from the library file *source* as it is now."""
    cached_version = int(data['store_version']) if 'store_version' in data else None
    if cached_version != STORE_VERSION:
        raise StaleStoreCacheError(
            f"Cache {path} has store_version={cached_version}, "
            f"expected {STORE_VERSION}; re-parse the library."
        )
    if 'source_size' not in data or 'source_mtime' not in data:
        raise StaleStoreCacheError(f"Cache {path} does not record which library it was made from")
    if (int(data['source_size']), int(data['source_mtime'])) != _source_stamp(source):
        raise StaleStoreCacheError(f"{source} has changed since cache {path} was written")


def _charges_to_uint8(values):
    """Validate precursor charges and narrow to the store's uint8 dtype.

    Any non-integral or out-of-range value is a hard error — malformed input
    must never be silently truncated into a uint8.
    """
    arr = np.asarray(values, dtype=np.float64)
    ok = (arr == np.floor(arr)) & (arr >= 1) & (arr <= 255)
    if not np.all(ok):
        raise ValueError(
            f"PrecursorCharge must be an integer in [1, 255]; found {arr[~ok][0]}")
    return arr.astype(np.uint8)

_ALL_KNOWN_FIELDS = _ALL_SCALAR_FIELDS | frozenset({
    'spectrum', 'ordered_frags', 'ordered_frag_codes', 'frag_intensities',
    'frags', 'top_n', 'parent_idx', 'spec_frags',
})


def _ensure_frag_codes(value):
    """Convert fragment names to int32 codes if they are strings."""
    arr = np.asarray(value)
    if arr.dtype == np.int32:
        return arr
    # object or string dtype — encode from strings
    return encode_frag_names(arr)


class KeyIndex:
    """Compact replacement for the (mod_seq, charge) -> row dict.

    Stores an int64 hash per row plus its argsort; lookup is searchsorted on
    the sorted hashes followed by a verify scan against the store's mod_seq /
    prec_z arrays (collision handling). ~12 B/row instead of ~200 B/row of
    dict + tuple objects. Never serialized — load() rebuilds it, so
    per-process string-hash salting is fine.

    Charge is canonicalized to float before hashing; int-charge lookups work
    because hash(2) == hash(2.0) and verification compares numerically —
    preserving the laxity some callers rely on. Read-only: the store's
    mutating dict API is unavailable when backed by a KeyIndex.
    """

    __slots__ = ('_store', '_sorted', '_order')

    def __init__(self, store):
        mod_seq = store.mod_seq
        n = len(mod_seq)
        if n > 2_000_000:
            from src.utils.logger import logger
            logger.info(f"Building key index ({n:,} entries)")
        import time
        t0 = time.perf_counter()
        hashes = np.empty(n, dtype=np.int64)
        # chunked tolist keeps the Python-float transient bounded (~4M objects)
        chunk = 4_000_000
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            zs = store.prec_z[a:b].tolist()
            hashes[a:b] = np.fromiter(
                (hash((mod_seq[i], zs[i - a])) for i in range(a, b)),
                dtype=np.int64, count=b - a,
            )
        self._store = store
        self._order = np.argsort(hashes, kind='stable')
        self._sorted = hashes[self._order]
        if n > 2_000_000:
            from src.utils.logger import logger
            logger.info(f"Key index built ({time.perf_counter() - t0:.1f}s)")

    @staticmethod
    def _canonical(key):
        try:
            return (key[0], float(key[1]))
        except (TypeError, ValueError, IndexError):
            return None

    def _find(self, key):
        k = self._canonical(key)
        if k is None:
            return -1
        h = hash(k)
        lo = int(np.searchsorted(self._sorted, h, side='left'))
        hi = int(np.searchsorted(self._sorted, h, side='right'))
        mod_seq, prec_z = self._store.mod_seq, self._store.prec_z
        for j in range(lo, hi):
            i = int(self._order[j])
            if mod_seq[i] == k[0] and prec_z[i] == k[1]:
                return i
        return -1

    def __getitem__(self, key):
        i = self._find(key)
        if i < 0:
            raise KeyError(key)
        return i

    def get(self, key, default=None):
        i = self._find(key)
        return default if i < 0 else i

    def __contains__(self, key):
        return self._find(key) >= 0

    def __len__(self):
        return len(self._sorted)

    def __iter__(self):
        mod_seq, prec_z = self._store.mod_seq, self._store.prec_z
        for i in range(len(self._sorted)):
            yield (mod_seq[i], float(prec_z[i]))

    def keys(self):
        return iter(self)

    def items(self):
        mod_seq, prec_z = self._store.mod_seq, self._store.prec_z
        for i in range(len(self._sorted)):
            yield (mod_seq[i], float(prec_z[i])), i

    def values(self):
        return iter(range(len(self._sorted)))

    def batch(self, keys):
        """Vectorized multi-key lookup; raises KeyError on any miss."""
        key_list = list(keys)
        hashes = np.fromiter(
            (hash((k[0], float(k[1]))) for k in key_list),
            dtype=np.int64, count=len(key_list),
        )
        los = np.searchsorted(self._sorted, hashes, side='left')
        his = np.searchsorted(self._sorted, hashes, side='right')
        mod_seq, prec_z = self._store.mod_seq, self._store.prec_z
        out = []
        for k, lo, hi in zip(key_list, los, his):
            for j in range(lo, hi):
                i = int(self._order[j])
                if mod_seq[i] == k[0] and prec_z[i] == float(k[1]):
                    out.append(i)
                    break
            else:
                raise KeyError(k)
        return out

    def __setitem__(self, key, value):
        raise NotImplementedError(
            "KeyIndex-backed stores are read-only; build via a factory instead")

    def __delitem__(self, key):
        raise NotImplementedError(
            "KeyIndex-backed stores are read-only; build via a factory instead")


class _TargetView:
    """Lightweight proxy that restricts iteration to target entries only.

    Shares all underlying numpy arrays with the parent store — no copies.
    ``__getitem__`` delegates to the full store so any key (including decoy)
    still works for direct lookups.

    ``copy.deepcopy`` returns a target-only ``SpectrumLibraryStore`` so that
    ``MZRTfit`` can safely mutate the copy without affecting the combined store.
    """

    __slots__ = ('_store',)

    def __init__(self, store):
        self._store = store

    def __len__(self):
        return self._store.n_targets

    def __iter__(self):
        s = self._store
        for i in range(s.n_targets):
            yield (s.mod_seq[i], float(s.prec_z[i]))

    def __contains__(self, key):
        idx = self._store.key_to_idx.get(key)
        return idx is not None and idx < self._store.n_targets

    def __getitem__(self, key):
        return self._store[key]

    def __setitem__(self, key, value):
        self._store[key] = value

    def keys(self):
        return iter(self)

    def values(self):
        store = self._store
        for key in self:
            yield store[key]

    def items(self):
        store = self._store
        for key in self:
            yield key, store[key]

    def get(self, key, default=None):
        if key in self:
            return self._store[key]
        return default

    def to_diann_df(self):
        """Export only target entries as a DIA-NN-format Polars DataFrame."""
        return self._store.to_diann_df(n=self._store.n_targets)

    def __getattr__(self, name):
        """Delegate attribute access to the underlying store for methods
        not explicitly overridden (e.g. resolve_indices)."""
        return getattr(self._store, name)

    def __deepcopy__(self, memo):
        """Return a target-only SpectrumLibraryStore (independent copy)."""
        return self._store._copy_targets()

# Canonical column name -> priority-ordered tuple of accepted input spellings.
# Canonical names match to_diann_df's output columns. Resolution is
# select-with-alias, not rename: alias lists overlap (ProteinID feeds both
# ProteinName and ProteinID when ProteinName is absent), so one source column
# may legitimately populate more than one canonical field.
#
# Known input/output asymmetries, preserved deliberately:
# - input prefers FragmentNumber, output emits FragmentSeriesNumber
# - input prefers Tr_recalibrated, output emits RT
_LIBRARY_COLUMN_ALIASES = {
    "Decoy":                ("Decoy",),
    "ModifiedPeptide":      ("ModifiedPeptide", "ModifiedSequence", "Modified.Sequence", "ModifiedPeptideSequence"),
    "StrippedPeptide":      ("StrippedPeptide", "PeptideSequence", "Stripped.Sequence"),
    "PrecursorCharge":      ("PrecursorCharge", "Precursor.Charge"),
    "PrecursorMz":          ("PrecursorMz", "Precursor.Mz"),
    "RT":                   ("Tr_recalibrated", "RT", "iRT", "AverageExperimentalRetentionTime", "NormalizedRetentionTime"),
    "IonMobility":          ("IonMobility", "IM", "PrecursorIonMobility"),
    "ProteinGroup":         ("ProteinGroup", "Protein.Group", "ProteinId"),
    "ProteinName":          ("ProteinName", "Protein.Names", "ProteinID", "ProteinId"),
    "ProteinID":            ("ProteinID", "UniprotID", "Protein.Ids", "ProteinId"),
    "Genes":                ("Genes", "GeneName"),
    "FragmentType":         ("FragmentType", "Fragment.Type"),
    "FragmentSeriesNumber": ("FragmentNumber", "FragmentSeriesNumber", "Fragment.Series.Number"),
    "FragmentCharge":       ("FragmentCharge", "Fragment.Charge"),
    "FragmentLossType":     ("FragmentLossType", "Fragment.Loss.Type"),
    "FragmentMz":           ("FragmentMz", "ProductMz", "Product.Mz"),
    "RelativeIntensity":    ("RelativeIntensity", "LibraryIntensity", "Relative.Intensity"),
}


def _scan_library_tsv(path):
    import polars as pl
    # infer_schema=False reads every column as Utf8 and
    # missing_utf8_is_empty_string keeps empty cells as "" rather than null,
    # together mirroring csv.DictReader
    return pl.scan_csv(path, separator="\t", infer_schema=False,
                       missing_utf8_is_empty_string=True)


def _scan_library_parquet(path):
    import polars as pl
    return pl.scan_parquet(path)


# Fragment-row formats: extension -> callable returning a polars LazyFrame.
# A new format only supplies bytes-to-frame; alias resolution is shared.
# (.blib carries spectra rather than fragment rows and keeps its own SQLite
# path in SpectrumLibraryStore.from_blib.)
_LIBRARY_READERS = {
    "tsv": _scan_library_tsv,
    "parquet": _scan_library_parquet,
}


class PooledStringColumn:
    """Interned string column: uint32 codes into a shared pool of uniques.

    Behaves like an object array for element reads/writes (``col[i]`` -> str,
    ``col[i] = s`` interns) and for slicing/fancy indexing (returns a new
    column sharing the pool), so per-entry consumers work unchanged while the
    per-row storage cost is 4 bytes instead of a Python string reference.

    ``np.asarray(col)`` decodes to a full object array — fine for tests and
    small stores, a deliberate footgun at 100M rows; bulk paths should use
    ``.codes`` / ``.pool`` directly.
    """

    __slots__ = ('codes', 'pool', '_rev')

    def __init__(self, codes, pool):
        self.codes = codes
        self.pool = pool          # list[str], append-only, shared by reference
        self._rev = None          # lazy {str: code} for intern-on-write

    @classmethod
    def from_strings(cls, values):
        values = np.asarray(values, dtype=object)
        if len(values) == 0:
            return cls(np.empty(0, dtype=np.uint32), [])
        uniques, inverse = np.unique(values, return_inverse=True)
        return cls(inverse.astype(np.uint32), list(uniques))

    def _reverse(self):
        if self._rev is None or len(self._rev) != len(self.pool):
            self._rev = {s: i for i, s in enumerate(self.pool)}
        return self._rev

    def intern(self, value):
        rev = self._reverse()
        code = rev.get(value)
        if code is None:
            code = len(self.pool)
            self.pool.append(value)
            rev[value] = code
        return np.uint32(code)

    def __getitem__(self, key):
        if isinstance(key, (int, np.integer)):
            return self.pool[self.codes[key]]
        # slice or fancy index -> new column sharing the pool
        return PooledStringColumn(self.codes[key], self.pool)

    def __setitem__(self, key, value):
        if isinstance(value, str):
            self.codes[key] = self.intern(value)
        else:
            raise TypeError("PooledStringColumn only stores strings")

    def __len__(self):
        return len(self.codes)

    def __iter__(self):
        pool = self.pool
        for c in self.codes:
            yield pool[c]

    def __array__(self, dtype=None, copy=None):
        out = np.empty(len(self.codes), dtype=object)
        pool = self.pool
        for i, c in enumerate(self.codes):
            out[i] = pool[c]
        return out

    def tolist(self):
        pool = self.pool
        return [pool[c] for c in self.codes]

    def copy(self):
        return PooledStringColumn(self.codes.copy(), self.pool)

    def append(self, value):
        """Grow by one element (rare path: store append)."""
        self.codes = np.append(self.codes, self.intern(value)).astype(np.uint32)

    @staticmethod
    def concat(columns):
        """Concatenate columns; fast path when all share one pool object."""
        first_pool = columns[0].pool
        if all(c.pool is first_pool for c in columns):
            return PooledStringColumn(
                np.concatenate([c.codes for c in columns]), first_pool)
        merged = PooledStringColumn(np.empty(0, dtype=np.uint32), list(first_pool))
        parts = []
        for c in columns:
            remap = np.array([merged.intern(s) for s in c.pool], dtype=np.uint32)
            parts.append(remap[c.codes])
        merged.codes = np.concatenate(parts) if parts else merged.codes
        return merged


def _as_pooled(values):
    """Coerce an object array / list / column to PooledStringColumn."""
    if isinstance(values, PooledStringColumn):
        return values
    return PooledStringColumn.from_strings(values)


def _stable_sort_permutation(primary, secondary):
    """Permutation that stably sorts by (primary, then secondary).

    Identical to ``np.lexsort((secondary, primary))`` — polars' sort with
    maintain_order=True is stable, so equal keys keep original order — but
    multithreaded (~60x faster on 100M+ rows).
    """
    import polars as pl
    return (
        pl.DataFrame({"p": primary, "s": secondary})
        .with_row_index("i")
        .sort(["p", "s"], maintain_order=True)["i"]
        .to_numpy().astype(np.int64, copy=False)
    )


def _load_library_frame(spec_lib_file, file_type):
    """Plan a lazy read of a library file with canonical column names.

    Only columns matching a known alias are selected. Returns
    ``(lf, found)`` where ``lf`` is a polars LazyFrame (nothing is read yet
    beyond the schema) and ``found`` maps canonical name -> the source column
    it was resolved from. The same source column may back several canonical
    columns (see _LIBRARY_COLUMN_ALIASES).

    The frame stays lazy so the full fragment-row table is never
    materialized: only the grouped outputs and tiny diagnostic aggregates
    are collected (streaming engine), bounding parse memory by the output
    size rather than the input size.
    """
    import polars as pl
    reader = _LIBRARY_READERS.get(file_type)
    if reader is None:
        raise ValueError(f"Unsupported spectral library format: {file_type}")
    spec_lib_lazy_frame = reader(spec_lib_file)
    present = spec_lib_lazy_frame.collect_schema().names()
    found = {}
    exprs = []
    for canonical, aliases in _LIBRARY_COLUMN_ALIASES.items():
        for name in aliases:
            if name in present:
                found[canonical] = name
                exprs.append(pl.col(name).alias(canonical))
                break
    return spec_lib_lazy_frame.select(exprs), found

class SpectrumLibraryStore:
    """Columnar store for spectral library data.

    Replaces dict[tuple, dict[str, Any]] with struct-of-arrays backed by
    numpy, eliminating millions of Python dicts from the GC heap.

    Downstream code accesses entries through ``store[key]`` which returns
    a lightweight ``_EntryView`` proxy that behaves like a dict.

    **Important**: ``frags`` and ``spectrum`` are stored independently.
    ``spectrum`` may contain isotope-expanded peaks while ``frags`` retains
    the original fragment dict data.
    """

    # Dtype contract (enforced by tests/models/spec_lib/test_library_snapshots
    # TestArrayDtypes; bump STORE_VERSION when changing):
    #   prec_z uint8 | prec_mz, ion_mob float32 | iRT float64
    #   frag_mz, frag_int, spectrum_mz, spectrum_int float32
    #   frag_keys_data, frag_names_data, *_lengths, top_n_data int32
    #   *_offsets, parent_idx int64 | spectrum_perm uint16
    # f32 m/z is deliberate: 24-bit mantissa = 0.06 ppm, 100-300x finer than
    # matching tolerances, and peppy_sage's Rust index is f32 internally.
    # Offsets stay int64: isotope expansion multiplies totals by n_iso and
    # int32 wraps silently past 2^31.
    __slots__ = (
        'key_to_idx',
        # scalar columns – strings (object arrays)
        'mod_seq', 'seq', 'protein_group', 'protein_name', 'genes', 'uniprot_id',
        # scalar columns – numeric (see dtype contract above)
        'prec_mz', 'prec_z', 'iRT', 'ion_mob',
        # concatenated variable-length spectrum data (may include isotopes)
        'spectrum_mz', 'spectrum_int', 'spectrum_offsets', 'spectrum_lengths',
        'frag_names_data',
        # concatenated variable-length original frags data (independent of spectrum)
        'frag_mz', 'frag_int', 'frag_keys_data', 'frag_offsets', 'frag_lengths',
        'spectrum_perm',
        # concatenated variable-length top_n data
        'top_n_data', 'top_n_offsets', 'top_n_lengths',
        # parent_idx (int64 array, -1 for targets, parent's index for decoys)
        'parent_idx',
        # target/decoy tracking
        'n_targets', 'n_decoys', 'is_decoy',
    )

    def __init__(
        self,
        key_to_idx,
        mod_seq, seq, prec_mz, prec_z, iRT, ion_mob,
        protein_group, protein_name, genes, uniprot_id,
        spectrum_mz, spectrum_int, spectrum_offsets, spectrum_lengths,
        frag_names_data,
        frag_mz, frag_int, frag_keys_data, frag_offsets, frag_lengths,
        top_n_data, top_n_offsets, top_n_lengths,
        parent_idx,
        n_targets=None, n_decoys=None, is_decoy=None,
        spectrum_perm=None,
        parent_key=None,  # deprecated, ignored
    ):
        self.mod_seq = mod_seq
        self.seq = seq
        self.prec_mz = prec_mz
        self.prec_z = prec_z
        self.iRT = iRT
        self.ion_mob = ion_mob
        self.protein_group = _as_pooled(protein_group)
        self.protein_name = _as_pooled(protein_name)
        self.genes = _as_pooled(genes)
        self.uniprot_id = _as_pooled(uniprot_id)
        # Pre-finalize state: spectrum_perm holds the per-entry mz sort
        # permutation and the five spectrum arrays are None; finalize_spectra
        # materializes them (spectrum_perm is the state discriminator).
        self.spectrum_perm = spectrum_perm
        self.spectrum_mz = spectrum_mz
        self.spectrum_int = spectrum_int
        self.spectrum_offsets = spectrum_offsets
        self.spectrum_lengths = spectrum_lengths
        self.frag_names_data = frag_names_data
        self.frag_mz = frag_mz
        self.frag_int = frag_int
        self.frag_keys_data = frag_keys_data
        self.frag_offsets = frag_offsets
        self.frag_lengths = frag_lengths
        self.top_n_data = top_n_data
        self.top_n_offsets = top_n_offsets
        self.top_n_lengths = top_n_lengths
        self.parent_idx = parent_idx
        # key_to_idx=None -> compact KeyIndex built from the arrays;
        # a plain dict is still accepted (from_dict / timeplex paths)
        self.key_to_idx = KeyIndex(self) if key_to_idx is None else key_to_idx
        # Target/decoy tracking — defaults to all-target
        n = len(self.key_to_idx)
        self.n_targets = n_targets if n_targets is not None else n
        self.n_decoys = n_decoys if n_decoys is not None else 0
        self.is_decoy = is_decoy if is_decoy is not None else np.zeros(n, dtype=bool)

    # ------------------------------------------------------------------
    # Backward-compat property for spectrum_data
    # ------------------------------------------------------------------

    @property
    def target_decoy_ratio(self):
        """Ratio of n_targets / n_decoys, for FDR correction."""
        if self.n_decoys == 0:
            return float('inf')
        return self.n_targets / self.n_decoys

    @property
    def has_ion_mobility(self):
        """True when every precursor carries a library ion mobility.

        loadSpecLib rejects a partially populated IM column, so a library has
        IM either for all of its precursors or for none.
        """
        finite = np.isfinite(np.asarray(self.ion_mob, dtype=np.float64))
        return bool(finite.size > 0 and finite.all())

    def target_view(self):
        """Return a lightweight proxy that only exposes target entries.

        Shares underlying arrays — no copies.  Used to restrict the
        preliminary search to targets only.
        """
        return _TargetView(self)

    def monoisotopic_targets(self):
        """Target entries with their isotope peaks stripped, for the first search.

        The first search is calibrated on monoisotopic spectra, but isotope
        expansion runs once, before it, and leaves n_iso peaks per fragment in
        the spectrum arrays.  Each fragment contributes exactly one iso-0 peak
        with its original m/z and intensity, so masking on the frag codes'
        isotope bits gives every entry back its monoisotopic spectrum, still
        m/z-sorted and ``frag_lengths`` peaks long.  top_n is copied as-is and
        so indexes the expanded spectra, not these; nothing in the first
        search reads it (fit_to_lib ranks peaks itself).

        Without expansion there is nothing to strip, and this is target_view().
        Otherwise it is an independent target-only store holding a copy of the
        monoisotopic target data.
        """
        n = self.n_targets
        if (self.spectrum_perm is not None
                or np.array_equal(self.spectrum_lengths[:n], self.frag_lengths[:n])):
            return self.target_view()

        from src.utils.frag_encoding import is_isotope
        spec_lengths = self.spectrum_lengths[:n].astype(np.int64)
        spec_total = int(spec_lengths.sum())
        in_order = np.concatenate(([0], np.cumsum(spec_lengths[:-1])))
        if np.array_equal(self.spectrum_offsets[:n], in_order):
            take = slice(0, spec_total)
        else:
            # a run's sort_spectra_by_rt moved them: each target's peaks, by index
            take = _segment_gather(self.spectrum_offsets[:n], spec_lengths)
        frag_codes = self.frag_names_data[take]
        keep = ~is_isotope(frag_codes)
        lengths = self.frag_lengths[:n].astype(self.spectrum_lengths.dtype)
        if int(keep.sum()) != int(lengths.sum()):
            raise RuntimeError(
                f"Found {int(keep.sum())} monoisotopic peaks for "
                f"{int(lengths.sum())} target fragments; expected one per fragment.")
        offsets = np.zeros(n, dtype=self.spectrum_offsets.dtype)
        if n > 1:
            np.cumsum(lengths[:-1], out=offsets[1:])
        return self._copy_targets(spectrum=(self.spectrum_mz[take][keep],
                                            self.spectrum_int[take][keep],
                                            offsets,
                                            lengths,
                                            frag_codes[keep]))

    def freeze(self):
        """Make every column read-only.

        Called once the library is built.  Anything run-specific belongs in a
        per-run array, so a step that writes into the shared library raises
        instead of silently changing it for every later run.  Copies (e.g.
        ``copy.deepcopy``) come back writable.
        """
        for name in self.__slots__:
            value = getattr(self, name, None)
            if isinstance(value, PooledStringColumn):
                value = value.codes
            if isinstance(value, np.ndarray):
                value.flags.writeable = False
        return self

    def _copy_targets(self, spectrum=None):
        """Independent target-only copy of this store.

        *spectrum*, when given, is ``(mz, int, offsets, lengths, frag_codes)``
        for the targets and replaces the copied spectrum arrays.
        """
        n = self.n_targets
        # Slice spectrum data for target entries; key index is rebuilt from
        # the sliced arrays (keys are always (mod_seq[i], float(prec_z[i])))
        pre = self.spectrum_perm is not None
        target_frag_total = int(self.frag_lengths[:n].sum())
        target_spec_total = target_frag_total if pre else int(self.spectrum_lengths[:n].sum())
        target_topn_total = int(self.top_n_lengths[:n].sum())
        if spectrum is None:
            spectrum = (None, None, None, None, None) if pre else (
                self.spectrum_mz[:target_spec_total].copy(),
                self.spectrum_int[:target_spec_total].copy(),
                self.spectrum_offsets[:n].copy(),
                self.spectrum_lengths[:n].copy(),
                self.frag_names_data[:target_spec_total].copy())
        spectrum_mz, spectrum_int, spectrum_offsets, spectrum_lengths, frag_names_data = spectrum
        return SpectrumLibraryStore(
            key_to_idx=None,
            mod_seq=self.mod_seq[:n].copy(),
            seq=self.seq[:n].copy(),
            prec_mz=self.prec_mz[:n].copy(),
            prec_z=self.prec_z[:n].copy(),
            iRT=self.iRT[:n].copy(),
            ion_mob=self.ion_mob[:n].copy(),
            protein_group=self.protein_group[:n].copy(),
            protein_name=self.protein_name[:n].copy(),
            genes=self.genes[:n].copy(),
            uniprot_id=self.uniprot_id[:n].copy(),
            spectrum_mz=spectrum_mz,
            spectrum_int=spectrum_int,
            spectrum_offsets=spectrum_offsets,
            spectrum_lengths=spectrum_lengths,
            frag_names_data=frag_names_data,
            spectrum_perm=self.spectrum_perm[:target_frag_total].copy() if pre else None,
            frag_mz=self.frag_mz[:target_frag_total].copy(),
            frag_int=self.frag_int[:target_frag_total].copy(),
            frag_keys_data=self.frag_keys_data[:target_frag_total].copy(),
            frag_offsets=self.frag_offsets[:n].copy(),
            frag_lengths=self.frag_lengths[:n].copy(),
            top_n_data=self.top_n_data[:target_topn_total].copy(),
            top_n_offsets=self.top_n_offsets[:n].copy(),
            top_n_lengths=self.top_n_lengths[:n].copy(),
            parent_idx=self.parent_idx[:n].copy(),
        )

    @property
    def is_finalized(self):
        """True once the sorted spectrum arrays are materialized."""
        return self.spectrum_perm is None

    @property
    def spectrum_data(self):
        """Reconstruct (N,2) array for backward compatibility. Returns a copy."""
        return np.stack([self.spectrum_mz, self.spectrum_int], axis=1)

    @spectrum_data.setter
    def spectrum_data(self, value):
        """Accept (N,2) assignment for backward compatibility."""
        self.spectrum_mz = np.ascontiguousarray(value[:, 0])
        self.spectrum_int = np.ascontiguousarray(value[:, 1])

    # ------------------------------------------------------------------
    # Internal accessors
    # ------------------------------------------------------------------

    def _entry_perm(self, idx):
        """Pre-finalize: within-entry mz sort permutation for entry *idx*."""
        off = self.frag_offsets[idx]
        length = self.frag_lengths[idx]
        return self.spectrum_perm[off:off + length]

    def get_spectrum(self, idx):
        """Return (n_peaks, 2) float32 array for entry *idx* (mz-sorted)."""
        if self.spectrum_perm is not None:
            off = self.frag_offsets[idx]
            length = self.frag_lengths[idx]
            p = self.spectrum_perm[off:off + length]
            return np.stack([self.frag_mz[off:off + length][p],
                             self.frag_int[off:off + length][p]], axis=1)
        off = self.spectrum_offsets[idx]
        length = self.spectrum_lengths[idx]
        return np.stack([self.spectrum_mz[off:off + length],
                         self.spectrum_int[off:off + length]], axis=1)

    def get_ordered_frags(self, idx):
        """Return 1-D object array of decoded fragment name strings for entry *idx*."""
        return decode_frag_names(self.get_ordered_frag_codes(idx))

    def get_frag_intensities(self, idx):
        """Return 1-D float32 array of fragment intensities in spectrum order."""
        if self.spectrum_perm is not None:
            off = self.frag_offsets[idx]
            length = self.frag_lengths[idx]
            return self.frag_int[off:off + length][self._entry_perm(idx)]
        off = self.spectrum_offsets[idx]
        length = self.spectrum_lengths[idx]
        return self.spectrum_int[off:off + length]

    def get_ordered_frag_codes(self, idx):
        """Return 1-D int32 array of packed fragment name codes for entry *idx*.

        Use vectorized helpers from ``frag_encoding`` (is_b_ion, get_index,
        is_isotope, etc.) to query these codes without decoding to strings.
        """
        if self.spectrum_perm is not None:
            off = self.frag_offsets[idx]
            length = self.frag_lengths[idx]
            return self.frag_keys_data[off:off + length][self._entry_perm(idx)]
        off = self.spectrum_offsets[idx]
        length = self.spectrum_lengths[idx]
        return self.frag_names_data[off:off + length]

    def subset_entries(self, mask):
        """Return a new store containing only entries where *mask* is True
        (take_entries).  Row order is preserved; the key index is rebuilt
        from the kept arrays.
        """
        mask = np.asarray(mask, dtype=bool)
        if mask.all():
            return self
        return self.take_entries(np.flatnonzero(mask))

    def merge_il_twins(self):
        """Merge the entries that differ only in I and L, at the same charge:
        the same mass and fragments, so the search cannot tell them apart.
        Each set keeps its first entry, with the proteins of all of them
        (protein groups, names, genes and Protein.Ids each the union of the
        entries' ;-separated items, in order), so protein inference sees one
        peptide shared by those proteins rather than a unique peptide of
        each.  Pre-decoy use only (take_entries).  Returns (store, number of
        entries merged, number of entries they became)."""
        import polars as pl
        from src.utils.parse_peptides import il_form
        sets = (pl.DataFrame({"il": [il_form(s) for s in self.mod_seq], "z": np.asarray(self.prec_z)})
                .with_row_index("i").group_by("il", "z", maintain_order=True).agg(pl.col("i"))
                .filter(pl.col("i").list.len() > 1)["i"].to_list())
        if not sets:
            return self, 0, 0
        keep = np.ones(len(self.mod_seq), dtype=bool)
        for entries in sets:
            keep[entries[1:]] = False
            for column in (self.protein_group, self.protein_name, self.genes, self.uniprot_id):
                if column is None:
                    continue
                items = dict.fromkeys(item for j in entries for item in (column[j] or "").split(";") if item)
                column[entries[0]] = ";".join(items)
        return self.take_entries(np.flatnonzero(keep)), sum(len(e) for e in sets), len(sets)

    def take_entries(self, kept):
        """Return a new store of the entries at the indices *kept*, in that
        order; an index may repeat (each repeat is a separate entry).

        Kept decoys stay decoys, after the kept targets, which *kept* must
        list first.  A kept decoy stays linked to its target (parent_idx) when
        that target is kept, and has no target otherwise.  The key index is
        rebuilt from the new arrays; top_n is left empty (bulk_set_top_n).
        """
        kept = np.asarray(kept, dtype=np.intp)
        is_decoy = np.asarray(self.is_decoy, dtype=bool)[kept]
        if np.any(is_decoy[:-1] & ~is_decoy[1:]):
            raise ValueError("take_entries: the kept targets must come before the kept decoys")
        n_targets = int((~is_decoy).sum())
        new_index = np.full(len(self.mod_seq), -1, dtype=np.int64)
        new_index[kept[~is_decoy]] = np.arange(n_targets)
        parents = np.asarray(self.parent_idx)[kept]
        parent_idx = np.where(parents >= 0, new_index[np.maximum(parents, 0)], -1).astype(np.int64)
        frag_counts = self.frag_lengths[kept].astype(np.int64)
        gather = np.repeat(self.frag_offsets[kept], frag_counts)
        if len(gather):
            row_start = np.concatenate(([0], np.cumsum(frag_counts[:-1])))
            gather = gather + (np.arange(int(frag_counts.sum()), dtype=np.int64)
                               - np.repeat(row_start, frag_counts))
        new_frag_offsets = np.zeros(len(kept), dtype=np.int64)
        if len(kept) > 1:
            new_frag_offsets[1:] = np.cumsum(frag_counts[:-1])

        pre = self.spectrum_perm is not None
        # finalized spectra are read through their own offsets: a run's
        # sort_spectra_by_rt lays them out apart from the frag arrays
        spec_gather = gather if pre else _segment_gather(self.spectrum_offsets[kept], frag_counts)
        return SpectrumLibraryStore(
            key_to_idx=None,
            mod_seq=self.mod_seq[kept],
            seq=self.seq[kept],
            prec_mz=self.prec_mz[kept],
            prec_z=self.prec_z[kept],
            iRT=self.iRT[kept],
            ion_mob=self.ion_mob[kept],
            protein_group=self.protein_group[kept],
            protein_name=self.protein_name[kept],
            genes=self.genes[kept],
            uniprot_id=self.uniprot_id[kept],
            spectrum_mz=None if pre else self.spectrum_mz[spec_gather],
            spectrum_int=None if pre else self.spectrum_int[spec_gather],
            spectrum_offsets=None if pre else new_frag_offsets.copy(),
            spectrum_lengths=None if pre else frag_counts.astype(np.int32),
            frag_names_data=None if pre else self.frag_names_data[spec_gather],
            spectrum_perm=self.spectrum_perm[gather] if pre else None,
            frag_mz=self.frag_mz[gather],
            frag_int=self.frag_int[gather],
            frag_keys_data=self.frag_keys_data[gather],
            frag_offsets=new_frag_offsets,
            frag_lengths=frag_counts.astype(np.int32),
            top_n_data=np.empty(0, dtype=np.int32),
            top_n_offsets=np.zeros(len(kept), dtype=np.int64),
            top_n_lengths=np.zeros(len(kept), dtype=np.int32),
            parent_idx=parent_idx,
            n_targets=n_targets,
            n_decoys=len(kept) - n_targets,
            is_decoy=is_decoy,
        )

    def with_decoys(self, decoys, parent_idx):
        """A new store of this store's entries followed by *decoys*' entries,
        as decoys: decoy i linked to this store's target *parent_idx*[i], or to
        none at -1.  Both stores must be in the same state (finalized or not);
        top_n is concatenated as it stands."""
        parent_idx = np.asarray(parent_idx, dtype=np.int64)
        if len(parent_idx) != len(decoys):
            raise ValueError("with_decoys: one parent index per decoy")
        if np.any(parent_idx >= self.n_targets):
            raise ValueError("with_decoys: a decoy's parent must be one of the targets")
        pre = self.spectrum_perm is not None
        if pre != (decoys.spectrum_perm is not None):
            raise ValueError("with_decoys: both stores must be finalized, or neither")
        n_new = len(decoys)

        def cat(a, b):
            return np.concatenate([np.asarray(a), np.asarray(b)])

        if pre:
            spectrum = dict(spectrum_perm=cat(self.spectrum_perm, decoys.spectrum_perm),
                            spectrum_mz=None, spectrum_int=None, spectrum_offsets=None,
                            spectrum_lengths=None, frag_names_data=None)
        else:
            spectrum = dict(
                spectrum_perm=None,
                spectrum_mz=cat(self.spectrum_mz, decoys.spectrum_mz),
                spectrum_int=cat(self.spectrum_int, decoys.spectrum_int),
                spectrum_offsets=cat(self.spectrum_offsets,
                                     np.asarray(decoys.spectrum_offsets) + len(self.spectrum_mz)),
                spectrum_lengths=cat(self.spectrum_lengths, decoys.spectrum_lengths),
                frag_names_data=cat(self.frag_names_data, decoys.frag_names_data),
            )
        return SpectrumLibraryStore(
            key_to_idx=None,
            mod_seq=cat(self.mod_seq, decoys.mod_seq),
            seq=cat(self.seq, decoys.seq),
            prec_mz=cat(self.prec_mz, decoys.prec_mz),
            prec_z=cat(self.prec_z, decoys.prec_z),
            iRT=cat(self.iRT, decoys.iRT),
            ion_mob=cat(self.ion_mob, decoys.ion_mob),
            protein_group=PooledStringColumn.concat([self.protein_group, decoys.protein_group]),
            protein_name=PooledStringColumn.concat([self.protein_name, decoys.protein_name]),
            genes=PooledStringColumn.concat([self.genes, decoys.genes]),
            uniprot_id=PooledStringColumn.concat([self.uniprot_id, decoys.uniprot_id]),
            **spectrum,
            frag_mz=cat(self.frag_mz, decoys.frag_mz),
            frag_int=cat(self.frag_int, decoys.frag_int),
            frag_keys_data=cat(self.frag_keys_data, decoys.frag_keys_data),
            frag_offsets=cat(self.frag_offsets, np.asarray(decoys.frag_offsets) + len(self.frag_mz)),
            frag_lengths=cat(self.frag_lengths, decoys.frag_lengths),
            top_n_data=cat(self.top_n_data, decoys.top_n_data),
            top_n_offsets=cat(self.top_n_offsets, np.asarray(decoys.top_n_offsets) + len(self.top_n_data)),
            top_n_lengths=cat(self.top_n_lengths, decoys.top_n_lengths),
            parent_idx=cat(self.parent_idx, parent_idx),
            n_targets=self.n_targets,
            n_decoys=self.n_decoys + n_new,
            is_decoy=cat(np.asarray(self.is_decoy, dtype=bool), np.ones(n_new, dtype=bool)),
        )

    def finalize_spectra(self, memmap_dir=None, memmap_threshold=100_000_000):
        """Materialize the mz-sorted spectrum arrays from frag arrays + perm.

        Idempotent: no-op when already finalized. Called once, at the point
        the search first consumes sorted spectra (iso_library is the
        finalizer on iso runs — it rebuilds spectra itself and discards the
        perm).

        When *memmap_dir* is given and the library has at least
        *memmap_threshold* fragments, the six large fragment/spectrum arrays
        are backed by read-only .npy memory maps instead of anonymous RAM:
        cold pages are evicted for free and re-read from SSD, rather than
        cycling through the memory compressor. The store becomes read-only
        at the fragment level (set_spectrum etc. will fail on the maps)."""
        # TODO: drop the second copy of the fragments.  Without --iso, after
        # finalize frag_mz/frag_int/frag_keys_data (library-file order) and
        # spectrum_mz/spectrum_int/frag_names_data (m/z order) hold the same
        # values at the same offsets, so the library is held (or memory-mapped)
        # twice.  Point the frag_* arrays at the spectrum_* ones instead.
        # Blocker: hyperscore_b_y and longest_y (spectral_fitting.fit_to_lib,
        # the first search) pair library[i]["frags"], in file order, with the
        # matches, in m/z order, by position, so the change would alter
        # hyperscore, b_counts, y_counts and longest_y_ions wherever a library
        # entry's fragments are not m/z-sorted.  Check how many are, then fix
        # those two functions first.
        if self.spectrum_perm is None:
            return self
        total = len(self.frag_mz)
        use_mmap = memmap_dir is not None and total >= memmap_threshold
        if use_mmap:
            from numpy.lib.format import open_memmap
            from src.utils.logger import logger
            os.makedirs(memmap_dir, exist_ok=True)
            logger.info(f"Finalizing spectra into memory maps under {memmap_dir} "
                        f"({total:,} fragments)")
            def _mm(name, dtype):
                return open_memmap(os.path.join(memmap_dir, name + ".npy"),
                                   mode='w+', dtype=dtype, shape=(total,))
            spectrum_mz = _mm("spectrum_mz", np.float32)
            spectrum_int = _mm("spectrum_int", np.float32)
            frag_names_data = _mm("frag_names_data", np.int32)
        else:
            spectrum_mz = np.empty(total, dtype=np.float32)
            spectrum_int = np.empty(total, dtype=np.float32)
            frag_names_data = np.empty(total, dtype=np.int32)
        # Chunk by entry blocks so the int64 gather index stays bounded
        # (a single global index would be ~8 B/fragment transient)
        n = len(self.frag_offsets)
        block = 4_000_000
        for a in range(0, n, block):
            b = min(a + block, n)
            lo = int(self.frag_offsets[a])
            hi = int(self.frag_offsets[b - 1] + self.frag_lengths[b - 1])
            g = (np.repeat(self.frag_offsets[a:b], self.frag_lengths[a:b])
                 + self.spectrum_perm[lo:hi])
            spectrum_mz[lo:hi] = self.frag_mz[g]
            spectrum_int[lo:hi] = self.frag_int[g]
            frag_names_data[lo:hi] = self.frag_keys_data[g]
        if use_mmap:
            # flush the filled maps and reopen them (file-backed pages,
            # writable for each run's sort_spectra_by_rt), and move the
            # frag-side arrays onto disk the same way, read-only
            for name, arr in (("spectrum_mz", spectrum_mz),
                              ("spectrum_int", spectrum_int),
                              ("frag_names_data", frag_names_data)):
                arr.flush()
            del spectrum_mz, spectrum_int, frag_names_data
            spectrum_mz = np.load(os.path.join(memmap_dir, "spectrum_mz.npy"), mmap_mode='r+')
            spectrum_int = np.load(os.path.join(memmap_dir, "spectrum_int.npy"), mmap_mode='r+')
            frag_names_data = np.load(os.path.join(memmap_dir, "frag_names_data.npy"), mmap_mode='r+')
            for name in ("frag_mz", "frag_int", "frag_keys_data"):
                path = os.path.join(memmap_dir, name + ".npy")
                np.save(path, getattr(self, name))
                setattr(self, name, np.load(path, mmap_mode='r'))
        self.spectrum_mz = spectrum_mz
        self.spectrum_int = spectrum_int
        self.frag_names_data = frag_names_data
        self.spectrum_offsets = self.frag_offsets.copy()
        self.spectrum_lengths = self.frag_lengths.copy()
        self.spectrum_perm = None
        return self

    def sort_spectra_by_rt(self, rt):
        """Lay the spectrum data (spectrum_mz, spectrum_int, frag_names_data)
        and top_n data out in the order of *rt*, each entry's retention time,
        in place.  Targets and decoys are ordered separately, each in its own
        part of the arrays (targets first, as _copy_targets reads them).

        Only the data moves: an entry keeps its index, and its offsets point
        to the new place, so everything indexed by entry is unchanged.  A
        spectrum's candidates, selected by RT, then sit close together in
        memory rather than across the whole library.  A part already in
        order is left alone; otherwise each array is streamed through once,
        holding as much as entries move, up to _REORDER_RING_LIMIT, plus the
        data of entries that move further (_reorder_plan); the library's RT
        order at load (_read_from_tsv_or_parquet) keeps both small.
        Returns whether anything moved.
        """
        rt = np.asarray(rt)
        n, nt = len(self.spectrum_offsets), self.n_targets
        moved = False
        for a, b in ((0, nt), (nt, n)):
            if b - a < 2:
                continue
            order = a + np.argsort(rt[a:b], kind="stable")
            for offsets, lengths, arrays in (
                    (self.spectrum_offsets, self.spectrum_lengths,
                     (self.spectrum_mz, self.spectrum_int, self.frag_names_data)),
                    (self.top_n_offsets, self.top_n_lengths, (self.top_n_data,))):
                moved |= _reorder_part(offsets, lengths, arrays, order, a, b)
        return moved

    def get_frags(self, idx):
        """Reconstruct the ``frags`` dict on-the-fly from original frag data.

        Keys are decoded back to strings for backward compatibility with
        code that does string-based lookups (e.g. hyperscore_b_y).
        """
        off = self.frag_offsets[idx]
        length = self.frag_lengths[idx]
        if length == 0:
            return {}
        mzs = self.frag_mz[off:off + length]
        ints = self.frag_int[off:off + length]
        codes = self.frag_keys_data[off:off + length]
        names = decode_frag_names(codes)
        return {str(names[i]): [float(mzs[i]), float(ints[i])] for i in range(length)}

    def get_top_n(self, idx):
        """Return 1-D int32 array of top-N indices for entry *idx*."""
        off = self.top_n_offsets[idx]
        length = self.top_n_lengths[idx]
        return self.top_n_data[off:off + length]

    def top_n_frag_mz(self, idx):
        """The top-N fragments' m/z of the entries *idx* (an index array), in
        one pass: (each entry's top-N count, int64; their m/z, entry after
        entry, each entry's in get_top_n order).  What
        ``get_spectrum(i)[get_top_n(i), 0]`` gives entry by entry."""
        idx = np.asarray(idx, dtype=np.int64)
        lengths = self.top_n_lengths[idx].astype(np.int64)
        starts = np.zeros(len(idx), dtype=np.int64)
        np.cumsum(lengths[:-1], out=starts[1:])
        within = np.arange(int(lengths.sum()), dtype=np.int64) - np.repeat(starts, lengths)
        top_n = self.top_n_data[np.repeat(self.top_n_offsets[idx], lengths) + within]
        if self.spectrum_perm is not None:
            base = np.repeat(self.frag_offsets[idx].astype(np.int64), lengths)
            return lengths, self.frag_mz[base + self.spectrum_perm[base + top_n]]
        base = np.repeat(self.spectrum_offsets[idx].astype(np.int64), lengths)
        return lengths, self.spectrum_mz[base + top_n]

    def set_spectrum(self, idx, spectrum_array, ordered_frags=None):
        """Replace spectrum data for entry *idx*.

        ``ordered_frags`` can be int32 codes or string names (auto-encoded).
        Does NOT modify the original frags — use ``set_frags`` for that.
        """
        if self.spectrum_perm is not None:
            raise RuntimeError(
                "set_spectrum on a pre-finalize store; call finalize_spectra() first")
        spectrum_array = np.asarray(spectrum_array, dtype=np.float32)
        old_len = self.spectrum_lengths[idx]
        new_len = len(spectrum_array)
        if new_len == old_len:
            off = self.spectrum_offsets[idx]
            self.spectrum_mz[off:off + new_len] = spectrum_array[:, 0]
            self.spectrum_int[off:off + new_len] = spectrum_array[:, 1]
            if ordered_frags is not None:
                self.frag_names_data[off:off + new_len] = _ensure_frag_codes(ordered_frags)
        else:
            new_off = len(self.spectrum_mz)
            self.spectrum_mz = np.concatenate(
                [self.spectrum_mz, np.ascontiguousarray(spectrum_array[:, 0])]
            )
            self.spectrum_int = np.concatenate(
                [self.spectrum_int, np.ascontiguousarray(spectrum_array[:, 1])]
            )
            if ordered_frags is not None:
                self.frag_names_data = np.concatenate(
                    [self.frag_names_data, _ensure_frag_codes(ordered_frags)]
                )
            else:
                self.frag_names_data = np.concatenate(
                    [self.frag_names_data, np.zeros(new_len, dtype=np.int32)]
                )
            self.spectrum_offsets[idx] = new_off
            self.spectrum_lengths[idx] = new_len

    def set_top_n(self, idx, top_n_array):
        """Replace top_n data for entry *idx*."""
        top_n_array = np.asarray(top_n_array, dtype=np.int32)
        new_off = len(self.top_n_data)
        self.top_n_data = np.concatenate([self.top_n_data, top_n_array])
        self.top_n_offsets[idx] = new_off
        self.top_n_lengths[idx] = len(top_n_array)

    def bulk_set_top_n(self, n):
        """Compute and set top_n for all entries in a single pass."""
        all_top_n = []
        offsets = np.empty(len(self.key_to_idx), dtype=np.int64)
        lengths = np.empty(len(self.key_to_idx), dtype=np.int32)
        cursor = 0
        for idx in range(len(self.key_to_idx)):
            spec = self.get_spectrum(idx)
            if spec is not None and len(spec) > 0:
                tn = np.argsort(-spec[:, 1])[:n].astype(np.int32)
            else:
                tn = np.empty(0, dtype=np.int32)
            all_top_n.append(tn)
            offsets[idx] = cursor
            lengths[idx] = len(tn)
            cursor += len(tn)
        self.top_n_data = np.concatenate(all_top_n) if all_top_n else np.empty(0, dtype=np.int32)
        self.top_n_offsets = offsets
        self.top_n_lengths = lengths

    def set_frags(self, idx, frags_dict):
        """Replace frags for entry *idx* from a plain dict.

        Updates both the original frag arrays AND the spectrum/ordered_frags.
        """
        from src.utils.misc_functions import frag_to_peak
        spectrum, ordered_frags = frag_to_peak(frags_dict, return_frags=True)
        self.set_spectrum(idx, spectrum, ordered_frags)
        self._set_frag_arrays(idx, frags_dict)

    def _set_frag_arrays(self, idx, frags_dict):
        """Update the original frag storage arrays."""
        keys = list(frags_dict.keys())
        vals = np.array(list(frags_dict.values()), dtype=np.float32)
        codes = encode_frag_names(keys)
        n_frags = len(keys)

        new_off = len(self.frag_mz)
        if n_frags > 0:
            self.frag_mz = np.concatenate([self.frag_mz, np.ascontiguousarray(vals[:, 0])])
            self.frag_int = np.concatenate([self.frag_int, np.ascontiguousarray(vals[:, 1])])
        self.frag_keys_data = np.concatenate(
            [self.frag_keys_data, codes]
        ) if n_frags > 0 else self.frag_keys_data
        self.frag_offsets[idx] = new_off
        self.frag_lengths[idx] = n_frags

    # ------------------------------------------------------------------
    # Batch accessors — bypass _EntryView for bulk reads in hot loops
    # ------------------------------------------------------------------

    def resolve_indices(self, keys):
        """Convert an iterable of keys to a list of internal integer indices."""
        k2i = self.key_to_idx
        if isinstance(k2i, KeyIndex):
            return k2i.batch(keys)
        return [k2i[k] for k in keys]

    def get_spectra_batch(self, indices):
        """Return list of (n_peaks, 2) spectrum arrays for internal indices."""
        if self.spectrum_perm is not None:
            return [self.get_spectrum(i) for i in indices]
        smz, si, so, sl = self.spectrum_mz, self.spectrum_int, self.spectrum_offsets, self.spectrum_lengths
        return [np.stack([smz[so[i]:so[i] + sl[i]], si[so[i]:so[i] + sl[i]]], axis=1) for i in indices]

    def get_top_n_batch(self, indices):
        """Return list of int32 top-N index arrays for internal indices."""
        td, to, tl = self.top_n_data, self.top_n_offsets, self.top_n_lengths
        return [td[to[i]:to[i] + tl[i]] for i in indices]

    def get_frag_codes_batch(self, indices):
        """Return list of int32 frag code arrays for internal indices."""
        if self.spectrum_perm is not None:
            return [self.get_ordered_frag_codes(i) for i in indices]
        fd, so, sl = self.frag_names_data, self.spectrum_offsets, self.spectrum_lengths
        return [fd[so[i]:so[i] + sl[i]] for i in indices]

    def get_scalar_batch(self, indices, field):
        """Return values for a scalar field at given internal indices.

        For string fields returns a list; for float fields returns a numpy slice.
        """
        _field_map = {
            'mod_seq': self.mod_seq,
            'seq': self.seq,
            'protein_group': self.protein_group,
            'protein_name': self.protein_name,
            'genes': self.genes,
            'UniprotID': self.uniprot_id,
            'prec_mz': self.prec_mz,
            'prec_z': self.prec_z,
            'iRT': self.iRT,
            'IonMob': self.ion_mob,
        }
        arr = _field_map[field]
        return [arr[i] for i in indices]

    # ------------------------------------------------------------------
    # Dict-like interface
    # ------------------------------------------------------------------

    def __len__(self):
        return len(self.key_to_idx)

    def __contains__(self, key):
        return key in self.key_to_idx

    def __iter__(self):
        return iter(self.key_to_idx)

    def __getitem__(self, key):
        idx = self.key_to_idx[key]
        return _EntryView(self, idx)

    def __setitem__(self, key, value):
        """Allow ``store[key] = dict_entry`` for compatibility."""
        if isinstance(value, _EntryView) and value._store is self:
            self.key_to_idx[key] = value._idx
            return
        if key in self.key_to_idx:
            idx = self.key_to_idx[key]
            self._write_entry(idx, value)
        else:
            idx = self._append_entry(value)
            self.key_to_idx[key] = idx

    def __delitem__(self, key):
        del self.key_to_idx[key]

    def keys(self):
        return self.key_to_idx.keys()

    def values(self):
        for key in self.key_to_idx:
            yield _EntryView(self, self.key_to_idx[key])

    def items(self):
        for key, idx in self.key_to_idx.items():
            yield key, _EntryView(self, idx)

    def get(self, key, default=None):
        if key in self.key_to_idx:
            return _EntryView(self, self.key_to_idx[key])
        return default

    def setdefault(self, key, default=None):
        if key in self.key_to_idx:
            return _EntryView(self, self.key_to_idx[key])
        if default is None:
            default = {}
        self[key] = default
        return self[key]

    def pop(self, key, *args):
        if key in self.key_to_idx:
            view = _EntryView(self, self.key_to_idx[key])
            del self.key_to_idx[key]
            return view
        if args:
            return args[0]
        raise KeyError(key)

    def update(self, other):
        for key, value in other.items():
            self[key] = value

    # ------------------------------------------------------------------
    # Internal mutation helpers
    # ------------------------------------------------------------------

    def _write_entry(self, idx, entry_dict):
        """Overwrite slot *idx* from a plain dict."""
        for field in _SCALAR_STR_FIELDS:
            arr = self._str_array_for(field)
            if field in entry_dict:
                arr[idx] = entry_dict[field]
        for field in _SCALAR_FLOAT_FIELDS:
            arr = self._float_array_for(field)
            if field in entry_dict:
                val = entry_dict[field]
                arr[idx] = np.nan if val is None else float(val)

        if 'parent_idx' in entry_dict:
            self.parent_idx[idx] = entry_dict['parent_idx']

        if 'frags' in entry_dict:
            self.set_frags(idx, entry_dict['frags'])
            # If spectrum is ALSO provided separately (e.g., isotope-expanded),
            # overwrite spectrum after frags
            if 'spectrum' in entry_dict:
                self.set_spectrum(
                    idx,
                    entry_dict['spectrum'],
                    entry_dict.get('ordered_frags'),
                )
        elif 'spectrum' in entry_dict:
            self.set_spectrum(
                idx,
                entry_dict['spectrum'],
                entry_dict.get('ordered_frags'),
            )

        if 'top_n' in entry_dict:
            self.set_top_n(idx, entry_dict['top_n'])

    def _append_entry(self, entry_dict):
        """Append a new entry from a plain dict, return its index."""
        idx = len(self.prec_mz)

        # Grow scalar arrays by 1
        for field in _SCALAR_STR_FIELDS:
            arr = self._str_array_for(field)
            if isinstance(arr, PooledStringColumn):
                arr.append(entry_dict.get(field, ''))
                continue
            new_arr = np.empty(idx + 1, dtype=object)
            new_arr[:idx] = arr
            new_arr[idx] = entry_dict.get(field, '')
            self._set_str_array(field, new_arr)

        for field in _SCALAR_FLOAT_FIELDS:
            arr = self._float_array_for(field)
            # Preserve the column dtype (prec_z is uint8, prec_mz/ion_mob
            # float32); growing as float64 would silently re-widen the store
            new_arr = np.empty(idx + 1, dtype=arr.dtype)
            new_arr[:idx] = arr
            val = entry_dict.get(field)
            if field == 'prec_z':
                if val is None:
                    raise ValueError("prec_z is required when appending an entry")
                new_arr[idx] = _charges_to_uint8([val])[0]
            else:
                new_arr[idx] = np.nan if val is None else float(val)
            self._set_float_array(field, new_arr)

        # parent_idx
        new_pi = np.empty(idx + 1, dtype=np.int64)
        new_pi[:idx] = self.parent_idx
        new_pi[idx] = entry_dict.get('parent_idx', -1)
        self.parent_idx = new_pi

        # spectrum offsets / lengths
        self.spectrum_offsets = np.append(self.spectrum_offsets, len(self.spectrum_mz))
        self.spectrum_lengths = np.append(self.spectrum_lengths, np.int32(0))

        # frag offsets / lengths
        self.frag_offsets = np.append(self.frag_offsets, len(self.frag_mz))
        self.frag_lengths = np.append(self.frag_lengths, np.int32(0))

        # top_n offsets / lengths
        self.top_n_offsets = np.append(self.top_n_offsets, len(self.top_n_data))
        self.top_n_lengths = np.append(self.top_n_lengths, np.int32(0))

        # Now write spectrum / frags / top_n
        if 'frags' in entry_dict:
            self.set_frags(idx, entry_dict['frags'])
            if 'spectrum' in entry_dict:
                self.set_spectrum(
                    idx,
                    entry_dict['spectrum'],
                    entry_dict.get('ordered_frags'),
                )
        elif 'spectrum' in entry_dict:
            self.set_spectrum(
                idx,
                entry_dict['spectrum'],
                entry_dict.get('ordered_frags'),
            )

        if 'top_n' in entry_dict:
            self.set_top_n(idx, entry_dict['top_n'])

        return idx

    def _str_array_for(self, field):
        _map = {
            'mod_seq': 'mod_seq', 'seq': 'seq',
            'protein_group': 'protein_group', 'protein_name': 'protein_name',
            'genes': 'genes', 'UniprotID': 'uniprot_id',
        }
        return getattr(self, _map[field])

    def _set_str_array(self, field, arr):
        _map = {
            'mod_seq': 'mod_seq', 'seq': 'seq',
            'protein_group': 'protein_group', 'protein_name': 'protein_name',
            'genes': 'genes', 'UniprotID': 'uniprot_id',
        }
        setattr(self, _map[field], arr)

    def _float_array_for(self, field):
        _map = {
            'prec_mz': 'prec_mz', 'prec_z': 'prec_z',
            'iRT': 'iRT', 'IonMob': 'ion_mob',
        }
        return getattr(self, _map[field])

    def _set_float_array(self, field, arr):
        _map = {
            'prec_mz': 'prec_mz', 'prec_z': 'prec_z',
            'iRT': 'iRT', 'IonMob': 'ion_mob',
        }
        setattr(self, _map[field], arr)

    # ------------------------------------------------------------------
    # Builders
    # ------------------------------------------------------------------

    def __deepcopy__(self, memo):
        """Support ``copy.deepcopy(store)``."""
        import copy
        # A KeyIndex is derived from mod_seq/prec_z and points back at its
        # store, so deep-copying it recurses into this method before the new
        # store exists.  Rebuild it from the copied arrays instead; only the
        # plain dicts of the from_dict / timeplex paths are copied as-is.
        key_to_idx = (None if isinstance(self.key_to_idx, KeyIndex)
                      else copy.deepcopy(self.key_to_idx, memo))
        return SpectrumLibraryStore(
            key_to_idx=key_to_idx,
            mod_seq=self.mod_seq.copy(),
            seq=self.seq.copy(),
            prec_mz=self.prec_mz.copy(),
            prec_z=self.prec_z.copy(),
            iRT=self.iRT.copy(),
            ion_mob=self.ion_mob.copy(),
            protein_group=self.protein_group.copy(),
            protein_name=self.protein_name.copy(),
            genes=self.genes.copy(),
            uniprot_id=self.uniprot_id.copy(),
            spectrum_mz=None if self.spectrum_mz is None else self.spectrum_mz.copy(),
            spectrum_int=None if self.spectrum_int is None else self.spectrum_int.copy(),
            spectrum_offsets=None if self.spectrum_offsets is None else self.spectrum_offsets.copy(),
            spectrum_lengths=None if self.spectrum_lengths is None else self.spectrum_lengths.copy(),
            frag_names_data=None if self.frag_names_data is None else self.frag_names_data.copy(),
            spectrum_perm=None if self.spectrum_perm is None else self.spectrum_perm.copy(),
            frag_mz=self.frag_mz.copy(),
            frag_int=self.frag_int.copy(),
            frag_keys_data=self.frag_keys_data.copy(),
            frag_offsets=self.frag_offsets.copy(),
            frag_lengths=self.frag_lengths.copy(),
            top_n_data=self.top_n_data.copy(),
            top_n_offsets=self.top_n_offsets.copy(),
            top_n_lengths=self.top_n_lengths.copy(),
            parent_idx=self.parent_idx.copy(),
            n_targets=self.n_targets,
            n_decoys=self.n_decoys,
            is_decoy=self.is_decoy.copy(),
        )

    def __copy__(self):
        """Support ``copy.copy(store)`` — same as shallow_copy."""
        return self.shallow_copy()

    def build_key_index(self):
        """(Re)build the compact key index from mod_seq/prec_z."""
        self.key_to_idx = KeyIndex(self)


    def shallow_copy(self):
        """Return a new store sharing spectrum data but with independent
        scalar arrays for fields that may be mutated (iRT, parent_idx)."""
        return SpectrumLibraryStore(
            key_to_idx=dict(self.key_to_idx),
            mod_seq=self.mod_seq,
            seq=self.seq,
            prec_mz=self.prec_mz,
            prec_z=self.prec_z,
            iRT=self.iRT.copy(),
            ion_mob=self.ion_mob,
            protein_group=self.protein_group,
            protein_name=self.protein_name,
            genes=self.genes,
            uniprot_id=self.uniprot_id,
            spectrum_mz=self.spectrum_mz,
            spectrum_int=self.spectrum_int,
            spectrum_offsets=None if self.spectrum_offsets is None else self.spectrum_offsets.copy(),
            spectrum_lengths=None if self.spectrum_lengths is None else self.spectrum_lengths.copy(),
            frag_names_data=self.frag_names_data,
            spectrum_perm=self.spectrum_perm,
            frag_mz=self.frag_mz,
            frag_int=self.frag_int,
            frag_keys_data=self.frag_keys_data,
            frag_offsets=self.frag_offsets.copy(),
            frag_lengths=self.frag_lengths.copy(),
            top_n_data=self.top_n_data,
            top_n_offsets=self.top_n_offsets.copy(),
            top_n_lengths=self.top_n_lengths.copy(),
            parent_idx=self.parent_idx.copy(),
            n_targets=self.n_targets,
            n_decoys=self.n_decoys,
            is_decoy=self.is_decoy,
        )

    # ------------------------------------------------------------------
    # Serialization (npz binary cache)
    # ------------------------------------------------------------------

    def save(self, path, source):
        """Save all arrays to a ``.npz`` file, the binary cache of the library
        file *source*.

        The cache records *source*'s size and modification time, so a cache
        left from an earlier version of the library is stale.  It is written
        to a temporary file in the same folder and renamed into place, so
        *path* never holds a partly written cache (a run stopped mid-save, or
        two runs saving at once).

        Field presence encodes the state: pre-finalize stores carry
        spectrum_perm and omit the spectrum arrays; finalized stores the
        reverse."""
        source_size, source_mtime = _source_stamp(source)
        tmp_path = f"{path}.{os.getpid()}.tmp"
        try:
            with open(tmp_path, "wb") as f:
                self._savez(f, source_size, source_mtime)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, path)
        except BaseException:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    def _savez(self, f, source_size, source_mtime):
        if self.spectrum_perm is not None:
            state_fields = dict(spectrum_perm=self.spectrum_perm)
        else:
            state_fields = dict(
                spectrum_mz=self.spectrum_mz,
                spectrum_int=self.spectrum_int,
                spectrum_offsets=self.spectrum_offsets,
                spectrum_lengths=self.spectrum_lengths,
                frag_names_data=self.frag_names_data,
            )
        np.savez(
            f,
            **state_fields,
            mod_seq=self.mod_seq,
            seq=self.seq,
            prec_mz=self.prec_mz,
            prec_z=self.prec_z,
            iRT=self.iRT,
            ion_mob=self.ion_mob,
            protein_group_codes=self.protein_group.codes,
            protein_group_pool=np.array(self.protein_group.pool, dtype=object),
            protein_name_codes=self.protein_name.codes,
            protein_name_pool=np.array(self.protein_name.pool, dtype=object),
            genes_codes=self.genes.codes,
            genes_pool=np.array(self.genes.pool, dtype=object),
            uniprot_id_codes=self.uniprot_id.codes,
            uniprot_id_pool=np.array(self.uniprot_id.pool, dtype=object),
            frag_mz=self.frag_mz,
            frag_int=self.frag_int,
            frag_keys_data=self.frag_keys_data,
            frag_offsets=self.frag_offsets,
            frag_lengths=self.frag_lengths,
            top_n_data=self.top_n_data,
            top_n_offsets=self.top_n_offsets,
            top_n_lengths=self.top_n_lengths,
            parent_idx=self.parent_idx,
            n_targets=np.array(self.n_targets),
            n_decoys=np.array(self.n_decoys),
            is_decoy=self.is_decoy,
            store_version=np.array(STORE_VERSION),
            source_size=np.array(source_size),
            source_mtime=np.array(source_mtime),
        )

    @classmethod
    def load(cls, path, source):
        """Load from a ``.npz`` file, the binary cache of the library file
        *source*, and rebuild the key index.

        Raises StaleStoreCacheError when the cache cannot be used: written
        by another parser version, from another version of *source*
        (check_store_cache), or unreadable (a partly written file).

        Handles both the current format (with separate frag arrays) and
        older caches (without them) by falling back to spectrum data.
        Also handles older caches with object-dtype frag name arrays
        by re-encoding them as int32.
        """
        try:
            with np.load(path, allow_pickle=True) as npz:
                data = {name: npz[name] for name in npz.files}
        except Exception as e:  # any failure to read it: BadZipFile, EOFError, OSError, ...
            raise StaleStoreCacheError(f"Cache {path} is unreadable ({type(e).__name__}: {e})") from e

        check_store_cache(data, path, source)

        frag_keys_data = data['frag_keys_data']
        frag_offsets = data['frag_offsets']
        frag_lengths = data['frag_lengths']
        if 'spectrum_perm' in data:
            spectrum_perm = data['spectrum_perm']
            spectrum_mz = spectrum_int = frag_names_data = None
            spectrum_offsets = spectrum_lengths = None
        else:
            spectrum_perm = None
            spectrum_mz = data['spectrum_mz']
            spectrum_int = data['spectrum_int']
            frag_names_data = data['frag_names_data']
            spectrum_offsets = data['spectrum_offsets']
            spectrum_lengths = data['spectrum_lengths']

        # Handle target/decoy fields (may be absent in old caches)
        n_total = len(data['mod_seq'])
        if 'n_targets' in data:
            n_targets = int(data['n_targets'])
            n_decoys = int(data['n_decoys'])
            is_decoy_arr = data['is_decoy']
        else:
            n_targets = n_total
            n_decoys = 0
            is_decoy_arr = np.zeros(n_total, dtype=bool)

        store = cls(
            key_to_idx=None,
            mod_seq=data['mod_seq'],
            seq=data['seq'],
            prec_mz=data['prec_mz'],
            prec_z=data['prec_z'],
            iRT=data['iRT'],
            ion_mob=data['ion_mob'],
            protein_group=PooledStringColumn(
                data['protein_group_codes'], list(data['protein_group_pool'])),
            protein_name=PooledStringColumn(
                data['protein_name_codes'], list(data['protein_name_pool'])),
            genes=PooledStringColumn(
                data['genes_codes'], list(data['genes_pool'])),
            uniprot_id=PooledStringColumn(
                data['uniprot_id_codes'], list(data['uniprot_id_pool'])),
            spectrum_mz=spectrum_mz,
            spectrum_int=spectrum_int,
            spectrum_offsets=spectrum_offsets,
            spectrum_lengths=spectrum_lengths,
            frag_names_data=frag_names_data,
            spectrum_perm=spectrum_perm,
            frag_mz=data['frag_mz'],
            frag_int=data['frag_int'],
            frag_keys_data=frag_keys_data,
            frag_offsets=frag_offsets,
            frag_lengths=frag_lengths,
            top_n_data=data['top_n_data'],
            top_n_offsets=data['top_n_offsets'],
            top_n_lengths=data['top_n_lengths'],
            parent_idx=data['parent_idx'] if 'parent_idx' in data else np.full(n_total, -1, dtype=np.int64),
            n_targets=n_targets,
            n_decoys=n_decoys,
            is_decoy=is_decoy_arr,
        )
        return store

    # ------------------------------------------------------------------
    # Factory: from existing dict-of-dicts
    # ------------------------------------------------------------------

    @classmethod
    def from_dict(cls, python_lib):
        """Convert an existing ``dict[tuple, dict]`` library to columnar form."""
        n = len(python_lib)
        if n == 0:
            return cls._empty()

        keys = list(python_lib.keys())

        # Pre-allocate scalar lists
        mod_seq_list = []
        seq_list = []
        prec_mz_list = []
        prec_z_list = []
        iRT_list = []
        ion_mob_list = []
        protein_group_list = []
        protein_name_list = []
        genes_list = []
        uniprot_id_list = []
        parent_idx_list = []

        # Variable-length accumulators for spectrum
        all_spec_peaks = []
        all_spec_frag_names = []
        spec_offsets = []
        spec_lengths = []
        spec_cursor = 0

        # Variable-length accumulators for original frags
        all_frag_peaks = []
        all_frag_keys = []
        frag_offsets = []
        frag_lengths = []
        frag_cursor = 0

        # top_n
        top_n_all = []
        top_n_offsets = []
        top_n_lengths = []
        top_n_cursor = 0

        key_to_idx = {}

        for i, key in enumerate(keys):
            entry = python_lib[key]
            key_to_idx[key] = i

            mod_seq_list.append(entry.get('mod_seq', key[0] if isinstance(key, tuple) else ''))
            seq_list.append(entry.get('seq', ''))
            prec_mz_list.append(float(entry['prec_mz']) if 'prec_mz' in entry else np.nan)
            prec_z_list.append(float(entry['prec_z']) if 'prec_z' in entry else (float(key[1]) if isinstance(key, tuple) else np.nan))

            irt = entry.get('iRT')
            iRT_list.append(np.nan if irt is None else float(irt))

            imob = entry.get('IonMob')
            ion_mob_list.append(np.nan if imob is None else float(imob))

            protein_group_list.append(entry.get('protein_group', ''))
            protein_name_list.append(entry.get('protein_name', ''))
            genes_list.append(entry.get('genes', ''))
            uniprot_id_list.append(entry.get('UniprotID', ''))
            parent_idx_list.append(entry.get('parent_idx', -1))

            # Original frags data
            frags = entry.get('frags')
            frag_offsets.append(frag_cursor)
            if frags:
                frag_keys_arr = encode_frag_names(list(frags.keys()))
                frag_vals_arr = np.array(list(frags.values()), dtype=np.float64)
                n_frags = len(frag_keys_arr)
                all_frag_keys.append(frag_keys_arr)
                all_frag_peaks.append(frag_vals_arr)
                frag_lengths.append(n_frags)
                frag_cursor += n_frags
            else:
                frag_lengths.append(0)

            # Spectrum data
            spec_offsets.append(spec_cursor)
            if 'spectrum' in entry and entry['spectrum'] is not None:
                spec = np.asarray(entry['spectrum'], dtype=np.float64)
                n_peaks = len(spec)
                all_spec_peaks.append(spec)
                if 'ordered_frags' in entry and entry['ordered_frags'] is not None:
                    of_raw = entry['ordered_frags']
                    # Accept both pre-encoded int32 and string arrays
                    if hasattr(of_raw, 'dtype') and of_raw.dtype == np.int32:
                        all_spec_frag_names.append(of_raw)
                    else:
                        all_spec_frag_names.append(encode_frag_names(of_raw))
                elif frags:
                    from src.utils.misc_functions import frag_to_peak
                    _, of = frag_to_peak(frags, return_frags=True)
                    all_spec_frag_names.append(encode_frag_names(of))
                else:
                    all_spec_frag_names.append(np.zeros(n_peaks, dtype=np.int32))
            elif frags:
                from src.utils.misc_functions import frag_to_peak
                spec, of = frag_to_peak(frags, return_frags=True)
                n_peaks = len(spec)
                all_spec_peaks.append(spec)
                all_spec_frag_names.append(encode_frag_names(of))
            else:
                n_peaks = 0
            spec_lengths.append(n_peaks)
            spec_cursor += n_peaks

            # Top N data
            top_n_offsets.append(top_n_cursor)
            if 'top_n' in entry and entry['top_n'] is not None:
                tn = np.asarray(entry['top_n'], dtype=np.int32)
                top_n_all.append(tn)
                top_n_lengths.append(len(tn))
                top_n_cursor += len(tn)
            else:
                top_n_lengths.append(0)

        # Build numpy arrays
        if all_spec_peaks:
            _sd = np.concatenate(all_spec_peaks, axis=0)
            spectrum_mz = np.ascontiguousarray(_sd[:, 0]).astype(np.float32)
            spectrum_int = np.ascontiguousarray(_sd[:, 1]).astype(np.float32)
        else:
            spectrum_mz = np.empty(0, dtype=np.float32)
            spectrum_int = np.empty(0, dtype=np.float32)
        frag_names_data = np.concatenate(all_spec_frag_names) if all_spec_frag_names else np.empty(0, dtype=np.int32)
        if all_frag_peaks:
            _fd = np.concatenate(all_frag_peaks, axis=0).astype(np.float32)
            frag_mz_arr = np.ascontiguousarray(_fd[:, 0])
            frag_int_arr = np.ascontiguousarray(_fd[:, 1])
        else:
            frag_mz_arr = np.empty(0, dtype=np.float32)
            frag_int_arr = np.empty(0, dtype=np.float32)
        frag_keys_data = np.concatenate(all_frag_keys) if all_frag_keys else np.empty(0, dtype=np.int32)
        top_n_data = np.concatenate(top_n_all) if top_n_all else np.empty(0, dtype=np.int32)

        # TODO: Sort library entries by calibrated RT before building spectrum_data.
        #       This aligns physical memory layout with the RT-ordered access pattern
        #       from fragment index queries, improving L3 cache locality when multiple
        #       threads read nearby RT neighborhoods simultaneously.

        return cls(
            key_to_idx=key_to_idx,
            mod_seq=np.array(mod_seq_list, dtype=object),
            seq=np.array(seq_list, dtype=object),
            prec_mz=np.array(prec_mz_list, dtype=np.float32),
            prec_z=_charges_to_uint8(np.array(prec_z_list, dtype=np.float64)),
            iRT=np.array(iRT_list, dtype=np.float64),
            ion_mob=np.array(ion_mob_list, dtype=np.float32),
            protein_group=np.array(protein_group_list, dtype=object),
            protein_name=np.array(protein_name_list, dtype=object),
            genes=np.array(genes_list, dtype=object),
            uniprot_id=np.array(uniprot_id_list, dtype=object),
            spectrum_mz=spectrum_mz,
            spectrum_int=spectrum_int,
            spectrum_offsets=np.array(spec_offsets, dtype=np.int64),
            spectrum_lengths=np.array(spec_lengths, dtype=np.int32),
            frag_names_data=frag_names_data,
            frag_mz=frag_mz_arr,
            frag_int=frag_int_arr,
            frag_keys_data=frag_keys_data,
            frag_offsets=np.array(frag_offsets, dtype=np.int64),
            frag_lengths=np.array(frag_lengths, dtype=np.int32),
            top_n_data=top_n_data,
            top_n_offsets=np.array(top_n_offsets, dtype=np.int64),
            top_n_lengths=np.array(top_n_lengths, dtype=np.int32),
            parent_idx=np.array(parent_idx_list, dtype=np.int64),
        )

    # ------------------------------------------------------------------
    # Factory: build decoy store from target + worker results
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Factory: columnar decoy generation (no worker pool, no dicts)
    # ------------------------------------------------------------------

    @staticmethod
    def _decoy_sequences_and_token_masses(target_store, rules, tag, mods, tag_sites="", existing_decoys=None):
        """Per-precursor Python pass: decoy sequence strings, collision
        removal, and flat per-token prefix/suffix mass sums.

        *existing_decoys* maps the (I/L-form) key of each decoy the library
        already has to its position: a target whose decoy is one of them gets
        no new one, and is linked to it instead (``links``).

        *tag_sites* (parse_peptides.tag_site_residues): for an untagged
        library that a mass tag will label after the decoys are made, the
        residues it labels, which rev_tag keeps in place.  A decoy is dropped
        when it equals a target, or an earlier decoy, with I and L taken as
        equal (il_form): the same mass and fragments.

        prefix[k] = masses of first k+1 tokens summed left-to-right (the
        exact fast_mass accumulation order, so b ions are bit-identical);
        suffix[k] = last k+1 tokens (y ions, float-noise-level differences).
        N-terminal modifications stay on the decoy's first token.
        """
        from src.utils.parse_peptides import (
            parse_peptide, decoy_permutation, change_seq, extract_mod, split_nterm,
            tag_anchors, il_form,
        )
        from src.utils.chem.mass import std_aa_mass
        from src.utils.logger import logger
        from array import array
        from types import SimpleNamespace
        import tqdm

        all_keys = list(target_store.keys())
        N = len(all_keys)
        # Every target's key with I read as L, hashed: a sorted array is a
        # fraction of the memory of a set of the keys themselves
        target_il_hashes = np.sort(np.fromiter(
            (hash((il_form(k[0]), *k[1:])) for k in all_keys), dtype=np.int64, count=N))
        existing_decoys = existing_decoys or {}
        links = {}                  # existing decoy position -> its target
        seen_decoy_keys = set()
        tag_re = re.compile(f"(\\({tag.name}.*?\\))") if tag else None
        close_d = {"[": "]", "(": ")"}
        mod_masses = mods
        token_cache = {}  # stripped token -> (aa base mass, summed mod mass)

        def token_masses(tok):
            cached = token_cache.get(tok)
            if cached is None:
                mods = [m.strip(m[0] + close_d[m[0]]) for m in extract_mod(tok)]
                mod_mass = sum([mod_masses[j] for j in mods if j in mod_masses])
                cached = (std_aa_mass[tok[0]], mod_mass)
                token_cache[tok] = cached
            return cached

        def nterm_mod_mass(nterm):
            # a placeholder residue, so the group parses as one token's mods
            return token_masses("G" + nterm)[1] if nterm else 0.0

        n_target_collisions = 0
        n_decoy_collisions = 0
        valid_indices = []          # target index per surviving decoy
        decoy_mod_seqs = []
        decoy_keys = []
        token_lengths = []
        prefix_aa = array('d'); suffix_aa = array('d')
        prefix_mod = array('d'); suffix_mod = array('d')
        prefix_tag = array('d'); suffix_tag = array('d')

        for i in tqdm.tqdm(range(N), desc="Generating decoys", miniters=10000):
            mod_seq_i = target_store.mod_seq[i]
            new_seq = change_seq(mod_seq_i, rules, tag=tag, tag_sites=tag_sites)
            decoy_key = (il_form(new_seq), *all_keys[i][1:])
            if decoy_key in existing_decoys:
                links.setdefault(existing_decoys[decoy_key], i)
                continue
            h = hash(decoy_key)
            j = np.searchsorted(target_il_hashes, h)
            if j < N and target_il_hashes[j] == h:
                n_target_collisions += 1
                continue
            if decoy_key in seen_decoy_keys:
                n_decoy_collisions += 1
                continue
            seen_decoy_keys.add(decoy_key)

            nterm, body = split_nterm(mod_seq_i)
            tokens = parse_peptide(body)
            if tag:
                tag_lists = [tag_re.findall(t) for t in tokens]
                stripped = [tag_re.sub("", t) for t in tokens]
                nterm_tags = tag_re.findall(nterm)
                nterm = tag_re.sub("", nterm)
            else:
                stripped = tokens
            perm = decoy_permutation(
                stripped, rules,
                anchored=tag_anchors(stripped, tag_lists if tag else None, tag_sites))
            new_tokens = [stripped[j] for j in perm]
            L = len(new_tokens)

            if tag:
                # N-terminal tags stay at position 0; others follow their
                # residue (same rule as change_seq)
                new_tags = [tag_lists[j] for j in perm]
                new_tags[0] = new_tags[0] + nterm_tags
                tag_mass = [
                    sum([tag.mass_dict[t.strip("()")] for t in grp
                         if t.strip("()") in tag.mass_dict])
                    for grp in new_tags
                ]

            valid_indices.append(i)
            decoy_mod_seqs.append(new_seq)
            decoy_keys.append(decoy_key)
            token_lengths.append(L)

            aa = [0.0] * L
            mod = [0.0] * L
            for j, tok in enumerate(new_tokens):
                aa[j], mod[j] = token_masses(tok)
            if nterm:
                mod[0] += nterm_mod_mass(nterm)

            pa = pm = pt = 0.0
            for j in range(L):
                pa += aa[j]; prefix_aa.append(pa)
                pm += mod[j]; prefix_mod.append(pm)
                if tag:
                    pt += tag_mass[j]; prefix_tag.append(pt)
            sa = sm = st = 0.0
            for j in range(L - 1, -1, -1):
                sa += aa[j]; suffix_aa.append(sa)
                sm += mod[j]; suffix_mod.append(sm)
                if tag:
                    st += tag_mass[j]; suffix_tag.append(st)

        if n_target_collisions > 0 or n_decoy_collisions > 0:
            logger.info(
                f"Decoy collision removal: {n_target_collisions} matched target keys, "
                f"{n_decoy_collisions} duplicate decoy keys discarded ({len(valid_indices)} decoys kept)"
            )

        M = len(valid_indices)
        token_lengths = np.array(token_lengths, dtype=np.int64)
        token_offsets = np.zeros(M, dtype=np.int64)
        if M > 1:
            token_offsets[1:] = np.cumsum(token_lengths[:-1])
        return SimpleNamespace(
            all_keys=all_keys,
            links=links,
            valid_indices=np.array(valid_indices, dtype=np.intp),
            mod_seqs=decoy_mod_seqs,
            keys=decoy_keys,
            token_offsets=token_offsets,
            prefix_aa=np.frombuffer(prefix_aa, dtype=np.float64),
            suffix_aa=np.frombuffer(suffix_aa, dtype=np.float64),
            prefix_mod=np.frombuffer(prefix_mod, dtype=np.float64),
            suffix_mod=np.frombuffer(suffix_mod, dtype=np.float64),
            prefix_tag=np.frombuffer(prefix_tag, dtype=np.float64) if tag else None,
            suffix_tag=np.frombuffer(suffix_tag, dtype=np.float64) if tag else None,
        )

    @staticmethod
    def _decoy_fragment_mz(target_store, decoys, tag):
        """Vectorized decoy fragment m/z: gather codes/intensities from the
        target's arrays (decoy fragment names are the target's) and recompute
        masses in place, preserving fast_mass + convert_frags' exact op order:

            ((sum + H2O) + delta_ion + z*H+)/z  -  loss/z  +  (tag_sum + mod_sum)/z
        """
        from src.utils.chem.mass import std_ion_comp, nist_mass, calculate_mass
        from src.utils.frag_encoding import get_ion_type, get_index, get_charge, get_loss

        H2O = nist_mass['H'][0][0] * 2 + nist_mass['O'][0][0]
        PROTON = nist_mass['H+'][0][0]
        ion_delta = {
            it: sum(nist_mass[el][0][0] * num for el, num in std_ion_comp[it].items())
            for it in ('b', 'y')
        }
        # Loss codes 0-3 are the only encodable losses (frag_encoding._INT_TO_LOSS)
        loss_table = np.array([0.0, calculate_mass('H2O'), calculate_mass('NH3'),
                               calculate_mass('H3PO4')], dtype=np.float64)

        M = len(decoys.valid_indices)
        d_frag_counts = target_store.frag_lengths[decoys.valid_indices].astype(np.int64)
        total_frags = int(d_frag_counts.sum())
        gather = np.arange(total_frags, dtype=np.int64)
        if M > 0:
            gather -= np.repeat(np.concatenate(([0], np.cumsum(d_frag_counts[:-1]))), d_frag_counts)
            gather += np.repeat(target_store.frag_offsets[decoys.valid_indices], d_frag_counts)

        codes = target_store.frag_keys_data[gather]
        intensities = target_store.frag_int[gather]
        del gather

        ion = get_ion_type(codes)
        if total_frags > 0 and not np.all((ion == 0) | (ion == 1)):
            raise ValueError("Decoy generation only supports b/y fragment ions")
        is_b = ion == 0
        del ion

        frag_prec = np.repeat(np.arange(M, dtype=np.int64), d_frag_counts)
        # index into the [prefix | suffix] concatenations: prefix half for
        # b ions, suffix half for y ions
        tok_idx = decoys.token_offsets[frag_prec] + (get_index(codes).astype(np.int64) - 1)
        tok_idx[~is_b] += len(decoys.prefix_aa)

        # TODO(f64-intermediates): decoy/tag m/z shifts compute in f64 and
        # store f32. Either justify the round-trip quantitatively (accumulated
        # rounding across token-mass sums) or compute natively in f32; changing
        # it re-baselines test_decoy_differential (pinned to f64 fast_mass).
        z = get_charge(codes).astype(np.float64)
        m = np.concatenate([decoys.prefix_aa, decoys.suffix_aa])[tok_idx]
        m += H2O
        m[is_b] += ion_delta['b']
        m[~is_b] += ion_delta['y']
        tmp = z * PROTON
        m += tmp
        m /= z
        np.take(loss_table, get_loss(codes), out=tmp)
        tmp /= z
        m -= tmp
        tmp = np.concatenate([decoys.prefix_mod, decoys.suffix_mod])[tok_idx]
        if tag:
            tag_sum = np.concatenate([decoys.prefix_tag, decoys.suffix_tag])[tok_idx]
            tag_sum += tmp
            tmp = tag_sum
        tmp /= z
        m += tmp
        return d_frag_counts, codes, intensities, m, frag_prec

    @classmethod
    def from_target_with_decoys(cls, target_store, rules, mods, tag=None, tag_sites="", _existing_decoys=None):
        """Build a combined target+decoy store columnar-style.  *mods* is the
        experiment's mod table (spec_lib.mod_table), for the decoys' masses.

        A store that already holds decoys (the match-between-runs library's
        first-pass decoys) keeps them: a target whose decoy is already there
        gets no new one, and that decoy is linked to it.  The new decoys
        follow the targets, then the decoys it had.

        Decoy sequences come from the same decoy_permutation / change_seq
        logic as the legacy worker path, so the generated decoy strings and
        collision removal are identical. Fragment codes and intensities are
        gathered from the target's arrays; only m/z is recomputed (b ions
        bit-identical, y ions within float noise). Targets occupy [0, N),
        decoys [N, N+M).

        CONSUMES target_store: each large target array is dropped right
        after being copied into the combined store, so peak memory is roughly
        one large array over the combined size instead of target + combined.
        The input store is unusable afterward; every caller rebinds.
        """
        from src.utils.logger import logger
        from src.utils.parse_peptides import il_form
        import tqdm
        import time

        if target_store.n_decoys:
            n = target_store.n_targets
            existing_keys = {(il_form(target_store.mod_seq[i]), float(target_store.prec_z[i])): i - n
                             for i in range(n, len(target_store))}
            existing = target_store.take_entries(np.arange(n, len(target_store)))
            targets = target_store.take_entries(np.arange(n))
            combined, links = cls.from_target_with_decoys(targets, rules, mods, tag, tag_sites,
                                                          _existing_decoys=existing_keys)
            parent_idx = np.full(len(existing), -1, dtype=np.int64)
            parent_idx[list(links)] = list(links.values())
            logger.info(f"{len(existing):,} decoys already in the library, {len(links):,} of them "
                        f"their target's; {combined.n_decoys:,} made for the other targets")
            return combined.with_decoys(existing, parent_idx)

        decoys = cls._decoy_sequences_and_token_masses(target_store, rules, tag, mods, tag_sites, _existing_decoys)
        all_keys = decoys.all_keys
        valid_indices = decoys.valid_indices
        N = len(all_keys)
        M = len(valid_indices)

        progress = tqdm.tqdm(total=3, desc="Building decoy store", unit="stage", leave=False)
        _t_stage = time.perf_counter()

        def _stage(name):
            nonlocal _t_stage
            progress.set_postfix_str(name)
            progress.update(1)
            logger.info(f"Decoy store: {name} ({time.perf_counter() - _t_stage:.1f}s)")
            _t_stage = time.perf_counter()

        d_frag_counts, codes, intensities, d_frag_mz, frag_prec = \
            cls._decoy_fragment_mz(target_store, decoys, tag)
        d_frag_lengths = d_frag_counts.astype(np.int32)
        total_frags = len(codes)
        _stage("computed decoy m/z")

        # --- Assemble combined store (key index rebuilt from the arrays) ---

        decoy_mod_seq_arr = np.array(decoys.mod_seqs, dtype=object)
        decoy_seq_arr = np.array(
            [re.sub(r'\(.*?\)', '', s) if '(' in s else s for s in decoys.mod_seqs],
            dtype=object)

        mod_seq = np.concatenate([target_store.mod_seq, decoy_mod_seq_arr])
        seq = np.concatenate([target_store.seq, decoy_seq_arr])
        prec_mz = np.concatenate([target_store.prec_mz, target_store.prec_mz[valid_indices]])
        prec_z = np.concatenate([target_store.prec_z, target_store.prec_z[valid_indices]])
        iRT = np.concatenate([target_store.iRT, target_store.iRT[valid_indices]])
        ion_mob = np.concatenate([target_store.ion_mob, target_store.ion_mob[valid_indices]])
        protein_group = PooledStringColumn.concat(
            [target_store.protein_group, target_store.protein_group[valid_indices]])
        protein_name = PooledStringColumn.concat(
            [target_store.protein_name, target_store.protein_name[valid_indices]])
        genes = PooledStringColumn.concat(
            [target_store.genes, target_store.genes[valid_indices]])
        uniprot_id = PooledStringColumn.concat(
            [target_store.uniprot_id, target_store.uniprot_id[valid_indices]])

        parent_idx = np.full(N + M, -1, dtype=np.int64)
        parent_idx[N:] = valid_indices

        # Frag arrays (target order preserved per decoy); final arrays are
        # allocated once and filled by slice to avoid intermediate copies
        target_total_frag = int(target_store.frag_lengths.sum()) if N > 0 else 0
        d_frag_offsets = np.empty(M, dtype=np.int64)
        if M > 0:
            d_frag_offsets[0] = target_total_frag
            if M > 1:
                np.cumsum(d_frag_counts[:-1], out=d_frag_offsets[1:])
                d_frag_offsets[1:] += target_total_frag
        frag_offsets = np.concatenate([target_store.frag_offsets, d_frag_offsets])
        frag_lengths = np.concatenate([target_store.frag_lengths, d_frag_lengths])
        frag_keys_data = np.concatenate([target_store.frag_keys_data, codes])
        target_store.frag_keys_data = None
        # m/z computed in f64, stored f32; the spectrum sort below runs on the
        # stored f32 values so stored order is always self-consistent
        d_frag_mz32 = d_frag_mz.astype(np.float32)
        del d_frag_mz
        frag_mz = np.empty(target_total_frag + total_frags, dtype=np.float32)
        frag_mz[:target_total_frag] = target_store.frag_mz
        frag_mz[target_total_frag:] = d_frag_mz32
        target_store.frag_mz = None
        frag_int = np.empty(target_total_frag + total_frags, dtype=np.float32)
        frag_int[:target_total_frag] = target_store.frag_int
        frag_int[target_total_frag:] = intensities
        target_store.frag_int = None
        _stage("assembled arrays")

        # Spectrum: per-decoy stable mz sort, matching frag_to_peak's
        # kind="stable" (equal m/z keeps target frag order)
        perm_spec = _stable_sort_permutation(frag_prec, d_frag_mz32)
        del frag_prec, d_frag_mz32
        if target_store.spectrum_perm is not None:
            # Pre-finalize input -> pre-finalize output: store the decoy
            # within-entry permutation; no spectrum arrays are built
            if M > 0 and int(d_frag_lengths.max()) >= 65536:
                raise ValueError("entry fragment count exceeds uint16 spectrum_perm range")
            d_local_off = (np.concatenate(([0], np.cumsum(d_frag_counts[:-1])))
                           if M > 0 else np.empty(0, dtype=np.int64))
            d_perm = (perm_spec - np.repeat(d_local_off, d_frag_counts)).astype(np.uint16)
            spectrum_perm = np.concatenate([target_store.spectrum_perm, d_perm])
            target_store.spectrum_perm = None
            spectrum_mz = spectrum_int = frag_names_data = None
            spectrum_offsets = spectrum_lengths = None
            del intensities
        else:
            spectrum_perm = None
            target_total_spec = int(target_store.spectrum_lengths.sum()) if N > 0 else 0
            d_spec_offsets = d_frag_offsets - target_total_frag + target_total_spec
            spectrum_offsets = np.concatenate([target_store.spectrum_offsets, d_spec_offsets])
            spectrum_lengths = np.concatenate([target_store.spectrum_lengths, d_frag_lengths])

            total_spec = target_total_spec + total_frags
            spectrum_mz = np.empty(total_spec, dtype=np.float32)
            spectrum_mz[:target_total_spec] = target_store.spectrum_mz
            np.take(frag_mz[target_total_frag:], perm_spec, out=spectrum_mz[target_total_spec:])
            target_store.spectrum_mz = None
            spectrum_int = np.empty(total_spec, dtype=np.float32)
            spectrum_int[:target_total_spec] = target_store.spectrum_int
            np.take(intensities, perm_spec, out=spectrum_int[target_total_spec:])
            target_store.spectrum_int = None
            del intensities
            frag_names_data = np.empty(total_spec, dtype=np.int32)
            frag_names_data[:target_total_spec] = target_store.frag_names_data
            np.take(codes, perm_spec, out=frag_names_data[target_total_spec:])
            target_store.frag_names_data = None
        _stage("sorted decoy spectra")
        progress.close()

        # Top-N: target top_n + empty for decoys (recomputed by bulk_set_top_n)
        top_n_data = target_store.top_n_data.copy()
        top_n_offsets = np.concatenate([
            target_store.top_n_offsets, np.full(M, len(top_n_data), dtype=np.int64)])
        top_n_lengths = np.concatenate([
            target_store.top_n_lengths, np.zeros(M, dtype=np.int32)])

        is_decoy = np.zeros(N + M, dtype=bool)
        is_decoy[N:] = True

        store = cls(
            key_to_idx=None,
            spectrum_perm=spectrum_perm,
            mod_seq=mod_seq,
            seq=seq,
            prec_mz=prec_mz,
            prec_z=prec_z,
            iRT=iRT,
            ion_mob=ion_mob,
            protein_group=protein_group,
            protein_name=protein_name,
            genes=genes,
            uniprot_id=uniprot_id,
            spectrum_mz=spectrum_mz,
            spectrum_int=spectrum_int,
            spectrum_offsets=spectrum_offsets,
            spectrum_lengths=spectrum_lengths,
            frag_names_data=frag_names_data,
            frag_mz=frag_mz,
            frag_int=frag_int,
            frag_keys_data=frag_keys_data,
            frag_offsets=frag_offsets,
            frag_lengths=frag_lengths,
            top_n_data=top_n_data,
            top_n_offsets=top_n_offsets,
            top_n_lengths=top_n_lengths,
            parent_idx=parent_idx,
            n_targets=N,
            n_decoys=M,
            is_decoy=is_decoy,
        )
        return (store, decoys.links) if _existing_decoys is not None else store

    # ------------------------------------------------------------------
    # Factory: build tagged store from target + mass tag
    # ------------------------------------------------------------------

    @classmethod
    def from_tagged(cls, target_store, tag, source_channel=None):
        """Build a tagged SpectrumLibraryStore by pre-allocating arrays.

        For each entry in *target_store*, creates M copies (one per tag
        channel), with modified ``mod_seq``, ``prec_mz``, and fragment
        m/z values.  No deepcopy, no intermediate dicts.

        Parameters
        ----------
        target_store : SpectrumLibraryStore
            The untagged library. CONSUMED: its large arrays are released
            as soon as they are no longer needed, so the M-channel output
            does not coexist with a full copy of the input. Every caller
            rebinds.
        tag : massTag
            Mass tag with ``channel_names``, ``channel_masses``,
            ``rules``, ``name``.
        """
        from src.utils.parse_peptides import parse_peptide, split_nterm
        from src.mass_tags import get_tag_pos
        from src.utils.frag_encoding import get_ion_type, get_index, get_charge
        from src.utils.logger import logger
        import tqdm

        logger.info(f"Tagging library with {tag.name} "
                    f"({tag.n_channels} channels, 4 stages)")
        import time as _time
        _t_stage = _time.perf_counter()

        def _stage(name):
            nonlocal _t_stage
            logger.info(f"Tagging: {name} ({_time.perf_counter() - _t_stage:.1f}s)")
            _t_stage = _time.perf_counter()

        # Tagged spectra are rebuilt from the frag arrays below; the input's
        # spectrum arrays are never read, so release them before the
        # M-channel output is allocated
        target_store.spectrum_mz = None
        target_store.spectrum_int = None
        target_store.frag_names_data = None

        if source_channel:
            source_channel_mass = tag.mass_dict[source_channel]
        else:
            source_channel_mass = 0


        N = len(target_store.key_to_idx)
        M = tag.n_channels

        # --- Phase 1: Pre-compute per-entry tag info ---
        total_target_frag = len(target_store.frag_mz)
        frag_n_tags = np.empty(total_target_frag, dtype=np.float64)
        n_tag_sites = np.empty(N, dtype=np.float64)
        tagged_templates = np.empty(N, dtype=object)

        # Pre-compute frag charges for all frags at once
        if total_target_frag > 0:
            all_frag_charges = get_charge(
                target_store.frag_keys_data
            ).astype(np.float64)
        else:
            all_frag_charges = np.empty(0, dtype=np.float64)

        for i in tqdm.tqdm(range(N), desc="Tagging 1/4: tag positions"):
            mod_seq_str = target_store.mod_seq[i]
            peptide = (
                mod_seq_str
                if isinstance(mod_seq_str, str)
                else "".join(mod_seq_str)
            )

            if source_channel is not None:
                src_channel_name = source_channel.replace(tag.name + "-", "")
                strip_annotation = "(" + tag.name + "-" + src_channel_name + ")"
                # Relabel to generic tag.name, preserving exact positions
                tagged_templates[i] = peptide.replace(strip_annotation, "(" + tag.name + ")")
                
                # Derive tag positions from what's actually in the sequence
                split_peptide = parse_peptide(tagged_templates[i])
                actual_tag_mask = np.array([res.count("(" + tag.name + ")") for res in split_peptide], dtype=int)
                n_tag_sites[i] = actual_tag_mask.sum()
                num_tags_n = np.cumsum(actual_tag_mask)
                num_tags_c = np.cumsum(actual_tag_mask[::-1])
            else:
                nterm, body = split_nterm(peptide)
                split_peptide = parse_peptide(body)
                all_tag_pos, additional_tag_masses = get_tag_pos(split_peptide, tag.rules)
                n_tag_sites[i] = len(all_tag_pos)
                num_tags_n = np.cumsum(additional_tag_masses, dtype=int)
                num_tags_c = np.cumsum(additional_tag_masses[::-1], dtype=int)
                # The N-terminal tag goes in front of the first residue,
                # after any N-terminal modifications already there
                residue_tag_pos = list(all_tag_pos)
                if "n" in tag.rules:
                    residue_tag_pos.remove(0)
                    nterm += "(" + tag.name + ")"
                for pos in residue_tag_pos:
                    split_peptide[pos] += "(" + tag.name + ")"
                tagged_templates[i] = nterm + "".join(split_peptide)

            foff = int(target_store.frag_offsets[i])
            flen = int(target_store.frag_lengths[i])
            if flen > 0:
                codes = target_store.frag_keys_data[foff:foff + flen]
                ion_types = get_ion_type(codes)
                indices = get_index(codes)
                local = np.empty(flen, dtype=np.float64)
                # N-terminal ions: b=0, a=2, c=3
                n_term = (
                    (ion_types == 0) | (ion_types == 2) | (ion_types == 3)
                )
                c_term = ~n_term  # y=1, x=4, z=5
                if n_term.any():
                    local[n_term] = num_tags_n[
                        indices[n_term] - 1
                    ].astype(np.float64)
                if c_term.any():
                    local[c_term] = num_tags_c[
                        indices[c_term] - 1
                    ].astype(np.float64)
                frag_n_tags[foff:foff + flen] = local

        _stage("computed tag positions (1/4)")

        # --- Phase 2: Pre-compute keys and filter collisions ---
        # Peptides with zero tag sites produce identical keys across channels.
        # Deduplicate so key_to_idx and arrays stay in sync.
        # Channel keys collide exactly when a template has zero tag sites:
        # the channel substitution is then a no-op and all M copies are
        # identical, so only channel 0 is kept. (Replaces a 100M-entry
        # (str, float) tuple set — ~10 GB transient at 9-plex scale.)
        zero_site = n_tag_sites == 0
        row_counts = np.where(zero_site, 1, M).astype(np.int64)
        V = int(row_counts.sum())
        n_collisions = N * M - V
        valid_i = np.repeat(np.arange(N, dtype=np.int64), row_counts)
        row_starts = np.concatenate(([0], np.cumsum(row_counts[:-1])))
        valid_c = (np.arange(V, dtype=np.int64)
                   - np.repeat(row_starts, row_counts)).astype(np.uint8)

        replacements = [tag.name + "-" + str(tag_n) for tag_n in tag.channel_names]
        out_mod_seq = np.empty(V, dtype=object)
        k = 0
        for i in range(N):
            template = tagged_templates[i]
            if zero_site[i]:
                out_mod_seq[k] = template
                k += 1
            else:
                for c in range(M):
                    out_mod_seq[k] = template.replace(tag.name, replacements[c])
                    k += 1

        if n_collisions > 0:
            logger.info(
                f"Tag collision removal: {n_collisions} duplicate tagged keys "
                f"discarded ({V} entries kept)"
            )

        _stage("built channel keys, filtered collisions (2/4)")

        # --- Phase 3: Pre-allocate output arrays ---
        # Compute total frag length for valid entries only
        total_out_frag = int(target_store.frag_lengths[valid_i].sum())

        # Scalar arrays (vectorized gathers along valid_i / valid_c)
        channel_masses = np.asarray(tag.channel_masses, dtype=np.float64)
        out_seq = target_store.seq[valid_i]
        out_prec_z = target_store.prec_z[valid_i]
        out_iRT = target_store.iRT[valid_i]
        out_ion_mob = target_store.ion_mob[valid_i]
        # f64 intermediates for the tag-mass shift, stored back at the store's
        # f32 (see TODO(f64-intermediates) at _decoy_fragment_mz)
        out_prec_mz = (target_store.prec_mz[valid_i].astype(np.float64)
                       + (channel_masses[valid_c] - source_channel_mass)
                       * n_tag_sites[valid_i] / out_prec_z
                       ).astype(np.float32)
        out_protein_group = PooledStringColumn(
            target_store.protein_group.codes[valid_i], target_store.protein_group.pool)
        out_protein_name = PooledStringColumn(
            target_store.protein_name.codes[valid_i], target_store.protein_name.pool)
        out_genes = PooledStringColumn(
            target_store.genes.codes[valid_i], target_store.genes.pool)
        out_uniprot_id = PooledStringColumn(
            target_store.uniprot_id.codes[valid_i], target_store.uniprot_id.pool)

        # parent_idx: map (source index, channel) -> output row arithmetically
        out_idx_map = np.full(N * M, -1, dtype=np.int64)
        out_idx_map[valid_i * M + valid_c] = np.arange(V, dtype=np.int64)
        out_parent_idx = np.full(V, -1, dtype=np.int64)
        parents = target_store.parent_idx[valid_i]
        has_parent = parents >= 0
        out_parent_idx[has_parent] = out_idx_map[
            parents[has_parent] * M + valid_c[has_parent]]
        del out_idx_map

        # Variable-length arrays; pre-finalize inputs produce pre-finalize
        # outputs (perm instead of materialized spectrum arrays)
        pre_finalize = target_store.spectrum_perm is not None
        out_frag_mz = np.empty(total_out_frag, dtype=np.float32)
        out_frag_int = np.empty(total_out_frag, dtype=np.float32)
        out_frag_keys_data = np.empty(total_out_frag, dtype=np.int32)
        out_frag_offsets = np.empty(V, dtype=np.int64)
        out_frag_lengths = np.empty(V, dtype=np.int32)
        if pre_finalize:
            out_spectrum_perm = np.empty(total_out_frag, dtype=np.uint16)
            out_spectrum_mz = out_spectrum_int = out_frag_names_data = None
            out_spec_offsets = out_spec_lengths = None
            target_store.spectrum_perm = None
        else:
            out_spectrum_perm = None
            out_spectrum_mz = np.empty(total_out_frag, dtype=np.float32)
            out_spectrum_int = np.empty(total_out_frag, dtype=np.float32)
            out_frag_names_data = np.empty(total_out_frag, dtype=np.int32)
            out_spec_offsets = np.empty(V, dtype=np.int64)
            out_spec_lengths = np.empty(V, dtype=np.int32)


        _stage("allocated output, filled precursor scalars (3/4)")

        # --- Phase 4: Fill variable-length arrays ---
        if V > 0 and int(target_store.frag_lengths.max()) >= 65536:
            raise ValueError("entry fragment count exceeds uint16 spectrum_perm range")
        cursor = 0
        for out_idx in tqdm.tqdm(range(V), desc="Tagging 4/4: fragment arrays", miniters=100000):
            i = valid_i[out_idx]
            foff = int(target_store.frag_offsets[i])
            flen = int(target_store.frag_lengths[i])

            out_frag_offsets[out_idx] = cursor
            out_frag_lengths[out_idx] = flen

            if flen > 0:
                src_mz = target_store.frag_mz[foff:foff + flen]
                src_int = target_store.frag_int[foff:foff + flen]
                src_keys = target_store.frag_keys_data[foff:foff + flen]
                local_n_tags = frag_n_tags[foff:foff + flen]
                local_charges = all_frag_charges[foff:foff + flen]

                tag_mass = channel_masses[valid_c[out_idx]]
                # compute in f64, store f32; sort on the stored f32 values so
                # stored order is self-consistent
                # TODO(f64-intermediates): see _decoy_fragment_mz
                new_mz = (src_mz.astype(np.float64)
                          + ((tag_mass - source_channel_mass) * local_n_tags / local_charges)
                          ).astype(np.float32)

                # Frag data (original ordering)
                out_frag_mz[cursor:cursor + flen] = new_mz
                out_frag_int[cursor:cursor + flen] = src_int
                out_frag_keys_data[cursor:cursor + flen] = src_keys

                # Spectrum ordering (stable: equal m/z keeps frag order)
                order = np.argsort(new_mz, kind="stable")
                if pre_finalize:
                    out_spectrum_perm[cursor:cursor + flen] = order
                else:
                    out_spec_offsets[out_idx] = cursor
                    out_spec_lengths[out_idx] = flen
                    out_spectrum_mz[cursor:cursor + flen] = new_mz[order]
                    out_spectrum_int[cursor:cursor + flen] = src_int[order]
                    out_frag_names_data[cursor:cursor + flen] = src_keys[order]
            elif not pre_finalize:
                out_spec_offsets[out_idx] = cursor
                out_spec_lengths[out_idx] = flen

            cursor += flen

        target_store.frag_mz = None
        target_store.frag_int = None
        target_store.frag_keys_data = None
        _stage("filled fragment arrays (4/4)")

        # Top-N: empty (recomputed downstream when needed)
        out_top_n_data = np.empty(0, dtype=np.int32)
        out_top_n_offsets = np.zeros(V, dtype=np.int64)
        out_top_n_lengths = np.zeros(V, dtype=np.int32)

        # Propagate target/decoy info
        out_is_decoy = target_store.is_decoy[valid_i]
        out_n_targets = int(np.sum(~out_is_decoy))
        out_n_decoys = int(np.sum(out_is_decoy))

        return cls(
            key_to_idx=None,
            mod_seq=out_mod_seq,
            seq=out_seq,
            prec_mz=out_prec_mz,
            prec_z=out_prec_z,
            iRT=out_iRT,
            ion_mob=out_ion_mob,
            protein_group=out_protein_group,
            protein_name=out_protein_name,
            genes=out_genes,
            uniprot_id=out_uniprot_id,
            spectrum_perm=out_spectrum_perm,
            spectrum_mz=out_spectrum_mz,
            spectrum_int=out_spectrum_int,
            spectrum_offsets=out_spec_offsets,
            spectrum_lengths=out_spec_lengths,
            frag_names_data=out_frag_names_data,
            frag_mz=out_frag_mz,
            frag_int=out_frag_int,
            frag_keys_data=out_frag_keys_data,
            frag_offsets=out_frag_offsets,
            frag_lengths=out_frag_lengths,
            top_n_data=out_top_n_data,
            top_n_offsets=out_top_n_offsets,
            top_n_lengths=out_top_n_lengths,
            parent_idx=out_parent_idx,
            n_targets=out_n_targets,
            n_decoys=out_n_decoys,
            is_decoy=out_is_decoy,
        )

    # ------------------------------------------------------------------
    # Export: vectorized DIA-NN-format Polars DataFrame
    # ------------------------------------------------------------------

    def to_diann_df(self, n=None):
        """Convert to a one-row-per-fragment Polars DataFrame (DIA-NN format).

        Uses a join strategy to avoid numpy fancy indexing on object arrays
        (which is extremely slow for large libraries).

        Parameters
        ----------
        n : int, optional
            Number of entries to export (from the start). Defaults to all.
        """
        import polars as pl
        from src.utils.frag_encoding import (
            get_ion_type, get_index, get_charge, get_loss,
        )

        N = n if n is not None else len(self)
        frag_lens = self.frag_lengths[:N].astype(np.intp)
        total_frags = int(frag_lens.sum())

        # -- Build gather index (handles potential gaps in frag_data) --
        entry_idx = np.repeat(np.arange(N, dtype=np.intp), frag_lens)
        offsets_expanded = np.repeat(self.frag_offsets[:N], frag_lens)
        within_group = np.arange(total_frags, dtype=np.intp) - np.repeat(
            np.cumsum(frag_lens) - frag_lens, frag_lens
        )
        gather_idx = offsets_expanded + within_group

        # -- Fragment-level columns from frag_data / frag_keys_data --
        # Emitted as float32: peppy_sage's index stores fragment m/z and
        # intensity as f32 internally, so f64 here is a pure 2x memory cost
        frag_mz = self.frag_mz[gather_idx]
        frag_int = self.frag_int[gather_idx]
        codes = self.frag_keys_data[gather_idx]

        # Decode packed int32 codes into separate fields
        _ION_NAMES = pl.Series(values=['b', 'y', 'a', 'c', 'x', 'z'])
        _LOSS_NAMES = pl.Series(values=['noloss', 'H2O', 'NH3', 'H3PO4'])

        # -- Gather index as a polars series for .gather() calls --
        entry_idx_pl = pl.Series(values=entry_idx, dtype=pl.UInt32)

        # -- Precursor string columns: build polars series once at N level,
        #    then expand via gather (all in Rust, no Python object arrays) --
        mod_seq = pl.Series("ModifiedPeptide", self.mod_seq[:N]).gather(entry_idx_pl)
        seq = pl.Series("StrippedPeptide", self.seq[:N]).gather(entry_idx_pl)
        def _gather_pooled(name, col):
            codes = pl.Series(col.codes[:N].astype(np.uint32)).gather(entry_idx_pl)
            return pl.Series(name, col.pool, dtype=pl.Utf8).gather(codes)
        protein_group = _gather_pooled("ProteinGroup", self.protein_group)
        protein_name = _gather_pooled("ProteinName", self.protein_name)
        genes = _gather_pooled("Genes", self.genes)
        uniprot_id = _gather_pooled("ProteinID", self.uniprot_id)

        # -- Numeric precursor columns: numpy repeat is fast on contiguous arrays --
        prec_mz = self.prec_mz[:N][entry_idx]
        prec_z = self.prec_z[:N][entry_idx]
        iRT = self.iRT[:N][entry_idx]
        ion_mob = self.ion_mob[:N][entry_idx]

        # -- Fragment-level columns --
        ion_type_codes = get_ion_type(codes)
        loss_codes = get_loss(codes)

        # Decoys, 1/0 as other libraries write them (TSV has no boolean)
        decoy_columns = {}
        is_decoy = np.asarray(self.is_decoy[:N], dtype=bool)
        if is_decoy.any():
            decoy_columns = {"Decoy": pl.Series(is_decoy.astype(np.int8)).gather(entry_idx_pl)}

        return pl.DataFrame({
            "ModifiedPeptide": mod_seq,
            "StrippedPeptide": seq,
            "PrecursorCharge": prec_z.astype(np.int32),
            "RT": iRT,
            "IonMobility": ion_mob,
            "PrecursorMz": prec_mz,
            "FragmentMz": frag_mz,
            "RelativeIntensity": frag_int,
            "FragmentType": _ION_NAMES.gather(ion_type_codes.astype(np.uint32)),
            "FragmentCharge": get_charge(codes).astype(np.int32),
            "FragmentSeriesNumber": get_index(codes).astype(np.int32),
            "FragmentLossType": _LOSS_NAMES.gather(loss_codes.astype(np.uint32)),
            "ProteinID": uniprot_id,
            "ProteinGroup": protein_group,
            "ProteinName": protein_name,
            "Genes": genes,
            **decoy_columns,
        })

    # ------------------------------------------------------------------
    # Factory: direct TSV parser
    # ------------------------------------------------------------------
    @classmethod
    def from_tsv(cls, spec_lib_file, keep_decoys=False):
        from src.utils.logger import logger
        logger.info("using: SpectrumLibraryStore.from_tsv")
        return cls._read_from_tsv_or_parquet(spec_lib_file, "tsv", keep_decoys)

    @classmethod
    def from_parquet(cls, spec_lib_file, keep_decoys=False):
        from src.utils.logger import logger
        logger.info("using: SpectrumLibraryStore.from_parquet")
        return cls._read_from_tsv_or_parquet(spec_lib_file, "parquet", keep_decoys)

    @classmethod
    def _read_from_tsv_or_parquet(cls, spec_lib_file, file_type, keep_decoys=False):
        """Parse a DIA-NN / FragPipe TSV or Parquet directly into columnar form.

        The rows its Decoy column marks are dropped, unless *keep_decoys*
        (the match-between-runs library, whose decoys are the first pass's):
        then they are the store's decoys, after its targets, with no target
        each (decoy generation links them, from_target_with_decoys)."""
        from src.utils.logger import logger
        import polars as pl
        import time
        import tqdm

        t_start = time.perf_counter()
        lf, found = _load_library_frame(spec_lib_file, file_type)
        schema = lf.collect_schema()
        # Emptiness probe: reads a single row, not the file
        is_empty = lf.limit(1).collect().height == 0

        progress = tqdm.tqdm(total=6, desc="Parsing library", unit="stage", leave=False)

        def _stage(name):
            progress.set_postfix_str(name)
            progress.update(1)

        def _raise(message):
            raise JModError(message)

        def _require(canonical, message):
            if canonical not in found and not is_empty:
                _raise(message)

        def _utf8(canonical):
            return pl.col(canonical).cast(pl.Utf8)

        def _str_col(canonical):
            expr = _utf8(canonical) if canonical in found else pl.lit("")
            return expr.fill_null("")

        if is_empty:
            progress.close()
            return cls._empty()

        _require("ModifiedPeptide", "Unknown ModifiedPeptide column")
        _require("StrippedPeptide", "Unknown StrippedPeptide column")
        _require("PrecursorCharge", "Unknown PrecursorCharge column")
        _require("RT", "Unknown retention time column")
        _require("PrecursorMz", "Unknown PrecursorMz column")
        for canonical in ("FragmentType", "FragmentSeriesNumber", "FragmentCharge",
                          "FragmentMz", "RelativeIntensity"):
            _require(canonical, f"Unknown {canonical} column")

        # Everything below builds one lazy plan; the file is only read at the
        # collect_all / collect calls, on the streaming engine, so the full
        # fragment-row table is never resident. Ordering is made explicit via
        # a row index (_ridx) instead of maintain_order, which the streaming
        # engine may not honor without falling back to in-memory execution.
        # Lazy-frame internals stay f64 (_prec_z is a group key); the store's
        # narrow dtypes (see the contract at __slots__) are applied at the
        # numpy conversion after collect.
        lf = lf.with_row_index("_ridx")

        lf = lf.with_columns(
            _utf8("ModifiedPeptide")
            .str.strip_chars("_")
            .str.replace_all("[", "(", literal=True)
            .str.replace_all("]", ")", literal=True)
            .alias("_mod_pep_raw")
        )
        # Charge is cast non-strict ONLY so failures raise the historical
        # custom message instead of a raw polars ComputeError at collect; any
        # null result (unparseable, empty, or null input) is a hard error —
        # checked after the first collect pass, before any data is used. All
        # other casts in this pipeline stay strict and abort the parse at
        # collect on malformed values.
        lf = lf.with_columns(
            pl.col("PrecursorCharge").cast(pl.Float64, strict=False).alias("_prec_z"))
        bad_charge_diag = lf.filter(pl.col("_prec_z").is_null()).select(pl.len())

        # Decoy rows: same accepted spellings as str(x).strip() in ("1","1.0","True")
        if "Decoy" in found:
            decoy_dtype = schema["Decoy"]
            if decoy_dtype == pl.Boolean:
                decoy_mask = pl.col("Decoy")
            elif decoy_dtype.is_numeric():
                decoy_mask = pl.col("Decoy").cast(pl.Float64) == 1.0
            else:
                decoy_mask = _utf8("Decoy").str.strip_chars().is_in(["1", "1.0", "True"])
            decoy_mask = decoy_mask.fill_null(False)
        else:
            decoy_mask = pl.lit(False)

        decoy_diag = (lf.filter(decoy_mask).select(["_mod_pep_raw", "_prec_z"])
                      .unique().select(pl.len()))
        if keep_decoys:
            lf = lf.with_columns(decoy_mask.alias("_decoy"))
        else:
            lf = lf.filter(~decoy_mask)

        ## Check for non-valid AAs
        x_mask = _utf8("StrippedPeptide").str.contains("X", literal=True).fill_null(False)
        invalid_x_lf = lf.filter(x_mask).select(
            pl.col("_mod_pep_raw").alias("_bad_pep"), pl.col("_prec_z"))
        lf = lf.filter(~x_mask)

        nested_diag = (
            lf.filter(pl.col("_mod_pep_raw").str.contains(r"\([^()]*\(").fill_null(False))
            .select(pl.len().alias("n"),
                    _utf8("ModifiedPeptide").first().alias("example"))
        )

        lf = lf.with_columns(pl.col("_mod_pep_raw").alias("_mod_pep"))

        # Skip precursors carrying non-canonical residues: those with no mass
        # would make fast_mass raise in decoy generation, and the RT/IM models
        # cannot represent any of them.
        nonstd_mask = _utf8("StrippedPeptide").str.contains(
            "[^" + "".join(sorted(_STANDARD_RESIDUES)) + "]"
        ).fill_null(False)
        invalid_nonstd_lf = lf.filter(nonstd_mask).select(
            pl.col("_mod_pep").alias("_bad_pep"), pl.col("_prec_z"))
        lf = lf.filter(~nonstd_mask)
        invalid_diag = (
            pl.concat([invalid_x_lf, invalid_nonstd_lf]).unique()
            .select(pl.len().alias("n"), pl.col("_bad_pep").min().alias("example"))
        )

        rt = pl.col("RT")
        if schema["RT"] == pl.Utf8:
            rt = pl.when(rt == "").then(None).otherwise(rt)

        pmz = pl.col("PrecursorMz")
        if schema["PrecursorMz"] == pl.Utf8:
            pmz = pl.when(pmz == "").then(None).otherwise(pmz)

        if "IonMobility" in found:
            im = pl.col("IonMobility")
            if schema["IonMobility"] == pl.Utf8:
                im = pl.when(im == "").then(None).otherwise(im)
            im = im.cast(pl.Float64)
            # in DIANN IM = 0.0 if experiment does not have IM
            im = pl.when(im == 0.0).then(None).otherwise(im)
        else:
            im = pl.lit(None, dtype=pl.Float64)

        genes_base = _utf8("Genes") if "Genes" in found else pl.lit("")
        ## standardize JMod and DIANN speclibs: empty Genes -> '""'
        genes = pl.when(genes_base == "").then(pl.lit('""')).otherwise(genes_base).fill_null("")

        # Fragment key, e.g. "y4-H2O_1". Loss strings are not enumerated:
        # anything other than unknown/noloss/"" is carried into the key
        # verbatim, so fragments differing only in loss type stay distinct.
        loss_base = _utf8("FragmentLossType").fill_null("") if "FragmentLossType" in found else pl.lit("")
        loss = pl.when(loss_base.is_in(["unknown", "noloss", ""])) \
                 .then(pl.lit("")).otherwise(pl.lit("-") + loss_base)
        frag_key = (_utf8("FragmentType") + _utf8("FragmentSeriesNumber")
                    + loss + pl.lit("_") + _utf8("FragmentCharge"))

        lf = lf.with_columns(
            _utf8("StrippedPeptide").alias("_seq"),
            rt.cast(pl.Float64).alias("_iRT"),
            pmz.cast(pl.Float64).alias("_prec_mz"),
            im.alias("_ion_mob"),
            _str_col("ProteinGroup").alias("_protein_group"),
            _str_col("ProteinName").alias("_protein_name"),
            genes.alias("_genes"),
            _str_col("ProteinID").alias("_uniprot_id"),
            frag_key.alias("_frag_key"),
            pl.col("FragmentMz").cast(pl.Float64).alias("_frag_mz"),
            pl.col("RelativeIntensity").cast(pl.Float64).alias("_frag_int"),
            # Key components, kept for arithmetic fragment-code encoding
            _utf8("FragmentType").alias("_frag_ion"),
            pl.col("FragmentSeriesNumber").cast(pl.Int64).alias("_frag_idx"),
            loss_base.alias("_frag_loss"),
            pl.col("FragmentCharge").cast(pl.Int64).alias("_frag_z"),
        )
        _stage("planned lazy pipeline")

        # RT and PrecursorMz are mandatory for every precursor (IM is optional)
        null_diag = lf.select(
            pl.col("_iRT").null_count().alias("n_null_rt"),
            pl.col("_prec_mz").null_count().alias("n_null_pmz"),
            pl.len().alias("n_rows"),
        )

        # Precursor-level fields come from each precursor's first row
        # (sort_by _ridx inside the agg + the final sort reproduce the old
        # maintain_order first-appearance semantics, streaming-safe)
        def _first(c):
            return pl.col(c).sort_by("_ridx").first()

        prec_lazy = lf.group_by(["_mod_pep", "_prec_z"]).agg(
            _first("_seq"),
            _first("_iRT"),
            _first("_ion_mob"),
            _first("_protein_group"),
            _first("_protein_name"),
            _first("_genes"),
            _first("_uniprot_id"),
            _first("_prec_mz"),
            *([_first("_decoy")] if keep_decoys else []),
            pl.col("_ridx").min().alias("_first_ridx"),
        )

        # First read pass: precursors + all diagnostics in one streaming
        # collect (common subplans are shared across the frames).
        prec_df, decoy_n, invalid_res, nested_res, bad_charge_n, null_res = pl.collect_all(
            [prec_lazy, decoy_diag, invalid_diag, nested_diag, bad_charge_diag, null_diag],
            engine="streaming",
        )
        _stage("collected precursors + diagnostics")

        if bad_charge_n.item() > 0:
            _raise("SpecLib Charge Cannot be Converted to Float")
        if nested_res["n"].item() > 0:
            _raise(f"Nested modification parentheses are not supported "
                   f"({nested_res['n'].item()} rows, e.g. {nested_res['example'].item()})")
        if null_res["n_null_rt"].item() > 0:
            _raise(f"Library retention time has {null_res['n_null_rt'].item()} missing values")
        if null_res["n_null_pmz"].item() > 0:
            _raise(f"Library PrecursorMz has {null_res['n_null_pmz'].item()} missing values")

        logger.info(f"Parsing spectral library: {null_res['n_rows'].item():,} fragment rows "
                    f"(after decoy/invalid filtering)")

        if decoy_n.item() > 0 and not keep_decoys:
            logger.info(f"{decoy_n.item()} decoy precursors removed from input library")
        if invalid_res["n"].item() > 0:
            logger.info(f"{invalid_res['n'].item()} precursors with non-standard residues "
                        f"removed from input library (e.g. {invalid_res['example'].item()})")

        if prec_df.height == 0:
            progress.close()
            return cls._empty()

        # Precursors in library retention time order (first appearance breaks
        # ties), then contiguous _pidx.  Every array is laid out in this order,
        # so the entries a spectrum's RT window selects sit close together in
        # memory; each run then reorders the fragment data by its calibrated
        # RT (sort_spectra_by_rt), which this order keeps short
        # Kept decoys follow the targets
        order = (["_decoy"] if keep_decoys else []) + ["_iRT", "_first_ridx"]
        prec_df = (prec_df.sort(order).drop("_first_ridx")
                   .with_row_index("_pidx"))

        # Duplicate fragment keys (identical type+number+loss+charge):
        # dict-update semantics are first-appearance position, last-seen value
        frag_lazy = lf.group_by(["_mod_pep", "_prec_z", "_frag_key"]).agg(
            pl.col("_frag_mz").sort_by("_ridx").last(),
            pl.col("_frag_int").sort_by("_ridx").last(),
            # equal keys imply equal components
            pl.col("_frag_ion").first(),
            pl.col("_frag_idx").first(),
            pl.col("_frag_loss").first(),
            pl.col("_frag_z").first(),
            pl.col("_ridx").min().alias("_first_ridx"),
        )
        # Second read pass: contiguous per-precursor fragment blocks in
        # precursor order; the _first_ridx tie-break keeps within-precursor
        # first-appearance order (the old stable sort's guarantee)
        frag_df = (
            frag_lazy.join(
                prec_df.lazy().select(["_mod_pep", "_prec_z", "_pidx"]),
                on=["_mod_pep", "_prec_z"],
                how="left",
            )
            .sort(["_pidx", "_first_ridx"])
            .drop("_first_ridx")
            .collect(engine="streaming")
        )
        _stage("collected deduplicated fragments")

        n = prec_df.height
        mod_seq_list = prec_df["_mod_pep"].to_list()
        prec_z_list = prec_df["_prec_z"].to_list()

        mod_seq_arr = np.array(mod_seq_list, dtype=object)
        seq_arr = np.array(prec_df["_seq"].to_list(), dtype=object)
        prec_mz_arr = prec_df["_prec_mz"].to_numpy().astype(np.float32)
        try:
            prec_z_arr = _charges_to_uint8(prec_df["_prec_z"].to_numpy())
        except ValueError as e:
            _raise(str(e))
        iRT_arr = prec_df["_iRT"].to_numpy().astype(np.float64, copy=False)
        # nulls (no IM) become NaN
        ion_mob_arr = prec_df["_ion_mob"].to_numpy().astype(np.float32)
        protein_group_arr = np.array(prec_df["_protein_group"].to_list(), dtype=object)
        protein_name_arr = np.array(prec_df["_protein_name"].to_list(), dtype=object)
        genes_arr = np.array(prec_df["_genes"].to_list(), dtype=object)
        uniprot_id_arr = np.array(prec_df["_uniprot_id"].to_list(), dtype=object)
        parent_idx_arr = np.full(n, -1, dtype=np.int64)
        decoy_fields = {}
        if keep_decoys:
            is_decoy_arr = prec_df["_decoy"].to_numpy().astype(bool)
            n_decoys = int(is_decoy_arr.sum())
            decoy_fields = dict(n_targets=n - n_decoys, n_decoys=n_decoys, is_decoy=is_decoy_arr)
        _stage("built precursor arrays")

        # Original frags: frag_df is already one contiguous block per precursor
        frag_lengths_arr = (
            frag_df.group_by("_pidx", maintain_order=True).len()["len"]
            .to_numpy().astype(np.int32)
        )
        frag_offsets_arr = np.zeros(n, dtype=np.int64)
        frag_offsets_arr[1:] = np.cumsum(frag_lengths_arr[:-1], dtype=np.int64)

        frag_keys_data = encode_frag_columns(
            frag_df["_frag_ion"].to_list(),
            frag_df["_frag_idx"].to_numpy(),
            frag_df["_frag_loss"].to_list(),
            frag_df["_frag_z"].to_numpy(),
        )
        frag_mz = frag_df["_frag_mz"].to_numpy().astype(np.float32)
        frag_int = frag_df["_frag_int"].to_numpy().astype(np.float32)
        _stage("encoded fragment codes")

        # Spectrum: one global stable sort by (precursor, m/z) replaces the
        # per-precursor frag_to_peak argsorts; equal-m/z ties keep
        # first-appearance order, matching frag_to_peak's kind="stable"
        pidx = frag_df["_pidx"].to_numpy()
        perm = _stable_sort_permutation(pidx, frag_mz)
        if n > 0 and int(frag_lengths_arr.max()) >= 65536:
            raise ValueError("entry fragment count exceeds uint16 spectrum_perm range")
        spectrum_perm = (perm - np.repeat(frag_offsets_arr, frag_lengths_arr)).astype(np.uint16)
        _stage("computed spectrum sort permutation")
        progress.close()

        logger.info(f"Parsed {n:,} precursors / {len(frag_keys_data):,} fragments "
                    f"in {time.perf_counter() - t_start:.1f}s")

        return cls(
            key_to_idx=None,
            mod_seq=mod_seq_arr,
            seq=seq_arr,
            prec_mz=prec_mz_arr,
            prec_z=prec_z_arr,
            iRT=iRT_arr,
            ion_mob=ion_mob_arr,
            protein_group=protein_group_arr,
            protein_name=protein_name_arr,
            genes=genes_arr,
            uniprot_id=uniprot_id_arr,
            spectrum_mz=None,
            spectrum_int=None,
            spectrum_offsets=None,
            spectrum_lengths=None,
            frag_names_data=None,
            spectrum_perm=spectrum_perm,
            frag_mz=frag_mz,
            frag_int=frag_int,
            frag_keys_data=frag_keys_data,
            frag_offsets=frag_offsets_arr,
            frag_lengths=frag_lengths_arr,
            top_n_data=np.empty(0, dtype=np.int32),
            top_n_offsets=np.zeros(n, dtype=np.int64),
            top_n_lengths=np.zeros(n, dtype=np.int32),
            parent_idx=parent_idx_arr,
            **decoy_fields,
        )

    # ------------------------------------------------------------------
    # Factory: direct blib parser
    # ------------------------------------------------------------------

    @classmethod
    def from_blib(cls, spec_lib_file):
        """Parse a .blib SQLite file directly into columnar form."""
        import sqlite3
        import struct
        import zlib
        import pandas as pd

        python_lib = {}
        sql_lib = sqlite3.connect(spec_lib_file)
        Precursors = pd.read_sql("SELECT * FROM RefSpectra", sql_lib)

        for i in range(len(Precursors)):
            precID = str(Precursors["id"][i])
            precKey = (Precursors["peptideModSeq"][i], Precursors["precursorCharge"][i])
            NumPeaks = pd.read_sql("SELECT numPeaks FROM RefSpectra WHERE id = " + precID, sql_lib)['numPeaks'][0]

            SpectrumMZ = pd.read_sql("SELECT peakMZ FROM RefSpectraPeaks WHERE RefSpectraID = " + precID, sql_lib)['peakMZ'][0]
            SpectrumIntensities = pd.read_sql("SELECT peakIntensity FROM RefSpectraPeaks WHERE RefSpectraID = " + precID, sql_lib)['peakIntensity'][0]

            spectrum = None
            if len(SpectrumMZ) == 8 * NumPeaks and len(SpectrumIntensities) == 4 * NumPeaks:
                mzs = struct.unpack('d' * NumPeaks, SpectrumMZ)
                ints = struct.unpack('f' * NumPeaks, SpectrumIntensities)
                spectrum = np.array((mzs, ints)).T
            elif len(SpectrumIntensities) == 4 * NumPeaks:
                mzs = struct.unpack('d' * NumPeaks, zlib.decompress(SpectrumMZ))
                ints = struct.unpack('f' * NumPeaks, SpectrumIntensities)
                spectrum = np.array((mzs, ints)).T
            elif len(SpectrumMZ) == 8 * NumPeaks:
                mzs = struct.unpack('d' * NumPeaks, SpectrumMZ)
                ints = struct.unpack('f' * NumPeaks, zlib.decompress(SpectrumIntensities))
                spectrum = np.array((mzs, ints)).T
            elif len(zlib.decompress(SpectrumMZ)) == 8 * NumPeaks and len(zlib.decompress(SpectrumIntensities)) == 4 * NumPeaks:
                mzs = struct.unpack('d' * NumPeaks, zlib.decompress(SpectrumMZ))
                ints = struct.unpack('f' * NumPeaks, zlib.decompress(SpectrumIntensities))
                spectrum = np.array((mzs, ints)).T

            if spectrum is not None:
                python_lib[precKey] = {
                    'spectrum': spectrum,
                    'prec_mz': Precursors['precursorMZ'][i],
                    'iRT': Precursors['retentionTime'][i],
                }

        sql_lib.close()
        return cls.from_dict(python_lib)

    # ------------------------------------------------------------------
    # Empty store helper
    # ------------------------------------------------------------------

    @classmethod
    def _empty(cls):
        n = 0
        return cls(
            key_to_idx=None,
            mod_seq=np.empty(n, dtype=object),
            seq=np.empty(n, dtype=object),
            prec_mz=np.empty(n, dtype=np.float32),
            prec_z=np.empty(n, dtype=np.uint8),
            iRT=np.empty(n, dtype=np.float64),
            ion_mob=np.empty(n, dtype=np.float32),
            protein_group=np.empty(n, dtype=object),
            protein_name=np.empty(n, dtype=object),
            genes=np.empty(n, dtype=object),
            uniprot_id=np.empty(n, dtype=object),
            spectrum_mz=np.empty(0, dtype=np.float32),
            spectrum_int=np.empty(0, dtype=np.float32),
            spectrum_offsets=np.empty(n, dtype=np.int64),
            spectrum_lengths=np.empty(n, dtype=np.int32),
            frag_names_data=np.empty(0, dtype=np.int32),
            frag_mz=np.empty(0, dtype=np.float32),
            frag_int=np.empty(0, dtype=np.float32),
            frag_keys_data=np.empty(0, dtype=np.int32),
            frag_offsets=np.empty(n, dtype=np.int64),
            frag_lengths=np.empty(n, dtype=np.int32),
            top_n_data=np.empty(0, dtype=np.int32),
            top_n_offsets=np.empty(n, dtype=np.int64),
            top_n_lengths=np.empty(n, dtype=np.int32),
            parent_idx=np.full(n, -1, dtype=np.int64),
        )
    
    def relabel_tag(self, library_tag_name, source_channel):
        """Replace a placeholder tag annotation (e.g. "(tag)") with a concrete
        source channel annotation (e.g. "(PSMtag_5plex-d0)") throughout this store.

        Updates both ``mod_seq`` values and the ``key_to_idx`` keys so they stay
        in sync. Mutates in place and returns self.
        """
        old_annotation = "(" + library_tag_name + ")"
        new_annotation = "(" + source_channel + ")"

        for i in range(len(self.mod_seq)):
            old_seq = self.mod_seq[i]
            if old_annotation in old_seq:
                self.mod_seq[i] = old_seq.replace(old_annotation, new_annotation)

        # Keys derive from mod_seq, so rebuilding the index resyncs them
        self.build_key_index()

        return self

    def edit_mods(self, edits):
        """Strip, then add, the fixed modifications in *edits*
        (spec_lib.ModEdits) on every entry, then make the variable
        modifications' copies, shifting precursor and fragment m/z to match.

        The rules are _edit_sequence's and _variable_copies'; what they did is
        logged (_edit_summary).  Entries that become identical (stripping a
        modification some copies of a peptide carried and others did not, or a
        copy the library already had) are reduced to the first, the library's
        own.  Returns the edited store, this one or a new one: the caller
        rebinds.
        """
        from src.utils.logger import logger
        import polars as pl
        import tqdm

        if self.n_decoys:
            # A decoy's modifications are its target's, moved: editing them
            # here would not make the decoy of the edited target
            # TODO: apply the edits to a library with decoys instead of
            # refusing (a match-between-runs library searched on its own):
            # edit the targets, then give each kept decoy its edited
            # target's modifications at the decoy's positions
            raise JModError("This library holds decoys (a match-between-runs library), so "
                            "--strip_mod, --add_fixed_mod and --add_variable_mod cannot be applied to it")
        if self.is_finalized:
            # New m/z values change each spectrum's sort order: go back to the
            # pre-finalize form, which keeps only that order
            perm = np.empty(len(self.frag_mz), dtype=np.uint16)
            for i in range(len(self)):
                o, n = int(self.frag_offsets[i]), int(self.frag_lengths[i])
                perm[o:o + n] = np.argsort(self.frag_mz[o:o + n], kind="stable")
            self.spectrum_perm = perm
            self.spectrum_mz = self.spectrum_int = self.frag_names_data = None
            self.spectrum_offsets = self.spectrum_lengths = None
        for field in ("prec_mz", "frag_mz", "spectrum_perm"):
            if not getattr(self, field).flags.writeable:
                setattr(self, field, getattr(self, field).copy())

        counts = _EditCounts(edits)
        n_before = len(self)
        if edits.strip or edits.add:
            for i in tqdm.tqdm(range(n_before), desc="Editing library modifications", miniters=100000):
                edited = _edit_sequence(self.mod_seq[i], edits, counts)
                if edited is not None:
                    self.mod_seq[i], delta = edited
                    self._shift_masses(i, delta)

        store = self
        if edits.variable:
            parents, copies = [], []
            for i in tqdm.tqdm(range(n_before), desc="Variable modifications", miniters=100000):
                for copy in _variable_copies(self.mod_seq[i], edits.variable, edits.max_variable, counts):
                    parents.append(i)
                    copies.append(copy)
            if parents:
                store = self.take_entries(np.concatenate([np.arange(n_before), parents]))
                for c, (seq, delta) in enumerate(copies):
                    store.mod_seq[n_before + c] = seq
                    store._shift_masses(n_before + c, delta)

        # The library's own entries come first, so they are the ones kept
        keep = (pl.DataFrame({"mod_seq": pl.Series(store.mod_seq, dtype=pl.String),
                              "prec_z": store.prec_z})
                .select(pl.struct(pl.all()).is_first_distinct()).to_series().to_numpy())
        n_duplicates = int((~keep).sum())
        for level, message in _edit_summary(edits, counts, n_before, n_duplicates):
            logger.log(level, message)
        if n_duplicates:
            return store.subset_entries(keep)
        store.build_key_index()
        return store

    def _shift_masses(self, i, delta):
        """Shift entry *i*'s precursor and fragment m/z by *delta*, the mass
        change at each residue (the N-terminus counts as the first residue),
        and re-sort its spectrum.  A b ion (or a/c) of index k holds the first
        k residues, a y ion (or x/z) the last k."""
        from src.utils.frag_encoding import get_ion_type, get_index, get_charge

        if not delta.any():
            return
        self.prec_mz[i] += delta.sum() / self.prec_z[i]
        foff, flen = int(self.frag_offsets[i]), int(self.frag_lengths[i])
        if flen == 0:
            return
        codes = self.frag_keys_data[foff:foff + flen]
        ion_types = get_ion_type(codes)
        k = get_index(codes).astype(np.int64) - 1
        n_term_ion = (ion_types == 0) | (ion_types == 2) | (ion_types == 3)
        shift = np.where(n_term_ion, np.cumsum(delta)[k], np.cumsum(delta[::-1])[k])
        new_mz = (self.frag_mz[foff:foff + flen].astype(np.float64)
                  + shift / get_charge(codes)).astype(np.float32)
        self.frag_mz[foff:foff + flen] = new_mz
        self.spectrum_perm[foff:foff + flen] = np.argsort(new_mz, kind="stable")


_MOD_NAME = re.compile(r"\(([^()]*)\)")


class _EditCounts:
    """What _edit_sequence and _variable_copies did, per modification, by
    position in its list (one modification may be both stripped and added)."""

    def __init__(self, edits):
        self.stripped = [0] * len(edits.strip)
        self.added = [0] * len(edits.add)
        self.already = [0] * len(edits.add)   # sites that had it
        # Sites skipped because another modification is there (no ,stack): how
        # many, on how many precursors, and which (modification, site) blocked them
        self.skipped = {kind: [0] * len(specs) for kind, specs in (("add", edits.add), ("variable", edits.variable))}
        self.skipped_precursors = {kind: [0] * len(v) for kind, v in self.skipped.items()}
        self.blockers = {kind: [Counter() for _ in v] for kind, v in self.skipped.items()}
        self.copies_with = [0] * len(edits.variable)
        self.n_changed = 0      # precursors the strips and fixed adds changed
        self.n_copies = 0
        self.n_parents = 0      # precursors with at least one variable copy

    def skip(self, kind, index, token, site):
        self.skipped[kind][index] += 1
        self.blockers[kind][index].update((name, site) for name in _MOD_NAME.findall(token))


def _edit_sequence(seq, edits, counts):
    """*seq* after the strips and fixed adds of *edits*, as (new sequence,
    mass change at each residue); None when nothing changes.  *counts*
    (_EditCounts) records what was done.

    A modification is stripped from each of its sites that carries it, and
    added to each that does not.  A site that carries another modification is
    skipped unless the spec stacks: e.g. a protein N-terminal acetyl blocks an
    N-terminal label.  The N-terminus counts as the first residue's mass.
    """
    from src.utils.parse_peptides import parse_peptide, split_nterm

    nterm, body = split_nterm(seq)
    tokens = parse_peptide(body)
    if not tokens:
        return None
    delta = np.zeros(len(tokens))
    changed = False

    for s, spec in enumerate(edits.strip):
        mod = spec.annotation
        if spec.nterm and mod in nterm:
            nterm = nterm.replace(mod, "", 1)
            delta[0] -= spec.mass
            counts.stripped[s] += 1
            changed = True
        for j, token in enumerate(tokens):
            if token[0] in spec.residues and mod in token:
                tokens[j] = token.replace(mod, "", 1)
                delta[j] -= spec.mass
                counts.stripped[s] += 1
                changed = True

    for a, spec in enumerate(edits.add):
        mod = spec.annotation
        skipped_here = False
        if spec.nterm:
            if mod in nterm:
                counts.already[a] += 1
            elif nterm and not spec.stack:
                counts.skip("add", a, nterm, "n")
                skipped_here = True
            else:
                nterm += mod
                delta[0] += spec.mass
                counts.added[a] += 1
                changed = True
        for j, token in enumerate(tokens):
            if token[0] in spec.residues:
                if mod in token:
                    counts.already[a] += 1
                elif len(token) > 1 and not spec.stack:
                    counts.skip("add", a, token, token[0])
                    skipped_here = True
                else:
                    tokens[j] = token + mod
                    delta[j] += spec.mass
                    counts.added[a] += 1
                    changed = True
        counts.skipped_precursors["add"][a] += skipped_here

    if not changed:
        return None
    counts.n_changed += 1
    return nterm + "".join(tokens), delta


def _variable_copies(seq, specs, max_mods, counts):
    """*seq*'s copies for the variable modifications *specs*, as [(sequence,
    mass change at each residue)]: one for every combination of 1 to
    *max_mods* of its sites, every position, one variable modification per
    site.  A site that already carries the modification is not a site for it;
    one that carries another is skipped unless the spec stacks."""
    from itertools import combinations, product
    from src.utils.parse_peptides import parse_peptide, split_nterm

    nterm, body = split_nterm(seq)
    tokens = parse_peptide(body)
    if not tokens:
        return []
    # site -> the specs that can go there; site -1 is the N-terminus
    options = {}
    for v, spec in enumerate(specs):
        mod = spec.annotation
        skipped_here = False
        if spec.nterm and mod not in nterm:
            if nterm and not spec.stack:
                counts.skip("variable", v, nterm, "n")
                skipped_here = True
            else:
                options.setdefault(-1, []).append(v)
        for j, token in enumerate(tokens):
            if token[0] in spec.residues and mod not in token:
                if len(token) > 1 and not spec.stack:
                    counts.skip("variable", v, token, token[0])
                    skipped_here = True
                else:
                    options.setdefault(j, []).append(v)
        counts.skipped_precursors["variable"][v] += skipped_here

    copies = []
    sites = sorted(options)
    for n_mods in range(1, min(max_mods, len(sites)) + 1):
        for chosen in combinations(sites, n_mods):
            for picks in product(*(options[site] for site in chosen)):
                new_nterm, new_tokens = nterm, list(tokens)
                delta = np.zeros(len(tokens))
                for site, v in zip(chosen, picks):
                    if site == -1:
                        new_nterm += specs[v].annotation
                        delta[0] += specs[v].mass
                    else:
                        new_tokens[site] += specs[v].annotation
                        delta[site] += specs[v].mass
                for v in set(picks):
                    counts.copies_with[v] += 1
                copies.append((new_nterm + "".join(new_tokens), delta))
    counts.n_copies += len(copies)
    counts.n_parents += bool(copies)
    return copies


def _edit_summary(edits, counts, n_before, n_duplicates):
    """What the edits did, as [(logging level, message)], for the log and the
    --inspect_library report.  *n_before*: precursors before the edits."""
    import logging

    lines = []
    for spec, n in zip(edits.strip, counts.stripped):
        lines.append((logging.INFO, f"Stripped {spec.name} from {n:,} sites"))
    for a, spec in enumerate(edits.add):
        note = f" ({counts.already[a]:,} sites already had it)" if counts.already[a] else ""
        lines.append((logging.INFO, f"Added {spec.name} to {counts.added[a]:,} sites{note}"))
        if counts.skipped["add"][a]:
            lines.append((logging.WARNING, _skipped_sites_message(
                "--add_fixed_mod", spec, counts.skipped["add"][a],
                counts.skipped_precursors["add"][a], counts.blockers["add"][a])))
    if edits.strip or edits.add:
        lines.append((logging.INFO, f"Modifications edited on {counts.n_changed:,} of {n_before:,} "
                                    f"library precursors"))
    if edits.variable:
        for v, spec in enumerate(edits.variable):
            if counts.skipped["variable"][v]:
                lines.append((logging.WARNING, _skipped_sites_message(
                    "--add_variable_mod", spec, counts.skipped["variable"][v],
                    counts.skipped_precursors["variable"][v], counts.blockers["variable"][v])))
        if not counts.n_copies:
            lines.append((logging.INFO, "Variable modifications: no precursor has a site for them"))
        else:
            n_after = n_before + counts.n_copies
            growth = n_after / n_before
            lines.append((logging.INFO, f"Variable modifications: {counts.n_copies:,} copies of "
                                        f"{counts.n_parents:,} precursors; the library grows from "
                                        f"{n_before:,} to {n_after:,} precursors ({growth:.2f}x)"))
            for spec, n_copies in zip(edits.variable, counts.copies_with):
                lines.append((logging.INFO, f"  {spec.name} is on {n_copies:,} of the copies"))
            if growth > 3:
                lines.append((logging.WARNING, f"Variable modifications grew the library {growth:.1f}x, "
                                               f"to {n_after:,} precursors; fewer sites or a lower "
                                               f"--max_variable_mods would make it smaller"))
    if n_duplicates:
        lines.append((logging.INFO, f"{n_duplicates:,} library precursors became identical to another "
                                    f"one after the modification edits and were removed"))
    return lines


def _skipped_sites_message(flag, spec, n_sites, n_precursors, blockers):
    """The warning for the sites *flag* (--add_fixed_mod or --add_variable_mod)
    *spec* skipped because another modification was there; *blockers* counts
    (modification, site) pairs."""
    from src.models.spec_lib.spec_lib import known_mod_mass
    by_mod = {}
    for (name, site), n in blockers.most_common():
        by_mod.setdefault(name, []).append(site)
    shown = ", ".join(f"{name} ({''.join(sites)})" for name, sites in by_mod.items())
    strips = " ".join(
        f"--strip_mod {name},{''.join(sites)}" if known_mod_mass(name) is not None
        else f"--strip_mod {name},MASS,{''.join(sites)}"
        for name, sites in by_mod.items())
    return (f"{flag} {spec.name}: skipped {n_sites:,} sites on {n_precursors:,} precursors "
            f"that already carry another modification there: {shown}. If that is fine, nothing "
            f"needs to change. To add {spec.name} there instead, strip those first ({strips}), "
            f"or add it alongside them ({flag} {spec.name},{spec.mass},{spec.sites},stack)")


class _EntryView:
    """Lightweight proxy that makes ``store[key]`` behave like a dict.

    Uses ``__slots__`` so it has no ``__dict__`` and is not GC-tracked.
    """

    __slots__ = ('_store', '_idx')

    def __init__(self, store, idx):
        object.__setattr__(self, '_store', store)
        object.__setattr__(self, '_idx', idx)

    # ---- dict-like read ----

    def __getitem__(self, field):
        store = self._store
        idx = self._idx

        if field == 'spectrum':
            return store.get_spectrum(idx)
        if field == 'ordered_frags':
            return store.get_ordered_frags(idx)
        if field == 'ordered_frag_codes':
            return store.get_ordered_frag_codes(idx)
        if field == 'frag_intensities':
            return store.get_frag_intensities(idx)
        if field == 'frags':
            return store.get_frags(idx)
        if field == 'top_n':
            return store.get_top_n(idx)
        if field == 'parent_idx':
            return int(store.parent_idx[idx])
        if field == 'spec_frags':
            return None

        # Scalar string fields
        if field == 'mod_seq':
            return store.mod_seq[idx]
        if field == 'seq':
            return store.seq[idx]
        if field == 'protein_group':
            return store.protein_group[idx]
        if field == 'protein_name':
            return store.protein_name[idx]
        if field == 'genes':
            return store.genes[idx]
        if field == 'UniprotID':
            return store.uniprot_id[idx]

        # Scalar float fields
        if field == 'prec_mz':
            return float(store.prec_mz[idx])
        if field == 'prec_z':
            return float(store.prec_z[idx])
        if field == 'iRT':
            val = store.iRT[idx]
            return None if np.isnan(val) else float(val)
        if field == 'IonMob':
            val = store.ion_mob[idx]
            return None if np.isnan(val) else float(val)

        raise KeyError(field)

    # ---- dict-like write ----

    def __setitem__(self, field, value):
        store = self._store
        idx = self._idx

        if field == 'spectrum':
            store.set_spectrum(idx, value)
            return
        if field == 'ordered_frags':
            off = store.spectrum_offsets[idx]
            length = store.spectrum_lengths[idx]
            value = _ensure_frag_codes(value)
            if len(value) == length:
                store.frag_names_data[off:off + length] = value
            else:
                store.set_spectrum(idx, store.get_spectrum(idx), value)
            return
        if field == 'frags':
            store.set_frags(idx, value)
            return
        if field == 'top_n':
            store.set_top_n(idx, value)
            return
        if field == 'parent_idx':
            store.parent_idx[idx] = value
            return

        # Scalar string fields
        if field == 'mod_seq':
            store.mod_seq[idx] = value
            return
        if field == 'seq':
            store.seq[idx] = value
            return
        if field == 'protein_group':
            store.protein_group[idx] = value
            return
        if field == 'protein_name':
            store.protein_name[idx] = value
            return
        if field == 'genes':
            store.genes[idx] = value
            return
        if field == 'UniprotID':
            store.uniprot_id[idx] = value
            return

        # Scalar float fields
        if field == 'prec_mz':
            store.prec_mz[idx] = float(value)
            return
        if field == 'prec_z':
            # uint8 column: validate rather than let numpy truncate silently
            store.prec_z[idx] = _charges_to_uint8([value])[0]
            return
        if field == 'iRT':
            store.iRT[idx] = np.nan if value is None else float(value)
            return
        if field == 'IonMob':
            store.ion_mob[idx] = np.nan if value is None else float(value)
            return

        raise KeyError(f"Unknown field: {field}")

    # ---- dict-like membership / iteration ----

    def __contains__(self, field):
        if field in _ALL_KNOWN_FIELDS:
            if field == 'IonMob':
                return not np.isnan(self._store.ion_mob[self._idx])
            if field == 'UniprotID':
                val = self._store.uniprot_id[self._idx]
                return val is not None and val != ''
            if field == 'spec_frags':
                return False
            if field == 'top_n':
                return self._store.top_n_lengths[self._idx] > 0
            if field == 'parent_idx':
                return self._store.parent_idx[self._idx] >= 0
            return True
        return False

    def keys(self):
        """Return field names present for this entry."""
        result = ['mod_seq', 'seq', 'prec_mz', 'prec_z', 'iRT',
                  'frags', 'spectrum', 'ordered_frags']
        if not np.isnan(self._store.ion_mob[self._idx]):
            result.append('IonMob')
        pg = self._store.protein_group[self._idx]
        if pg is not None and pg != '':
            result.append('protein_group')
        pn = self._store.protein_name[self._idx]
        if pn is not None and pn != '':
            result.append('protein_name')
        g = self._store.genes[self._idx]
        if g is not None and g != '':
            result.append('genes')
        uid = self._store.uniprot_id[self._idx]
        if uid is not None and uid != '':
            result.append('UniprotID')
        if self._store.top_n_lengths[self._idx] > 0:
            result.append('top_n')
        if self._store.parent_idx[self._idx] >= 0:
            result.append('parent_idx')
        return result

    def get(self, field, default=None):
        try:
            return self[field]
        except KeyError:
            return default

    def setdefault(self, field, default=None):
        if field in self:
            return self[field]
        self[field] = default
        return default

    def __iter__(self):
        return iter(self.keys())

    def __repr__(self):
        return f"_EntryView(idx={self._idx}, mod_seq={self._store.mod_seq[self._idx]})"

    def __deepcopy__(self, memo):
        """Return a plain dict deep copy — prevents deepcopy from cloning the whole store."""
        import copy
        return copy.deepcopy(dict(self), memo)
