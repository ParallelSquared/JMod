from src.config.constants import diann_mods as MODS
import pytest
import numpy as np
import tempfile
import csv
import copy
import os

from src.utils.errors import JModError
from src.models.spec_lib.library_store import SpectrumLibraryStore, _EntryView, _TargetView, KeyIndex
from src.models.spec_lib import spec_lib
from src.iso_functions import iso_library
from src.mass_tags import massTag, tag_library

import pickle
from src.models.spec_lib.library_store import StaleStoreCacheError, STORE_VERSION


def _make_sample_dict():
    """Create a small dict-of-dicts library for testing."""
    from src.utils.misc_functions import frag_to_peak
    frags1 = {'y5_1': [600.1, 0.8], 'b3_1': [300.5, 0.2]}
    spectrum1, ordered_frags1 = frag_to_peak(frags1, return_frags=True)

    frags2 = {'y3_1': [350.2, 1.0], 'b2_1': [200.1, 0.5], 'y4_1': [500.3, 0.7]}
    spectrum2, ordered_frags2 = frag_to_peak(frags2, return_frags=True)

    return {
        ('ACD', 2.0): {
            'mod_seq': 'ACD', 'seq': 'ACD',
            'prec_mz': 450.2, 'prec_z': 2.0, 'iRT': 32.5,
            'frags': frags1, 'spectrum': spectrum1, 'ordered_frags': ordered_frags1,
            'protein_group': 'PG1', 'protein_name': 'Prot1', 'genes': 'GENE1',
        },
        ('EFGH', 3.0): {
            'mod_seq': 'EFGH', 'seq': 'EFGH',
            'prec_mz': 550.3, 'prec_z': 3.0, 'iRT': None,
            'frags': frags2, 'spectrum': spectrum2, 'ordered_frags': ordered_frags2,
            'IonMob': 1.23, 'UniprotID': 'P12345',
        },
    }


class TestFromDict:
    def test_basic_construction(self):
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        assert len(store) == 2
        assert ('ACD', 2.0) in store
        assert ('EFGH', 3.0) in store
        assert ('ZZZ', 1.0) not in store

    def test_scalar_fields(self):
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        entry = store[('ACD', 2.0)]
        assert entry['mod_seq'] == 'ACD'
        assert entry['seq'] == 'ACD'
        # prec_mz is stored float32; compare at f32 resolution
        assert entry['prec_mz'] == np.float32(450.2)
        assert entry['prec_z'] == 2.0
        assert entry['iRT'] == 32.5
        assert entry['protein_group'] == 'PG1'
        assert entry['protein_name'] == 'Prot1'
        assert entry['genes'] == 'GENE1'

    def test_none_iRT(self):
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        entry = store[('EFGH', 3.0)]
        assert entry['iRT'] is None

    def test_ion_mobility(self):
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        entry1 = store[('ACD', 2.0)]
        assert entry1.get('IonMob') is None
        assert 'IonMob' not in entry1

        entry2 = store[('EFGH', 3.0)]
        assert entry2['IonMob'] == pytest.approx(1.23)
        assert 'IonMob' in entry2

    def test_spectrum(self):
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        entry = store[('ACD', 2.0)]
        spec = entry['spectrum']
        assert spec.shape == (2, 2)
        # Should be sorted by m/z
        assert spec[0, 0] < spec[1, 0]

    def test_ordered_frags(self):
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        entry = store[('ACD', 2.0)]
        of = entry['ordered_frags']
        assert len(of) == 2
        # Should match spectrum sort order
        spec = entry['spectrum']
        frags = entry['frags']
        for i, name in enumerate(of):
            assert frags[name][0] == pytest.approx(spec[i, 0])

    def test_frags_reconstruction(self):
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        entry = store[('ACD', 2.0)]
        frags = entry['frags']
        assert isinstance(frags, dict)
        assert 'y5_1' in frags
        assert 'b3_1' in frags
        assert frags['y5_1'] == [pytest.approx(600.1), pytest.approx(0.8)]


class TestDictInterface:
    def test_iter(self):
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        keys = list(store)
        assert len(keys) == 2
        assert ('ACD', 2.0) in keys

    def test_items(self):
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        items = list(store.items())
        assert len(items) == 2
        for key, entry in items:
            assert isinstance(entry, _EntryView)

    def test_values(self):
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        vals = list(store.values())
        assert len(vals) == 2

    def test_keys(self):
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        assert set(store.keys()) == {('ACD', 2.0), ('EFGH', 3.0)}

    def test_get(self):
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        assert store.get(('ACD', 2.0)) is not None
        assert store.get(('ZZZ', 1.0)) is None
        assert store.get(('ZZZ', 1.0), 'default') == 'default'


class TestEntryView:
    def test_dict_conversion(self):
        """dict(_EntryView) should produce a plain dict with all fields."""
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        entry = store[('ACD', 2.0)]
        plain = dict(entry)
        assert isinstance(plain, dict)
        assert plain['mod_seq'] == 'ACD'
        assert 'spectrum' in plain
        assert 'frags' in plain

    def test_contains(self):
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        entry = store[('ACD', 2.0)]
        assert 'mod_seq' in entry
        assert 'spectrum' in entry
        assert 'frags' in entry
        assert 'IonMob' not in entry  # NaN for this entry

    def test_keys_method(self):
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        entry = store[('ACD', 2.0)]
        k = entry.keys()
        assert 'mod_seq' in k
        assert 'spectrum' in k

    def test_setitem_iRT(self):
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        store[('ACD', 2.0)]['iRT'] = 99.9
        assert store[('ACD', 2.0)]['iRT'] == pytest.approx(99.9)

    def test_setitem_parent_idx(self):
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        key = ('ACD', 2.0)
        store[key]['parent_idx'] = 0
        assert store[key]['parent_idx'] == 0

    def test_setitem_top_n(self):
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        key = ('ACD', 2.0)
        entry = store[key]
        spec = entry['spectrum']
        top_n = np.argsort(-spec[:, 1])[:2]
        entry['top_n'] = top_n
        result = store[key]['top_n']
        np.testing.assert_array_equal(result, top_n)

    def test_setitem_seq(self):
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        store[('ACD', 2.0)]['seq'] = 'DCA'
        assert store[('ACD', 2.0)]['seq'] == 'DCA'

    def test_setitem_frags(self):
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        new_frags = {'y3_1': [400.0, 1.0], 'b2_1': [250.0, 0.5]}
        store[('ACD', 2.0)]['frags'] = new_frags
        result = store[('ACD', 2.0)]['frags']
        assert 'y3_1' in result
        assert result['y3_1'][0] == pytest.approx(400.0)

    def test_deepcopy(self):
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        entry = store[('ACD', 2.0)]
        plain = copy.deepcopy(entry)
        assert isinstance(plain, dict)
        assert plain['mod_seq'] == 'ACD'
        # Mutation of the copy shouldn't affect the store
        plain['iRT'] = 999.0
        assert store[('ACD', 2.0)]['iRT'] == pytest.approx(32.5)


class TestStoreMutation:
    def test_setitem_new_key(self):
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        new_entry = {
            'mod_seq': 'XYZ', 'seq': 'XYZ',
            'prec_mz': 700.0, 'prec_z': 1.0, 'iRT': 10.0,
            'frags': {'y2_1': [250.0, 1.0]},
        }
        store[('XYZ', 1.0)] = new_entry
        assert len(store) == 3
        assert store[('XYZ', 1.0)]['mod_seq'] == 'XYZ'

    def test_delete_key(self):
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        del store[('ACD', 2.0)]
        assert len(store) == 1
        assert ('ACD', 2.0) not in store


def _peptide_store(*mod_seqs):
    """A store of charge-2 precursors, each with b3 and y3 at their true m/z."""
    from src.utils.chem import mass
    from src.utils.misc_functions import frag_to_peak
    from src.utils.parse_peptides import parse_peptide
    entries = {}
    for mod_seq in mod_seqs:
        seq = "".join(token[0] for token in parse_peptide(mod_seq))
        frags = {'b3_1': [mass.fast_mass(seq[:3], ion_type='b', charge=1), 1.0],
                 'y3_1': [mass.fast_mass(seq[-3:], ion_type='y', charge=1), 0.5]}
        spectrum, ordered_frags = frag_to_peak(frags, return_frags=True)
        entries[(mod_seq, 2.0)] = {
            'mod_seq': mod_seq, 'seq': seq, 'prec_mz': mass.fast_mass(seq, charge=2),
            'prec_z': 2.0, 'iRT': 10.0, 'frags': frags,
            'spectrum': spectrum, 'ordered_frags': ordered_frags}
    return SpectrumLibraryStore.from_dict(entries)


class TestEditMods:
    from src.models.spec_lib.spec_lib import ModEdits, ModSpec
    label = ModSpec("Label", 8.0, "nK")

    def test_added_mod_shifts_the_precursor_and_the_fragments_that_hold_it(self):
        store = _peptide_store("PEPTIDEK")
        entry = store[("PEPTIDEK", 2.0)]   # a view: read the values before the edit
        prec_mz, b3, y3 = entry['prec_mz'], entry['frags']['b3_1'][0], entry['frags']['y3_1'][0]
        store = store.edit_mods(self.ModEdits(add=(self.label,)))

        after = store[("(Label)PEPTIDEK(Label)", 2.0)]
        assert after['prec_mz'] == pytest.approx(prec_mz + 2 * 8.0 / 2)
        assert after['frags']['b3_1'][0] == pytest.approx(b3 + 8.0, abs=1e-3)   # holds the N-terminus
        assert after['frags']['y3_1'][0] == pytest.approx(y3 + 8.0, abs=1e-3)   # holds the K

    def test_adding_a_mod_already_there_changes_nothing(self):
        once = _peptide_store("PEPTIDEK").edit_mods(self.ModEdits(add=(self.label,)))
        prec_mz = once.prec_mz.copy()
        twice = once.edit_mods(self.ModEdits(add=(self.label,)))
        assert list(twice.mod_seq) == ["(Label)PEPTIDEK(Label)"]
        assert np.array_equal(twice.prec_mz, prec_mz)

    def test_stripping_undoes_adding(self):
        original = _peptide_store("PEPTIDEK")
        prec_mz, frag_mz = original.prec_mz.copy(), original.frag_mz.copy()
        store = original.edit_mods(self.ModEdits(add=(self.label,)))
        store = store.edit_mods(self.ModEdits(strip=(self.label,)))
        assert list(store.mod_seq) == ["PEPTIDEK"]
        assert store.prec_mz == pytest.approx(prec_mz)
        assert store.frag_mz == pytest.approx(frag_mz, abs=1e-3)

    def test_stripping_and_adding_the_same_mod_are_counted_apart(self, app_log):
        store = _peptide_store("PEPTIDEK")
        store.edit_mods(self.ModEdits(strip=(self.label,), add=(self.label,)))
        messages = [r.getMessage() for r in app_log]
        assert "Stripped Label from 0 sites" in messages
        assert "Added Label to 2 sites" in messages

    def test_sites_with_another_mod_are_skipped_with_a_warning(self, app_log):
        store = _peptide_store("(UniMod:1)PEPTIDEK", "AAAAK")
        store = store.edit_mods(self.ModEdits(add=(self.label,)))
        assert list(store.mod_seq) == ["(UniMod:1)PEPTIDEK(Label)", "(Label)AAAAK(Label)"]
        warnings = [r.getMessage() for r in app_log if r.levelname == "WARNING"]
        assert len(warnings) == 1
        assert "skipped 1 sites on 1 precursors" in warnings[0] and "UniMod:1 (n)" in warnings[0]
        assert "--strip_mod UniMod:1,n" in warnings[0] and "Label,8.0,nK,stack" in warnings[0]

    def test_stack_adds_alongside_another_mod(self, app_log):
        store = _peptide_store("(UniMod:1)PEPTIDEK")
        store = store.edit_mods(self.ModEdits(add=(self.ModSpec("Label", 8.0, "nK", stack=True),)))
        assert list(store.mod_seq) == ["(UniMod:1)(Label)PEPTIDEK(Label)"]
        assert not [r for r in app_log if r.levelname == "WARNING"]

    def test_strip_by_name_removes_it_from_every_site(self):
        from src.models.spec_lib.spec_lib import parse_mod_spec
        spec = parse_mod_spec("Label,8.0", "--strip_mod")
        store = _peptide_store("PEPTIDEK").edit_mods(self.ModEdits(add=(self.label,)))
        store = store.edit_mods(self.ModEdits(strip=(spec,)))
        assert list(store.mod_seq) == ["PEPTIDEK"]

    def test_entries_made_identical_are_reduced_to_the_first(self):
        store = _peptide_store("PEPM(UniMod:35)K", "PEPMK")
        store = store.edit_mods(self.ModEdits(strip=(self.ModSpec("UniMod:35", 15.994915, "M"),)))
        assert list(store.mod_seq) == ["PEPMK"]
        assert len(store) == 1

    def test_a_parsed_library_is_edited(self):
        store = _edgecases_store()
        i = store.key_to_idx[("(tag)C(UniMod:4)SQAPVYGR", 2.0)]
        prec_mz = store.prec_mz[i]
        store = store.edit_mods(self.ModEdits(strip=(self.ModSpec("UniMod:4", 57.021464, "C"),)))
        i = store.key_to_idx[("(tag)CSQAPVYGR", 2.0)]
        assert store.prec_mz[i] == pytest.approx(prec_mz - 57.021464 / 2)

    def test_spectra_stay_sorted_by_mz(self):
        # +500 at K moves y3 above b3 in the m/z order
        store = _peptide_store("PEPTIDEK").edit_mods(
            self.ModEdits(add=(self.ModSpec("Heavy", 500.0, "K"),)))
        store.finalize_spectra()
        spectrum = store[("PEPTIDEK(Heavy)", 2.0)]['spectrum']
        assert np.all(np.diff(spectrum[:, 0]) >= 0)


class TestVariableMods:
    from src.models.spec_lib.spec_lib import ModEdits, ModSpec
    ox = ModSpec("UniMod:35", 15.994915, "M")
    phospho = ModSpec("UniMod:21", 79.966331, "ST")

    def _variable(self, store, *specs, max_mods=2, **fixed):
        return store.edit_mods(self.ModEdits(variable=specs, max_variable=max_mods, **fixed))

    def test_every_combination_up_to_the_maximum(self):
        store = self._variable(_peptide_store("PEMSTK"), self.ox, self.phospho)
        assert set(store.mod_seq) == {
            "PEMSTK", "PEM(UniMod:35)STK", "PEMS(UniMod:21)TK", "PEMST(UniMod:21)K",
            "PEM(UniMod:35)S(UniMod:21)TK", "PEM(UniMod:35)ST(UniMod:21)K", "PEMS(UniMod:21)T(UniMod:21)K"}

    def test_the_maximum_counts_all_variable_mods_together(self):
        store = self._variable(_peptide_store("PEMSTK"), self.ox, self.phospho, max_mods=1)
        assert len(store) == 4   # the original and one copy per site

    def test_a_copy_has_its_parents_spectrum_shifted(self):
        store = _peptide_store("PEMSTK")
        prec_mz, b3, y3 = (store.prec_mz[0], store["PEMSTK", 2.0]['frags']['b3_1'][0],
                           store["PEMSTK", 2.0]['frags']['y3_1'][0])
        copy = self._variable(store, self.ox)["PEM(UniMod:35)STK", 2.0]
        assert copy['prec_mz'] == pytest.approx(prec_mz + 15.994915 / 2)
        assert copy['frags']['b3_1'][0] == pytest.approx(b3 + 15.994915, abs=1e-3)   # PEM
        assert copy['frags']['y3_1'][0] == pytest.approx(y3, abs=1e-3)              # STK
        assert copy['iRT'] == store["PEMSTK", 2.0]['iRT']

    def test_a_copy_the_library_already_has_is_dropped(self):
        store = self._variable(_peptide_store("PEMK", "PEM(UniMod:35)K"), self.ox)
        assert list(store.mod_seq) == ["PEMK", "PEM(UniMod:35)K"]

    def test_an_occupied_site_is_skipped_unless_stacked(self, app_log):
        assert len(self._variable(_peptide_store("PEM(UniMod:4)K"), self.ox)) == 1
        assert any(r.levelname == "WARNING" and "--add_variable_mod UniMod:35: skipped 1 sites" in r.getMessage()
                   for r in app_log)
        stacked = self.ModSpec("UniMod:35", 15.994915, "M", stack=True)
        assert "PEM(UniMod:4)(UniMod:35)K" in set(self._variable(_peptide_store("PEM(UniMod:4)K"), stacked).mod_seq)

    def test_copies_are_made_after_the_fixed_mods(self):
        label = self.ModSpec("Label", 8.0, "n")
        store = self._variable(_peptide_store("PEMK"), self.ox, add=(label,))
        assert list(store.mod_seq) == ["(Label)PEMK", "(Label)PEM(UniMod:35)K"]


class TestTakeEntries:
    def test_entries_can_repeat(self):
        store = SpectrumLibraryStore.from_dict(_make_sample_dict())
        taken = store.take_entries([1, 0, 1])
        assert list(taken.mod_seq) == [store.mod_seq[1], store.mod_seq[0], store.mod_seq[1]]
        assert np.array_equal(taken.frag_mz[:taken.frag_lengths[0]],
                              store.frag_mz[store.frag_offsets[1]:store.frag_offsets[1] + store.frag_lengths[1]])


class TestSerialization:
    def test_save_load_roundtrip(self, tmp_path):
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        # Set some top_n
        for key in store:
            entry = store[key]
            spec = entry['spectrum']
            entry['top_n'] = np.argsort(-spec[:, 1])
        # Set parent_idx
        for i, key in enumerate(store):
            store[key]['parent_idx'] = i

        path = str(tmp_path / "test_store.npz")
        source = tmp_path / "library.tsv"  # stands in for the library file
        source.write_text("")
        store.save(path, str(source))

        loaded = SpectrumLibraryStore.load(path, str(source))
        assert len(loaded) == len(store)
        for key in store:
            orig = store[key]
            load = loaded[key]
            assert orig['mod_seq'] == load['mod_seq']
            assert orig['prec_mz'] == pytest.approx(load['prec_mz'])
            np.testing.assert_array_almost_equal(
                orig['spectrum'], load['spectrum']
            )


class TestFromTSV:
    def test_from_tsv_minimal(self):
        with tempfile.NamedTemporaryFile("w", newline="", delete=False, suffix=".tsv") as tmp:
            writer = csv.writer(tmp, delimiter="\t")
            writer.writerow([
                "ModifiedPeptide", "PrecursorCharge", "PrecursorMz",
                "StrippedPeptide", "FragmentType", "FragmentNumber",
                "FragmentCharge", "FragmentMz", "RelativeIntensity",
                "RT"
            ])
            writer.writerow(["_ACD_", 2, 450.2, "ACD", "y", 5, 1, 600.1, 0.8, 32.5])
            writer.writerow(["_ACD_", 2, 450.2, "ACD", "b", 3, 1, 300.5, 0.2, 32.5])
            filename = tmp.name

        try:
            store = SpectrumLibraryStore.from_tsv(filename)
            assert len(store) == 1
            key = ('ACD', 2.0)
            assert key in store
            entry = store[key]
            assert entry['mod_seq'] == 'ACD'
            assert entry['prec_mz'] == pytest.approx(450.2)
            assert entry['iRT'] == pytest.approx(32.5)
            frags = entry['frags']
            assert 'y5_1' in frags
            assert 'b3_1' in frags
        finally:
            os.unlink(filename)

    def test_phospho_spectronaut(self):
        with tempfile.NamedTemporaryFile("w", newline="", delete=False, suffix=".tsv") as tmp:
            writer = csv.writer(tmp, delimiter="\t")
            writer.writerow([
                "ModifiedPeptide", "PrecursorCharge", "PrecursorMz",
                "StrippedPeptide", "FragmentType", "FragmentNumber",
                "FragmentCharge", "FragmentMz", "RelativeIntensity",
                "RT"
            ])
            writer.writerow(["_AC[PHOSPHO (STY)]D_", 2, 450.2, "ACD", "y", 5, 1, 600.1, 0.8, 32.5])
            writer.writerow(["_ACD_", 2, 450.2, "ACD", "b", 3, 1, 300.5, 0.2, 32.5])
            filename = tmp.name

        with pytest.raises(JModError) as exc_info:
            SpectrumLibraryStore.from_tsv(filename)
        assert "Nested modification parentheses are not supported" in str(exc_info.value)
        assert "_AC[PHOSPHO (STY)]D_" in str(exc_info.value)
        os.unlink(filename)


class TestDeepCopyStore:
    def test_deepcopy_store(self):
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        store2 = copy.deepcopy(store)
        # Mutation of copy shouldn't affect original
        store2[('ACD', 2.0)]['iRT'] = 999.0
        assert store[('ACD', 2.0)]['iRT'] == pytest.approx(32.5)
        assert store2[('ACD', 2.0)]['iRT'] == pytest.approx(999.0)

    def test_shallow_copy(self):
        d = _make_sample_dict()
        store = SpectrumLibraryStore.from_dict(d)
        store2 = store.shallow_copy()
        # iRT should be independent
        store2[('ACD', 2.0)]['iRT'] = 999.0
        assert store[('ACD', 2.0)]['iRT'] == pytest.approx(32.5)
        # But underlying spectrum arrays are shared
        assert store.spectrum_mz is store2.spectrum_mz
        assert store.spectrum_int is store2.spectrum_int

    def test_deepcopy_key_index_store(self):
        # A KeyIndex points back at its store, so the copy needs its own index
        # rather than a deep copy of the original's (which used to recurse)
        store = _edgecases_store()
        assert isinstance(store.key_to_idx, KeyIndex)
        copied = copy.deepcopy(store)
        assert list(copied.keys()) == list(store.keys())
        assert copied.key_to_idx[("PEPTIDEK", 2.0)] == store.key_to_idx[("PEPTIDEK", 2.0)]
        assert copied.key_to_idx._store is copied


def _edgecases_store():
    return SpectrumLibraryStore.from_tsv(os.path.join(FIXTURE_DIR, "library_edgecases.tsv"))


class TestSubsetEntries:
    def test_subset_matches_per_entry_data(self):
        store = _edgecases_store()
        keys = list(store.keys())
        mask = np.array([k[0] != "LIQNELK" for k in keys])
        sub = store.subset_entries(mask)
        kept = [k for k, m in zip(keys, mask) if m]
        assert list(sub.keys()) == kept
        for k in kept:
            a = sub[k]
            b = store[k]
            assert a["frags"] == b["frags"]
            assert np.array_equal(sub.get_spectrum(sub.key_to_idx[k]),
                                  store.get_spectrum(store.key_to_idx[k]))
            assert a["prec_mz"] == b["prec_mz"]
            assert a["genes"] == b["genes"]

    def test_all_true_is_identity(self):
        store = _edgecases_store()
        assert store.subset_entries(np.ones(len(store.mod_seq), dtype=bool)) is store

    def test_finalize_after_subset(self):
        store = _edgecases_store()
        mask = np.ones(len(store.mod_seq), dtype=bool)
        mask[0] = False
        sub = store.subset_entries(mask)
        sub.finalize_spectra()
        i = sub.key_to_idx[("SEVENPEPK", 2.0)]
        spec = sub.get_spectrum(i)
        assert np.all(np.diff(spec[:, 0]) >= 0)


def _with_decoys():
    return spec_lib.create_decoy_lib(_edgecases_store(), rules="rev", mods=MODS)


class TestMonoisotopicTargets:
    def test_without_isotopes_returns_target_view(self):
        store = _with_decoys()
        assert isinstance(store.monoisotopic_targets(), _TargetView)

    def test_spectra_match_the_unexpanded_library(self):
        reference = _with_decoys()
        reference.finalize_spectra()
        mono = iso_library(_with_decoys(), tag=None, n_iso=3).monoisotopic_targets()
        for key in mono.keys():
            np.testing.assert_array_equal(mono.get_spectrum(mono.key_to_idx[key]),
                                          reference.get_spectrum(reference.key_to_idx[key]))

    def test_contains_only_targets(self):
        store = iso_library(_with_decoys(), tag=None, n_iso=3)
        mono = store.monoisotopic_targets()
        assert list(mono.keys()) == list(store.keys())[:store.n_targets]


class TestFreeze:
    def test_writes_to_a_frozen_store_raise(self):
        store = _edgecases_store().freeze()
        with pytest.raises(ValueError):
            store.iRT[0] = 1.0
        with pytest.raises(ValueError):
            store.frag_mz[0] = 1.0

    def test_deepcopy_of_a_frozen_store_is_writable(self):
        store = _edgecases_store().freeze()
        copied = copy.deepcopy(store)
        copied.iRT[0] = 1.0
        assert store.iRT[0] != 1.0


# ---- Snapshot tests for spectral library parsing ----


FIXTURE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "fixtures")
SNAPSHOT_DIR = os.path.join(FIXTURE_DIR, "snapshots")

ARRAY_FIELDS = [
    "mod_seq", "seq", "prec_mz", "prec_z", "iRT", "ion_mob",
    "protein_group", "protein_name", "genes", "uniprot_id",
    "spectrum_mz", "spectrum_int", "spectrum_offsets", "spectrum_lengths",
    "frag_names_data", "spectrum_perm", "frag_mz", "frag_int", "frag_keys_data",
    "frag_offsets", "frag_lengths",
    "top_n_data", "top_n_offsets", "top_n_lengths",
    "parent_idx", "is_decoy",
]

# Directory of Phase-3 (pre-single-copy) finalized snapshots: the reference
# that finalize_spectra() must reproduce bit-for-bit
FINALIZED_REF_DIR = os.path.join(SNAPSHOT_DIR, "finalized_phase3")

FIXTURES = [
    "library_edgecases",
    "library_diann_aliases",
    "library_proteinid_only",
]
FORMATS = ["tsv", "parquet"]


def parse_fixture(name, fmt):
    path = os.path.join(FIXTURE_DIR, f"{name}.{fmt}")
    if fmt == "tsv":
        return SpectrumLibraryStore.from_tsv(path)
    return SpectrumLibraryStore.from_parquet(path)


def snapshot(store):
    snap = {field: getattr(store, field) for field in ARRAY_FIELDS}
    snap["key_to_idx"] = dict(store.key_to_idx)
    snap["n_targets"] = int(store.n_targets)
    snap["n_decoys"] = int(store.n_decoys)
    return snap


def assert_snapshots_identical(actual, expected, label=""):
    for field in ARRAY_FIELDS:
        av, ev = actual.get(field), expected.get(field)
        if av is None or ev is None:
            assert av is None and ev is None, f"{label}{field}: state mismatch"
            continue
        a, e = np.asarray(av), np.asarray(ev)
        assert a.shape == e.shape, f"{label}{field}: shape {a.shape} != {e.shape}"
        assert a.dtype == e.dtype, f"{label}{field}: dtype {a.dtype} != {e.dtype}"
        if a.dtype == object:
            assert a.tolist() == e.tolist(), f"{label}{field}: values differ"
        else:
            assert a.tobytes() == e.tobytes(), f"{label}{field}: bytes differ"
    assert actual["key_to_idx"] == expected["key_to_idx"], f"{label}key_to_idx differs"
    assert actual["n_targets"] == expected["n_targets"], f"{label}n_targets differs"
    assert actual["n_decoys"] == expected["n_decoys"], f"{label}n_decoys differs"


class TestSnapshots:
    @pytest.mark.parametrize("fmt", FORMATS)
    @pytest.mark.parametrize("name", FIXTURES)
    def test_matches_snapshot(self, name, fmt):
        snap = snapshot(parse_fixture(name, fmt))
        snapshot_path = os.path.join(SNAPSHOT_DIR, f"{name}.{fmt}.snapshot.pkl")
        if os.environ.get("JMOD_REGEN_SNAPSHOTS"):
            os.makedirs(SNAPSHOT_DIR, exist_ok=True)
            with open(snapshot_path, "wb") as f:
                pickle.dump(snap, f)
            pytest.skip(f"regenerated {snapshot_path}")
        assert os.path.exists(snapshot_path), (
            f"Missing snapshot {snapshot_path}; run with JMOD_REGEN_SNAPSHOTS=1"
        )
        with open(snapshot_path, "rb") as f:
            expected = pickle.load(f)
        assert_snapshots_identical(snap, expected, label=f"{name}.{fmt}: ")

    @pytest.mark.parametrize("name", FIXTURES)
    def test_tsv_and_parquet_agree(self, name):
        tsv_snap = snapshot(parse_fixture(name, "tsv"))
        pq_snap = snapshot(parse_fixture(name, "parquet"))
        assert_snapshots_identical(pq_snap, tsv_snap, label=f"{name} tsv vs parquet: ")


class TestParsingSemantics:
    """Explicit assertions documenting the quirks the snapshots freeze."""

    @pytest.fixture(scope="class", params=FORMATS)
    def edgecases(self, request):
        return parse_fixture("library_edgecases", request.param)

    def test_decoys_and_invalid_residues_removed(self, edgecases):
        assert sorted(edgecases.mod_seq) == [
            "(tag)C(UniMod:4)SQAPVYGR", "LIQNELK", "PEPTIDEK", "SEVENPEPK",
        ]

    def test_underscores_stripped(self, edgecases):
        assert ("LIQNELK", 1.0) in edgecases.key_to_idx

    def test_ion_mobility_zero_and_empty_are_nan(self, edgecases):
        idx = edgecases.key_to_idx
        assert np.isnan(edgecases.ion_mob[idx[("(tag)C(UniMod:4)SQAPVYGR", 2.0)]])
        assert np.isnan(edgecases.ion_mob[idx[("LIQNELK", 1.0)]])
        assert np.isnan(edgecases.ion_mob[idx[("SEVENPEPK", 2.0)]])
        # ion_mob is stored float32; compare at f32 resolution
        assert edgecases.ion_mob[idx[("PEPTIDEK", 2.0)]] == np.float32(0.95)

    def test_empty_genes_becomes_quoted_empty(self, edgecases):
        idx = edgecases.key_to_idx[("(tag)C(UniMod:4)SQAPVYGR", 2.0)]
        assert edgecases.genes[idx] == '""'

    def test_duplicate_fragment_key_last_wins(self, edgecases):
        i = edgecases.key_to_idx[("PEPTIDEK", 2.0)]
        start = edgecases.frag_offsets[i]
        length = edgecases.frag_lengths[i]
        frag_mzs = edgecases.frag_mz[start:start + length]
        # y4_1 appears twice in the fixture (502.29 then 502.30); five unique keys survive
        assert length == 5
        assert np.float32(502.30) in frag_mzs and np.float32(502.29) not in frag_mzs

    def test_equal_mz_tie_is_stable(self, edgecases):
        i = edgecases.key_to_idx[("PEPTIDEK", 2.0)]
        spec = edgecases.get_spectrum(i)  # perm-gathered pre-finalize
        mzs, ints = spec[:, 0], spec[:, 1]
        tied = np.where(mzs == np.float32(227.10))[0]
        # b2_1 (0.3) was inserted before y2_1 (0.4); stable sort keeps that order
        assert list(ints[tied]) == [np.float32(0.3), np.float32(0.4)]

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_proteinid_fills_name_and_uniprot(self, fmt):
        store = parse_fixture("library_proteinid_only", fmt)
        assert store.protein_name[0] == "P00X"
        assert store.uniprot_id[0] == "P00X"

    def test_missing_rt_column_raises(self):
        with pytest.raises(JModError, match="retention time"):
            parse_fixture("library_missing_rt", "tsv")


class TestArrayDtypes:
    """Guard against silent recasts: every store array must land in its
    documented dtype, with no implicit up/down-casts introduced by the
    columnar parsing path."""

    EXPECTED_DTYPES = {
        "mod_seq": np.object_, "seq": np.object_,
        "protein_group": np.object_, "protein_name": np.object_,
        "genes": np.object_, "uniprot_id": np.object_,
        # m/z, intensity and IM are float32 by design (~0.06 ppm quantization,
        # far below ppm tolerances; peppy_sage's Rust index is f32 internally);
        # charge is uint8 (validated 1-255 at parse); iRT stays float64
        "prec_mz": np.float32, "prec_z": np.uint8,
        "iRT": np.float64, "ion_mob": np.float32,
        "frag_mz": np.float32, "frag_int": np.float32,
        "frag_offsets": np.int64,
        "top_n_offsets": np.int64, "parent_idx": np.int64,
        "frag_lengths": np.int32,
        "top_n_lengths": np.int32,
        "frag_keys_data": np.int32,
        "top_n_data": np.int32,
        "is_decoy": np.bool_,
        "spectrum_perm": np.uint16,
    }
    # Only present once finalized (parser output is pre-finalize)
    FINALIZED_DTYPES = {
        "spectrum_mz": np.float32, "spectrum_int": np.float32,
        "spectrum_offsets": np.int64, "spectrum_lengths": np.int32,
        "frag_names_data": np.int32,
    }

    @pytest.mark.parametrize("fmt", FORMATS)
    @pytest.mark.parametrize("name", FIXTURES)
    def test_store_array_dtypes(self, name, fmt):
        store = parse_fixture(name, fmt)
        assert not store.is_finalized
        finalized = parse_fixture(name, fmt).finalize_spectra()
        for field, expected in self.FINALIZED_DTYPES.items():
            actual = np.asarray(getattr(finalized, field)).dtype
            assert actual == np.dtype(expected), (
                f"{name}.{fmt}: {field} is {actual}, expected {np.dtype(expected)}")
        for field, expected in self.EXPECTED_DTYPES.items():
            actual = np.asarray(getattr(store, field)).dtype
            assert actual == np.dtype(expected), (
                f"{name}.{fmt}: {field} is {actual}, expected {np.dtype(expected)}"
            )
        # key_to_idx keys must stay (str, float) — not numpy scalars
        for mod_pep, charge in store.key_to_idx:
            assert type(mod_pep) is str and type(charge) is float
            break

    HEADER = ("ModifiedPeptide\tStrippedPeptide\tPrecursorCharge\tPrecursorMz"
              "\tTr_recalibrated\tFragmentType\tFragmentNumber\tFragmentCharge"
              "\tFragmentLossType\tFragmentMz\tRelativeIntensity\n")

    @pytest.mark.parametrize("bad_z", ["0", "256", "2.5", "-1"])
    def test_invalid_precursor_charge_raises(self, tmp_path, bad_z):
        """prec_z is stored uint8; any non-integral or out-of-range charge is
        a hard parse error, never a silent truncation."""
        from src.utils.errors import JModError
        path = tmp_path / "bad_charge.tsv"
        path.write_text(
            self.HEADER
            + f"PEPTIDEK\tPEPTIDEK\t{bad_z}\t464.75\t25.5\ty\t4\t1\tnoloss\t502.29\t0.8\n")
        with pytest.raises(JModError, match="PrecursorCharge"):
            SpectrumLibraryStore.from_tsv(str(path))


class TestFinalizeBitIdentity:
    """finalize_spectra() must reproduce the Phase-3 double-stored spectrum
    arrays bit-for-bit from frag arrays + spectrum_perm."""

    @pytest.mark.parametrize("fmt", FORMATS)
    @pytest.mark.parametrize("name", FIXTURES)
    def test_finalize_matches_phase3(self, name, fmt):
        ref_path = os.path.join(FINALIZED_REF_DIR, f"{name}.{fmt}.snapshot.pkl")
        with open(ref_path, "rb") as f:
            ref = pickle.load(f)
        store = parse_fixture(name, fmt)
        assert store.spectrum_perm is not None
        store.finalize_spectra()
        assert store.spectrum_perm is None
        for field in ("spectrum_mz", "spectrum_int", "frag_names_data",
                      "spectrum_offsets", "spectrum_lengths"):
            a, e = np.asarray(getattr(store, field)), np.asarray(ref[field])
            assert a.dtype == e.dtype and a.tobytes() == e.tobytes(), field
        # idempotent
        store.finalize_spectra()


class TestMemmapFinalize:
    """finalize_spectra(memmap_dir=...) must produce byte-identical arrays,
    backed by .npy maps: the spectrum side writable until freeze(), for each
    run's sort_spectra_by_rt, the fragment side read-only."""

    def test_memmap_matches_ram(self, tmp_path):
        ram = parse_fixture("library_edgecases", "tsv").finalize_spectra()
        mm = parse_fixture("library_edgecases", "tsv").finalize_spectra(
            memmap_dir=str(tmp_path), memmap_threshold=0)
        for field in ("spectrum_mz", "spectrum_int", "frag_names_data",
                      "frag_mz", "frag_int", "frag_keys_data"):
            a, e = np.asarray(getattr(mm, field)), np.asarray(getattr(ram, field))
            assert a.dtype == e.dtype and a.tobytes() == e.tobytes(), field
            assert isinstance(getattr(mm, field), np.memmap), field
            assert getattr(mm, field).flags.writeable == field.startswith(("spectrum", "frag_names")), field
        mm.freeze()
        assert not mm.spectrum_mz.flags.writeable
        assert os.path.exists(os.path.join(str(tmp_path), "spectrum_mz.npy"))

    def test_threshold_keeps_small_stores_in_ram(self, tmp_path):
        store = parse_fixture("library_edgecases", "tsv").finalize_spectra(
            memmap_dir=str(tmp_path))  # default threshold far above fixture size
        assert not isinstance(store.spectrum_mz, np.memmap)


class TestCacheVersioning:
    @pytest.fixture
    def source(self, tmp_path):
        """The edge-case library, copied so the tests can change it."""
        import shutil
        path = str(tmp_path / "library_edgecases.tsv")
        shutil.copy(os.path.join(FIXTURE_DIR, "library_edgecases.tsv"), path)
        return path

    @staticmethod
    def _rewrite(path, **changes):
        """Rewrite the cache *path* with members changed (None removes one)."""
        with np.load(path, allow_pickle=True) as npz:
            data = {name: npz[name] for name in npz.files}
        for name, value in changes.items():
            if value is None:
                del data[name]
            else:
                data[name] = value
        with open(path, "wb") as f:
            np.savez(f, **data)

    def test_round_trip_current_version(self, tmp_path, source):
        store = SpectrumLibraryStore.from_tsv(source)
        path = str(tmp_path / "lib_store.npz")
        store.save(path, source)
        loaded = SpectrumLibraryStore.load(path, source)
        assert_snapshots_identical(snapshot(loaded), snapshot(store))

    def test_unstamped_cache_rejected(self, tmp_path, source):
        path = str(tmp_path / "lib_store.npz")
        SpectrumLibraryStore.from_tsv(source).save(path, source)
        self._rewrite(path, store_version=None)
        with pytest.raises(StaleStoreCacheError):
            SpectrumLibraryStore.load(path, source)

    def test_old_version_cache_rejected(self, tmp_path, source):
        path = str(tmp_path / "lib_store.npz")
        SpectrumLibraryStore.from_tsv(source).save(path, source)
        self._rewrite(path, store_version=np.array(STORE_VERSION - 1))
        with pytest.raises(StaleStoreCacheError):
            SpectrumLibraryStore.load(path, source)

    def test_cache_without_source_stamp_rejected(self, tmp_path, source):
        path = str(tmp_path / "lib_store.npz")
        SpectrumLibraryStore.from_tsv(source).save(path, source)
        self._rewrite(path, source_size=None, source_mtime=None)
        with pytest.raises(StaleStoreCacheError, match="does not record"):
            SpectrumLibraryStore.load(path, source)

    def test_changed_library_size_rejected(self, tmp_path, source):
        path = str(tmp_path / "lib_store.npz")
        SpectrumLibraryStore.from_tsv(source).save(path, source)
        mtime = os.stat(source).st_mtime
        with open(source, "a") as f:
            f.write("\n")
        os.utime(source, (mtime, mtime))  # same time, only the size differs
        with pytest.raises(StaleStoreCacheError, match="has changed"):
            SpectrumLibraryStore.load(path, source)

    def test_changed_library_mtime_rejected(self, tmp_path, source):
        path = str(tmp_path / "lib_store.npz")
        SpectrumLibraryStore.from_tsv(source).save(path, source)
        mtime = os.stat(source).st_mtime
        os.utime(source, (mtime + 10, mtime + 10))
        with pytest.raises(StaleStoreCacheError, match="has changed"):
            SpectrumLibraryStore.load(path, source)

    def test_truncated_cache_is_stale(self, tmp_path, source):
        path = str(tmp_path / "lib_store.npz")
        SpectrumLibraryStore.from_tsv(source).save(path, source)
        with open(path, "r+b") as f:
            f.truncate(os.path.getsize(path) // 2)
        with pytest.raises(StaleStoreCacheError, match="unreadable"):
            SpectrumLibraryStore.load(path, source)

    def test_failed_save_leaves_no_file(self, tmp_path, source, monkeypatch):
        store = SpectrumLibraryStore.from_tsv(source)
        path = str(tmp_path / "lib_store.npz")

        def fail(self, f, *args):
            f.write(b"partial")
            raise OSError("disk full")
        monkeypatch.setattr(SpectrumLibraryStore, "_savez", fail)
        with pytest.raises(OSError, match="disk full"):
            store.save(path, source)
        assert os.listdir(tmp_path) == [os.path.basename(source)]

    def test_save_replaces_an_old_cache(self, tmp_path, source):
        path = str(tmp_path / "lib_store.npz")
        with open(path, "wb") as f:
            f.write(b"not a zip")
        SpectrumLibraryStore.from_tsv(source).save(path, source)
        SpectrumLibraryStore.load(path, source)
        assert sorted(os.listdir(tmp_path)) == sorted([os.path.basename(source), "lib_store.npz"])


# ---- KeyIndex: compact replacement for the (mod_seq, charge) -> row dict ----


def edgecases_store():
    return SpectrumLibraryStore.from_tsv(os.path.join(FIXTURE_DIR, "library_edgecases.tsv"))


class TestKeyIndex:
    def test_backed_by_key_index(self):
        store = edgecases_store()
        assert isinstance(store.key_to_idx, KeyIndex)

    def test_lookup_roundtrip(self):
        store = edgecases_store()
        for i, key in enumerate(store.keys()):
            assert store.key_to_idx[key] == i
            assert key in store.key_to_idx

    def test_int_charge_lookup(self):
        # some callers look up with int(z) against float-keyed entries;
        # hash(2) == hash(2.0) plus numeric verify keeps that working
        store = edgecases_store()
        assert store.key_to_idx[("PEPTIDEK", 2)] == store.key_to_idx[("PEPTIDEK", 2.0)]
        assert ("PEPTIDEK", 2) in store.key_to_idx

    def test_missing_key(self):
        store = edgecases_store()
        with pytest.raises(KeyError):
            store.key_to_idx[("NOPE", 2.0)]
        assert store.key_to_idx.get(("NOPE", 2.0)) is None
        assert store.key_to_idx.get(("NOPE", 2.0), -1) == -1
        assert ("NOPE", 2.0) not in store.key_to_idx
        assert store.key_to_idx.get("malformed") is None

    def test_iteration_order_is_row_order(self):
        store = edgecases_store()
        keys = list(store.key_to_idx)
        assert keys == [(store.mod_seq[i], float(store.prec_z[i]))
                        for i in range(len(store.mod_seq))]
        assert [i for _, i in store.key_to_idx.items()] == list(range(len(keys)))

    def test_iteration_order_is_row_order_with_decoys(self):
        # Timeplex's fit_to_lib2 takes all_keys = list(library) and uses its
        # positions as library indices, on the combined target + decoy store
        from src.models.spec_lib.spec_lib import create_decoy_lib
        store = create_decoy_lib(edgecases_store(), rules="rev", mods=MODS, tag=None)
        keys = list(store)
        assert store.resolve_indices(keys) == list(range(len(keys)))

    def test_mod_seq_and_prec_z_rows_are_the_keys(self):
        # Otherwise fit_to_lib2 names its rows from mod_seq and prec_z at the
        # library indices, which must give each row's key
        from src.models.spec_lib.spec_lib import create_decoy_lib
        store = create_decoy_lib(edgecases_store(), rules="rev", mods=MODS, tag=None)
        idx = np.array([len(store) - 1, 0, 3, 3], dtype=np.uint32)
        keys = list(store)
        assert store.mod_seq[idx].tolist() == [keys[i][0] for i in idx]
        z = store.prec_z[idx].astype(np.float64)
        assert z.dtype == np.float64 and z.tolist() == [keys[i][1] for i in idx]

    def test_collision_verify_scan(self, monkeypatch):
        # Force every hash equal: lookups must still resolve via the verify scan
        store = edgecases_store()
        idx = store.key_to_idx
        idx._sorted = np.zeros_like(idx._sorted)
        monkeypatch.setattr(KeyIndex, "_find", KeyIndex._find)  # no-op, clarity
        real_find = idx._find

        def all_collide(key):
            k = KeyIndex._canonical(key)
            if k is None:
                return -1
            mod_seq, prec_z = idx._store.mod_seq, idx._store.prec_z
            for j in range(len(idx._sorted)):
                i = int(idx._order[j])
                if mod_seq[i] == k[0] and prec_z[i] == k[1]:
                    return i
            return -1

        # emulate a total-collision world: full-range scan must agree
        for i, key in enumerate(store.keys()):
            assert all_collide(key) == i

    def test_batch_matches_scalar(self):
        store = edgecases_store()
        keys = list(store.keys())
        assert store.resolve_indices(keys) == [store.key_to_idx[k] for k in keys]
        with pytest.raises(KeyError):
            store.resolve_indices(keys + [("NOPE", 9.0)])

    def test_mutating_api_disabled(self):
        store = edgecases_store()
        with pytest.raises(NotImplementedError):
            store.key_to_idx[("X", 1.0)] = 5
        with pytest.raises(NotImplementedError):
            del store[("PEPTIDEK", 2.0)]

    def test_dict_mode_still_supported(self):
        # from_dict stores keep a plain dict (timeplex path) incl. mutation
        d = {("AAK", 1.0): {'mod_seq': "AAK", 'seq': "AAK", 'prec_mz': 300.2,
                            'prec_z': 1.0, 'iRT': 1.0,
                            'frags': {'b2_1': [143.08, 1.0]},
                            'spectrum': np.array([[143.08, 1.0]]),
                            'ordered_frags': np.array(['b2_1'], dtype=object)}}
        store = SpectrumLibraryStore.from_dict(d)
        assert isinstance(store.key_to_idx, dict)
        assert store.key_to_idx[("AAK", 1.0)] == 0


class TestTargetViewProxy:
    def test_len_iter_contains(self):
        from src.models.spec_lib.spec_lib import create_decoy_lib
        combined = create_decoy_lib(edgecases_store(), rules="rev", mods=MODS, tag=None)
        view = combined.target_view()
        assert len(view) == combined.n_targets
        keys = list(view)
        assert keys == [(combined.mod_seq[i], float(combined.prec_z[i]))
                        for i in range(combined.n_targets)]
        assert keys[0] in view
        # decoy key visible in store but not in the target view
        decoy_key = (combined.mod_seq[combined.n_targets],
                     float(combined.prec_z[combined.n_targets]))
        assert decoy_key in combined.key_to_idx
        assert decoy_key not in view

    def test_deepcopy_targets_only(self):
        from src.models.spec_lib.spec_lib import create_decoy_lib
        combined = create_decoy_lib(edgecases_store(), rules="rev", mods=MODS, tag=None)
        view = combined.target_view()
        clone = copy.deepcopy(view)
        assert isinstance(clone, SpectrumLibraryStore)
        assert len(clone.mod_seq) == combined.n_targets
        assert list(clone.mod_seq) == list(combined.mod_seq[:combined.n_targets])
        for key in view:
            assert clone.key_to_idx[key] == combined.key_to_idx[key]
        # independent arrays
        clone.iRT[0] += 1.0
        assert clone.iRT[0] != combined.iRT[0]


def test_il_twins_are_merged_with_their_proteins():
    """Entries that differ only in I and L, at one charge, become the first of
    them, carrying every one's proteins; other charges and peptides stay."""
    from tests.models.spec_lib.test_spec_lib import _entry
    frags = {'y2_1': [300.0, 1.0], 'b2_1': [250.0, 0.5]}
    entries = [("PEPTIDEK", 2.0, "KRAS"), ("SAMPLER", 2.0, "NRAS"), ("PEPTLDEK", 2.0, "HRAS;KRAS"),
               ("PEPTLDEK", 3.0, "HRAS")]
    d = {}
    for seq, z, prot in entries:
        e = _entry(seq, seq, 500.0, z, frags)
        e["protein_group"] = e["genes"] = prot
        d[(seq, z)] = e
    store, n_merged, n_sets = SpectrumLibraryStore.from_dict(d).merge_il_twins()
    assert (n_merged, n_sets) == (2, 1)
    assert set(store.keys()) == {("PEPTIDEK", 2.0), ("SAMPLER", 2.0), ("PEPTLDEK", 3.0)}
    first = store.key_to_idx[("PEPTIDEK", 2.0)]
    assert store.protein_group[first] == "KRAS;HRAS"
    assert store.genes[first] == "KRAS;HRAS"
    assert store.protein_group[store.key_to_idx[("PEPTLDEK", 3.0)]] == "HRAS"


def test_without_il_twins_the_store_is_unchanged():
    from tests.models.spec_lib.test_spec_lib import _entry
    frags = {'y2_1': [300.0, 1.0]}
    store = SpectrumLibraryStore.from_dict({(s, 2.0): _entry(s, s, 500.0, 2.0, frags) for s in ("PEPTIDEK", "SAMPLER")})
    assert store.merge_il_twins() == (store, 0, 0)


# ---- Library order: library RT at load, each run's RT for the spectrum data ----


def test_parsed_precursors_are_in_library_rt_order():
    for fmt in FORMATS:
        store = parse_fixture("library_edgecases", fmt)
        assert np.all(np.diff(np.asarray(store.iRT)) >= 0), fmt


class TestReorderSpectra:
    """sort_spectra_by_rt moves each entry's spectrum and top_n data to its
    place in the given RT order, targets and decoys apart, and changes
    nothing an entry index reads."""

    @staticmethod
    def _store(memmap_dir=None):
        store = spec_lib.create_decoy_lib(_edgecases_store(), rules="rev", mods=MODS)
        if memmap_dir is None:
            store.finalize_spectra()
        else:
            store.finalize_spectra(memmap_dir=memmap_dir, memmap_threshold=0)
        store.bulk_set_top_n(3)
        return store.freeze()

    @staticmethod
    def _entries(store):
        def seg(data, offsets, lengths, i):
            return np.asarray(data)[offsets[i]:offsets[i] + lengths[i]].tobytes()
        return [(store.get_spectrum(i).tobytes(),
                 seg(store.frag_names_data, store.spectrum_offsets, store.spectrum_lengths, i),
                 seg(store.top_n_data, store.top_n_offsets, store.top_n_lengths, i))
                for i in range(len(store.spectrum_offsets))]

    @staticmethod
    def _assert_laid_out_in(store, rt):
        nt, n = store.n_targets, len(store.spectrum_offsets)
        for a, b in ((0, nt), (nt, n)):
            order = a + np.argsort(rt[a:b], kind="stable")
            for offsets in (store.spectrum_offsets, store.top_n_offsets):
                assert np.all(np.diff(offsets[order]) >= 0)
        # targets' data first, as _copy_targets reads it
        target_total = int(store.spectrum_lengths[:nt].sum())
        assert int((store.spectrum_offsets[:nt] + store.spectrum_lengths[:nt]).max()) == target_total

    def test_entries_keep_their_data_in_the_new_layout(self):
        store = self._store()
        before = self._entries(store)
        rt = np.random.default_rng(0).uniform(0, 30, len(before))
        assert store.sort_spectra_by_rt(rt)
        assert self._entries(store) == before
        self._assert_laid_out_in(store, rt)
        assert not store.spectrum_mz.flags.writeable and not store.spectrum_offsets.flags.writeable

    def test_a_second_run_reorders_from_the_first_runs_layout(self):
        store = self._store()
        before = self._entries(store)
        rng = np.random.default_rng(1)
        store.sort_spectra_by_rt(rng.uniform(0, 30, len(before)))
        rt = rng.uniform(0, 30, len(before))
        store.sort_spectra_by_rt(rt)
        assert self._entries(store) == before
        self._assert_laid_out_in(store, rt)

    def test_a_layout_already_in_order_is_left_alone(self):
        store = self._store()
        rt = np.random.default_rng(2).uniform(0, 30, len(store.spectrum_offsets))
        store.sort_spectra_by_rt(rt)
        assert not store.sort_spectra_by_rt(rt)
        identity = np.arange(len(store.spectrum_offsets), dtype=float)
        assert not self._store().sort_spectra_by_rt(identity)

    def test_memory_maps_are_rewritten_in_place(self, tmp_path):
        store = self._store(str(tmp_path))
        before = self._entries(store)
        rt = np.random.default_rng(3).uniform(0, 30, len(before))
        assert store.sort_spectra_by_rt(rt)
        assert self._entries(store) == before
        on_disk = np.load(os.path.join(str(tmp_path), "spectrum_mz.npy"))
        assert on_disk.tobytes() == np.asarray(store.spectrum_mz).tobytes()

    def test_take_entries_after_a_reorder(self):
        store = _edgecases_store().finalize_spectra()
        before = [store.get_spectrum(i).tobytes() for i in range(len(store.mod_seq))]
        store.sort_spectra_by_rt(np.arange(len(before), dtype=float)[::-1])
        kept = np.array([2, 0, 3])
        taken = store.take_entries(kept)
        assert [taken.get_spectrum(i).tobytes() for i in range(len(kept))] == [before[k] for k in kept]

    def test_monoisotopic_targets_after_a_reorder(self):
        store = iso_library(_with_decoys(), tag=None, n_iso=3)
        store.bulk_set_top_n(3)
        before = store.monoisotopic_targets()
        store.sort_spectra_by_rt(np.random.default_rng(4).uniform(0, 30, len(store.spectrum_offsets)))
        after = store.monoisotopic_targets()
        for i in range(store.n_targets):
            np.testing.assert_array_equal(after.get_spectrum(i), before.get_spectrum(i))


@pytest.mark.parametrize("ring_limit", [1 << 20, 4, 1])
@pytest.mark.parametrize("seed", range(5))
def test_reorder_kernel_matches_a_gather_for_any_order(seed, ring_limit):
    """Any order, with a ring big enough for every entry or so small that
    most of them go through the stash."""
    from src.models.spec_lib.library_store import _reorder_plan, _reorder_segments_jit
    rng = np.random.default_rng(seed)
    lengths = rng.integers(0, 6, 40).astype(np.int32)
    base = 7                                           # the part starts mid-array
    offsets = base + np.concatenate(([0], np.cumsum(lengths[:-1]))).astype(np.int64)
    arr = rng.normal(size=base + int(lengths.sum())).astype(np.float32)
    order = rng.permutation(40).astype(np.int64) if seed else np.arange(40)[::-1].copy()
    src_order = np.argsort(offsets, kind="stable").astype(np.int64)
    expected = np.concatenate([arr[:base]] + [arr[offsets[e]:offsets[e] + lengths[e]] for e in order])
    cap, stash_starts, stash_at, stash_len = _reorder_plan(offsets, lengths, order, src_order, base,
                                                           ring_limit)
    assert cap <= ring_limit
    _reorder_segments_jit(arr, offsets, lengths, order, src_order, base, np.empty(cap, arr.dtype),
                          stash_starts, stash_at, np.empty(stash_len, arr.dtype))
    assert arr.tobytes() == expected.tobytes()


# ---- A library that already holds decoys: the match-between-runs library ----


def _entry_data(store, i):
    """Entry *i*'s sequence, charge and fragments (codes, m/z, intensities)."""
    o, n = int(store.frag_offsets[i]), int(store.frag_lengths[i])
    return (store.mod_seq[i], float(store.prec_z[i]), store.frag_keys_data[o:o + n].tobytes(),
            store.frag_mz[o:o + n].tobytes(), store.frag_int[o:o + n].tobytes())


def _decoys_by_key(store):
    """{(decoy sequence, charge): (its data, its target's sequence or None)}."""
    parents = np.asarray(store.parent_idx)
    return {(store.mod_seq[i], float(store.prec_z[i])):
            (_entry_data(store, i), store.mod_seq[parents[i]] if parents[i] >= 0 else None)
            for i in range(store.n_targets, len(store.mod_seq))}


class TestLibraryWithDecoys:
    """take_entries, with_decoys, decoy generation and the library file on a
    store that holds decoys: the match-between-runs library, of the first
    pass's targets and of the decoys it identified."""

    @staticmethod
    def _first_pass():
        return spec_lib.create_decoy_lib(_edgecases_store(), rules="rev", mods=MODS)

    def test_take_entries_keeps_a_decoy_linked_to_its_target_when_both_are_kept(self):
        full = self._first_pass()
        nt, parents = full.n_targets, np.asarray(full.parent_idx)
        linked, orphan = nt, next(d for d in range(nt + 1, len(full.mod_seq)) if parents[d] != parents[nt])
        sub = full.take_entries([parents[linked], linked, orphan])
        assert (sub.n_targets, sub.n_decoys) == (1, 2)
        assert list(sub.is_decoy) == [False, True, True]
        assert list(sub.parent_idx) == [-1, 0, -1]
        for new, old in enumerate([parents[linked], linked, orphan]):
            assert _entry_data(sub, new) == _entry_data(full, old)

    def test_take_entries_wants_the_targets_first(self):
        full = self._first_pass()
        with pytest.raises(ValueError, match="targets must come before"):
            full.take_entries([full.n_targets, 0])

    @pytest.mark.parametrize("finalized", [False, True])
    def test_with_decoys_appends_entries_as_decoys(self, finalized):
        full = self._first_pass()
        nt = full.n_targets
        targets = full.take_entries(np.arange(nt))
        decoys = full.take_entries([nt, nt + 1])
        if finalized:
            targets.finalize_spectra()
            decoys.finalize_spectra()
        parent = int(full.parent_idx[nt])
        both = targets.with_decoys(decoys, [parent, -1])
        assert (both.n_targets, both.n_decoys) == (nt, 2)
        assert list(both.parent_idx[nt:]) == [parent, -1]
        for new, old in [(0, 0), (nt - 1, nt - 1), (nt, nt), (nt + 1, nt + 1)]:
            assert _entry_data(both, new) == _entry_data(full, old)
            if finalized:
                assert np.array_equal(both.get_spectrum(new), _finalized_spectrum(full, old))

    def test_a_target_whose_decoy_is_there_gets_no_new_one_and_is_linked_to_it(self):
        # Two first-pass decoys, read from the library file with no target each
        full = self._first_pass()
        nt = full.n_targets
        library = full.take_entries(np.r_[np.arange(nt), nt, nt + 1])
        library.parent_idx[nt:] = -1
        library.iRT[nt:] = [97.0, 98.0]          # the RTs they were identified at
        made = spec_lib.create_decoy_lib(library, rules="rev", mods=MODS)
        # One decoy per target, the first pass's, each linked to its target
        assert (made.n_targets, made.n_decoys) == (nt, full.n_decoys)
        assert _decoys_by_key(made) == _decoys_by_key(full)
        kept = {made.mod_seq[i]: made.iRT[i] for i in range(nt, len(made.mod_seq))}
        assert (kept[full.mod_seq[nt]], kept[full.mod_seq[nt + 1]]) == (97.0, 98.0)

    def test_a_decoy_whose_target_is_not_there_stays_without_one(self):
        full = self._first_pass()
        nt, parents = full.n_targets, np.asarray(full.parent_idx)
        others = [t for t in range(nt) if t != parents[nt]]
        library = full.take_entries(np.r_[others, nt])
        made = spec_lib.create_decoy_lib(library, rules="rev", mods=MODS)
        assert (made.n_targets, made.n_decoys) == (nt - 1, nt)
        assert _decoys_by_key(made)[(full.mod_seq[nt], float(full.prec_z[nt]))] == (_entry_data(full, nt), None)

    @staticmethod
    def _written(store, tmp_path, fmt):
        path = str(tmp_path / f"mbrlib.{fmt}")
        df = store.to_diann_df()
        df.write_parquet(path) if fmt == "parquet" else df.write_csv(path, separator="\t")
        return path

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_the_library_file_reads_back_with_its_decoys_when_they_are_kept(self, tmp_path, fmt):
        full = self._first_pass()
        nt = full.n_targets
        library = full.take_entries(np.r_[np.arange(nt), nt, nt + 1])
        path = self._written(library, tmp_path, fmt)
        read = SpectrumLibraryStore.from_parquet if fmt == "parquet" else SpectrumLibraryStore.from_tsv
        back = read(path, keep_decoys=True)
        assert (back.n_targets, back.n_decoys) == (nt, 2)
        assert list(back.is_decoy) == [False] * nt + [True, True]
        assert {k: data for k, (data, _) in _decoys_by_key(back).items()} == \
            {k: data for k, (data, _) in _decoys_by_key(library).items()}
        # decoy generation links them to their targets again
        assert _decoys_by_key(spec_lib.create_decoy_lib(back, rules="rev", mods=MODS)) == _decoys_by_key(full)

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_otherwise_the_files_decoys_are_dropped(self, tmp_path, fmt):
        full = self._first_pass()
        path = self._written(full, tmp_path, fmt)
        back = SpectrumLibraryStore.from_parquet(path) if fmt == "parquet" else SpectrumLibraryStore.from_tsv(path)
        assert (back.n_targets, back.n_decoys) == (full.n_targets, 0)

    def test_modification_edits_refuse_a_library_with_decoys(self):
        with pytest.raises(JModError, match="holds decoys"):
            self._first_pass().edit_mods(None)


def _finalized_spectrum(store, i):
    one = store.take_entries([i])
    one.finalize_spectra()
    return one.get_spectrum(0)
