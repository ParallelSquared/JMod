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

from functools import partial

import pytest
import numpy as np
import sys, os
from src.utils.chem import mass

def assert_frags_approx(actual, expected, rtol=3e-7):
    """Fragment dicts match keywise; m/z & intensity within f32 quantization."""
    assert set(actual) == set(expected), (set(actual) ^ set(expected))
    for k, (mz, inten) in expected.items():
        amz, aint = actual[k]
        assert amz == pytest.approx(mz, rel=rtol), (k, amz, mz)
        assert aint == pytest.approx(inten, rel=rtol), (k, aint, inten)


sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))



from src.iso_functions import get_seq_comp, precursor_isotopes, fragment_seq, gen_isotopes_dict, iso_library, iso_library_multi
from src.utils.chem.isotope_distribution import Peak, isotopic_variants
from src.mass_tags import massTag, read_json_to_massTag
from src.models.spec_lib.library_store import SpectrumLibraryStore
import src.iso_functions as iso
import copy




class TestUnimod:
    def test_the_bundled_copy_is_read_without_the_network(self, monkeypatch):
        import socket

        def no_network(*args, **kwargs):
            raise AssertionError("Unimod tried to use the network")

        monkeypatch.setattr(socket.socket, "connect", no_network)
        iso.unimods.cache_clear()
        try:
            carbamidomethyl = iso.unimods().by_id(4)
        finally:
            iso.unimods.cache_clear()  # later tests read it afresh, with the network back
        assert carbamidomethyl["composition"] == mass.Composition(formula="C2H3NO")
        assert carbamidomethyl["mono_mass"] == pytest.approx(57.021464)


class TestIsotopeEnvelopeCache:
    def test_the_cache_never_changes_the_result(self, monkeypatch):
        tag = read_json_to_massTag("tests/MassTags/", "PSMtag_5plex.json")
        seq = "(PSMtag_5plex-4)PEPC(UniMod:4)TIDEK(PSMtag_5plex-4)"
        frags = {"y1_1": [200.0, 0.5], "y3-H2O_2": [300.0, 0.6], "b2_1": [250.0, 1.0], "b4_2": [400.0, 0.4]}
        iso._ENVELOPES.clear()
        cold = gen_isotopes_dict(seq, frags, tag, 3)
        warm = gen_isotopes_dict(seq, frags, tag, 3)
        monkeypatch.setattr(iso, "_MAX_ENVELOPES", 2)  # fills and clears within one peptide
        iso._ENVELOPES.clear()
        clearing = gen_isotopes_dict(seq, frags, tag, 3)
        for spectrum, names in (warm, clearing):
            assert np.array_equal(spectrum, cold[0]) and np.array_equal(names, cold[1])
        assert len(iso._ENVELOPES) <= 2


# Fragment compositions written out by hand: residues (amino acid less water),
# modifications, and what each ion type adds to its residues (pyteomics'
# conventions, which JMod uses)
_RESIDUES = {"P": {"C": 5, "H": 7, "N": 1, "O": 1}, "E": {"C": 5, "H": 7, "N": 1, "O": 3},
             "T": {"C": 4, "H": 7, "N": 1, "O": 2}, "I": {"C": 6, "H": 11, "N": 1, "O": 1},
             "D": {"C": 4, "H": 5, "N": 1, "O": 3}, "K": {"C": 6, "H": 12, "N": 2, "O": 1},
             "C": {"C": 3, "H": 5, "N": 1, "O": 1, "S": 1}}
_CARBAMIDOMETHYL = {"C": 2, "H": 3, "N": 1, "O": 1}  # UniMod:4
_PSMTAG_5PLEX_4 = {"C": 16, "H": 16, "N": 2, "O": 2, "C[13]": 2, "O[18]": 1}  # tests/MassTags/PSMtag_5plex.json
_ION = {"a": {"C": -1, "O": -1}, "b": {}, "c": {"H": 3, "N": 1},
        "x": {"C": 1, "O": 2}, "y": {"H": 2, "O": 1}, "z": {"H": -1, "N": -1, "O": 1}}
_NH3_LOSS = {"N": -1, "H": -3}


def _composition(residues, *extra):
    """The summed composition of *residues* (one letter each) and *extra* compositions."""
    total = {}
    for comp in [_RESIDUES[r] for r in residues] + list(extra):
        for element, n in comp.items():
            total[element] = total.get(element, 0) + n
    return {element: n for element, n in total.items() if n}


def _assert_fragment_envelope(seq, frag, comp, tag=None, n_iso=3):
    """gen_isotopes_dict's peaks for fragment *frag* of *seq* (at m/z 500,
    intensity 1) are isotopic_variants' envelope of composition *comp*."""
    charge = int(frag.rsplit("_", 1)[1])
    spectrum, names = gen_isotopes_dict(seq, {frag: [500.0, 1.0]}, tag, n_iso)
    isotopes = isotopic_variants(comp, npeaks=n_iso, charge=charge)
    expected = [[500.0 + i.mz - isotopes[0].mz, i.intensity / isotopes[0].intensity] for i in isotopes]
    assert np.allclose(spectrum, expected, rtol=1e-9, atol=0)
    assert list(names) == [frag] + [f"{frag}_iso{i}" for i in range(1, n_iso)]


class TestFragmentCompositions:
    @pytest.mark.parametrize("frag, residues", [
        ("a3_1", "PEP"), ("b3_1", "PEP"), ("c3_1", "PEP"), ("c3_2", "PEP"),
        ("x2_1", "EK"), ("y2_1", "EK"), ("z2_1", "EK"), ("z2_2", "EK")])
    def test_each_ion_type(self, frag, residues):
        _assert_fragment_envelope("PEPTIDEK", frag, _composition(residues, _ION[frag[0]]))

    def test_an_nh3_loss(self):
        _assert_fragment_envelope("PEPTIDEK", "y3-NH3_1", _composition("DEK", _ION["y"], _NH3_LOSS))

    @pytest.mark.parametrize("frag, residues, carbamidomethyl", [
        ("b4_1", "PEPC", True), ("b3_1", "PEP", False), ("y6_1", "CTIDEK", True), ("y5_2", "TIDEK", False)])
    def test_carbamidomethylation_counts_only_in_fragments_with_its_residue(self, frag, residues, carbamidomethyl):
        extra = [_CARBAMIDOMETHYL] if carbamidomethyl else []
        _assert_fragment_envelope("PEPC(UniMod:4)TIDEK", frag, _composition(residues, _ION[frag[0]], *extra))

    @pytest.mark.parametrize("seq", ["PEPC(UniMod:4)(PSMtag_5plex-4)TIDEK", "PEPC(PSMtag_5plex-4)(UniMod:4)TIDEK"])
    @pytest.mark.parametrize("frag, residues, on_residue", [
        ("y6_2", "CTIDEK", True), ("b4_1", "PEPC", True), ("b3_1", "PEP", False)])
    def test_unimod_4_and_a_tag_on_the_same_residue(self, seq, frag, residues, on_residue):
        tag = read_json_to_massTag("tests/MassTags/", "PSMtag_5plex.json")
        extra = [_CARBAMIDOMETHYL, _PSMTAG_5PLEX_4] if on_residue else []
        _assert_fragment_envelope(seq, frag, _composition(residues, _ION[frag[0]], *extra), tag=tag)

    @pytest.mark.parametrize("frag, residues", [("b7_1", "PEPTIDE"), ("y7_1", "EPTIDEK")])
    def test_the_longest_fragment_is_one_residue_short(self, frag, residues):
        _assert_fragment_envelope("PEPTIDEK", frag, _composition(residues, _ION[frag[0]]))

    @pytest.mark.parametrize("frag", ["b8_1", "y8_1", "y9_1", "c12_2"])
    def test_a_fragment_index_at_or_past_the_peptides_length_raises(self, frag):
        with pytest.raises(AssertionError):
            gen_isotopes_dict("PEPTIDEK", {frag: [500.0, 1.0]}, None, 2)


class Test_get_seq_comp():

    ##Tags are ignored by get_seq_comp. They are handled by precursor_isotopes downstream, but maybe not all things that call it?
    
    def test_no_tag(self):
        split_seq = ['A', 'A', 'A', 'A', 'A', 'D', 'L', 'A', 'N', 'R']
        ion_type = "M"
        seq_comp = get_seq_comp(split_seq, ion_type)
        assert seq_comp == mass.Composition({'H': 66, 'C': 38, 'O': 14, 'N': 14})


    def test_one_tag(self):
        split_seq = ['A(PSMtag_5plex-0)', 'A', 'A', 'A', 'A', 'D', 'L', 'A', 'N', 'R']
        ion_type = "M"
        seq_comp = get_seq_comp(split_seq, ion_type)
        assert seq_comp == mass.Composition({'H': 66, 'C': 38, 'O': 14, 'N': 14})

    def test_two_tags(self):
        split_seq = ['A(PSMtag_5plex-0)', 'A', 'A', 'A', 'A', 'D', 'L', 'A', 'N', 'R(PSMtag_5plex-0)']
        ion_type = "M"
        seq_comp = get_seq_comp(split_seq, ion_type)
        assert seq_comp == mass.Composition({'H': 66, 'C': 38, 'O': 14, 'N': 14})

    def test_one_aa(self):
        seq_comp = get_seq_comp(["A"], "M")
        assert seq_comp == mass.Composition({'H': 7, 'C': 3, 'O': 2, 'N': 1})

    def test_y_ion(self):
        split_seq = ["A", "C", "K"]
        ion_type = "y"
        seq_comp = get_seq_comp(split_seq, ion_type)
        assert seq_comp == mass.Composition({'H': 24, 'C': 12, 'O': 4, 'N': 4, 'S': 1})

    def test_carbamidomethylation(self):
        seq_comp = get_seq_comp(["A", "C(Unimod:4)", "K"], "M")
        assert seq_comp == mass.Composition({'H': 27, 'C': 14, 'O': 5, 'N': 5, 'S': 1})
    
    def test_phosphorylation(self):
        seq_comp = get_seq_comp(["A", "S(Unimod:21)", "K"], "M")
        assert seq_comp == mass.Composition({'H': 25, 'C': 12, 'O': 8, 'N': 4, 'P': 1})

    def test_weird_things_from_parse_peptide_tests(self):
        seq_comp = get_seq_comp(["A(+15.99)", "S[+80]", "K"], "M")
        assert seq_comp == mass.Composition({'H': 24, 'C': 12, 'O': 5, 'N': 4})

    def test_tag_before_mod(self):
        split_seq = ["M(PSMtag_5plex-0)(Unimod:35)", "E", "A", "T", "S", "T", "I", "C", "K"]
        ion_type = "M"
        seq_comp = get_seq_comp(split_seq, ion_type)
        assert seq_comp == mass.Composition({'H': 70, 'C': 39, 'S': 2, 'O': 16, 'N': 10})

    def test_mod_before_tag(self):
        split_seq = ["M(Unimod:35)(PSMtag_5plex-0)", "E", "A", "T", "S", "T", "I", "C", "K"]
        ion_type = "M"
        seq_comp = get_seq_comp(split_seq, ion_type)
        assert seq_comp == mass.Composition({'H': 70, 'C': 39, 'S': 2, 'O': 16, 'N': 10})

    def test_two_mods(self):
        seq_comp = get_seq_comp(["A(Unimod:35)", "S(Unimod:21)", "K"], "M")
        assert seq_comp == mass.Composition({'H': 25, 'C': 12, 'O': 9, 'N': 4, 'P': 1})

    def test_phospho_loss(self):
        seq_comp = get_seq_comp(["A(Unimod:35)", "S(Unimod:21)", "K"], "M", "H3PO4")
        assert seq_comp == mass.Composition({'H': 22, 'C': 12, 'O': 5, 'N': 4})

    def test_H2O_loss(self):
        seq_comp = get_seq_comp(["A(Unimod:35)", "S(Unimod:21)", "K"], "M", "H2O")
        assert seq_comp == mass.Composition({'H': 23, 'C': 12, 'O': 8, 'N': 4, 'P': 1})

    def test_NH3_loss(self):
        seq_comp = get_seq_comp(["A(Unimod:35)", "S(Unimod:21)", "K"], "M", "NH3")
        assert seq_comp == mass.Composition({'H': 22, 'C': 12, 'O': 9, 'N': 3, 'P': 1})



class Test_precursor_isotopes():

    tag = read_json_to_massTag("tests/MassTags/", "PSMtag_5plex.json")

    tag_no_comps = copy.deepcopy(tag)
    tag_no_comps.channel_comp = None

    def compare_outputs(self, output, expected_output):
        assert len(output) == len(expected_output)
        for peak_a, peak_b in list(zip(output, expected_output)):
            assert np.isclose(peak_a.mz, peak_b.mz, atol=1e-6)
            assert np.isclose(peak_a.intensity, peak_b.intensity, atol=1e-6)
            assert peak_a.charge == peak_b.charge

    def test_stripped_seq(self):
        output = precursor_isotopes("PEPTIDEK", 2, None, 2)
        expected_output = [Peak(mz=464.734740, intensity=0.676096, charge=2), Peak(mz=465.236229, intensity=0.323904, charge=2)]
        self.compare_outputs(output, expected_output)

    def test_five_isos(self):
        output = precursor_isotopes("PEPTIDEK", 2, None, 5)
        expected_output = [Peak(mz=464.734740, intensity=0.601188, charge=2), Peak(mz=465.236229, intensity=0.288017, charge=2), Peak(mz=465.737521, intensity=0.087315, charge=2), Peak(mz=466.238790, intensity=0.019799, charge=2), Peak(mz=466.740027, intensity=0.003682, charge=2)]
        self.compare_outputs(output, expected_output)

    def test_untag_seq_with_tag(self):
        output = precursor_isotopes("PEPTIDEK", 2, [self.tag], 2)
        expected_output = [Peak(mz=464.734740, intensity=0.676096, charge=2), Peak(mz=465.236229, intensity=0.323904, charge=2)]
        self.compare_outputs(output, expected_output)

    def test_tag_seq_no_tag(self):
        output = precursor_isotopes("P(PSMtag_5plex-0)EPTIDEK", 2, None, 2)
        expected_output = [Peak(mz=464.734740, intensity=0.676096, charge=2), Peak(mz=465.236229, intensity=0.323904, charge=2)]
        self.compare_outputs(output, expected_output)

    def test_one_tag(self):
        output = precursor_isotopes("P(PSMtag_5plex-0)EPTIDEK", 2, [self.tag], 2)
        expected_output = [Peak(mz=618.792786, intensity=0.593806, charge=2), Peak(mz=619.294302, intensity=0.406194, charge=2)]
        self.compare_outputs(output, expected_output)

    def test_two_tags(self):
        output = precursor_isotopes("P(PSMtag_5plex-0)EPTIDEK(PSMtag_5plex-0)", 2, [self.tag], 2)
        expected_output = [Peak(mz=772.850832, intensity=0.529374, charge=2), Peak(mz=773.352363, intensity=0.470626, charge=2)]
        self.compare_outputs(output, expected_output)

    def test_different_channel(self):
        output = precursor_isotopes("P(PSMtag_5plex-4)EPTIDEK", 2, [self.tag], 2)
        expected_output = [Peak(mz=620.798264, intensity=0.601670, charge=2), Peak(mz=621.299775, intensity=0.398330, charge=2)]
        self.compare_outputs(output, expected_output)

    def test_absent_channel(self):
        with pytest.raises(KeyError) as exc_info:
            precursor_isotopes("P(PSMtag_5plex-2)EPTIDEK", 2, [self.tag], 2)
        assert "'2'" in str(exc_info.value)

    def test_stripped_seq_z3(self):
        output = precursor_isotopes("PEPTIDEK", 3, None, 2)
        expected_output = [Peak(mz=310.158919, intensity=0.676096, charge=3), Peak(mz=310.493245, intensity=0.323904, charge=3)]
        self.compare_outputs(output, expected_output)

    def test_one_tag_z3(self):
        output = precursor_isotopes("P(PSMtag_5plex-0)EPTIDEK", 3, [self.tag], 2)
        expected_output = [Peak(mz=412.864283, intensity=0.593806, charge=3), Peak(mz=413.198627, intensity=0.406194, charge=3)]
        self.compare_outputs(output, expected_output)

    def test_two_different_tags(self):
        output = precursor_isotopes("P(PSMtag_5plex-0)EPTIDEK(PSMtag_5plex-4)", 3, [self.tag], 2)
        expected_output = [Peak(mz=516.906632, intensity=0.535615, charge=3), Peak(mz=517.240984, intensity=0.464385, charge=3)]
        self.compare_outputs(output, expected_output)

    def test_phosphorylation(self):
        output = precursor_isotopes("PEPT(Unimod:21)IDEK", 2, [self.tag], 2)
        expected_output = [Peak(mz=504.717905, intensity=0.675522, charge=2), Peak(mz=505.219396, intensity=0.324478, charge=2)]
        self.compare_outputs(output, expected_output)

    def test_mod_and_tag(self):
        output = precursor_isotopes("PEPT(Unimod:21)IDEK(PSMtag_5plex-0)", 2, [self.tag], 2)
        expected_output = [Peak(mz=658.775951, intensity=0.593363, charge=2), Peak(mz=659.277469, intensity=0.406637, charge=2)]
        self.compare_outputs(output, expected_output)

    def test_tag_before_mod(self):
        output = precursor_isotopes("PEPT(PSMtag_5plex-0)(Unimod:21)IDEK", 2, [self.tag], 2)
        expected_output = [Peak(mz=658.775951, intensity=0.593363, charge=2), Peak(mz=659.277469, intensity=0.406637, charge=2)]
        self.compare_outputs(output, expected_output)

    def test_mod_before_tag(self):
        output = precursor_isotopes("PEPT(Unimod:21)(PSMtag_5plex-0)IDEK", 2, [self.tag], 2)
        expected_output = [Peak(mz=658.775951, intensity=0.593363, charge=2), Peak(mz=659.277469, intensity=0.406637, charge=2)]
        self.compare_outputs(output, expected_output)

    def test_decoy_peptide(self):
        output = precursor_isotopes("Decoy_PEPTIDEK", 2, None, 2)
        expected_output = [Peak(mz=464.734740, intensity=0.676096, charge=2), Peak(mz=465.236229, intensity=0.323904, charge=2)]
        self.compare_outputs(output, expected_output)

    def test_decoy_peptide_explicit(self):
        output = precursor_isotopes("Decoy_PEPTIDEK", 2, None, 2, decoys=True)
        expected_output = [Peak(mz=464.734740, intensity=0.676096, charge=2), Peak(mz=465.236229, intensity=0.323904, charge=2)]
        self.compare_outputs(output, expected_output)

    def test_decoy_peptide_decoys_off(self):
        # "Decoy_" is left in, so its lowercase letters are not residues
        with pytest.raises(ValueError, match="No information for e "):
            precursor_isotopes("Decoy_PEPTIDEK", 2, None, 2, decoys=False)

    def test_tag_channel_comp_is_none(self):
        output = precursor_isotopes("P(PSMtag_5plex-0)EPTIDEK", 2, [self.tag_no_comps], 2)
        expected_output = [Peak(mz=464.734740, intensity=0.676096, charge=2), Peak(mz=465.236229, intensity=0.323904, charge=2)]
        self.compare_outputs(output, expected_output)


class Test_fragment_seq():

    def compare_outputs(self, oseq, olist, eseq, elist):
        assert oseq == eseq
        for a, b in zip(olist, elist):
            assert a == b

    def test_b_ion(self):
        oseq, olist = fragment_seq("PEPTIDEK", "b5_2")
        eseq = ["P", "E", "P", "T", "I"]
        elist = ["b", 5, "", "2"]
        self.compare_outputs(oseq, olist, eseq, elist)

    def test_c_ion(self):
        oseq, olist = fragment_seq("PEPTIDEK", "c5_2")
        eseq = ["P", "E", "P", "T", "I"]
        elist = ["c", 5, "", "2"]
        self.compare_outputs(oseq, olist, eseq, elist)

    def test_y_ion(self):
        oseq, olist = fragment_seq("PEPTIDEK", "y3_1")
        eseq = ["D", "E", "K"]
        elist = ["y", 3, "", "1"]
        self.compare_outputs(oseq, olist, eseq, elist)

    def test_bad_ion(self):
        with pytest.raises(ValueError):
            oseq, olist = fragment_seq("PEPTIDEK", "Y3_1")

    def test_tag_as_list(self):
        oseq, olist = fragment_seq(["P", "E", "P", "T", "I", "D", "E", "K"], "b5_2")
        eseq = ["P", "E", "P", "T", "I"]
        elist = ["b", 5, "", "2"]
        self.compare_outputs(oseq, olist, eseq, elist)

    def test_assertion_error(self):
        with pytest.raises(AssertionError):
            oseq, olist = fragment_seq("PEPTIDEK", "b20_2")

    def test_neutral_loss(self):
        oseq, olist = fragment_seq("PEPTIDEK", "y3-H2O_1")
        eseq = ["D", "E", "K"]
        elist = ["y", 3, "H2O", "1"]
        self.compare_outputs(oseq, olist, eseq, elist)

    def test_one_tag(self):
        oseq, olist = fragment_seq("P(PSMtag_5plex-0)EPTIDEK", "b5_2")
        eseq = ["P(PSMtag_5plex-0)", "E", "P", "T", "I"]
        elist = ["b", 5, "", "2"]
        self.compare_outputs(oseq, olist, eseq, elist)

    def test_mod(self):
        oseq, olist = fragment_seq("PEPT(Unimod:21)IDEK", "b5_2")
        eseq = ["P", "E", "P", "T(Unimod:21)", "I"]
        elist = ["b", 5, "", "2"]
        self.compare_outputs(oseq, olist, eseq, elist)


class Test_gen_isotopes_dict():

    def compare_outputs(self, output, expected):
        assert_frags_approx(output['frags'], expected['frags'])
        assert np.allclose(output['spectrum'], expected['spectrum'])
        assert np.array_equal(output['ordered_frags'], expected['ordered_frags'])

    def test_no_pep_tag(self):
        new_library = {}
        key = ("PEPTIDEK", 2.0)
        frags = {
            "y1_1": [mass.fast_mass(sequence="K", ion_type='y'), 0.5],
            "y2_1": [mass.fast_mass(sequence="EK", ion_type='y'), 0.6],
            "b2_1": [mass.fast_mass(sequence="PE", ion_type='b'), 1],
            "b5_2": [mass.fast_mass(sequence="PEPTI", ion_type='b'), 0.4],
            "b5-H2O_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')-mass.calculate_mass(formula='H2O'), 0.1],
        }
        new_library[key] = {}
        new_library[key]["frags"] = frags
        tag = read_json_to_massTag("tests/MassTags/", "PSMtag_5plex.json")
        n_iso = 3

        new_library[key]["spectrum"],new_library[key]["ordered_frags"] = gen_isotopes_dict(key[0],frags,tag,n_iso)

        new_library_expected = {}
        new_library_expected[key] = {
            "frags": frags,
            "spectrum": np.array([[1.46105528e+02, 5.00000000e-01],
                                [1.47108335e+02, 3.72865011e-02],
                                [1.48110245e+02, 3.26301469e-03],
                                [2.26095357e+02, 1.00000000e+00],
                                [2.27098373e+02, 1.18597767e-01],
                                [2.28100371e+02, 1.46540604e-02],
                                [2.75148121e+02, 6.00000000e-01],
                                [2.76151024e+02, 8.05516867e-02],
                                [2.77153048e+02, 1.11737793e-02],
                                [5.19269299e+02, 1.00000000e-01],
                                [5.19770806e+02, 2.95581666e-02],
                                [5.20272081e+02, 5.65728474e-03],
                                [5.37279863e+02, 4.00000000e-01],
                                [5.37781372e+02, 1.18477047e-01],
                                [5.38282626e+02, 2.35234112e-02]]),
            "ordered_frags": np.array(['y1_1', 'y1_1_iso1', 'y1_1_iso2', 'b2_1', 'b2_1_iso1', 'b2_1_iso2',
                                        'y2_1', 'y2_1_iso1', 'y2_1_iso2', 'b5-H2O_2', 'b5-H2O_2_iso1',
                                        'b5-H2O_2_iso2', 'b5_2', 'b5_2_iso1', 'b5_2_iso2'], dtype='<U13')
        }

        self.compare_outputs(new_library[key], new_library_expected[key])


    def test_no_tag(self):
        new_library = {}
        key = ("PEPTIDEK", 2.0)
        frags = {
            "y1_1": [mass.fast_mass(sequence="K", ion_type='y'), 0.5],
            "y2_1": [mass.fast_mass(sequence="EK", ion_type='y'), 0.6],
            "b2_1": [mass.fast_mass(sequence="PE", ion_type='b'), 1],
            "b5_2": [mass.fast_mass(sequence="PEPTI", ion_type='b'), 0.4],
            "b5-H2O_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')-mass.calculate_mass(formula='H2O'), 0.1],
        }
        new_library[key] = {}
        new_library[key]["frags"] = frags
        tag = None
        n_iso = 3

        new_library[key]["spectrum"],new_library[key]["ordered_frags"] = gen_isotopes_dict(key[0],frags,tag,n_iso)

        new_library_expected = {}
        new_library_expected[key] = {
            "frags": frags,
            "spectrum": np.array([[1.46105528e+02, 5.00000000e-01],
                                [1.47108335e+02, 3.72865011e-02],
                                [1.48110245e+02, 3.26301469e-03],
                                [2.26095357e+02, 1.00000000e+00],
                                [2.27098373e+02, 1.18597767e-01],
                                [2.28100371e+02, 1.46540604e-02],
                                [2.75148121e+02, 6.00000000e-01],
                                [2.76151024e+02, 8.05516867e-02],
                                [2.77153048e+02, 1.11737793e-02],
                                [5.19269299e+02, 1.00000000e-01],
                                [5.19770806e+02, 2.95581666e-02],
                                [5.20272081e+02, 5.65728474e-03],
                                [5.37279863e+02, 4.00000000e-01],
                                [5.37781372e+02, 1.18477047e-01],
                                [5.38282626e+02, 2.35234112e-02]]),
            "ordered_frags": np.array(['y1_1', 'y1_1_iso1', 'y1_1_iso2', 'b2_1', 'b2_1_iso1', 'b2_1_iso2',
                                        'y2_1', 'y2_1_iso1', 'y2_1_iso2', 'b5-H2O_2', 'b5-H2O_2_iso1',
                                        'b5-H2O_2_iso2', 'b5_2', 'b5_2_iso1', 'b5_2_iso2'], dtype='<U13')
        }

        self.compare_outputs(new_library[key], new_library_expected[key])


    def test_one_tag(self):
        new_library = {}
        tag = read_json_to_massTag("tests/MassTags/", "PSMtag_5plex.json")
        key = ("P(PSMtag_5plex-0)EPTIDEK", 2.0)
        frags = {
            "y1_1": [mass.fast_mass(sequence="K", ion_type='y'), 0.5],
            "y2_1": [mass.fast_mass(sequence="EK", ion_type='y'), 0.6],
            "b2_1": [mass.fast_mass(sequence="PE", ion_type='b')+tag.mass, 1],
            "b5_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+tag.mass, 0.4],
            "b5-H2O_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+tag.mass-mass.calculate_mass(formula='H2O'), 0.1],
        }
        new_library[key] = {}
        new_library[key]["frags"] = frags
        n_iso = 3

        new_library[key]["spectrum"],new_library[key]["ordered_frags"] = gen_isotopes_dict(key[0],frags,tag,n_iso)

        new_library_expected = {}
        new_library_expected[key] = {
            "frags": frags,
            "spectrum": np.array([[1.46105528e+02, 5.00000000e-01],
                                    [1.47108335e+02, 3.72865011e-02],
                                    [1.48110245e+02, 3.26301469e-03],
                                    [2.75148121e+02, 6.00000000e-01],
                                    [2.76151024e+02, 8.05516867e-02],
                                    [2.77153048e+02, 1.11737793e-02],
                                    [5.34211449e+02, 1.00000000e+00],
                                    [5.35214557e+02, 3.23570461e-01],
                                    [5.36217222e+02, 6.50687578e-02],
                                    [8.27385391e+02, 1.00000000e-01],
                                    [8.27886928e+02, 5.00554360e-02],
                                    [8.28388326e+02, 1.43264411e-02],
                                    [8.45395956e+02, 4.00000000e-01],
                                    [8.45897494e+02, 2.00466125e-01],
                                    [8.46398881e+02, 5.82501283e-02]]),
            "ordered_frags": np.array(['y1_1', 'y1_1_iso1', 'y1_1_iso2', 'y2_1', 'y2_1_iso1', 'y2_1_iso2',
                                        'b2_1', 'b2_1_iso1', 'b2_1_iso2', 'b5-H2O_2', 'b5-H2O_2_iso1',
                                        'b5-H2O_2_iso2', 'b5_2', 'b5_2_iso1', 'b5_2_iso2'], dtype='<U13')
        }

        self.compare_outputs(new_library[key], new_library_expected[key])

    def test_two_tags(self):
        new_library = {}
        tag = read_json_to_massTag("tests/MassTags/", "PSMtag_5plex.json")
        key = ("P(PSMtag_5plex-0)EPTIDEK(PSMtag_5plex-0)", 2.0)
        frags = {
            "y1_1": [mass.fast_mass(sequence="K", ion_type='y')+tag.mass, 0.5],
            "y2_1": [mass.fast_mass(sequence="EK", ion_type='y')+tag.mass, 0.6],
            "b2_1": [mass.fast_mass(sequence="PE", ion_type='b')+tag.mass, 1],
            "b5_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+tag.mass, 0.4],
            "b5-H2O_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+tag.mass-mass.calculate_mass(formula='H2O'), 0.1],
        }
        new_library[key] = {}
        new_library[key]["frags"] = frags
        n_iso = 3

        new_library[key]["spectrum"],new_library[key]["ordered_frags"] = gen_isotopes_dict(key[0],frags,tag,n_iso)

        new_library_expected = {}
        new_library_expected[key] = {
            "frags": frags,
            "spectrum": np.array([[4.54221620e+02, 5.00000000e-01],
                                    [4.55224686e+02, 1.39772848e-01],
                                    [4.56227338e+02, 2.39584261e-02],
                                    [5.34211449e+02, 1.00000000e+00],
                                    [5.35214557e+02, 3.23570461e-01],
                                    [5.36217222e+02, 6.50687578e-02],
                                    [5.83264213e+02, 6.00000000e-01],
                                    [5.84267272e+02, 2.03535303e-01],
                                    [5.85269897e+02, 4.33479117e-02],
                                    [8.27385391e+02, 1.00000000e-01],
                                    [8.27886928e+02, 5.00554360e-02],
                                    [8.28388326e+02, 1.43264411e-02],
                                    [8.45395956e+02, 4.00000000e-01],
                                    [8.45897494e+02, 2.00466125e-01],
                                    [8.46398881e+02, 5.82501283e-02]]),
            "ordered_frags": np.array(['y1_1', 'y1_1_iso1', 'y1_1_iso2', 'b2_1', 'b2_1_iso1', 'b2_1_iso2',
                                        'y2_1', 'y2_1_iso1', 'y2_1_iso2', 'b5-H2O_2', 'b5-H2O_2_iso1',
                                        'b5-H2O_2_iso2', 'b5_2', 'b5_2_iso1', 'b5_2_iso2'], dtype='<U13')
        }

        self.compare_outputs(new_library[key], new_library_expected[key])

    def test_mod(self):
        new_library = {}
        key = ("PEPT(Unimod:21)IDEK", 2.0)
        frags = {
            "y1_1": [mass.fast_mass(sequence="K", ion_type='y'), 0.5],
            "y2_1": [mass.fast_mass(sequence="EK", ion_type='y'), 0.6],
            "b2_1": [mass.fast_mass(sequence="PE", ion_type='b'), 1],
            "b5_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+mass.calculate_mass(formula='H3PO4'), 0.4],
            "b5-H2O_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+mass.calculate_mass(formula='H3PO4')-mass.calculate_mass(formula='H2O'), 0.1],
        }
        new_library[key] = {}
        new_library[key]["frags"] = frags
        tag = None
        n_iso = 3

        new_library[key]["spectrum"],new_library[key]["ordered_frags"] = gen_isotopes_dict(key[0],frags,tag,n_iso)

        new_library_expected = {}
        new_library_expected[key] = {
            "frags": frags,
            "spectrum": np.array([[1.46105528e+02, 5.00000000e-01],
                                    [1.47108335e+02, 3.72865011e-02],
                                    [1.48110245e+02, 3.26301469e-03],
                                    [2.26095357e+02, 1.00000000e+00],
                                    [2.27098373e+02, 1.18597767e-01],
                                    [2.28100371e+02, 1.46540604e-02],
                                    [2.75148121e+02, 6.00000000e-01],
                                    [2.76151024e+02, 8.05516867e-02],
                                    [2.77153048e+02, 1.11737793e-02],
                                    [6.17246194e+02, 1.00000000e-01],
                                    [6.17747704e+02, 2.96839456e-02],
                                    [6.18248917e+02, 6.31101747e-03],
                                    [6.35256758e+02, 4.00000000e-01],
                                    [6.35758270e+02, 1.18980163e-01],
                                    [6.36259466e+02, 2.61386496e-02]]),
            "ordered_frags": np.array(['y1_1', 'y1_1_iso1', 'y1_1_iso2', 'b2_1', 'b2_1_iso1', 'b2_1_iso2',
                                        'y2_1', 'y2_1_iso1', 'y2_1_iso2', 'b5-H2O_2', 'b5-H2O_2_iso1',
                                        'b5-H2O_2_iso2', 'b5_2', 'b5_2_iso1', 'b5_2_iso2'], dtype='<U13')
        }

        self.compare_outputs(new_library[key], new_library_expected[key])

    def test_dif_iso_num(self):
        new_library = {}
        key = ("PEPTIDEK", 2.0)
        frags = {
            "y1_1": [mass.fast_mass(sequence="K", ion_type='y'), 0.5],
            "y2_1": [mass.fast_mass(sequence="EK", ion_type='y'), 0.6],
            "b2_1": [mass.fast_mass(sequence="PE", ion_type='b'), 1],
            "b5_2": [mass.fast_mass(sequence="PEPTI", ion_type='b'), 0.4],
            "b5-H2O_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')-mass.calculate_mass(formula='H2O'), 0.1],
        }
        new_library[key] = {}
        new_library[key]["frags"] = frags
        tag = None
        n_iso = 2

        new_library[key]["spectrum"],new_library[key]["ordered_frags"] = gen_isotopes_dict(key[0],frags,tag,n_iso)

        new_library_expected = {}
        new_library_expected[key] = {
            "frags": frags,
            "spectrum": np.array([[1.46105528e+02, 5.00000000e-01],
                                [1.47108335e+02, 3.72865011e-02],
                                [2.26095357e+02, 1.00000000e+00],
                                [2.27098373e+02, 1.18597767e-01],
                                [2.75148121e+02, 6.00000000e-01],
                                [2.76151024e+02, 8.05516867e-02],
                                [5.19269299e+02, 1.00000000e-01],
                                [5.19770806e+02, 2.95581666e-02],
                                [5.37279863e+02, 4.00000000e-01],
                                [5.37781372e+02, 1.18477047e-01]]),
            "ordered_frags": np.array(['y1_1', 'y1_1_iso1', 'b2_1', 'b2_1_iso1',
                                        'y2_1', 'y2_1_iso1', 'b5-H2O_2', 'b5-H2O_2_iso1',
                                        'b5_2', 'b5_2_iso1',], dtype='<U13')
        }

        self.compare_outputs(new_library[key], new_library_expected[key])

class Test_iso_library():

    def compare_outputs(self, output, expected):
        assert_frags_approx(output['frags'], expected['frags'])
        assert np.allclose(output['spectrum'], expected['spectrum'])
        assert np.array_equal(output['ordered_frags'], expected['ordered_frags'])

    def test_it(self):
        tag = read_json_to_massTag("tests/MassTags/", "PSMtag_5plex.json")
        new_library = {}

        keys = []
        all_frags = []

        #no tag
        key = ("PEPTIDEK", 2.0)
        keys.append(key)
        frags = {
            "y1_1": [mass.fast_mass(sequence="K", ion_type='y'), 0.5],
            "y2_1": [mass.fast_mass(sequence="EK", ion_type='y'), 0.6],
            "b2_1": [mass.fast_mass(sequence="PE", ion_type='b'), 1],
            "b5_2": [mass.fast_mass(sequence="PEPTI", ion_type='b'), 0.4],
            "b5-H2O_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')-mass.calculate_mass(formula='H2O'), 0.1],
        }
        all_frags.append(frags)
        new_library[key] = {}
        new_library[key]["frags"] = frags

        #one tag
        key = ("P(PSMtag_5plex-0)EPTIDEK", 2.0)
        keys.append(key)
        frags = {
            "y1_1": [mass.fast_mass(sequence="K", ion_type='y'), 0.5],
            "y2_1": [mass.fast_mass(sequence="EK", ion_type='y'), 0.6],
            "b2_1": [mass.fast_mass(sequence="PE", ion_type='b')+tag.mass, 1],
            "b5_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+tag.mass, 0.4],
            "b5-H2O_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+tag.mass-mass.calculate_mass(formula='H2O'), 0.1],
        }
        all_frags.append(frags)
        new_library[key] = {}
        new_library[key]["frags"] = frags

        #two tags
        key = ("P(PSMtag_5plex-0)EPTIDEK(PSMtag_5plex-0)", 2.0)
        keys.append(key)
        frags = {
            "y1_1": [mass.fast_mass(sequence="K", ion_type='y')+tag.mass, 0.5],
            "y2_1": [mass.fast_mass(sequence="EK", ion_type='y')+tag.mass, 0.6],
            "b2_1": [mass.fast_mass(sequence="PE", ion_type='b')+tag.mass, 1],
            "b5_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+tag.mass, 0.4],
            "b5-H2O_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+tag.mass-mass.calculate_mass(formula='H2O'), 0.1],
        }
        all_frags.append(frags)
        new_library[key] = {}
        new_library[key]["frags"] = frags

        #mod
        key = ("PEPT(Unimod:21)IDEK", 2.0)
        keys.append(key)
        frags = {
            "y1_1": [mass.fast_mass(sequence="K", ion_type='y'), 0.5],
            "y2_1": [mass.fast_mass(sequence="EK", ion_type='y'), 0.6],
            "b2_1": [mass.fast_mass(sequence="PE", ion_type='b'), 1],
            "b5_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+mass.calculate_mass(formula='H3PO4'), 0.4],
            "b5-H2O_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+mass.calculate_mass(formula='H3PO4')-mass.calculate_mass(formula='H2O'), 0.1],
        }
        all_frags.append(frags)
        new_library[key] = {}
        new_library[key]["frags"] = frags

        n_iso = 3

        new_library_output = iso_library(SpectrumLibraryStore.from_dict(new_library),tag,n_iso)

        new_library_expected = {
            ("PEPTIDEK", 2.0): {
            "frags": all_frags[0],
            "spectrum": np.array([[1.46105528e+02, 5.00000000e-01],
                                [1.47108335e+02, 3.72865011e-02],
                                [1.48110245e+02, 3.26301469e-03],
                                [2.26095357e+02, 1.00000000e+00],
                                [2.27098373e+02, 1.18597767e-01],
                                [2.28100371e+02, 1.46540604e-02],
                                [2.75148121e+02, 6.00000000e-01],
                                [2.76151024e+02, 8.05516867e-02],
                                [2.77153048e+02, 1.11737793e-02],
                                [5.19269299e+02, 1.00000000e-01],
                                [5.19770806e+02, 2.95581666e-02],
                                [5.20272081e+02, 5.65728474e-03],
                                [5.37279863e+02, 4.00000000e-01],
                                [5.37781372e+02, 1.18477047e-01],
                                [5.38282626e+02, 2.35234112e-02]]),
            "ordered_frags": np.array(['y1_1', 'y1_1_iso1', 'y1_1_iso2', 'b2_1', 'b2_1_iso1', 'b2_1_iso2',
                                        'y2_1', 'y2_1_iso1', 'y2_1_iso2', 'b5-H2O_2', 'b5-H2O_2_iso1',
                                        'b5-H2O_2_iso2', 'b5_2', 'b5_2_iso1', 'b5_2_iso2'], dtype='<U13')
        },

            ("P(PSMtag_5plex-0)EPTIDEK", 2.0): {
            "frags": all_frags[1],
            "spectrum": np.array([[1.46105528e+02, 5.00000000e-01],
                                    [1.47108335e+02, 3.72865011e-02],
                                    [1.48110245e+02, 3.26301469e-03],
                                    [2.75148121e+02, 6.00000000e-01],
                                    [2.76151024e+02, 8.05516867e-02],
                                    [2.77153048e+02, 1.11737793e-02],
                                    [5.34211449e+02, 1.00000000e+00],
                                    [5.35214557e+02, 3.23570461e-01],
                                    [5.36217222e+02, 6.50687578e-02],
                                    [8.27385391e+02, 1.00000000e-01],
                                    [8.27886928e+02, 5.00554360e-02],
                                    [8.28388326e+02, 1.43264411e-02],
                                    [8.45395956e+02, 4.00000000e-01],
                                    [8.45897494e+02, 2.00466125e-01],
                                    [8.46398881e+02, 5.82501283e-02]]),
            "ordered_frags": np.array(['y1_1', 'y1_1_iso1', 'y1_1_iso2', 'y2_1', 'y2_1_iso1', 'y2_1_iso2',
                                        'b2_1', 'b2_1_iso1', 'b2_1_iso2', 'b5-H2O_2', 'b5-H2O_2_iso1',
                                        'b5-H2O_2_iso2', 'b5_2', 'b5_2_iso1', 'b5_2_iso2'], dtype='<U13')
        },

            ("P(PSMtag_5plex-0)EPTIDEK(PSMtag_5plex-0)", 2.0): {
            "frags": all_frags[2],
            "spectrum": np.array([[4.54221620e+02, 5.00000000e-01],
                                    [4.55224686e+02, 1.39772848e-01],
                                    [4.56227338e+02, 2.39584261e-02],
                                    [5.34211449e+02, 1.00000000e+00],
                                    [5.35214557e+02, 3.23570461e-01],
                                    [5.36217222e+02, 6.50687578e-02],
                                    [5.83264213e+02, 6.00000000e-01],
                                    [5.84267272e+02, 2.03535303e-01],
                                    [5.85269897e+02, 4.33479117e-02],
                                    [8.27385391e+02, 1.00000000e-01],
                                    [8.27886928e+02, 5.00554360e-02],
                                    [8.28388326e+02, 1.43264411e-02],
                                    [8.45395956e+02, 4.00000000e-01],
                                    [8.45897494e+02, 2.00466125e-01],
                                    [8.46398881e+02, 5.82501283e-02]]),
            "ordered_frags": np.array(['y1_1', 'y1_1_iso1', 'y1_1_iso2', 'b2_1', 'b2_1_iso1', 'b2_1_iso2',
                                        'y2_1', 'y2_1_iso1', 'y2_1_iso2', 'b5-H2O_2', 'b5-H2O_2_iso1',
                                        'b5-H2O_2_iso2', 'b5_2', 'b5_2_iso1', 'b5_2_iso2'], dtype='<U13')
        },

            ("PEPT(Unimod:21)IDEK", 2.0): {
            "frags": all_frags[3],
            "spectrum": np.array([[1.46105528e+02, 5.00000000e-01],
                                    [1.47108335e+02, 3.72865011e-02],
                                    [1.48110245e+02, 3.26301469e-03],
                                    [2.26095357e+02, 1.00000000e+00],
                                    [2.27098373e+02, 1.18597767e-01],
                                    [2.28100371e+02, 1.46540604e-02],
                                    [2.75148121e+02, 6.00000000e-01],
                                    [2.76151024e+02, 8.05516867e-02],
                                    [2.77153048e+02, 1.11737793e-02],
                                    [6.17246194e+02, 1.00000000e-01],
                                    [6.17747704e+02, 2.96839456e-02],
                                    [6.18248917e+02, 6.31101747e-03],
                                    [6.35256758e+02, 4.00000000e-01],
                                    [6.35758270e+02, 1.18980163e-01],
                                    [6.36259466e+02, 2.61386496e-02]]),
            "ordered_frags": np.array(['y1_1', 'y1_1_iso1', 'y1_1_iso2', 'b2_1', 'b2_1_iso1', 'b2_1_iso2',
                                        'y2_1', 'y2_1_iso1', 'y2_1_iso2', 'b5-H2O_2', 'b5-H2O_2_iso1',
                                        'b5-H2O_2_iso2', 'b5_2', 'b5_2_iso1', 'b5_2_iso2'], dtype='<U13')
        },

        }

        for key in keys:
            self.compare_outputs(new_library_output[key], new_library_expected[key])


    def test_dif_num_iso(self):
        tag = read_json_to_massTag("tests/MassTags/", "PSMtag_5plex.json")
        new_library = {}

        keys = []
        all_frags = []

        #no tag
        key = ("PEPTIDEK", 2.0)
        keys.append(key)
        frags = {
            "y1_1": [mass.fast_mass(sequence="K", ion_type='y'), 0.5],
            "y2_1": [mass.fast_mass(sequence="EK", ion_type='y'), 0.6],
            "b2_1": [mass.fast_mass(sequence="PE", ion_type='b'), 1],
            "b5_2": [mass.fast_mass(sequence="PEPTI", ion_type='b'), 0.4],
            "b5-H2O_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')-mass.calculate_mass(formula='H2O'), 0.1],
        }
        all_frags.append(frags)
        new_library[key] = {}
        new_library[key]["frags"] = frags

        #one tag
        key = ("P(PSMtag_5plex-0)EPTIDEK", 2.0)
        keys.append(key)
        frags = {
            "y1_1": [mass.fast_mass(sequence="K", ion_type='y'), 0.5],
            "y2_1": [mass.fast_mass(sequence="EK", ion_type='y'), 0.6],
            "b2_1": [mass.fast_mass(sequence="PE", ion_type='b')+tag.mass, 1],
            "b5_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+tag.mass, 0.4],
            "b5-H2O_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+tag.mass-mass.calculate_mass(formula='H2O'), 0.1],
        }
        all_frags.append(frags)
        new_library[key] = {}
        new_library[key]["frags"] = frags

        #two tags
        key = ("P(PSMtag_5plex-0)EPTIDEK(PSMtag_5plex-0)", 2.0)
        keys.append(key)
        frags = {
            "y1_1": [mass.fast_mass(sequence="K", ion_type='y')+tag.mass, 0.5],
            "y2_1": [mass.fast_mass(sequence="EK", ion_type='y')+tag.mass, 0.6],
            "b2_1": [mass.fast_mass(sequence="PE", ion_type='b')+tag.mass, 1],
            "b5_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+tag.mass, 0.4],
            "b5-H2O_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+tag.mass-mass.calculate_mass(formula='H2O'), 0.1],
        }
        all_frags.append(frags)
        new_library[key] = {}
        new_library[key]["frags"] = frags

        #mod
        key = ("PEPT(Unimod:21)IDEK", 2.0)
        keys.append(key)
        frags = {
            "y1_1": [mass.fast_mass(sequence="K", ion_type='y'), 0.5],
            "y2_1": [mass.fast_mass(sequence="EK", ion_type='y'), 0.6],
            "b2_1": [mass.fast_mass(sequence="PE", ion_type='b'), 1],
            "b5_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+mass.calculate_mass(formula='H3PO4'), 0.4],
            "b5-H2O_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+mass.calculate_mass(formula='H3PO4')-mass.calculate_mass(formula='H2O'), 0.1],
        }
        all_frags.append(frags)
        new_library[key] = {}
        new_library[key]["frags"] = frags

        n_iso = 2

        new_library_output = iso_library(SpectrumLibraryStore.from_dict(new_library),tag,n_iso)

        new_library_expected = {
            ("PEPTIDEK", 2.0): {
            "frags": all_frags[0],
            "spectrum": np.array([[1.46105528e+02, 5.00000000e-01],
                                [1.47108335e+02, 3.72865011e-02],
                                [2.26095357e+02, 1.00000000e+00],
                                [2.27098373e+02, 1.18597767e-01],
                                [2.75148121e+02, 6.00000000e-01],
                                [2.76151024e+02, 8.05516867e-02],
                                [5.19269299e+02, 1.00000000e-01],
                                [5.19770806e+02, 2.95581666e-02],
                                [5.37279863e+02, 4.00000000e-01],
                                [5.37781372e+02, 1.18477047e-01]]),
            "ordered_frags": np.array(['y1_1', 'y1_1_iso1', 'b2_1', 'b2_1_iso1',
                                        'y2_1', 'y2_1_iso1', 'b5-H2O_2', 'b5-H2O_2_iso1',
                                        'b5_2', 'b5_2_iso1'], dtype='<U13')
        },

            ("P(PSMtag_5plex-0)EPTIDEK", 2.0): {
            "frags": all_frags[1],
            "spectrum": np.array([[1.46105528e+02, 5.00000000e-01],
                                    [1.47108335e+02, 3.72865011e-02],
                                    [2.75148121e+02, 6.00000000e-01],
                                    [2.76151024e+02, 8.05516867e-02],
                                    [5.34211449e+02, 1.00000000e+00],
                                    [5.35214557e+02, 3.23570461e-01],
                                    [8.27385391e+02, 1.00000000e-01],
                                    [8.27886928e+02, 5.00554360e-02],
                                    [8.45395956e+02, 4.00000000e-01],
                                    [8.45897494e+02, 2.00466125e-01]]),
            "ordered_frags": np.array(['y1_1', 'y1_1_iso1', 'y2_1', 'y2_1_iso1',
                                        'b2_1', 'b2_1_iso1', 'b5-H2O_2', 'b5-H2O_2_iso1',
                                        'b5_2', 'b5_2_iso1'], dtype='<U13')
        },

            ("P(PSMtag_5plex-0)EPTIDEK(PSMtag_5plex-0)", 2.0): {
            "frags": all_frags[2],
            "spectrum": np.array([[4.54221620e+02, 5.00000000e-01],
                                    [4.55224686e+02, 1.39772848e-01],
                                    [5.34211449e+02, 1.00000000e+00],
                                    [5.35214557e+02, 3.23570461e-01],
                                    [5.83264213e+02, 6.00000000e-01],
                                    [5.84267272e+02, 2.03535303e-01],
                                    [8.27385391e+02, 1.00000000e-01],
                                    [8.27886928e+02, 5.00554360e-02],
                                    [8.45395956e+02, 4.00000000e-01],
                                    [8.45897494e+02, 2.00466125e-01]]),
            "ordered_frags": np.array(['y1_1', 'y1_1_iso1', 'b2_1', 'b2_1_iso1',
                                        'y2_1', 'y2_1_iso1', 'b5-H2O_2', 'b5-H2O_2_iso1',
                                        'b5_2', 'b5_2_iso1'], dtype='<U13')
        },

            ("PEPT(Unimod:21)IDEK", 2.0): {
            "frags": all_frags[3],
            "spectrum": np.array([[1.46105528e+02, 5.00000000e-01],
                                    [1.47108335e+02, 3.72865011e-02],
                                    [2.26095357e+02, 1.00000000e+00],
                                    [2.27098373e+02, 1.18597767e-01],
                                    [2.75148121e+02, 6.00000000e-01],
                                    [2.76151024e+02, 8.05516867e-02],
                                    [6.17246194e+02, 1.00000000e-01],
                                    [6.17747704e+02, 2.96839456e-02],
                                    [6.35256758e+02, 4.00000000e-01],
                                    [6.35758270e+02, 1.18980163e-01]]),
            "ordered_frags": np.array(['y1_1', 'y1_1_iso1', 'b2_1', 'b2_1_iso1',
                                        'y2_1', 'y2_1_iso1', 'b5-H2O_2', 'b5-H2O_2_iso1',
                                        'b5_2', 'b5_2_iso1'], dtype='<U13')
        },

        }

        for key in keys:
            self.compare_outputs(new_library_output[key], new_library_expected[key])


def _loss_takes_parent_envelope(expected):
    """*expected* (exact neutral-loss isotopes) as iso_library_multi gives it:
    a loss fragment's isotope peaks are its parent ion's envelope (offset and
    ratio from the parent's monoisotopic peak) applied to its own
    monoisotopic peak.  Every other peak is unchanged."""
    spectrum = np.array(expected['spectrum'], dtype=np.float64)
    names = [str(n) for n in expected['ordered_frags']]
    row = {n: i for i, n in enumerate(names)}
    for i, name in enumerate(names):
        base, _, iso = name.partition('_iso')
        ion, _, rest = base.partition('-')
        if not rest or not iso:
            continue
        parent = ion + '_' + rest.split('_', 1)[1]
        mono, p_mono, p_iso = row[base], row[parent], row[parent + '_iso' + iso]
        spectrum[i, 0] = spectrum[mono, 0] + (spectrum[p_iso, 0] - spectrum[p_mono, 0])
        spectrum[i, 1] = spectrum[mono, 1] * (spectrum[p_iso, 1] / spectrum[p_mono, 1])
    return dict(expected, spectrum=spectrum)


class Test_iso_library_multi():

    def compare_outputs(self, output, expected):
        expected = _loss_takes_parent_envelope(expected)
        assert_frags_approx(output['frags'], expected['frags'])
        assert np.allclose(output['spectrum'], expected['spectrum'])
        assert np.array_equal(output['ordered_frags'], expected['ordered_frags'])

    def test_it(self):
        tag = read_json_to_massTag("tests/MassTags/", "PSMtag_5plex.json")
        new_library = {}

        keys = []
        all_frags = []

        #no tag
        key = ("PEPTIDEK", 2.0)
        keys.append(key)
        frags = {
            "y1_1": [mass.fast_mass(sequence="K", ion_type='y'), 0.5],
            "y2_1": [mass.fast_mass(sequence="EK", ion_type='y'), 0.6],
            "b2_1": [mass.fast_mass(sequence="PE", ion_type='b'), 1],
            "b5_2": [mass.fast_mass(sequence="PEPTI", ion_type='b'), 0.4],
            "b5-H2O_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')-mass.calculate_mass(formula='H2O'), 0.1],
        }
        all_frags.append(frags)
        new_library[key] = {}
        new_library[key]["frags"] = frags

        #one tag
        key = ("P(PSMtag_5plex-0)EPTIDEK", 2.0)
        keys.append(key)
        frags = {
            "y1_1": [mass.fast_mass(sequence="K", ion_type='y'), 0.5],
            "y2_1": [mass.fast_mass(sequence="EK", ion_type='y'), 0.6],
            "b2_1": [mass.fast_mass(sequence="PE", ion_type='b')+tag.mass, 1],
            "b5_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+tag.mass, 0.4],
            "b5-H2O_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+tag.mass-mass.calculate_mass(formula='H2O'), 0.1],
        }
        all_frags.append(frags)
        new_library[key] = {}
        new_library[key]["frags"] = frags

        #two tags
        key = ("P(PSMtag_5plex-0)EPTIDEK(PSMtag_5plex-0)", 2.0)
        keys.append(key)
        frags = {
            "y1_1": [mass.fast_mass(sequence="K", ion_type='y')+tag.mass, 0.5],
            "y2_1": [mass.fast_mass(sequence="EK", ion_type='y')+tag.mass, 0.6],
            "b2_1": [mass.fast_mass(sequence="PE", ion_type='b')+tag.mass, 1],
            "b5_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+tag.mass, 0.4],
            "b5-H2O_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+tag.mass-mass.calculate_mass(formula='H2O'), 0.1],
        }
        all_frags.append(frags)
        new_library[key] = {}
        new_library[key]["frags"] = frags

        #mod
        key = ("PEPT(Unimod:21)IDEK", 2.0)
        keys.append(key)
        frags = {
            "y1_1": [mass.fast_mass(sequence="K", ion_type='y'), 0.5],
            "y2_1": [mass.fast_mass(sequence="EK", ion_type='y'), 0.6],
            "b2_1": [mass.fast_mass(sequence="PE", ion_type='b'), 1],
            "b5_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+mass.calculate_mass(formula='H3PO4'), 0.4],
            "b5-H2O_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+mass.calculate_mass(formula='H3PO4')-mass.calculate_mass(formula='H2O'), 0.1],
        }
        all_frags.append(frags)
        new_library[key] = {}
        new_library[key]["frags"] = frags

        n_iso = 3

        new_library_output = iso_library_multi(SpectrumLibraryStore.from_dict(new_library),tag,n_iso,3)

        new_library_expected = {
            ("PEPTIDEK", 2.0): {
            "frags": all_frags[0],
            "spectrum": np.array([[1.46105528e+02, 5.00000000e-01],
                                [1.47108335e+02, 3.72865011e-02],
                                [1.48110245e+02, 3.26301469e-03],
                                [2.26095357e+02, 1.00000000e+00],
                                [2.27098373e+02, 1.18597767e-01],
                                [2.28100371e+02, 1.46540604e-02],
                                [2.75148121e+02, 6.00000000e-01],
                                [2.76151024e+02, 8.05516867e-02],
                                [2.77153048e+02, 1.11737793e-02],
                                [5.19269299e+02, 1.00000000e-01],
                                [5.19770806e+02, 2.95581666e-02],
                                [5.20272081e+02, 5.65728474e-03],
                                [5.37279863e+02, 4.00000000e-01],
                                [5.37781372e+02, 1.18477047e-01],
                                [5.38282626e+02, 2.35234112e-02]]),
            "ordered_frags": np.array(['y1_1', 'y1_1_iso1', 'y1_1_iso2', 'b2_1', 'b2_1_iso1', 'b2_1_iso2',
                                        'y2_1', 'y2_1_iso1', 'y2_1_iso2', 'b5-H2O_2', 'b5-H2O_2_iso1',
                                        'b5-H2O_2_iso2', 'b5_2', 'b5_2_iso1', 'b5_2_iso2'], dtype='<U13')
        },

            ("P(PSMtag_5plex-0)EPTIDEK", 2.0): {
            "frags": all_frags[1],
            "spectrum": np.array([[1.46105528e+02, 5.00000000e-01],
                                    [1.47108335e+02, 3.72865011e-02],
                                    [1.48110245e+02, 3.26301469e-03],
                                    [2.75148121e+02, 6.00000000e-01],
                                    [2.76151024e+02, 8.05516867e-02],
                                    [2.77153048e+02, 1.11737793e-02],
                                    [5.34211449e+02, 1.00000000e+00],
                                    [5.35214557e+02, 3.23570461e-01],
                                    [5.36217222e+02, 6.50687578e-02],
                                    [8.27385391e+02, 1.00000000e-01],
                                    [8.27886928e+02, 5.00554360e-02],
                                    [8.28388326e+02, 1.43264411e-02],
                                    [8.45395956e+02, 4.00000000e-01],
                                    [8.45897494e+02, 2.00466125e-01],
                                    [8.46398881e+02, 5.82501283e-02]]),
            "ordered_frags": np.array(['y1_1', 'y1_1_iso1', 'y1_1_iso2', 'y2_1', 'y2_1_iso1', 'y2_1_iso2',
                                        'b2_1', 'b2_1_iso1', 'b2_1_iso2', 'b5-H2O_2', 'b5-H2O_2_iso1',
                                        'b5-H2O_2_iso2', 'b5_2', 'b5_2_iso1', 'b5_2_iso2'], dtype='<U13')
        },

            ("P(PSMtag_5plex-0)EPTIDEK(PSMtag_5plex-0)", 2.0): {
            "frags": all_frags[2],
            "spectrum": np.array([[4.54221620e+02, 5.00000000e-01],
                                    [4.55224686e+02, 1.39772848e-01],
                                    [4.56227338e+02, 2.39584261e-02],
                                    [5.34211449e+02, 1.00000000e+00],
                                    [5.35214557e+02, 3.23570461e-01],
                                    [5.36217222e+02, 6.50687578e-02],
                                    [5.83264213e+02, 6.00000000e-01],
                                    [5.84267272e+02, 2.03535303e-01],
                                    [5.85269897e+02, 4.33479117e-02],
                                    [8.27385391e+02, 1.00000000e-01],
                                    [8.27886928e+02, 5.00554360e-02],
                                    [8.28388326e+02, 1.43264411e-02],
                                    [8.45395956e+02, 4.00000000e-01],
                                    [8.45897494e+02, 2.00466125e-01],
                                    [8.46398881e+02, 5.82501283e-02]]),
            "ordered_frags": np.array(['y1_1', 'y1_1_iso1', 'y1_1_iso2', 'b2_1', 'b2_1_iso1', 'b2_1_iso2',
                                        'y2_1', 'y2_1_iso1', 'y2_1_iso2', 'b5-H2O_2', 'b5-H2O_2_iso1',
                                        'b5-H2O_2_iso2', 'b5_2', 'b5_2_iso1', 'b5_2_iso2'], dtype='<U13')
        },

            ("PEPT(Unimod:21)IDEK", 2.0): {
            "frags": all_frags[3],
            "spectrum": np.array([[1.46105528e+02, 5.00000000e-01],
                                    [1.47108335e+02, 3.72865011e-02],
                                    [1.48110245e+02, 3.26301469e-03],
                                    [2.26095357e+02, 1.00000000e+00],
                                    [2.27098373e+02, 1.18597767e-01],
                                    [2.28100371e+02, 1.46540604e-02],
                                    [2.75148121e+02, 6.00000000e-01],
                                    [2.76151024e+02, 8.05516867e-02],
                                    [2.77153048e+02, 1.11737793e-02],
                                    [6.17246194e+02, 1.00000000e-01],
                                    [6.17747704e+02, 2.96839456e-02],
                                    [6.18248917e+02, 6.31101747e-03],
                                    [6.35256758e+02, 4.00000000e-01],
                                    [6.35758270e+02, 1.18980163e-01],
                                    [6.36259466e+02, 2.61386496e-02]]),
            "ordered_frags": np.array(['y1_1', 'y1_1_iso1', 'y1_1_iso2', 'b2_1', 'b2_1_iso1', 'b2_1_iso2',
                                        'y2_1', 'y2_1_iso1', 'y2_1_iso2', 'b5-H2O_2', 'b5-H2O_2_iso1',
                                        'b5-H2O_2_iso2', 'b5_2', 'b5_2_iso1', 'b5_2_iso2'], dtype='<U13')
        },

        }

        for key in keys:
            self.compare_outputs(new_library_output[key], new_library_expected[key])


    def test_dif_num_iso(self):
        tag = read_json_to_massTag("tests/MassTags/", "PSMtag_5plex.json")
        new_library = {}

        keys = []
        all_frags = []

        #no tag
        key = ("PEPTIDEK", 2.0)
        keys.append(key)
        frags = {
            "y1_1": [mass.fast_mass(sequence="K", ion_type='y'), 0.5],
            "y2_1": [mass.fast_mass(sequence="EK", ion_type='y'), 0.6],
            "b2_1": [mass.fast_mass(sequence="PE", ion_type='b'), 1],
            "b5_2": [mass.fast_mass(sequence="PEPTI", ion_type='b'), 0.4],
            "b5-H2O_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')-mass.calculate_mass(formula='H2O'), 0.1],
        }
        all_frags.append(frags)
        new_library[key] = {}
        new_library[key]["frags"] = frags

        #one tag
        key = ("P(PSMtag_5plex-0)EPTIDEK", 2.0)
        keys.append(key)
        frags = {
            "y1_1": [mass.fast_mass(sequence="K", ion_type='y'), 0.5],
            "y2_1": [mass.fast_mass(sequence="EK", ion_type='y'), 0.6],
            "b2_1": [mass.fast_mass(sequence="PE", ion_type='b')+tag.mass, 1],
            "b5_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+tag.mass, 0.4],
            "b5-H2O_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+tag.mass-mass.calculate_mass(formula='H2O'), 0.1],
        }
        all_frags.append(frags)
        new_library[key] = {}
        new_library[key]["frags"] = frags

        #two tags
        key = ("P(PSMtag_5plex-0)EPTIDEK(PSMtag_5plex-0)", 2.0)
        keys.append(key)
        frags = {
            "y1_1": [mass.fast_mass(sequence="K", ion_type='y')+tag.mass, 0.5],
            "y2_1": [mass.fast_mass(sequence="EK", ion_type='y')+tag.mass, 0.6],
            "b2_1": [mass.fast_mass(sequence="PE", ion_type='b')+tag.mass, 1],
            "b5_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+tag.mass, 0.4],
            "b5-H2O_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+tag.mass-mass.calculate_mass(formula='H2O'), 0.1],
        }
        all_frags.append(frags)
        new_library[key] = {}
        new_library[key]["frags"] = frags

        #mod
        key = ("PEPT(Unimod:21)IDEK", 2.0)
        keys.append(key)
        frags = {
            "y1_1": [mass.fast_mass(sequence="K", ion_type='y'), 0.5],
            "y2_1": [mass.fast_mass(sequence="EK", ion_type='y'), 0.6],
            "b2_1": [mass.fast_mass(sequence="PE", ion_type='b'), 1],
            "b5_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+mass.calculate_mass(formula='H3PO4'), 0.4],
            "b5-H2O_2": [mass.fast_mass(sequence="PEPTI", ion_type='b')+mass.calculate_mass(formula='H3PO4')-mass.calculate_mass(formula='H2O'), 0.1],
        }
        all_frags.append(frags)
        new_library[key] = {}
        new_library[key]["frags"] = frags

        n_iso = 2

        new_library_output = iso_library_multi(SpectrumLibraryStore.from_dict(new_library),tag,n_iso,3)

        new_library_expected = {
            ("PEPTIDEK", 2.0): {
            "frags": all_frags[0],
            "spectrum": np.array([[1.46105528e+02, 5.00000000e-01],
                                [1.47108335e+02, 3.72865011e-02],
                                [2.26095357e+02, 1.00000000e+00],
                                [2.27098373e+02, 1.18597767e-01],
                                [2.75148121e+02, 6.00000000e-01],
                                [2.76151024e+02, 8.05516867e-02],
                                [5.19269299e+02, 1.00000000e-01],
                                [5.19770806e+02, 2.95581666e-02],
                                [5.37279863e+02, 4.00000000e-01],
                                [5.37781372e+02, 1.18477047e-01]]),
            "ordered_frags": np.array(['y1_1', 'y1_1_iso1', 'b2_1', 'b2_1_iso1',
                                        'y2_1', 'y2_1_iso1', 'b5-H2O_2', 'b5-H2O_2_iso1',
                                        'b5_2', 'b5_2_iso1'], dtype='<U13')
        },

            ("P(PSMtag_5plex-0)EPTIDEK", 2.0): {
            "frags": all_frags[1],
            "spectrum": np.array([[1.46105528e+02, 5.00000000e-01],
                                    [1.47108335e+02, 3.72865011e-02],
                                    [2.75148121e+02, 6.00000000e-01],
                                    [2.76151024e+02, 8.05516867e-02],
                                    [5.34211449e+02, 1.00000000e+00],
                                    [5.35214557e+02, 3.23570461e-01],
                                    [8.27385391e+02, 1.00000000e-01],
                                    [8.27886928e+02, 5.00554360e-02],
                                    [8.45395956e+02, 4.00000000e-01],
                                    [8.45897494e+02, 2.00466125e-01]]),
            "ordered_frags": np.array(['y1_1', 'y1_1_iso1', 'y2_1', 'y2_1_iso1',
                                        'b2_1', 'b2_1_iso1', 'b5-H2O_2', 'b5-H2O_2_iso1',
                                        'b5_2', 'b5_2_iso1'], dtype='<U13')
        },

            ("P(PSMtag_5plex-0)EPTIDEK(PSMtag_5plex-0)", 2.0): {
            "frags": all_frags[2],
            "spectrum": np.array([[4.54221620e+02, 5.00000000e-01],
                                    [4.55224686e+02, 1.39772848e-01],
                                    [5.34211449e+02, 1.00000000e+00],
                                    [5.35214557e+02, 3.23570461e-01],
                                    [5.83264213e+02, 6.00000000e-01],
                                    [5.84267272e+02, 2.03535303e-01],
                                    [8.27385391e+02, 1.00000000e-01],
                                    [8.27886928e+02, 5.00554360e-02],
                                    [8.45395956e+02, 4.00000000e-01],
                                    [8.45897494e+02, 2.00466125e-01]]),
            "ordered_frags": np.array(['y1_1', 'y1_1_iso1', 'b2_1', 'b2_1_iso1',
                                        'y2_1', 'y2_1_iso1', 'b5-H2O_2', 'b5-H2O_2_iso1',
                                        'b5_2', 'b5_2_iso1'], dtype='<U13')
        },

            ("PEPT(Unimod:21)IDEK", 2.0): {
            "frags": all_frags[3],
            "spectrum": np.array([[1.46105528e+02, 5.00000000e-01],
                                    [1.47108335e+02, 3.72865011e-02],
                                    [2.26095357e+02, 1.00000000e+00],
                                    [2.27098373e+02, 1.18597767e-01],
                                    [2.75148121e+02, 6.00000000e-01],
                                    [2.76151024e+02, 8.05516867e-02],
                                    [6.17246194e+02, 1.00000000e-01],
                                    [6.17747704e+02, 2.96839456e-02],
                                    [6.35256758e+02, 4.00000000e-01],
                                    [6.35758270e+02, 1.18980163e-01]]),
            "ordered_frags": np.array(['y1_1', 'y1_1_iso1', 'b2_1', 'b2_1_iso1',
                                        'y2_1', 'y2_1_iso1', 'b5-H2O_2', 'b5-H2O_2_iso1',
                                        'b5_2', 'b5_2_iso1'], dtype='<U13')
        },

        }

        for key in keys:
            self.compare_outputs(new_library_output[key], new_library_expected[key])
            





class Test_iso_layout():
    """The flat spectrum arrays must stay compact after isotope generation.

    _TargetView.__deepcopy__ and from_target_with_decoys both assume
    spectrum_lengths.sum() == len(spectrum_mz), and iso_library preallocates
    from frag_lengths * n_iso rather than measuring the output.
    """

    def build_library(self):
        library = {}
        for seq, charge in (("PEPTIDEK", 2.0), ("PEPTIDEKR", 2.0), ("ELVISK", 3.0)):
            library[(seq, charge)] = {"frags": {
                "y1_1": [mass.fast_mass(sequence=seq[-1:], ion_type='y'), 0.5],
                "b2_1": [mass.fast_mass(sequence=seq[:2], ion_type='b'), 1.0],
                "y2_1": [mass.fast_mass(sequence=seq[-2:], ion_type='y'), 0.6],
            }}
        return library

    @pytest.mark.parametrize("iso_func", [iso_library, partial(iso_library_multi, n_workers=3)],
                             ids=["iso_library", "iso_library_multi"])
    @pytest.mark.parametrize("n_iso", [2, 3])
    def test_layout_is_compact(self, iso_func, n_iso):
        store = iso_func(SpectrumLibraryStore.from_dict(self.build_library()), None, n_iso)

        assert store.spectrum_lengths.sum() == len(store.spectrum_mz)
        assert len(store.spectrum_int) == len(store.spectrum_mz)
        assert len(store.frag_names_data) == len(store.spectrum_mz)

        lengths = store.spectrum_lengths.astype(np.int64)
        assert np.array_equal(store.spectrum_offsets[1:], np.cumsum(lengths)[:-1])
        assert store.spectrum_offsets[0] == 0

    @pytest.mark.parametrize("iso_func", [iso_library, partial(iso_library_multi, n_workers=3)],
                             ids=["iso_library", "iso_library_multi"])
    @pytest.mark.parametrize("n_iso", [2, 3])
    def test_peak_count_is_exact(self, iso_func, n_iso):
        """Every fragment yields exactly n_iso peaks while the intensity cut is off."""
        store = iso_func(SpectrumLibraryStore.from_dict(self.build_library()), None, n_iso)

        for key in store:
            assert len(store[key]["spectrum"]) == len(store[key]["frags"]) * n_iso


def main():

   pass



if __name__ == "__main__":
    main()




class TestIsoLibraryKernel:
    """iso_library_multi (per-peptide kernel, threads) gives exactly what
    iso_library (gen_isotopes_dict per fragment) gives for fragments without
    neutral losses, across several chunks and threads."""

    @staticmethod
    def _library(n=2500):
        rng = np.random.default_rng(0)
        aas = list("ACDEFGHIKLMNPQRSTVWY")
        lib = {}
        while len(lib) < n:
            pep = "".join(rng.choice(aas, rng.integers(7, 15))) + "K"
            seq = "(PSMtag_5plex-0)" + pep + "(PSMtag_5plex-0)" if rng.random() < 0.5 else pep
            frags = {"y1_1": [mass.fast_mass(sequence="K", ion_type='y'), 0.5],
                     "y3_1": [mass.fast_mass(sequence=pep[-3:], ion_type='y'), 0.8],
                     "b3_1": [mass.fast_mass(sequence=pep[:3], ion_type='b'), 1.0],
                     "b5_2": [mass.fast_mass(sequence=pep[:5], ion_type='b', charge=2), 0.4]}
            lib[(seq, float(rng.integers(2, 4)))] = {"frags": frags}
        return lib

    def test_matches_per_fragment_path(self):
        lib = self._library()
        tag = read_json_to_massTag("tests/MassTags/", "PSMtag_5plex.json")
        kernel = iso_library_multi(SpectrumLibraryStore.from_dict(lib), tag, 3, 3)
        exact = iso_library(SpectrumLibraryStore.from_dict(lib), tag, 3)
        for field in ("spectrum_mz", "spectrum_int", "frag_names_data",
                      "spectrum_offsets", "spectrum_lengths"):
            assert np.array_equal(getattr(kernel, field), getattr(exact, field)), field
