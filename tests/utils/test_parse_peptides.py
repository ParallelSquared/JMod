"""
Tests for functions in parse_peptides.py
"""
import pytest
from unittest.mock import Mock, patch
import numpy as np
import math

from src.utils.errors import JModError
import src.config as config
from src.constants import diann_mods as MODS


# Import the functions we want to test
from src.utils.parse_peptides import (
    change_seq, convert_prec_mz, convert_frags, parse_peptide, extract_mod, split_frag_name,
    untag_sequences, split_nterm, decoy_permutation, tag_site_residues, il_form
)
from src.mass_tags import available_tags
import random
import re

class TestChangeSeq:
    """Test cases for the change_seq function"""
    
    def test_change_seq_diann_simple(self):
        """Test change_seq with DIANN rules on simple sequences"""
        # Test simple sequence
        result = change_seq("PEPTIDE", "diann")
        assert result == "LDLSVED"
        
        # Test with single amino acid
        result = change_seq("A", "diann")
        assert result == "L"
        
        # Test with all unique conversions
        result = change_seq("GAVLIFMPWSTCYHKRQEND", "diann")
        assert result == "LLLVVLLLLTSSSSLLNDQE"
    
    def test_change_seq_reverse_simple(self):
        """Test change_seq with reverse rules"""
        # Test simple reversal - reverses all but last AA
        result = change_seq("PEPTIDE", "rev")
        assert result == "DITPEPE"  # Reverses PEPTID, keeps E at end
        
        # Test with two amino acids
        result = change_seq("KR", "rev")
        assert result == "KR"  # K reversed is K, R stays at end
        
        # Test with single amino acid
        result = change_seq("A", "rev")
        assert result == "A"
    
    def test_convert_frags_shuffle_masses(self):
        """Test that fragment m/z values are correctly recomputed after shuffle."""
        from src.utils.chem import mass as pmass

        seq = "AAAEQAISVR"
        frags = {
            'b3_1': [214.1186178209, 0.5],
            'y3_1': [361.21939449133, 0.5],
            'y7_1': [802.44174284642, 1.0],
        }
        result = convert_frags(seq, frags, MODS, "shuffle")

        # Get the shuffled sequence to verify masses independently
        shuffled = change_seq(seq, "shuffle")
        shuffled_tokens = parse_peptide(shuffled)
        unmod = [t[0] for t in shuffled_tokens]

        # Verify each fragment mass against direct computation
        for frag_key, (mz, intensity) in result.items():
            frag_type, frag_idx, loss, frag_z = split_frag_name(frag_key)
            if frag_type == "b":
                expected = pmass.fast_mass(unmod[:frag_idx], "b", int(frag_z))
            else:
                expected = pmass.fast_mass(unmod[-frag_idx:], "y", int(frag_z))
            assert abs(mz - expected) < 1e-6, f"{frag_key}: {mz} != {expected}"
            # Intensities must be preserved
            assert intensity == frags[frag_key][1]

    # def test_convert_frags_shuffle_tagged_channel_delta(self):
    #     """Test that tagged shuffle produces correct mass deltas between channels.

    #     For each fragment, the m/z difference between channels should equal
    #     (n_tags_in_fragment * channel_delta) / charge.
    #     """
    #     from src.mass_tags import massTag

    #     tag = massTag(
    #         rules="nK",
    #         base_mass=140.0949630177,
    #         delta=[0.0, 4.0070994, 8.0141988132],
    #         channel_names=["0", "4", "8"],
    #         name="mTRAQ",
    #     )

    #     base_seq = "KPEPTIKR"
    #     frags = {
    #         'b3_1': [1.0, 0.5],  # dummy m/z — will be recomputed
    #         'y3_1': [1.0, 0.5],
    #         'y6_1': [1.0, 1.0],
    #     }

    #     # Build tagged sequences for channels 0 and 4
    #     tagged_0 = "K(mTRAQ-0)PEPTIK(mTRAQ-0)R"
    #     tagged_4 = "K(mTRAQ-4)PEPTIK(mTRAQ-4)R"

    #     result_0 = convert_frags(tagged_0, frags, "shuffle", tag=tag)
    #     result_4 = convert_frags(tagged_4, frags, "shuffle", tag=tag)

    #     # Tags stay at their original positions (0 and 6) after shuffle,
    #     # NOT recomputed from nK rules on the shuffled sequence.
    #     # Original: K(mTRAQ)PEPTIK(mTRAQ)R → tags at positions 0 and 6
    #     tag_positions = np.zeros(len(base_seq))
    #     tag_positions[0] = 1  # n-term K
    #     tag_positions[6] = 1  # second K
    #     n_tags_n = np.cumsum(tag_positions, dtype=int)
    #     n_tags_c = np.cumsum(tag_positions[::-1], dtype=int)

    #     channel_delta = 4.0070994  # delta between channel 0 and 4

    #     for frag_key in frags:
    #         frag_type, frag_idx, loss, frag_z = split_frag_name(frag_key)
    #         if frag_type in "abc":
    #             n_tags = n_tags_n[frag_idx - 1]
    #         else:
    #             n_tags = n_tags_c[frag_idx - 1]

    #         expected_delta = (n_tags * channel_delta) / int(frag_z)
    #         actual_delta = result_4[frag_key][0] - result_0[frag_key][0]
    #         assert abs(actual_delta - expected_delta) < 1e-6, (
    #             f"{frag_key}: delta {actual_delta} != expected {expected_delta} "
    #             f"(n_tags={n_tags})"
    #         )

    def test_change_seq_shuffle_preserves_mods(self):
        """Test that non-tag modifications stay attached to their AA after shuffle."""
        seq = "PEC(+57.02)PTIM(+15.99)R"
        result = change_seq(seq, "shuffle")
        tokens = parse_peptide(result)

        # C-term R stays fixed
        assert tokens[-1] == "R"

        # Every C must still carry (+57.02), every M must still carry (+15.99)
        for token in tokens:
            if token[0] == "C":
                assert "(+57.02)" in token, f"C lost its mod: {token}"
            if token[0] == "M":
                assert "(+15.99)" in token, f"M lost its mod: {token}"

        # Composition of bare AAs must be preserved
        orig_tokens = parse_peptide(seq)
        assert sorted(t[0] for t in tokens) == sorted(t[0] for t in orig_tokens)

    def test_change_seq_shuffle_deterministic(self):
        """Test that shuffle produces the same result on repeated calls."""
        r1 = change_seq("PEPTIDE", "shuffle")
        r2 = change_seq("PEPTIDE", "shuffle")
        assert r1 == r2
        assert r1 != "PEPTIDE"

    def test_change_seq_invalid_rules(self):
        """Test change_seq with invalid rules raises JModError"""
        with pytest.raises(JModError, match="Unavailable rules selected"):
            change_seq("PEPTIDE", "invalid_rule")
        
        with pytest.raises(JModError, match="Unavailable rules selected"):
            change_seq("PEPTIDE", None)
    
    def test_change_seq_with_tags(self):
        """Test change_seq with tagged sequences: the N-terminal tag stays in front"""

        mock_tag = Mock()
        mock_tag.name = "mTRAQ"

        # Test with tagged sequence
        result = change_seq("(mTRAQ)KPEPTIDE", "diann", tag=mock_tag)
        assert result == "(mTRAQ)LLDLSVED"

        # Test reverse with tags
        result = change_seq("(mTRAQ)KPEPTIDE", "rev", tag=mock_tag)
        assert result == "(mTRAQ)DITPEPKE"

        result = change_seq("(mTRAQ)PEK(mTRAQ)PTIDER", "rev", tag=mock_tag)
        assert result == "(mTRAQ)EDITPK(mTRAQ)EPR"

        result = change_seq("(mTRAQ)K(mTRAQ)EK(mTRAQ)PTIDER", "rev", tag=mock_tag)
        assert result == "(mTRAQ)EDITPK(mTRAQ)EK(mTRAQ)R"

        result = change_seq("(mTRAQ)PEPTIDEK(mTRAQ)K(mTRAQ)", "rev", tag=mock_tag)
        assert result == "(mTRAQ)K(mTRAQ)EDITPEPK(mTRAQ)"

        result = change_seq("(mTRAQ)C(UniMod:4)EPTIDER", "rev", tag=mock_tag)
        assert result == "(mTRAQ)EDITPEC(UniMod:4)R"

        #test rev_nc with tags
        result = change_seq("(mTRAQ)KPEPTIDE", "rev_nc", tag=mock_tag)
        assert result == "(mTRAQ)KDITPEPE"

        result = change_seq("(mTRAQ)PEK(mTRAQ)PTIDER", "rev_nc", tag=mock_tag)
        assert result == "(mTRAQ)PEDITPK(mTRAQ)ER"

        result = change_seq("(mTRAQ)K(mTRAQ)EK(mTRAQ)PTIDER", "rev_nc", tag=mock_tag)
        assert result == "(mTRAQ)K(mTRAQ)EDITPK(mTRAQ)ER"

        result = change_seq("(mTRAQ)PEPTIDEK(mTRAQ)K(mTRAQ)", "rev_nc", tag=mock_tag)
        assert result == "(mTRAQ)PK(mTRAQ)EDITPEK(mTRAQ)"

        result = change_seq("(mTRAQ)C(UniMod:4)EPTIDER", "rev_nc", tag=mock_tag)
        assert result == "(mTRAQ)C(UniMod:4)EDITPER"

        #test shuffle with tags
        result = change_seq("(mTRAQ)KPEPTIDE", "shuffle", tag=mock_tag)
        assert result == "(mTRAQ)ETIPPKDE"

        result = change_seq("(mTRAQ)PEK(mTRAQ)PTIDER", "shuffle", tag=mock_tag)
        assert result == "(mTRAQ)TPEK(mTRAQ)EPIDR"

        result = change_seq("(mTRAQ)K(mTRAQ)EK(mTRAQ)PTIDER", "shuffle", tag=mock_tag)
        assert result == "(mTRAQ)EPK(mTRAQ)DETK(mTRAQ)IR"

        result = change_seq("(mTRAQ)PEPTIDEK(mTRAQ)K(mTRAQ)", "shuffle", tag=mock_tag)
        assert result == "(mTRAQ)K(mTRAQ)PTIEDPEK(mTRAQ)"

        result = change_seq("(mTRAQ)C(UniMod:4)EPTIDER", "shuffle", tag=mock_tag)
        assert result == "(mTRAQ)EDC(UniMod:4)IPTER"
        
    def test_change_seq_invalid_aa_keyerror(self):
        """Test that change_seq raises KeyError for unknown amino acids with diann rules"""
        with pytest.raises(KeyError, match="'X'"):
            change_seq("PQRSTVWXY", "diann")

    def test_change_seq_list_input(self):
       """Test change_seq with list input instead of string"""
       # Create a list that mimics parsed peptide
       seq_list = ['P', 'E', 'P', 'T', 'I', 'D', 'E']
       result = change_seq(seq_list, "diann")
       assert result == "LDLSVED"


class TestPrecMz:
    """Test cases for calculating precursor m/z ratios function"""
    def test_convert_prec_mz(self):
        """Test converting precursor m/z ratios"""
        # Test with a simple m/z value
        #Get precursor m/zs from Skyline for testing purposes 
        result = convert_prec_mz("PEPTIDE", 2)
        assert abs(result - 400.68725848012497) < 1e-6

        #Since no mods dict is specified the mod is ignored 
        result = convert_prec_mz("PEPTIDE(mTRAQ-0)", 2)
        assert abs(result - 400.68725848012497) < 1e-6

        result = convert_prec_mz("PEC(UniMod:4)TIDE", 2, {"UniMod:4": 57.021464})
        assert abs(result - 432.176201) < 1e-6

        #Now includes the mod mass 
        result = convert_prec_mz("PEPTIDE(mTRAQ-0)", 2, {"mTRAQ-0": 144.102063})
        assert abs(result - 400.68725848012497 - 144.102063/2) < 1e-6
        seq = 'AAAEQAISVR'
        frags = {
                        'b3_1': [214.1186178209, 0.48869178],
                        'b4_1': [343.16121090887, 0.29596102],
                        'b5_1': [471.21978841415, 0.13230422],
                        'b6_1': [542.25690219886, 0.1957216],
                        'y3_1': [361.21939449133, 0.51684165],
                        'y4_1': [474.30345846846, 0.22480424],
                        'y5_1': [545.34057225317, 0.35331511],
                        'y6_1': [673.39914975845, 0.5639957],
                        'y7_1': [802.44174284642, 1.0],
                        'y8_1': [873.47885663113, 0.8503218],
                        'y9_1': [944.51597041584, 0.49269193]
                    }
        expected_new_frags = {
            'b3_1': [300.19178276116, 0.48869178],
            'b4_1': [371.22889654587004, 0.29596102],
            'b5_1': [499.28747405115, 0.13230422],
            'b6_1': [628.3300671391199, 0.1957216],
            'y3_1': [317.19317974349, 0.51684165],
            'y4_1': [388.2302935282, 0.22480424],
            'y5_1': [517.2728866161699, 0.35331511],
            'y6_1': [645.3314641214499, 0.5639957],
            'y7_1': [716.3685779061599, 1.0],
            'y8_1': [829.4526418832899, 0.8503218],
            'y9_1': [916.4846702875599, 0.49269193]
        }
        
        result = convert_frags(seq, frags, MODS, "rev")
        expected = expected_new_frags

        for key in result:
            assert math.isclose(result[key][0], expected[key][0], rel_tol=1e-5, abs_tol=1e-8)
            assert math.isclose(result[key][1], expected[key][1], rel_tol=1e-5, abs_tol=1e-8)


class TestParsePeptide:
    """Test cases for the parse_peptide function"""
    
    def test_parse_simple_sequence(self):
        """Test parsing simple peptide sequences"""
        result = parse_peptide("PEPTIDE")
        assert result == ['P', 'E', 'P', 'T', 'I', 'D', 'E']
    
    def test_parse_with_modifications(self):
        """Test parsing peptides with modifications"""
        result = parse_peptide("PEP(+79.97)TIDE")
        assert result == ['P', 'E', 'P(+79.97)', 'T', 'I', 'D', 'E']
        
        result = parse_peptide("K(mTRAQ)PEPTIDE(+15.99)R")
        assert result == ['K(mTRAQ)', 'P', 'E', 'P', 'T', 'I', 'D', 'E(+15.99)', 'R']
    
    def test_parse_with_square_brackets(self):
        """Test parsing peptides with square bracket modifications"""
        result = parse_peptide("PEP[+80]TIDE")
        assert result == ['P', 'E', 'P[+80]', 'T', 'I', 'D', 'E']
    
    def test_parse_empty_string(self):
        """Test parsing empty string"""
        result = parse_peptide("")
        assert result == []
    
    def test_parse_single_amino_acid(self):
        """Test parsing single amino acid"""
        result = parse_peptide("A")
        assert result == ['A']
        
        result = parse_peptide("A(+15.99)")
        assert result == ['A(+15.99)']

class TestExtractMod:
    """Test cases for the extract_mod function"""
    
    def test_extract_mod_simple(self):
        """Test extracting modifications from amino acids"""
        result = extract_mod("K(mTRAQ)")
        assert result == ["(mTRAQ)"]
        
        result = extract_mod("E(+15.99)")
        assert result == ["(+15.99)"]

        result = extract_mod("K(mTRAQ)(+42)")
        assert result == ['(mTRAQ)', '(+42)']
    
    def test_extract_mod_no_modification(self):
        """Test extracting from unmodified amino acid"""
        result = extract_mod("K")
        assert result == []
    
    def test_extract_mod_square_brackets(self):
        """Test extracting square bracket modifications"""
        result = extract_mod("C[+57.02]")
        assert result == ["[+57.02]"]

class TestSplitFragName:
    """Test cases for the split_frag_name function"""
    
    def test_split_simple_fragment(self):
        """Test splitting simple fragment names without neutral losses"""
        # b-ion examples
        frag_type, frag_idx, loss, frag_z = split_frag_name("b5_2")
        assert frag_type == "b"
        assert frag_idx == 5
        assert loss == ""
        assert frag_z == "2"
        
        # y-ion examples
        frag_type, frag_idx, loss, frag_z = split_frag_name("y10_1")
        assert frag_type == "y"
        assert frag_idx == 10
        assert loss == ""
        assert frag_z == "1"
    
    def test_split_fragment_with_loss(self):
        """Test splitting fragment names with neutral losses"""
        # Water loss
        frag_type, frag_idx, loss, frag_z = split_frag_name("y10-H2O_1")
        assert frag_type == "y"
        assert frag_idx == 10
        assert loss == "H2O"
        assert frag_z == "1"
        
        # Ammonia loss
        frag_type, frag_idx, loss, frag_z = split_frag_name("b3-NH3_2")
        assert frag_type == "b"
        assert frag_idx == 3
        assert loss == "NH3"
        assert frag_z == "2"
        
    def test_split_fragment_various_ion_types(self):
        """Test various fragment ion types (a, b, c, x, y, z)"""
        # a-ion
        frag_type, frag_idx, loss, frag_z = split_frag_name("a3_1")
        assert frag_type == "a" and frag_idx == 3
        
        # b-ion
        frag_type, frag_idx, loss, frag_z = split_frag_name("b3_1")
        assert frag_type == "b" and frag_idx == 3
        
        # c-ion
        frag_type, frag_idx, loss, frag_z = split_frag_name("c3_1")
        assert frag_type == "c" and frag_idx == 3
        
        # x-ion
        frag_type, frag_idx, loss, frag_z = split_frag_name("x3_1")
        assert frag_type == "x" and frag_idx == 3
        
        # y-ion
        frag_type, frag_idx, loss, frag_z = split_frag_name("y7_2")
        assert frag_type == "y" and frag_idx == 7
        
        # z-ion
        frag_type, frag_idx, loss, frag_z = split_frag_name("z5_1")
        assert frag_type == "z" and frag_idx == 5
    
    def test_split_fragment_various_charges(self):
        """Test fragments with different charge states"""
        # Charge 1
        frag_type, frag_idx, loss, frag_z = split_frag_name("b5_1")
        assert frag_z == "1"
        
        # Charge 2
        frag_type, frag_idx, loss, frag_z = split_frag_name("y8_2")
        assert frag_z == "2"
        
        # Charge 3
        frag_type, frag_idx, loss, frag_z = split_frag_name("b12_3")
        assert frag_z == "3"
        
        # Higher charges
        frag_type, frag_idx, loss, frag_z = split_frag_name("y15_4")
        assert frag_z == "4"
    
    def test_split_fragment_edge_cases(self):
        """Test edge cases and potential problem inputs"""
        # Minimum index
        frag_type, frag_idx, loss, frag_z = split_frag_name("b1_1")
        assert frag_idx == 1
        
        # Loss with special characters (if supported)
        frag_type, frag_idx, loss, frag_z = split_frag_name("y5-98_1")
        assert loss == "98"  # Numeric loss (like -98 Da)


class TestUntagSequences:
    """Test cases for the untag_sequences function"""

    def test_mass_tag_labels_are_removed_wherever_they_are(self):
        seqs = ["(mTRAQ-0)PEPTIDEK(mTRAQ-0)", "(mTRAQ-8)ELVISK(mTRAQ-8)"]
        assert untag_sequences(seqs, available_tags["mTRAQ"], None) == ["PEPTIDEK", "ELVISK"]

    def test_mass_tag_and_SILAC_labels_are_both_removed(self):
        seqs = ["(mTRAQ-4)PEPTIDEK(mTRAQ-4)(K_6C13-6)"]
        assert untag_sequences(seqs, available_tags["mTRAQ"], available_tags["K_6C13"]) == ["PEPTIDEK"]

    def test_other_modifications_are_kept(self):
        seqs = ["(mTRAQ-0)PEPC(UniMod:4)TIDEK(mTRAQ-0)"]
        assert untag_sequences(seqs, available_tags["mTRAQ"], None) == ["PEPC(UniMod:4)TIDEK"]

    def test_without_tags_the_sequences_are_unchanged(self):
        assert untag_sequences(["PEPTIDEK(mTRAQ-0)"], None, None) == ["PEPTIDEK(mTRAQ-0)"]



class TestNTerminalModifications:
    """N-terminal modifications are written in front of the first residue."""

    def test_split_nterm_separates_the_leading_modifications(self):
        assert split_nterm("(UniMod:1)(mTRAQ-0)PEPTIDEK(mTRAQ-0)") == ("(UniMod:1)(mTRAQ-0)", "PEPTIDEK(mTRAQ-0)")
        assert split_nterm("PEPTIDEK") == ("", "PEPTIDEK")

    def test_parse_peptide_adds_them_to_the_first_residue(self):
        assert parse_peptide("(mTRAQ)K(mTRAQ)PEK") == ["K(mTRAQ)(mTRAQ)", "P", "E", "K"]

    @pytest.mark.parametrize("rules, expected", [
        ("rev", "(UniMod:1)EDITPEPK"),
        ("rev_nc", "(UniMod:1)PEDITPEK"),
        ("shuffle", "(UniMod:1)PPEETDIK"),
    ])
    def test_decoys_keep_them_at_the_N_terminus(self, rules, expected):
        assert change_seq("(UniMod:1)PEPTIDEK", rules) == expected


# ---- 'rev_tag' decoys: the mass tag kept at its positions ----


@pytest.fixture
def tag():
    t = Mock()
    t.name = "mTRAQ"
    return t


def _tagged_positions(seq, tag_name):
    """Body positions carrying the tag, and whether the N-terminus does."""
    nterm, body = split_nterm(seq)
    toks = parse_peptide(body)
    return ([i for i, t in enumerate(toks) if f"({tag_name}" in t],
            f"({tag_name}" in nterm, len(toks))


def _tags_per_ion(seq, tag_name):
    """Tag count on every b ion (prefix) and y ion (suffix)."""
    pos, nterm, n = _tagged_positions(seq, tag_name)
    b = [int(nterm) + sum(1 for p in pos if p < k) for k in range(1, n)]
    y = [sum(1 for p in pos if p >= n - k) for k in range(1, n)]
    return b, y


@pytest.mark.parametrize("target, expected", [
    # penultimate tagged K: stays put (under 'rev' it moves to the N-terminus)
    ("(mTRAQ)PEPTIDEK(mTRAQ)K(mTRAQ)", "(mTRAQ)EDITPEPK(mTRAQ)K(mTRAQ)"),
    ("(mTRAQ)PEPTIDEK(mTRAQ)R", "(mTRAQ)EDITPEPK(mTRAQ)R"),
    # internal tagged K keeps its index; the untagged residues reverse around it
    ("(mTRAQ)PEK(mTRAQ)PTIDER", "(mTRAQ)EDK(mTRAQ)ITPEPR"),
    # N-terminal tagged K
    ("(mTRAQ)K(mTRAQ)LIQNELR", "(mTRAQ)K(mTRAQ)LENQILR"),
    # other mods travel with their residue, as under 'rev'
    ("(mTRAQ)C(UniMod:4)EPTIDEK(mTRAQ)", "(mTRAQ)EDITPEC(UniMod:4)K(mTRAQ)"),
])
def test_rev_tag_examples(tag, target, expected):
    assert change_seq(target, "rev_tag", tag=tag) == expected


def test_rev_moves_a_penultimate_tag_to_the_n_terminus(tag):
    """The case rev_tag exists for: under 'rev' the tag changes ion series."""
    t = "(mTRAQ)PEPTIDEK(mTRAQ)K(mTRAQ)"
    d = change_seq(t, "rev", tag=tag)
    assert d == "(mTRAQ)K(mTRAQ)EDITPEPK(mTRAQ)"
    assert _tags_per_ion(d, "mTRAQ") != _tags_per_ion(t, "mTRAQ")


def test_every_ion_carries_the_same_number_of_tags(tag):
    rng = random.Random(0)
    aas = "ACDEFGHILMNPQRSTVWY"
    for _ in range(500):
        n = rng.randint(4, 20)
        body = [rng.choice(aas + "KK") for _ in range(n - 1)] + [rng.choice("KR")]
        seq = "(mTRAQ)" + "".join(a + ("(mTRAQ)" if a == "K" else "") for a in body)
        decoy = change_seq(seq, "rev_tag", tag=tag)
        assert _tags_per_ion(decoy, "mTRAQ") == _tags_per_ion(seq, "mTRAQ"), (seq, decoy)
        # same residue composition: it is a permutation
        strip = lambda s: re.sub(r"\(.*?\)", "", s)
        assert sorted(strip(decoy)) == sorted(strip(seq))


def test_without_a_tag_rev_tag_is_rev():
    for seq in ["PEPTIDEK", "PEPTIDEKK", "C(UniMod:4)EPTIDER", "KLIQNELR"]:
        assert change_seq(seq, "rev_tag") == change_seq(seq, "rev")
        toks = parse_peptide(seq)
        assert decoy_permutation(toks, "rev_tag") == decoy_permutation(toks, "rev")


def test_columnar_decoys_match_change_seq_and_keep_tag_masses():
    """The library's columnar decoy builder gives the same decoy sequences as
    change_seq, and its decoy fragment m/z differ from the target's only by
    residue masses -- never by a tag mass."""
    from src.utils.chem import mass
    from src.mass_tags import read_json_to_massTag
    from src.models.spec_lib.library_store import SpectrumLibraryStore
    from src.models.spec_lib.spec_lib import create_decoy_lib
    from tests.models.spec_lib.test_spec_lib import _entry

    one = read_json_to_massTag("tests/MassTags", "test_one_channel.json")
    t = "(test_one_channel-0)"
    tm = one.mass_dict["test_one_channel-0"]
    b = lambda s, n_tags: mass.fast_mass(sequence=s, ion_type='b', charge=1) + n_tags * tm
    y = lambda s, n_tags: mass.fast_mass(sequence=s, ion_type='y', charge=1) + n_tags * tm
    seqs = {
        # penultimate tagged K
        f"{t}PEPTIDEK{t}K{t}": ("PEPTIDEKK", {'b3_1': [b("PEP", 1), 1.0], 'b5_1': [b("PEPTI", 1), 0.8],
                                              'y2_1': [y("KK", 2), 0.9], 'y4_1': [y("DEKK", 2), 0.5]}),
        # internal tagged K
        f"{t}PEK{t}PTIDER": ("PEKPTIDER", {'b2_1': [b("PE", 1), 0.7], 'b4_1': [b("PEKP", 2), 1.0],
                                            'y3_1': [y("DER", 0), 0.6], 'y6_1': [y("PTIDER", 0), 0.4],
                                            'y7_1': [y("KPTIDER", 1), 0.3]}),
    }
    d = {(s, 2.0): _entry(s, plain, 500.0, 2.0, frags) for s, (plain, frags) in seqs.items()}
    combined = create_decoy_lib(SpectrumLibraryStore.from_dict(d), rules="rev_tag", mods=MODS, tag=one)

    for s, (plain, frags) in seqs.items():
        dseq = change_seq(s, "rev_tag", tag=one)
        assert (dseq, 2.0) in combined, f"decoy {dseq} missing"
        dplain = re.sub(r"\(.*?\)", "", dseq)
        dfrags = combined[(dseq, 2.0)]["frags"]
        for code, (mz, _) in frags.items():
            kind, k = code[0], int(code[1:code.index("_")])
            if kind == "b":
                residue_shift = (mass.fast_mass(sequence=dplain[:k], ion_type='b', charge=1)
                                 - mass.fast_mass(sequence=plain[:k], ion_type='b', charge=1))
            else:
                residue_shift = (mass.fast_mass(sequence=dplain[-k:], ion_type='y', charge=1)
                                 - mass.fast_mass(sequence=plain[-k:], ion_type='y', charge=1))
            assert dfrags[code][0] == pytest.approx(mz + residue_shift, abs=1e-4), (s, code)


# ---- an untagged library tagged after its decoys are made ----


def _random_tagged(rng, tag_name="mTRAQ"):
    """A random tagged peptide, (tagged, untagged): N-terminus and every K
    tagged, ending in K or R."""
    body = [rng.choice("ACDEFGHILMNPQRSTVWYKK") for _ in range(rng.randint(3, 19))] + [rng.choice("KR")]
    t = f"({tag_name})"
    return t + "".join(a + (t if a == "K" else "") for a in body), "".join(body)


def test_tag_sites_give_an_untagged_sequence_the_tagged_decoy(tag):
    """prepare_library makes decoys before tagging an untagged library: with
    the tag's sites, rev_tag gives the decoy it gives the tagged sequence."""
    tag.rules = "nK"
    rng = random.Random(1)
    for _ in range(500):
        tagged, untagged = _random_tagged(rng)
        expected = re.sub(r"\(mTRAQ\)", "", change_seq(tagged, "rev_tag", tag=tag))
        assert change_seq(untagged, "rev_tag", tag_sites=tag_site_residues(tag)) == expected, untagged


def test_tag_site_residues():
    tag = Mock(rules="nK")
    assert tag_site_residues(tag) == "K"
    assert tag_site_residues(None) == ""


def test_il_form_reads_isoleucine_residues_as_leucine():
    assert il_form("PEPTIDEK") == "PEPTLDEK"
    assert il_form("PEPTLDEK") == "PEPTLDEK"
    # not inside a modification
    assert il_form("(SILAC-I)PEPTIDEK(SILAC-K8)") == "(SILAC-I)PEPTLDEK(SILAC-K8)"


def test_columnar_decoys_of_an_untagged_library_keep_the_tag_sites():
    """The columnar builder, given an untagged library and the tag's sites,
    makes the same decoys as change_seq does with them, and these are the
    tagged library's decoys with the tag removed."""
    from src.mass_tags import read_json_to_massTag
    from src.models.spec_lib.library_store import SpectrumLibraryStore
    from src.models.spec_lib.spec_lib import create_decoy_lib
    from tests.models.spec_lib.test_spec_lib import _entry

    one = read_json_to_massTag("tests/MassTags", "test_one_channel.json")
    frags = {'y2_1': [300.0, 1.0], 'b2_1': [250.0, 0.5]}
    plain = ["PEPTIDEKK", "PEKPTIDER", "SKENAFK", "KLIQNELR", "AAKLGFK"]
    d = {(s, 2.0): _entry(s, s, 500.0, 2.0, frags) for s in plain}
    combined = create_decoy_lib(SpectrumLibraryStore.from_dict(d), rules="rev_tag", mods=MODS,
                                tag_sites=tag_site_residues(one))
    decoys = {k[0] for k in combined.keys()} - set(plain)
    assert decoys == {change_seq(s, "rev_tag", tag_sites="K") for s in plain}
    # SKENAFK keeps its internal K at index 1 (rev would give FANEKSK)
    assert "FKANESK" in decoys and "FANEKSK" not in decoys


def test_a_decoy_that_is_an_IL_twin_of_a_target_is_dropped():
    """The same mass and fragments as a target: not a decoy."""
    from src.models.spec_lib.library_store import SpectrumLibraryStore
    from src.models.spec_lib.spec_lib import create_decoy_lib
    from tests.models.spec_lib.test_spec_lib import _entry

    frags = {'y2_1': [300.0, 1.0], 'b2_1': [250.0, 0.5]}
    # LEDITPEPK reverses to PEPTIDELK, PEPTLDELK with I read as L, and the
    # other way round; SAMPLER's decoy, ELPMASR, collides with nothing
    plain = ["LEDITPEPK", "PEPTLDELK", "SAMPLER"]
    d = {(s, 2.0): _entry(s, s, 500.0, 2.0, frags) for s in plain}
    combined = create_decoy_lib(SpectrumLibraryStore.from_dict(d), rules="rev", mods=MODS)
    assert {k[0] for k in combined.keys()} - set(plain) == {"ELPMASR"}
