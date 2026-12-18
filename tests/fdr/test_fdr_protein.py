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

import numpy as np
import pandas as pd
import pytest

from src.fdr import fdr_protein
from src.fdr.fdr_protein import protein_channel_qvalues, protein_fdr, protein_groups


        
def test_protein_fdr_minimal(monkeypatch, tmp_path):
    df = pd.DataFrame({
        "file_name": ["A", "A"],
        "channel": [1, 1],
        "silac_channel": [0, 0],
        "Qvalue": [0.005, 0.005],
        "PredVal": [0.9, 0.8],
        "is_decoy": [False, True],
        "protein": ["P1", "DECOY_P1"],
        "untag_prec": ["p1", "p2"],
        "untag_seq": ["P1SEQ", "P2SEQ"],
    })

    out = protein_fdr(df, fdr_threshold=0.01)

    assert isinstance(out, pd.DataFrame)
    assert "Protein_Qvalue" in out.columns  # main thing it produces
    assert out.shape[0] == 2  # still same number of rows


def test_protein_fdr_ranks_by_the_plex_set_when_there_is_one():
    # each protein by its best plex set: every channel of a set has its PredVal and Qvalue
    df = pd.DataFrame({"file_name": "A", "channel": [0, 4, 0], "silac_channel": np.nan,
                       "Qvalue": [0.001, 0.001, 0.5], "PredVal": [0.9, 0.9, 0.2],
                       "is_decoy": [False, False, True], "protein": ["P1", "P1", "P1"],
                       "untag_prec": ["p1", "p1", "d1"], "untag_seq": ["P1SEQ", "P1SEQ", "D1SEQ"]})
    out = protein_fdr(df, fdr_threshold=0.01)
    # the decoy set fails its Qvalue, so only the target group is ranked: 1 / 1;
    # the q-value is on the target rows only
    assert out["Protein_Qvalue"].tolist()[:2] == pytest.approx([1.0, 1.0])
    assert np.isnan(out["Protein_Qvalue"].iloc[2])


class TestProteinChannelQvalues:
    """Whether a protein is in a channel: its best precursor in the channel,
    each real channel ranked against the decoy channel, from the ChannelScore
    the channel FDR put on the IDs."""

    @staticmethod
    def _ids():
        # P1 has two precursors in channel 0: its best, 0.9, counts.  Channel 20
        # is the decoy channel; the library decoy and P3 were not scored
        return pd.DataFrame({
            "protein_group": ["P1", "P1", "P1", "P1", "P2", "P2", "P2", "P1", "P3"],
            "channel": [0, 0, 4, 20, 0, 4, 20, 0, 0],
            "is_decoy_channel": [False, False, False, True, False, False, True, False, False],
            "is_decoy": [False, False, False, False, False, False, False, True, False],
            "ChannelScore": [0.2, 0.9, 0.1, 0.5, 0.8, 0.7, 0.3, np.nan, np.nan]},
            index=range(10, 19))

    def test_each_channel_against_the_decoy_channel(self):
        q = protein_channel_qvalues(self._ids())
        assert list(q.index) == list(range(10, 19))
        # channel 0: P1 0.9 T, P2 0.8 T, then the decoy channel's 0.5, 0.3: 1/2 for both
        # channel 4: P2 0.7 T, 0.5 D, 0.3 D, P1 0.1 T: 1/1, 2/1, 3/1, 3/2, the lowest from below
        assert q.loc[[10, 11, 14]].tolist() == pytest.approx([0.5, 0.5, 0.5])
        assert q.loc[[12, 15]].tolist() == pytest.approx([1.5, 1.0])
        # the decoy channel, a library decoy (its target's protein name), a protein not scored
        assert q.loc[[13, 16, 17, 18]].isna().all()

    def test_nothing_fitted(self):
        ids = self._ids()
        assert protein_channel_qvalues(ids.drop(columns="ChannelScore")).isna().all()
        assert protein_channel_qvalues(ids.assign(ChannelScore=np.nan)).isna().all()


def test_protein_fdr_adds_the_channel_qvalues_only_after_a_channel_fdr(monkeypatch):
    # the run level is not what this tests
    monkeypatch.setattr(fdr_protein, "assign_protein_groups", lambda df, *args: df)
    monkeypatch.setattr(fdr_protein, "protein_run_qvalues", lambda df, *args: pd.Series(0.001, index=df.index))
    monkeypatch.setattr(fdr_protein, "precursor_peps", lambda df, *args: pd.Series(np.nan, index=df.index))
    ids = TestProteinChannelQvalues._ids().assign(file_name="f", silac_channel=np.nan)
    out = protein_fdr(ids, 0.01)
    assert (out["Protein_Qvalue"] == 0.001).all()
    assert np.array_equal(out["Protein_Channel_Qvalue"], protein_channel_qvalues(ids), equal_nan=True)
    # label-free, or no decoy channel: no channel FDR, no ChannelScore
    label_free = TestProteinChannelQvalues._ids().assign(file_name="f", silac_channel=np.nan)
    assert "Protein_Channel_Qvalue" not in protein_fdr(label_free.drop(columns="ChannelScore"), 0.01).columns


class TestProteinGroups:
    """Parsimony: one map from protein string to group."""

    @staticmethod
    def _groups(rows):
        # rows: (protein string, precursor, q-value)
        protein, precursor, qvalue = zip(*rows)
        return protein_groups(protein, precursor, qvalue)

    def test_unique_precursors_keep_their_protein(self):
        assert self._groups([("A", "a1", 0.001), ("B", "b1", 0.001)]) == {"A": "A", "B": "B"}

    def test_indistinguishable_accessions_are_one_group(self):
        assert self._groups([("B;A", "p1", 0.001), ("A;B", "p2", 0.001)]) == {"B;A": "A;B", "A;B": "A;B"}

    def test_a_subset_protein_is_dropped(self):
        # C's only precursor is also B's, and B has one more
        assert self._groups([("B;C", "p1", 0.001), ("B", "p2", 0.001)]) == {"B;C": "B", "B": "B"}

    def test_a_shared_precursor_goes_to_the_protein_with_more(self):
        rows = [("A", "a1", 0.001), ("A", "a2", 0.001), ("B", "b1", 0.001), ("A;B", "s", 0.001)]
        assert self._groups(rows)["A;B"] == "A"

    def test_a_tie_goes_to_the_lower_best_qvalue(self):
        rows = [("A", "a1", 0.005), ("B", "b1", 0.001), ("A;B", "s", 0.003)]
        assert self._groups(rows)["A;B"] == "B"
        # equal q-values: by name, so the result is reproducible
        rows = [("A", "a1", 0.001), ("B", "b1", 0.001), ("A;B", "s", 0.001)]
        assert self._groups(rows)["A;B"] == "A"

    def test_a_protein_explained_by_others_gets_nothing(self):
        # C's precursors are A's and B's, which each have one of their own
        rows = [("A", "a1", 0.001), ("A;C", "p2", 0.001), ("B;C", "p3", 0.001), ("B", "b1", 0.001)]
        groups = self._groups(rows)
        assert set(groups.values()) == {"A", "B"}
        assert groups["A;C"] == "A" and groups["B;C"] == "B"

    def test_proteins_left_with_the_same_precursors_are_one_group(self):
        # NRAS (P01111) has a unique peptide and takes every peptide it shares.
        # QAQDLAR, HRAS's (P01112) and KRAS's (P01116), is left: they cannot be
        # told apart on it, so they are one group -- though KRAS's peptides are
        # a subset of HRAS's
        rows = [("P01111", "SFADINLYR_2", 0.0002),
                ("P01111;P01112", "DSDDVPMVLVGNK_3", 0.002), ("P01111;P01112", "QGVEDAFYTLVR_2", 0.0003),
                ("P01111;P01112", "QGVEDAFYTLVR_3", 0.0006),
                ("P01111;P01112;P01116", "LVVVGAGGVGK_2", 0.007), ("P01111;P01112;P01116", "LVVVGAGGVGK_3", 0.003),
                ("P01112;P01116", "QAQDLAR_2", 0.0003)]
        assert self._groups(rows) == {"P01111": "P01111", "P01111;P01112": "P01111",
                                      "P01111;P01112;P01116": "P01111", "P01112;P01116": "P01112;P01116"}

    def test_a_precursor_seen_twice_counts_once_at_its_best_qvalue(self):
        rows = [("A", "a1", 0.5), ("A", "a1", 0.001), ("B", "b1", 0.002), ("A;B", "s", 0.003)]
        assert self._groups(rows)["A;B"] == "A"


class TestProteinFdrOnGroups:
    @staticmethod
    def _ids():
        # Targets: A has a1 and the shared s, B only s, so s goes to A; C's
        # precursor fails.  Decoys, inferred on their own: D only, no target
        # string.  The decoy row with A's string fails.
        return pd.DataFrame({
            "file_name": "f", "channel": 0, "silac_channel": np.nan,
            "untag_prec": ["a1", "s", "c1", "d1", "x1"], "untag_seq": ["A1", "S", "C1", "D1", "X1"],
            "protein": ["A", "A;B", "C", "D", "A"],
            "is_decoy": [False, False, False, True, True],
            "Qvalue": [0.001, 0.002, 0.5, 0.003, 0.5],
            "PredVal": [0.9, 0.8, 0.1, 0.7, 0.1]})

    def test_groups_and_qvalues(self):
        out = protein_fdr(self._ids(), fdr_threshold=0.01)
        assert out["protein_group"].tolist()[:2] == ["A", "A"]
        assert out["protein_group"].iloc[3] == "D"          # the decoy side's own group
        assert out["protein_group"].iloc[[2, 4]].isna().all()   # no passing precursor of the string
        # A (0.9) above the decoy D (0.7): 1 / 1
        assert out["Protein_Qvalue"].iloc[:2].tolist() == pytest.approx([1.0, 1.0])
        assert out["Protein_Qvalue"].iloc[2:].isna().all()

    def test_the_threshold_sets_which_precursors_count(self):
        out = protein_fdr(self._ids(), fdr_threshold=0.6)
        assert out["protein_group"].iloc[2] == "C"

    def test_library_mode_takes_each_string_as_written(self):
        out = protein_fdr(self._ids(), fdr_threshold=0.01, mode="library")
        assert out["protein_group"].tolist()[:2] == ["A", "A;B"]   # the shared string is not merged
        assert out["protein_group"].iloc[3] == "D"
        assert out["protein_group"].iloc[[2, 4]].isna().all()



def test_channel_qvalues_are_on_the_groups():
    # Two strings in one group: the group's best ChannelScore in the channel counts
    ids = pd.DataFrame({
        "protein_group": ["A", "A", "A", "B", "B"],
        "channel": [0, 0, 20, 0, 20],
        "is_decoy_channel": [False, False, True, False, True],
        "is_decoy": False,
        "ChannelScore": [0.2, 0.9, 0.5, 0.8, 0.3]})
    q = protein_channel_qvalues(ids)
    # channel 0: A 0.9, B 0.8, then the decoy channel's 0.5, 0.3: 1/2 for both
    assert q.iloc[[0, 1, 3]].tolist() == pytest.approx([0.5, 0.5, 0.5])
    assert q.iloc[[2, 4]].isna().all()


class TestRestrictedProteinGroups:
    """--protein_groups restricted: each string less the proteins parsimony
    leaves out."""

    @staticmethod
    def _ids(rows):
        protein, precursor, qvalue = zip(*rows)
        n = len(rows)
        return pd.DataFrame({"file_name": "f", "channel": 0, "silac_channel": np.nan,
                             "protein": protein, "untag_prec": precursor, "untag_seq": precursor, "Qvalue": qvalue,
                             "is_decoy": False, "PredVal": 0.9})

    def test_a_precursor_shared_by_two_proteins_there_is_its_own_group(self):
        out = protein_fdr(self._ids([("A", "a1", 0.001), ("B", "b1", 0.001), ("A;B", "s", 0.001)]),
                          0.01, mode="restricted")
        assert out["protein_group"].tolist() == ["A", "B", "A;B"]

    def test_a_protein_with_no_evidence_of_its_own_is_left_out(self):
        # C's only precursor is shared with A: C is not in parsimony's set
        out = protein_fdr(self._ids([("A", "a1", 0.001), ("A;C", "s", 0.001)]), 0.01, mode="restricted")
        assert out["protein_group"].tolist() == ["A", "A"]

    def test_ras(self):
        # NRAS (P01111) has a unique peptide; HRAS (P01112) and KRAS (P01116) are
        # there together (QAQDLAR), so every string keeps its accessions
        rows = [("P01111", "SFADINLYR_2", 0.0002), ("P01111;P01112", "QGVEDAFYTLVR_2", 0.0003),
                ("P01111;P01112;P01116", "LVVVGAGGVGK_2", 0.007), ("P01112;P01116", "QAQDLAR_2", 0.0003)]
        out = protein_fdr(self._ids(rows), 0.01, mode="restricted")
        assert out["protein_group"].tolist() == ["P01111", "P01111;P01112", "P01111;P01112;P01116",
                                                 "P01112;P01116"]


class TestPickedGroups:
    """Picked protein group FDR (fdr_protein.picked_groups): a group drops when
    a better kept group of the other side has one of its proteins."""

    @staticmethod
    def _scores(*rows):
        return pd.DataFrame(rows, columns=["is_decoy", "protein_group", "score"])

    def test_each_protein_keeps_the_better_of_target_and_decoy(self):
        scores = self._scores((False, "KRAS", 0.9), (True, "KRAS", 0.5), (True, "NRAS", 0.8), (False, "NRAS", 0.4))
        assert fdr_protein.picked_groups(scores).tolist() == [True, False, True, False]

    def test_groups_compete_through_any_shared_protein(self):
        scores = self._scores((False, "HRAS;KRAS", 0.9), (True, "KRAS", 0.5), (True, "NRAS", 0.4))
        assert fdr_protein.picked_groups(scores).tolist() == [True, False, True]

    def test_a_dropped_group_drops_nothing(self):
        # The target HRAS;KRAS is dropped by the better decoy KRAS, so it does
        # not drop the decoy HRAS below it
        scores = self._scores((True, "KRAS", 0.9), (False, "HRAS;KRAS", 0.8), (True, "HRAS", 0.7))
        assert fdr_protein.picked_groups(scores).tolist() == [True, False, True]

    def test_on_a_tie_the_decoy_is_kept(self):
        scores = self._scores((False, "KRAS", 0.5), (True, "KRAS", 0.5))
        assert fdr_protein.picked_groups(scores).tolist() == [False, True]

    def test_a_target_group_that_lost_has_no_qvalue(self):
        df = pd.DataFrame({"is_decoy": [False, True, False], "protein_group": ["KRAS", "KRAS", "NRAS"],
                           "PredVal": [0.4, 0.5, 0.9], "Qvalue": [0.001] * 3,
                           "untag_seq": ["K1", "K1", "N1"], "untag_prec": ["K1_2", "K1_2", "N1_2"]})
        q = fdr_protein.protein_run_qvalues(df, 0.01, method="picked")
        assert np.isnan(q[0]) and np.isnan(q[1])
        assert q[2] == pytest.approx(1.0)     # (1 + 0) / 1: the losing KRAS target is not counted
        separate = fdr_protein.protein_run_qvalues(df, 0.01)
        assert separate[0] == pytest.approx(1.0)   # (1 + 1) / 2


class TestPeptideProductScore:
    """Each group scored by 1 - prod(PEP) over its passing peptides
    (protein_run_qvalues), on PEPs fitted per run (precursor_peps)."""

    @staticmethod
    def _ids(rows):
        group, seq, decoy, pep = zip(*rows)
        return pd.DataFrame({"protein_group": group, "untag_seq": seq, "is_decoy": decoy,
                             "Qvalue": 0.001, "PredVal": 0.5}), pd.Series(pep, dtype=float)

    def test_more_peptides_rank_a_group_higher(self):
        # KRAS has two peptides at PEP 0.1 (0.99), NRAS one (0.9), the decoy
        # HRAS one at 0.05 (0.95) and BRAF one at 0.001: BRAF, KRAS, HRAS, NRAS.
        # By the best precursor alone KRAS and NRAS would both be below the decoy
        df, pep = self._ids([("KRAS", "K1", False, 0.1), ("KRAS", "K2", False, 0.1),
                             ("NRAS", "N1", False, 0.1), ("HRAS", "H1", True, 0.05),
                             ("BRAF", "B1", False, 0.001)])
        q = fdr_protein.protein_run_qvalues(df, 0.01, pep=pep)
        assert q[[0, 1, 4]].tolist() == pytest.approx([0.5, 0.5, 0.5])   # (1 + 0) / 2
        assert q[2] == pytest.approx(2 / 3)                               # (1 + 1) / 3
        assert np.isnan(q[3])

    def test_a_peptide_counts_once_whatever_its_charges(self):
        # K1 at two charges is one peptide, its lower PEP: KRAS ties NRAS
        df, pep = self._ids([("KRAS", "K1", False, 0.1), ("KRAS", "K1", False, 0.3),
                             ("NRAS", "N1", False, 0.1), ("HRAS", "H1", True, 0.2)])
        q = fdr_protein.protein_run_qvalues(df, 0.01, pep=pep)
        assert q[0] == pytest.approx(q[2])

    def test_peps_are_fitted_per_run_without_the_decoy_channel_and_scaled(self):
        df = pd.DataFrame({"run_idx": [1, 1, 1, 1, 2, 2], "untag_prec": ["A", "D", "B", "A", "A", "D"],
                           "PredVal": [0.9, 0.8, 0.7, 0.9, 0.9, 0.8],
                           "is_decoy": [False, True, False, False, False, True],
                           "is_decoy_channel": [False, False, False, True, False, False]})
        pep = fdr_protein.precursor_peps(df, target_decoy_ratio=1.5)
        # run 1: 0.9 T, 0.8 D, 0.7 T -> decoy share 0, 1/2, 1/2 -> 0, 1, 1 (x 1.5, at most 1)
        assert pep[[0, 1, 2]].tolist() == pytest.approx([0.0, 1.0, 1.0])
        assert np.isnan(pep[3])                                     # the decoy channel's row
        # run 2 on its own: 0.9 T, 0.8 D -> 0, then share 1 -> 1
        assert pep[[4, 5]].tolist() == pytest.approx([0.0, 1.0])

    def test_peps_count_each_plex_set_once_whatever_its_channel_rows(self):
        # D above T1 (quantified in 5 channels) above T2: the decoy shares 1,
        # 0, 0 pool to one value.  One point per set, 1/3: PEP (1/3) / (2/3);
        # by rows T1 would weigh 5 and it would be 1/7: PEP 1/6
        rows = [("D", True, 0.9)] + [("T1", False, 0.8)] * 5 + [("T2", False, 0.7)]
        df = pd.DataFrame(rows, columns=["untag_prec", "is_decoy", "PredVal"])
        assert fdr_protein.precursor_peps(df).tolist() == pytest.approx([0.5] * 7)
