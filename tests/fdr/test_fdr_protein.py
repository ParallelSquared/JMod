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
from src.fdr.fdr_protein import compute_protein_FDR, protein_channel_qvalues, protein_fdr


        
def test_compute_protein_FDR_minimal(monkeypatch, tmp_path):
    df = pd.DataFrame({
        "file_name": ["A", "A"],
        "channel": [1, 1],
        "silac_channel": [0, 0],
        "Qvalue": [0.005, 0.005],
        "PredVal": [0.9, 0.8],
        "is_decoy": [False, True],
        "protein": ["P1", "DECOY_P1"],
        "untag_prec": ["p1", "p2"],
    })

    out = compute_protein_FDR(df, target_decoy_ratio=1.0)

    assert isinstance(out, pd.DataFrame)
    assert "Protein_Qvalue" in out.columns  # main thing it produces
    assert out.shape[0] == 2  # still same number of rows


def test_compute_protein_FDR_ranks_by_the_plex_set_when_there_is_one():
    # each protein by its best plex set: every channel of a set has its PredVal and Qvalue
    df = pd.DataFrame({"file_name": "A", "channel": [0, 4, 0], "silac_channel": np.nan,
                       "Qvalue": [0.001, 0.001, 0.5], "PredVal": [0.9, 0.9, 0.2],
                       "is_decoy": [False, False, True], "protein": ["P1", "P1", "P1"],
                       "untag_prec": ["p1", "p1", "d1"]})
    out = compute_protein_FDR(df, target_decoy_ratio=1.0)
    # the decoy set fails its Qvalue, so only the target protein is ranked: 1 / 1
    assert out["Protein_Qvalue"].tolist() == pytest.approx([1.0, 1.0, 1.0])


class TestProteinChannelQvalues:
    """Whether a protein is in a channel: its best precursor in the channel,
    each real channel ranked against the decoy channel, from the ChannelScore
    the channel FDR put on the IDs."""

    @staticmethod
    def _ids():
        # P1 has two precursors in channel 0: its best, 0.9, counts.  Channel 20
        # is the decoy channel; the library decoy and P3 were not scored
        return pd.DataFrame({
            "protein": ["P1", "P1", "P1", "P1", "P2", "P2", "P2", "P1", "P3"],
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
    monkeypatch.setattr(fdr_protein, "compute_protein_FDR", lambda df, **kwargs: df.assign(Protein_Qvalue=0.001))
    ids = TestProteinChannelQvalues._ids()
    out = protein_fdr(ids, 1.0)
    assert (out["Protein_Qvalue"] == 0.001).all()
    assert np.array_equal(out["Protein_Channel_Qvalue"], protein_channel_qvalues(ids), equal_nan=True)
    # label-free, or no decoy channel: no channel FDR, no ChannelScore
    assert "Protein_Channel_Qvalue" not in protein_fdr(ids.drop(columns="ChannelScore"), 1.0).columns
