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
import polars as pl

from src.fdr import score_run
from tests.models.test_experiment import default_experiment


def test_the_channel_fdr_puts_its_scores_and_qvalues_on_the_ids(monkeypatch):
    """channel_fdr with a channel FDR fitted: the channel FDR reads the channel
    IDs (the MS1 pass with the decoy channel fitted), and each scored
    precursor-channel of the IDs gets its ChannelScore and Channel_Qvalue, the
    decoy channel a ChannelScore only, and the library decoy neither."""
    ids = pd.DataFrame({"seq": ["(t-0)AK", "(t-4)AK", "(t-8)AK", "(t-0)KA"], "z": 2.0, "channel": [0, 4, 8, 0],
                        "is_decoy": [False, False, False, True], "is_decoy_channel": [False, False, True, False],
                        "protein": "P1", "Qvalue": 0.001, "PredVal": 0.9})
    features = pl.DataFrame({"seq": ids["seq"].tolist()[:3], "z": [2.0] * 3, "channel": [0, 4, 8],
                             "is_decoy_channel": [False, False, True], "protein": ["P1"] * 3,
                             "ChannelScore": [0.9, 0.2, 0.1], "Channel_Qvalue": [0.01, 0.5, None]})
    channel_ids = ids.assign(plexfitMS1_p=0.5)
    seen = {}

    def run_channel_fdr(rows, *args, **kwargs):
        seen["rows"] = rows
        return features

    monkeypatch.setattr("src.fdr.fdr_channel.run_channel_fdr", run_channel_fdr)

    out = score_run.channel_fdr(ids, channel_ids, None, None, None, None, None, "run", default_experiment(), output_level=1)

    assert seen["rows"] is channel_ids and "plexfitMS1_p" not in out.columns

    assert out["ChannelScore"].tolist()[:3] == [0.9, 0.2, 0.1] and np.isnan(out["ChannelScore"].iloc[3])
    assert out["Channel_Qvalue"].tolist()[:2] == [0.01, 0.5] and out["Channel_Qvalue"].iloc[2:].isna().all()
    assert "Protein_Qvalue" not in out.columns


def test_without_a_channel_fdr_the_ids_are_unchanged(monkeypatch):
    ids = pd.DataFrame({"seq": ["AK"], "z": 2.0})
    monkeypatch.setattr("src.fdr.fdr_channel.run_channel_fdr", lambda *args, **kwargs: None)
    assert list(score_run.channel_fdr(ids, ids, None, None, None, None, None, "run", default_experiment(), output_level=1).columns) == ["seq", "z"]
