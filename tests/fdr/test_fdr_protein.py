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

from src.fdr.fdr_protein import compute_protein_FDR


        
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
