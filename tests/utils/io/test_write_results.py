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

from src.fdr.fdr_protein import compute_protein_FDR
from src.utils.io.write_results import id_counts, id_table_lines, report_id_counts



def test_full_parquet_keeps_types_and_stringifies_mixed_columns(tmp_path):
    """write_full_parquet: list and numeric columns keep their types; a column mixing
    numbers and strings is written as strings, nulls kept."""
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from src.utils.io.write_results import write_full_parquet
    df = pd.DataFrame({
        "seq": ["PEPTIDEK", "PEPTIDER", "PEPK"],
        "coeff": [1.5, 2.0, np.nan],
        "is_decoy": [False, True, False],
        "frag_errors": [np.array([1.0, 2.0]), None, np.array([3.0])],
        "mixed": pd.Series([0, "235502.4;189496.8", np.nan], dtype=object),
    })
    path = tmp_path / "precursors.parquet"
    write_full_parquet(df, str(path))
    t = pq.read_table(path)
    assert t.schema.field("coeff").type == pa.float64()
    assert t.schema.field("is_decoy").type == pa.bool_()
    assert pa.types.is_list(t.schema.field("frag_errors").type)
    assert t.schema.field("mixed").type == pa.string()
    assert t.column("mixed").to_pylist() == ["0", "235502.4;189496.8", None]
    assert t.column("frag_errors").to_pylist() == [[1.0, 2.0], None, [3.0]]


def test_the_outputs_filter_the_ids_and_decode_their_fragment_names(tmp_path):
    """write_results: every row into all_precursors.parquet, its list
    columns joined back; only the target IDs passing the run's FDR, with their
    fragment names decoded, into the filtered tables."""
    import numpy as np
    import pandas as pd
    import polars as pl
    from src.utils.io.write_results import write_results
    from src.utils.frag_encoding import encode_frag_names
    (tmp_path / "outputs").mkdir()
    ids = pd.DataFrame({"__fdc_idx": [0, 1, 2], "seq": ["AK", "BK", "CK"], "z": 2.0,
                        "untag_prec": ["AK_2", "BK_2", "CK_2"], "file_name": "f", "channel": 0,
                        "is_decoy": [False, True, False], "is_decoy_channel": False,
                        "Qvalue": [0.001, 0.001, 0.5], "PredVal": [0.9, 0.8, 0.1],
                        "plex_Area": [10.0, 5.0, 0.0], "plexfitMS1_p": [0.9, 0.9, 0.1], "plex_snr": [5.0, 5.0, 0.0],
                        "MS2_median_fragment_intensity": [7.0, np.nan, np.nan],
                        "MS2_channel_specific_fit": [6.0, np.nan, np.nan]})
    codes = encode_frag_names(["y5_1", "b3_1"]).tolist()
    list_cols = pl.DataFrame({"__fdc_idx": [0, 1, 2], "frag_names": [codes] * 3})
    write_results(ids, list_cols, str(tmp_path))

    every_row = pd.read_parquet(tmp_path / "outputs" / "all_precursors.parquet")
    assert every_row["seq"].tolist() == ["AK", "BK", "CK"] and "__fdc_idx" not in every_row.columns
    assert list(every_row["frag_names"].iloc[0]) == codes                    # still packed
    filtered = pd.read_parquet(tmp_path / "filtered_precursors.parquet")
    assert filtered["seq"].tolist() == ["AK"]                                # not the decoy, nor q 0.5
    assert list(filtered["frag_names"].iloc[0]) == ["y5_1", "b3_1"]
    assert pd.read_parquet(tmp_path / "filtered_IDs.parquet")["seq"].tolist() == ["AK"]
    assert len(pd.read_parquet(tmp_path / "outputs" / "all_IDs_filtered.parquet")) == 3
    # the isolated-scan MS2 quants, in the main-columns tables too
    ms2 = pd.read_parquet(tmp_path / "filtered_IDs.parquet")
    assert ms2["MS2_median_fragment_intensity"].tolist() == [7.0] and ms2["MS2_channel_specific_fit"].tolist() == [6.0]
    assert "MS2_median_fragment_intensity" in pd.read_parquet(tmp_path / "outputs" / "all_IDs_filtered.parquet").columns


def test_id_counts_and_summary_leave_out_the_decoy_channel(tmp_path):
    df = pd.DataFrame({
        "file_name": ["A"] * 4, "channel": [0, 0, 8, 8], "silac_channel": [0] * 4,
        "Qvalue": [0.001, 0.002, 0.001, 0.002], "PredVal": [0.9, 0.8, 0.9, 0.8],
        "is_decoy": [False] * 4, "is_decoy_channel": [False, False, True, True],
        "protein": ["P1", "P2", "P1", "P2"], "untag_prec": ["p1", "p2", "p1", "p2"],
    })
    report_id_counts(compute_protein_FDR(df, target_decoy_ratio=1.0), str(tmp_path))
    # the precursors at Qvalue; too few proteins for a protein FDR
    assert [line.split() for line in (tmp_path / "Summary.txt").read_text().splitlines()] == [
        ["IDs", "at", "1%", "FDR,", "A"],
        ["channel", "Precursors", "Proteins"],
        ["0", "2", "0"],
        ["total", "2", "0"]]                                                   # no channel 8


def test_the_log_has_the_run_level_ids_and_summary_the_channel_ones_too(tmp_path, app_log):
    df = pd.DataFrame({"file_name": "A", "channel": [0, 4], "silac_channel": np.nan, "is_decoy": False,
                       "untag_prec": ["p0", "p1"], "protein": ["P0", "P1"],
                       "Qvalue": [0.001, 0.001], "Channel_Qvalue": [0.001, 0.5],
                       "Protein_Qvalue": [0.001, 0.001], "Protein_Channel_Qvalue": [0.001, 0.5]})
    report_id_counts(df, str(tmp_path))
    logged = [r.getMessage().split() for r in app_log if r.getMessage().strip()]
    assert ["channel", "Precursors", "Proteins"] in logged and ["total", "2", "2"] in logged
    assert not any("chan" in line for line in logged)
    summary = [line.split() for line in (tmp_path / "Summary.txt").read_text().splitlines()]
    assert summary[2] == ["channel", "Q", "chan", "Q", "Q", "chan", "Q"]
    assert summary[-1] == ["total", "2", "1", "2", "1"]


def _counted(file_name, channels, silac_channels=None):
    """IDs that pass everything."""
    n = len(channels)
    df = pd.DataFrame({"file_name": file_name, "channel": channels,
                       "silac_channel": silac_channels if silac_channels is not None else [np.nan] * n,
                       "is_decoy": False, "Qvalue": 0.001,
                       "Protein_Qvalue": 0.001, "untag_prec": [f"p{i}" for i in range(n)],
                       "protein": [f"P{i}" for i in range(n)]})
    return df


def test_id_table_label_free_is_one_level():
    lines = id_table_lines(id_counts(_counted("C:/data/run.mzML", [0, 0, 0])))
    assert lines == ["IDs at 1% FDR, run.mzML",
                     "channel   Precursors   Proteins",
                     "      0            3          3",
                     "  total            3          3"]


def test_id_table_sorts_the_channels_as_numbers_and_splits_timeplex():
    table = id_counts(_counted("f", ["1_4", "0_12", "0_4", "0_4"]))
    lines = id_table_lines(table, timeplex=True)
    rows = [line.split() for line in lines[2:]]
    assert lines[1].split() == ["time", "channel", "Precursors", "Proteins"]
    assert rows == [["0", "4", "2", "2"], ["0", "12", "1", "1"], ["1", "4", "1", "1"], ["total", "4", "4"]]


def test_id_counts_run_and_channel_fdr_levels():
    # Every set passes its Qvalue; p2 not its channel.  P0 is in the run
    # and the channel, P1 in the run but not the channel, P2 in the channel but
    # not the run
    df = pd.DataFrame({"file_name": "f", "channel": 0, "silac_channel": np.nan, "is_decoy": False,
                       "untag_prec": ["p0", "p1", "p2"], "protein": ["P0", "P1", "P2"],
                       "Qvalue": [0.001, 0.001, 0.001], "Channel_Qvalue": [0.001, 0.001, 0.5],
                       "Protein_Qvalue": [0.001, 0.001, 0.5], "Protein_Channel_Qvalue": [0.001, 0.5, 0.001]})
    table = id_counts(df)
    assert [label for _, label in table.columns] == ["Q", "chan Q"] * 2
    assert table.iloc[0].tolist() == [3, 2, 2, 1]
    # without a fitted channel FDR, no such column
    assert "chan Q" not in {label for _, label in id_counts(df.assign(Channel_Qvalue=np.nan)).columns}


def test_id_table_one_per_file_and_silac():
    df = pd.concat([_counted("a", [0, 0, 0], [0.0, 1.0, np.nan]),
                    _counted("b", [4], [0.0])])
    lines = id_table_lines(id_counts(df), silac=True)
    assert [line for line in lines if line.startswith("IDs")] == [
        "IDs at 1% FDR, a", "IDs at 1% FDR, b"]
    assert lines[1].split() == ["channel", "SILAC", "Precursors", "Proteins"]
    assert [line.split()[:2] for line in lines[2:5]] == [["0", "0"], ["0", "1"], ["0", "-"]]   # no label: "-"
    assert id_table_lines(id_counts(df.iloc[:0])) == ["IDs at 1% FDR: none"]
