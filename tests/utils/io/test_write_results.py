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

from src.fdr.fdr_protein import protein_fdr
import os

import pytest
from PIL import Image

from src.utils.figures import FIGURE_DPI, PANEL_SIZE
from src.utils.io import write_results
from src.utils.io import write_results as write_results_module
from src.utils.io.write_results import (IDS_BY_CHARGE_PLOT, IDS_BY_LAST_AA_PLOT, IDS_OVER_MZ_PLOT, IDS_OVER_RT_PLOT,
                                        id_counts, id_table_lines, identified_precursors,
                                        report_id_counts, write_id_plots)
from tests.models.test_experiment import default_experiment

EXPERIMENT = default_experiment()   # --fdr 0.01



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


@pytest.mark.parametrize("level", [2, 3])
def test_the_id_tables(tmp_path, monkeypatch, level):
    """write_results: every row into all_precursors.parquet, and with --output_level 2
    or 3, with every column, its list columns joined back, into
    all_precursors_full.parquet; only the target IDs passing the run's FDR into
    filtered_IDs.parquet, with all_precursors' columns."""
    import numpy as np
    import pandas as pd
    import polars as pl
    from src.utils.io.write_results import write_results
    from src.utils.frag_encoding import encode_frag_names
    ids = pd.DataFrame({"__fdc_idx": [0, 1, 2], "seq": ["AK", "BK", "CK"], "z": 2.0,
                        "untag_prec": ["AK_2", "BK_2", "CK_2"], "file_name": "f", "channel": 0,
                        "is_decoy": [False, True, False], "is_decoy_channel": False,
                        "Qvalue": [0.001, 0.001, 0.5], "PredVal": [0.9, 0.8, 0.1],
                        "plex_Area": [10.0, 5.0, 0.0], "plexfitMS1_p": [0.9, 0.9, 0.1], "plex_snr": [5.0, 5.0, 0.0]})
    codes = encode_frag_names(["y5_1", "b3_1"]).tolist()
    list_cols = pl.DataFrame({"__fdc_idx": [0, 1, 2], "frag_names": [codes] * 3})
    write_results(ids, list_cols, str(tmp_path), EXPERIMENT, output_level=level)

    # Straight into the run folder, no subfolders
    assert sorted(os.listdir(tmp_path)) == ["all_precursors.parquet", "all_precursors_full.parquet", "filtered_IDs.parquet"]
    full = pd.read_parquet(tmp_path / "all_precursors_full.parquet")
    assert full["seq"].tolist() == ["AK", "BK", "CK"] and "__fdc_idx" not in full.columns
    assert list(full["frag_names"].iloc[0]) == codes                          # still packed
    assert "plexfitMS1_p" in full.columns
    every_row = pd.read_parquet(tmp_path / "all_precursors.parquet")
    filtered = pd.read_parquet(tmp_path / "filtered_IDs.parquet")
    assert every_row["seq"].tolist() == ["AK", "BK", "CK"]
    assert filtered["seq"].tolist() == ["AK"]                                # not the decoy, nor q 0.5
    # the same columns, the ID columns only
    assert list(every_row.columns) == list(filtered.columns)
    assert "plex_snr" in filtered.columns and "plexfitMS1_p" not in filtered.columns


def test_at_output_level_1_only_the_two_id_tables(tmp_path):
    from src.utils.io.write_results import write_results
    ids = pd.DataFrame({"__fdc_idx": [0], "seq": ["AK"], "untag_prec": ["AK_2"], "is_decoy": [False],
                        "is_decoy_channel": [False], "Qvalue": [0.001]})
    write_results(ids, None, str(tmp_path), EXPERIMENT, output_level=1)       # its list columns are not needed, nor read
    assert sorted(os.listdir(tmp_path)) == ["all_precursors.parquet", "filtered_IDs.parquet"]


def test_id_counts_and_summary_leave_out_the_decoy_channel(tmp_path):
    df = pd.DataFrame({
        "file_name": ["A"] * 4, "channel": [0, 0, 8, 8], "silac_channel": [0] * 4,
        "Qvalue": [0.001, 0.002, 0.001, 0.002], "PredVal": [0.9, 0.8, 0.9, 0.8],
        "is_decoy": [False] * 4, "is_decoy_channel": [False, False, True, True],
        "protein": ["P1", "P2", "P1", "P2"], "untag_prec": ["p1", "p2", "p1", "p2"],
        "untag_seq": ["P1SEQ", "P2SEQ", "P1SEQ", "P2SEQ"],
    })
    report_id_counts(protein_fdr(df, fdr_threshold=0.01), EXPERIMENT, str(tmp_path))
    # the precursors at Qvalue; too few proteins for a protein FDR
    assert [line.split() for line in (tmp_path / "id_summary.txt").read_text().splitlines()] == [
        ["IDs", "at", "1%", "FDR,", "A"],
        ["channel", "Precursors", "Proteins"],
        ["0", "2", "0"],
        ["total", "2", "0"]]                                                   # no channel 8


def test_the_log_has_the_run_level_ids_and_summary_the_channel_ones_too(tmp_path, app_log):
    df = pd.DataFrame({"file_name": "A", "channel": [0, 4], "silac_channel": np.nan, "is_decoy": False,
                       "untag_prec": ["p0", "p1"], "protein_group": ["P0", "P1"],
                       "Qvalue": [0.001, 0.001], "Channel_Qvalue": [0.001, 0.5],
                       "Protein_Qvalue": [0.001, 0.001], "Protein_Channel_Qvalue": [0.001, 0.5]})
    report_id_counts(df, EXPERIMENT, str(tmp_path))
    logged = [r.getMessage().split() for r in app_log if r.getMessage().strip()]
    assert ["channel", "Precursors", "Proteins"] in logged and ["total", "2", "2"] in logged
    assert not any("chan" in line for line in logged)
    summary = [line.split() for line in (tmp_path / "id_summary.txt").read_text().splitlines()]
    assert summary[2] == ["channel", "Q", "chan", "Q", "Q", "chan", "Q"]
    assert summary[-1] == ["total", "2", "1", "2", "1"]


def _counted(file_name, channels, silac_channels=None):
    """IDs that pass everything."""
    n = len(channels)
    df = pd.DataFrame({"file_name": file_name, "channel": channels,
                       "silac_channel": silac_channels if silac_channels is not None else [np.nan] * n,
                       "is_decoy": False, "Qvalue": 0.001,
                       "Protein_Qvalue": 0.001, "untag_prec": [f"p{i}" for i in range(n)],
                       "protein_group": [f"P{i}" for i in range(n)]})
    return df


def test_id_counts_follow_the_runs_fdr():
    # Two precursors at q 0.001, one at 0.03: one more ID at 5% than at 1%
    df = _counted("run.mzML", [0, 0, 0]).assign(Qvalue=[0.001, 0.001, 0.03])
    at_5 = default_experiment(fdr=0.05)
    lines = id_table_lines(id_counts(df, at_5), at_5)
    assert lines[0] == "IDs at 5% FDR, run.mzML"
    assert lines[-1].split() == ["total", "3", "3"]
    at_01 = default_experiment(fdr=0.001)
    assert id_table_lines(id_counts(df.iloc[:0], at_01), at_01) == ["IDs at 0.1% FDR: none"]


def test_id_table_label_free_is_one_level():
    lines = id_table_lines(id_counts(_counted("C:/data/run.mzML", [0, 0, 0]), EXPERIMENT), EXPERIMENT)
    assert lines == ["IDs at 1% FDR, run.mzML",
                     "channel   Precursors   Proteins",
                     "      0            3          3",
                     "  total            3          3"]


def test_id_table_sorts_the_channels_as_numbers_and_splits_timeplex():
    table = id_counts(_counted("f", ["1_4", "0_12", "0_4", "0_4"]), EXPERIMENT)
    lines = id_table_lines(table, EXPERIMENT, timeplex=True)
    rows = [line.split() for line in lines[2:]]
    assert lines[1].split() == ["time", "channel", "Precursors", "Proteins"]
    assert rows == [["0", "4", "2", "2"], ["0", "12", "1", "1"], ["1", "4", "1", "1"], ["total", "4", "4"]]


def test_id_counts_run_and_channel_fdr_levels():
    # Every set passes its Qvalue; p2 not its channel.  P0 is in the run
    # and the channel, P1 in the run but not the channel, P2 in the channel but
    # not the run
    df = pd.DataFrame({"file_name": "f", "channel": 0, "silac_channel": np.nan, "is_decoy": False,
                       "untag_prec": ["p0", "p1", "p2"], "protein_group": ["P0", "P1", "P2"],
                       "Qvalue": [0.001, 0.001, 0.001], "Channel_Qvalue": [0.001, 0.001, 0.5],
                       "Protein_Qvalue": [0.001, 0.001, 0.5], "Protein_Channel_Qvalue": [0.001, 0.5, 0.001]})
    table = id_counts(df, EXPERIMENT)
    assert [label for _, label in table.columns] == ["Q", "chan Q"] * 2
    assert table.iloc[0].tolist() == [3, 2, 2, 1]
    # without a fitted channel FDR, no such column
    assert "chan Q" not in {label for _, label in id_counts(df.assign(Channel_Qvalue=np.nan), EXPERIMENT).columns}


def test_id_table_one_per_file_and_silac():
    df = pd.concat([_counted("a", [0, 0, 0], [0.0, 1.0, np.nan]),
                    _counted("b", [4], [0.0])])
    lines = id_table_lines(id_counts(df, EXPERIMENT), EXPERIMENT, silac=True)
    assert [line for line in lines if line.startswith("IDs")] == [
        "IDs at 1% FDR, a", "IDs at 1% FDR, b"]
    assert lines[1].split() == ["channel", "SILAC", "Precursors", "Proteins"]
    assert [line.split()[:2] for line in lines[2:5]] == [["0", "0"], ["0", "1"], ["0", "-"]]   # no label: "-"
    assert id_table_lines(id_counts(df.iloc[:0], EXPERIMENT), EXPERIMENT) == ["IDs at 1% FDR: none"]


def _scored_ids(n=200, seed=0):
    """A run's scored IDs: each precursor in two channels (d0, d4) and the decoy
    channel, some decoys, some failing the FDR."""
    rng = np.random.default_rng(seed)
    seqs = [("PEPTIDE" + "ACDE"[i % 4] * (i % 5) + "KRAG"[i % 4]) for i in range(n)]
    rows = []
    for i, seq in enumerate(seqs):
        z = 2 + i % 3
        for channel, decoy_channel in ((0, False), (4, False), (8, True)):
            rows.append({"untag_prec": f"{seq}{z}", "stripped_seq": seq, "z": z, "channel": channel,
                         "is_decoy_channel": decoy_channel, "is_decoy": i % 10 == 0,
                         "Qvalue": 0.001 * (i % 20),          # i % 20 >= 10 fails 0.01
                         "rt": 10 + 20 * rng.random() + 0.01 * channel, "mz": 400 + 3 * i + channel})
    return pd.DataFrame(rows)


class TestIdentifiedPrecursors:
    def test_each_passing_target_precursor_once(self):
        ids = _scored_ids()
        precursors = identified_precursors(ids, EXPERIMENT)
        expected = {f"{s}{z}" for s, z, d, q in
                    zip(ids.stripped_seq, ids.z, ids.is_decoy, ids.Qvalue) if not d and q < 0.01}
        assert set(precursors["untag_prec"]) == expected
        assert precursors["untag_prec"].is_unique
        assert not precursors["is_decoy_channel"].any() and not precursors["is_decoy"].any()

    def test_timeplex_keeps_each_time_channel(self):
        ids = pd.concat([_scored_ids().assign(time_channel=t) for t in (0, 1)])
        precursors = identified_precursors(ids, EXPERIMENT)
        assert len(precursors) == 2 * identified_precursors(_scored_ids(), EXPERIMENT)["untag_prec"].nunique()


class TestWriteIdPlots:
    def test_the_four_plots_at_the_panel_size(self, tmp_path):
        write_id_plots(_scored_ids(), str(tmp_path), EXPERIMENT)
        written = set(os.listdir(tmp_path))                  # into the run folder itself
        assert written == {IDS_OVER_RT_PLOT, IDS_OVER_MZ_PLOT, IDS_BY_LAST_AA_PLOT, IDS_BY_CHARGE_PLOT}
        for name in written:
            with Image.open(tmp_path / name) as png:
                # cropped to what is drawn: about the panel, never bigger
                assert png.width <= PANEL_SIZE[0] * FIGURE_DPI + 1
                assert png.height <= PANEL_SIZE[1] * FIGURE_DPI + 1
                assert png.width / png.height == pytest.approx(PANEL_SIZE[0] / PANEL_SIZE[1], rel=0.15)

    def test_nothing_without_passing_precursors(self, tmp_path):
        write_id_plots(_scored_ids().assign(Qvalue=0.5), str(tmp_path), EXPERIMENT)
        assert not os.listdir(tmp_path)

    def test_last_aa_plot_a_line_per_frequent_amino_acid_and_the_rest(self, tmp_path, monkeypatch):
        labels = []
        from matplotlib.axes import Axes
        real_legend = Axes.legend

        def legend(ax, *args, **kwargs):
            labels.extend(ax.get_legend_handles_labels()[1])
            return real_legend(ax, *args, **kwargs)

        monkeypatch.setattr(Axes, "legend", legend)
        # K, R and D each end over 10% of the 100; A and G under it, so "other"
        seqs = ["PEPK"] * 59 + ["PEPR"] * 25 + ["PEPD"] * 11 + ["PEPA"] * 3 + ["PEPG"] * 2
        precursors = pd.DataFrame({"stripped_seq": seqs, "rt": np.linspace(10, 30, len(seqs))})
        write_results.plot_ids_by_last_aa_over_rt(precursors, str(tmp_path))
        assert labels == ["K (n = 59)", "R (n = 25)", "D (n = 11)", "other (n = 5)"]


class TestLastAaLines:
    def _lines(self, counts):
        return write_results.last_aa_lines(np.array([aa for aa, n in counts.items() for _ in range(n)]))

    def test_over_ten_percent_most_frequent_first(self):
        lines = self._lines({"R": 30, "K": 50, "D": 11, "E": 9})
        assert [aa for aa, _ in lines] == ["K", "R", "D"]

    def test_exactly_ten_percent_is_not_over_it(self):
        assert [aa for aa, _ in self._lines({"K": 90, "R": 10})] == ["K"]

    def test_k_and_r_keep_their_colours_and_others_take_the_next_channel_colours(self):
        from src.utils.figures import BLUE, CHANNEL_COLORS, ORANGE
        assert self._lines({"R": 40, "K": 30, "D": 15, "E": 15}) == [
            ("R", ORANGE), ("K", BLUE), ("D", CHANNEL_COLORS[2]), ("E", CHANNEL_COLORS[3])]
        # without K or R, the first other still takes the next colour, not K's
        assert self._lines({"A": 100}) == [("A", CHANNEL_COLORS[2])]
