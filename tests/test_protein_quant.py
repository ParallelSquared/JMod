"""Protein quantities: MaxLFQ (src/protein_quant.py)."""
import numpy as np
import polars as pl
import pytest

from src.protein_quant import maxlfq, protein_quantities

# a sample, as multi_run.combined_proteins passes it
SAMPLES = ["run_idx", "silac_channel", "channel"]


def _maxlfq(rows, min_shared=1):
    """{(protein, sample): MaxLFQ} from rows (protein, sample, precursor, intensity)."""
    protein, sample, precursor, intensity = zip(*rows)
    out = maxlfq(np.array(protein), np.array(sample), np.array(precursor), np.array(intensity, dtype=float),
                 min_shared)
    return {(p, s): v for p, s, v in out.iter_rows()}


class TestMaxLFQ:
    def test_a_ratio_shared_by_the_precursors_scaled_to_their_summed_intensity(self):
        # Sample 2 is twice sample 1 in both precursors; the sum is 330
        q = _maxlfq([("KRAS", 1, "A", 10.0), ("KRAS", 2, "A", 20.0),
                     ("KRAS", 1, "B", 100.0), ("KRAS", 2, "B", 200.0)])
        assert q[("KRAS", 1)] == pytest.approx(110.0)
        assert q[("KRAS", 2)] == pytest.approx(220.0)

    def test_the_median_ratio_ignores_an_outlying_precursor(self):
        rows = [("KRAS", 1, p, 10.0) for p in "ABC"] + [("KRAS", 2, "A", 20.0), ("KRAS", 2, "B", 20.0),
                                                       ("KRAS", 2, "C", 80.0)]
        q = _maxlfq(rows)
        assert q[("KRAS", 2)] / q[("KRAS", 1)] == pytest.approx(2.0)

    def test_ratios_through_other_samples_are_fitted_together(self):
        # 1 and 3 share no precursor, but each shares one with 2: 2 = 2 x 1, 3 = 2 x 2
        q = _maxlfq([("KRAS", 1, "A", 10.0), ("KRAS", 2, "A", 20.0),
                     ("KRAS", 2, "B", 10.0), ("KRAS", 3, "B", 20.0)])
        assert q[("KRAS", 2)] / q[("KRAS", 1)] == pytest.approx(2.0)
        assert q[("KRAS", 3)] / q[("KRAS", 2)] == pytest.approx(2.0)

    def test_a_sample_with_no_ratio_to_another_has_no_value(self):
        # NRAS is in one sample; KRAS's sample 3 shares no precursor
        q = _maxlfq([("NRAS", 1, "N", 10.0),
                     ("KRAS", 1, "A", 10.0), ("KRAS", 2, "A", 20.0), ("KRAS", 3, "B", 5.0)])
        assert np.isnan(q[("NRAS", 1)])
        assert np.isnan(q[("KRAS", 3)])
        assert q[("KRAS", 1)] == pytest.approx(10.0)

    def test_min_shared_precursors_for_a_ratio(self):
        rows = [("KRAS", 1, "A", 10.0), ("KRAS", 2, "A", 20.0), ("KRAS", 1, "B", 10.0)]
        assert not np.isnan(_maxlfq(rows)[("KRAS", 2)])
        assert np.isnan(_maxlfq(rows, min_shared=2)[("KRAS", 2)])

    def test_proteins_are_quantified_apart(self):
        q = _maxlfq([("KRAS", 1, "A", 10.0), ("KRAS", 2, "A", 20.0),
                     ("NRAS", 1, "A", 40.0), ("NRAS", 2, "A", 10.0)])
        assert q[("NRAS", 1)] / q[("NRAS", 2)] == pytest.approx(4.0)
        assert q[("KRAS", 2)] / q[("KRAS", 1)] == pytest.approx(2.0)


class TestProteinQuantities:
    @staticmethod
    def _ids(rows, channel_q=True):
        """Combined IDs: (protein_group, run_idx, channel, untag_prec, plex_Area, Channel_Qvalue)."""
        group, run, channel, prec, area, cq = zip(*rows)
        df = pl.DataFrame({"protein_group": group, "run_idx": run, "channel": channel, "silac_channel": 0.0,
                           "untag_prec": prec, "plex_Area": area, "Channel_Qvalue": cq})
        return df if channel_q else df.drop("Channel_Qvalue")

    def test_one_value_per_group_and_sample_at_each_level(self):
        # Channel 4 of run 1 fails the channel FDR for precursor B
        rows = [("KRAS", 1, 0, "A", 10.0, 0.001), ("KRAS", 1, 4, "A", 20.0, 0.001),
                ("KRAS", 1, 0, "B", 100.0, 0.001), ("KRAS", 1, 4, "B", 400.0, 0.5)]
        q = protein_quantities(self._ids(rows), 0.01, SAMPLES)
        assert q.columns == ["protein_group", "run_idx", "silac_channel", "channel",
                             "Protein_MaxLFQ", "Protein_Channel_MaxLFQ"]
        by_channel = {c: (a, b) for _, _, _, c, a, b in q.iter_rows()}
        # both precursors: log2 ratios 1 and 2, median 1.5; only A at the channel level: ratio 2
        assert by_channel[4][0] / by_channel[0][0] == pytest.approx(2 ** 1.5)
        assert by_channel[4][1] / by_channel[0][1] == pytest.approx(2.0)

    def test_without_a_channel_fdr_one_level(self):
        rows = [("KRAS", 1, 0, "A", 10.0, None), ("KRAS", 2, 0, "A", 20.0, None)]
        q = protein_quantities(self._ids(rows, channel_q=False), 0.01, SAMPLES)
        assert "Protein_Channel_MaxLFQ" not in q.columns
        assert dict(zip(q["run_idx"], q["Protein_MaxLFQ"])) == pytest.approx({1: 10.0, 2: 20.0})

    def test_a_precursor_without_an_ms1_quantity_is_left_out(self):
        # B has no plex_Area in run 2: only A gives the ratio
        rows = [("KRAS", 1, 0, "A", 10.0, 0.001), ("KRAS", 2, 0, "A", 20.0, 0.001),
                ("KRAS", 1, 0, "B", 10.0, 0.001), ("KRAS", 2, 0, "B", 0.0, 0.001)]
        q = protein_quantities(self._ids(rows), 0.01, SAMPLES)
        values = dict(zip(q["run_idx"], q["Protein_MaxLFQ"]))
        assert values[2] / values[1] == pytest.approx(2.0)
