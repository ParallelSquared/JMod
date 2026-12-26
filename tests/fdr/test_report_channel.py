import numpy as np
import pandas as pd
import polars as pl

from src.fdr import report
from src.fdr.report import plot_feature_importance
from src.fdr.report_channel import (IDS_PLOT, IMPORTANCE_PLOT, RETAINED_PLOT, SCORE_PLOT, plot_channel_fdr,
                                   plot_channel_scores, retained_counts, score_cutoffs)


class TestOptions:
    def test_no_channel_fdr_plots_option(self):
        import argparse
        from src.config.parse_options import _add_arguments
        parser = argparse.ArgumentParser()
        _add_arguments(parser)
        assert not hasattr(parser.parse_args([]), "channel_fdr_plots")


class TestChannelFdrPlots:
    def _scored(self):
        # two sets of three channels, 20 the decoy
        return pl.DataFrame({
            "untag_prec": ["A", "A", "A", "B", "B", "B"], "seq": list("abcdef"),
            "channel": [0.0, 4.0, 20.0, 0.0, 4.0, 20.0],
            "is_decoy_channel": [False, False, True, False, False, True],
            "cosine_chan": [0.9, 0.99, 0.5, 1.0, 0.7, 1.0],
            "Channel_Qvalue": [0.02, 0.001, None, 0.005, 0.3, None]})

    def test_retained_counts_leave_out_the_decoy_channel(self):
        assert retained_counts(self._scored(), 0.01) == {0.0: (1, 2), 4.0: (1, 2)}
        assert retained_counts(self._scored(), 0.5) == {0.0: (2, 2), 4.0: (2, 2)}

    def test_every_channel_fdr_plot(self, tmp_path):
        plot_channel_fdr(self._scored(), str(tmp_path), 0.01, importance=self._importance())
        for name in (IDS_PLOT, RETAINED_PLOT, IMPORTANCE_PLOT):
            assert (tmp_path / name).exists()
        assert not (tmp_path / "ECDF").exists()

    def test_no_ids_plot_without_channel_qvalues(self, tmp_path):
        plot_channel_fdr(self._scored().drop("Channel_Qvalue"), str(tmp_path), 0.01)
        assert not list(tmp_path.iterdir())

    @staticmethod
    def _importance():
        return pd.DataFrame({"share_of_total_gain": [0.6, 0.3, 0.1], "share_of_total_gain_sd": [0.05, 0.02, 0.01]},
                            index=pd.Index(["ms1_cor", "cosine_chan", "z"], name="feature"))

    def test_feature_importance(self, tmp_path):
        plot_feature_importance(self._importance(), str(tmp_path), top=2)
        assert (tmp_path / report.IMPORTANCE_PLOT).exists()


class TestChannelStyles:
    def test_the_decoy_apart_and_reused_colours_dashed(self):
        from src.fdr.report_channel import _styles
        from src.utils.figures import CHANNEL_COLORS
        groups = [(float(c), False, None, 0) for c in range(15)] + [(99.0, True, None, 0)]
        styles = _styles(groups)
        assert [s["color"] for s in styles[:15]] == CHANNEL_COLORS + CHANNEL_COLORS[:3]
        assert [s["linestyle"] for s in styles[:15]] == ["-"] * 12 + ["--"] * 3
        assert styles[15]["color"] == "black"


class TestChannelScores:
    @staticmethod
    def _scored(n=30):
        # channels 0 and 4 real, 20 the decoy; channel 4 has no row at q < 0.01
        rng = np.random.default_rng(0)
        channel = np.repeat([0.0, 4.0, 20.0], n)
        score = rng.uniform(0, 1, channel.size)
        q = np.where(channel == 0, np.linspace(0, 0.1, channel.size), 0.5)
        return pl.DataFrame({"untag_prec": [f"P{i % n}" for i in range(channel.size)], "channel": channel,
                             "is_decoy_channel": channel == 20, "ChannelScore": score,
                             "Channel_Qvalue": np.where(channel == 20, np.nan, q)}).with_columns(
            pl.col("Channel_Qvalue").fill_nan(None))

    def test_the_cutoff_is_the_lowest_passing_score(self):
        f = self._scored()
        passing = f.filter((pl.col("channel") == 0) & (pl.col("Channel_Qvalue") < 0.01))
        assert score_cutoffs(f, 0.01) == {0.0: passing["ChannelScore"].min(), 4.0: None}

    def test_written(self, tmp_path):
        plot_channel_scores(self._scored(), str(tmp_path), 0.01)
        assert [p.name for p in tmp_path.iterdir()] == [SCORE_PLOT]

    def test_a_channel_too_small_for_a_violin(self, tmp_path):
        plot_channel_scores(self._scored(n=3), str(tmp_path), 0.01)
        assert (tmp_path / SCORE_PLOT).exists()

    def test_nothing_without_scores(self, tmp_path):
        plot_channel_scores(self._scored().with_columns(pl.lit(None, pl.Float64).alias("ChannelScore")), str(tmp_path),
                            0.01)
        plot_channel_scores(self._scored().drop("ChannelScore"), str(tmp_path), 0.01)
        assert not list(tmp_path.iterdir())
