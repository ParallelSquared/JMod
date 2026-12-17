"""--tP_decoy_placement / --raw_rt_error_features: the tP_decoy time channel need not copy time channel 0, and the
scoring model can be kept from seeing the RT error in minutes next to the per-channel-scaled one."""
import numpy as np

from src import config
import src.fdr_analysis as fa
from src.tP_decoy import place_tP_decoy_channel
from tests.test_abs_rt_features import _table, seen  # noqa: F401  (fixture)

PER_CH = np.array([[10.0, 12.0, 15.0], [20.0, 22.5, 26.0]])
B, S = [0.6, 1.2, 0.9], [0.15, 0.30, 0.225]


def test_ch0_placement_is_the_old_behaviour():
    per_ch, gap, b, s = place_tP_decoy_channel(PER_CH, B, S)
    assert np.allclose(per_ch[:, 3], [8.0, 17.5]) and np.allclose(gap, [2.0, 2.5])
    assert b == B + [0.6] and s == S + [0.15]


def test_mean_placement_copies_no_channel():
    per_ch, gap, b, s = place_tP_decoy_channel(PER_CH, B, S, mean=True)
    assert np.allclose(gap, [2.5, 3.0]) and np.allclose(per_ch[:, 3], [7.5, 17.0])
    assert np.isclose(b[3], 0.9) and np.isclose(s[3], 0.225) and b[:3] == B and s[:3] == S
    assert np.array_equal(per_ch[:, :3], PER_CH)


def test_no_per_channel_window_in_use():
    _, _, b, s = place_tP_decoy_channel(PER_CH, None, [], mean=True)
    assert b is None and s == []


def _scaled(t):
    t["sq_rt_error"] = t.rt_error ** 2
    t["rt_error_z_time_channel"] = t.rt_error / 0.2
    t["abs_rt_error_z_time_channel"] = t.rt_error_z_time_channel.abs()
    return t


def test_raw_rt_error_left_out_scaled_kept(seen, monkeypatch):
    monkeypatch.setattr(config.args, "raw_rt_error_features", "off", raising=False)
    fa.score_precursors(_scaled(_table()), target_decoy_ratio=1.0, model_type="xg")
    assert len(seen) == 3
    for c in seen:
        assert "rt_error" not in c and "sq_rt_error" not in c
        assert "rt_error_z_time_channel" in c and "abs_rt_error_z_time_channel" in c and "predicted_rt_qbin" in c


def test_raw_rt_error_default_and_without_scaled_inputs(seen, monkeypatch):
    fa.score_precursors(_scaled(_table()), target_decoy_ratio=1.0, model_type="xg")
    monkeypatch.setattr(config.args, "raw_rt_error_features", "off", raising=False)
    fa.score_precursors(_table(), target_decoy_ratio=1.0, model_type="xg")   # no scaled inputs: raw ones stay
    assert all("rt_error" in c for c in seen)
