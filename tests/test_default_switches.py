"""Default-on switches: the new features are on by default, their old flags are still
accepted, --no_<name> turns each off, and options that follow --ms2_auto_calib resolve in
config.resolve_auto_defaults."""
import pytest

import src.config as config

NEW = ("ms2_auto_calib", "ms1_apex_features", "tP_decoy_channel", "sibling_scores", "implied_rt_features",
       "ms1_isotope_features")
OLD_FLAGS = ["--ms2_auto_calib", "--tP_decoy_channel", "--sibling_scores", "--implied_rt_features",
             "--ms1_apex_features", "--first_ms2_ppm", "20", "--ms2_tol_mode", "intensity_mz",
             "--ms2_tol_mz_beta", "auto", "--ms2_tol_cov", "0.99"]


def _resolved(monkeypatch, argv):
    ns = config.parser.parse_args(argv)
    monkeypatch.setattr(config, "args", ns)
    config.resolve_auto_defaults()
    return ns


def _view(ns):
    return {k: getattr(ns, k) for k in NEW + ("ms2_tol_mode", "ms2_tol_mz_beta", "ms2_tol_cov", "first_ms2_ppm")}


def test_no_flags_is_the_recommended_set(monkeypatch):
    a = _resolved(monkeypatch, [])
    assert all(getattr(a, k) is True for k in NEW)
    assert a.ms2_tol_mode == "intensity_mz"
    assert a.ms2_tol_mz_beta == "auto"
    assert a.ms2_tol_cov == pytest.approx(0.99)
    assert a.first_ms2_ppm == pytest.approx(20.0)
    assert a.ms2_tol_core_k == pytest.approx(3.5)


def test_old_explicit_flags_still_mean_on(monkeypatch):
    assert _view(_resolved(monkeypatch, OLD_FLAGS)) == _view(_resolved(monkeypatch, []))


def test_off_switches_restore_the_previous_behaviour(monkeypatch):
    a = _resolved(monkeypatch, ["--no_ms2_auto_calib", "--no_ms1_apex_features", "--no_tP_decoy_channel"])
    assert not any(getattr(a, k) for k in NEW)
    assert a.ms2_tol_mode == "fixed"
    assert a.first_ms2_ppm == pytest.approx(10.0)


def test_no_tP_decoy_turns_off_the_sibling_pass(monkeypatch):
    a = _resolved(monkeypatch, ["--no_tP_decoy_channel"])
    assert a.ms2_auto_calib and a.ms1_apex_features
    assert not (a.tP_decoy_channel or a.sibling_scores or a.implied_rt_features)


def test_single_off_switch(monkeypatch):
    a = _resolved(monkeypatch, ["--no_sibling_scores"])
    assert a.sibling_scores is False
    assert a.tP_decoy_channel and a.implied_rt_features


def test_explicit_values_win_over_auto(monkeypatch):
    a = _resolved(monkeypatch, ["--no_ms2_auto_calib", "--first_ms2_ppm", "15", "--ms2_tol_mode", "intensity"])
    assert a.first_ms2_ppm == pytest.approx(15.0)
    assert a.ms2_tol_mode == "intensity"
    a = _resolved(monkeypatch, ["--ms2_tol_mode", "fixed"])
    assert a.ms2_tol_mode == "fixed" and a.ms2_auto_calib


def test_config_json_without_the_keys_takes_the_new_defaults(monkeypatch, tmp_path):
    import json
    p = tmp_path / "old_config.json"
    p.write_text(json.dumps({"ppm": 10, "iso": True}))
    ns = config.parser.parse_args([])
    monkeypatch.setattr(config, "args", ns)
    config.load_config_from_json(str(p))   # raises if the file cannot be read
    config.resolve_auto_defaults()
    assert ns.ms2_auto_calib and ns.ms2_tol_mode == "intensity_mz" and ns.first_ms2_ppm == pytest.approx(20.0)


def test_config_json_can_turn_calibration_off(monkeypatch, tmp_path):
    import json
    p = tmp_path / "off_config.json"
    p.write_text(json.dumps({"ms2_auto_calib": False, "tP_decoy_channel": False}))
    ns = config.parser.parse_args([])
    monkeypatch.setattr(config, "args", ns)
    config.load_config_from_json(str(p))   # raises if the file cannot be read
    config.resolve_auto_defaults()
    assert ns.ms2_tol_mode == "fixed" and ns.first_ms2_ppm == pytest.approx(10.0)
    assert not (ns.sibling_scores or ns.implied_rt_features)
