

"""bruker_d: the band spectra, the Bruker SDK's path, and the SDK's calibration
tables for .d files."""
import gc
import os
import sys
import weakref

import numpy as np
import pytest

from src.utils.errors import JModError
from src.utils.io import bruker_d as bd
from src.utils.io.bruker_d import BandSpectrum, resolve_bruker_sdk_path


def _band():
    # three runs, each sorted by m/z: [1, 3], [2, 4], [0.5, 5]
    mz = np.array([1.0, 3.0, 2.0, 4.0, 0.5, 5.0], dtype=np.float32)
    it = np.arange(6, dtype=np.float32)
    mob = np.linspace(0.8, 0.9, 6).astype(np.float32)
    return BandSpectrum((mz, it, mob), (0, 2, 4, 6))


def test_band_reads_merged_runs():
    s = _band()
    np.testing.assert_array_equal(s.mz, [0.5, 1.0, 2.0, 3.0, 4.0, 5.0])
    np.testing.assert_array_equal(s.intens, [4, 0, 2, 1, 3, 5])


def test_partial_assignment_keeps_band_for_the_rest():
    s = _band()
    s.mz = np.array([9.0], dtype=np.float32)
    np.testing.assert_array_equal(s.mz, [9.0])
    np.testing.assert_array_equal(s.intens, [4, 0, 2, 1, 3, 5])


def test_full_assignment_releases_group_buffer():
    # Replacing all three arrays: the group buffer must not stay alive behind
    # the new ones.
    buf = np.zeros(1000, dtype=np.float32)
    ref = weakref.ref(buf)
    s = BandSpectrum((buf, buf, buf), (0, 0, 0, 1000))
    del buf
    s.mz = np.array([1.0], dtype=np.float32)
    s.intens = np.array([2.0], dtype=np.float32)
    s.mobility = np.array([0.85], dtype=np.float32)
    gc.collect()
    assert ref() is None
    np.testing.assert_array_equal(s.mz, [1.0])
    np.testing.assert_array_equal(s.intens, [2.0])
    np.testing.assert_array_equal(s.mobility, np.array([0.85], dtype=np.float32))


def _random_group(rng):
    """A group buffer of three (m/z, mob, int)-sorted runs, with exact m/z ties
    across runs (raw TOF bins repeat m/z values)."""
    runs = []
    for n in rng.integers(0, 40, size=3):
        mz = rng.choice(np.arange(100, 140, dtype=np.float32), size=n)
        mob = rng.random(n).astype(np.float32)
        it = rng.random(n).astype(np.float32)
        o = np.lexsort((it, mob, mz))
        runs.append((mz[o], it[o], mob[o]))
    cuts = np.cumsum([0] + [len(r[0]) for r in runs])
    group = tuple(np.concatenate([r[k] for r in runs]) for k in range(3))
    return group, tuple(int(c) for c in cuts)


def test_gather_range_and_nearest_peak_match_merged_band():
    from src.utils.io.bruker_d import gather_range, merge_runs, nearest_peak
    rng = np.random.default_rng(0)
    for _ in range(300):
        (mz, it, mob), runs = _random_group(rng)
        bmz, bit, bmob = merge_runs(mz, it, mob, *runs)
        o = np.lexsort((bit, bmob, bmz))
        assert np.array_equal(o, np.arange(len(bmz)))          # merged in (mz, mob, int) order
        for lo, hi in [(105.0, 112.0), (99.0, 150.0), (120.0, 120.0), (200.0, 300.0)]:
            gmz, git, gmob = gather_range(mz, it, mob, *runs, lo, hi)
            a, b = np.searchsorted(bmz, lo), np.searchsorted(bmz, hi, side="right")
            np.testing.assert_array_equal(gmz, bmz[a:b])
            np.testing.assert_array_equal(git, bit[a:b])
            np.testing.assert_array_equal(gmob, bmob[a:b])
        for q in [99.5, 110.0, 110.5, 139.0, 141.0]:
            pred, succ = nearest_peak(mz, it, mob, *runs, q)
            pos = np.searchsorted(bmz, q)
            exp_pred = (bmz[pos - 1], bit[pos - 1]) if pos > 0 else None
            exp_succ = (bmz[pos], bit[pos]) if pos < len(bmz) else None
            assert (None if pred < 0 else (mz[pred], it[pred])) == exp_pred
            assert (None if succ < 0 else (mz[succ], it[succ])) == exp_succ


# ---- Resolution and validation of --bruker_sdk_path ----


@pytest.fixture
def fake_sdk(tmp_path):
    """A stand-in for the real SDK tree, including its thirdparty/ decoy."""
    root = tmp_path / "timsdata"
    for sub in ("win64", "linux64", "include/c", "examples", "thirdparty"):
        (root / sub).mkdir(parents=True)
    (root / "win64" / "timsdata.dll").write_bytes(b"")
    (root / "linux64" / "libtimsdata.so").write_bytes(b"")
    return root


def test_sdk_root_resolves_to_linux_library(fake_sdk):
    got = resolve_bruker_sdk_path(str(fake_sdk), platform="linux")
    assert got == str(fake_sdk / "linux64" / "libtimsdata.so")
    assert os.path.isabs(got) and os.path.isfile(got)


def test_sdk_root_resolves_to_windows_library(fake_sdk):
    got = resolve_bruker_sdk_path(str(fake_sdk), platform="win32")
    assert got == str(fake_sdk / "win64" / "timsdata.dll")


def test_platform_directory_directly(fake_sdk):
    got = resolve_bruker_sdk_path(str(fake_sdk / "linux64"), platform="linux")
    assert got == str(fake_sdk / "linux64" / "libtimsdata.so")


def test_library_file_directly(fake_sdk):
    lib = fake_sdk / "linux64" / "libtimsdata.so"
    assert resolve_bruker_sdk_path(str(lib), platform="linux") == str(lib)


def test_explicit_file_wins_regardless_of_name(tmp_path):
    # A versioned or renamed copy is taken at the user's word.
    lib = tmp_path / "libtimsdata.so.2.21"
    lib.write_bytes(b"")
    assert resolve_bruker_sdk_path(str(lib), platform="linux") == str(lib)


def test_found_two_levels_down(tmp_path):
    lib = tmp_path / "vendor" / "linux64" / "libtimsdata.so"
    lib.parent.mkdir(parents=True)
    lib.write_bytes(b"")
    assert resolve_bruker_sdk_path(str(tmp_path), platform="linux") == str(lib)


def test_not_found_three_levels_down(tmp_path):
    lib = tmp_path / "a" / "b" / "c" / "libtimsdata.so"
    lib.parent.mkdir(parents=True)
    lib.write_bytes(b"")
    with pytest.raises(JModError):
        resolve_bruker_sdk_path(str(tmp_path), platform="linux")


def test_search_is_deterministic(tmp_path):
    # Created out of alphabetical order: an unsorted iterdir would be free to
    # return either, and on some filesystems would return bbb first.
    for name in ("bbb", "aaa"):
        d = tmp_path / name
        d.mkdir()
        (d / "libtimsdata.so").write_bytes(b"")

    expected = str(tmp_path / "aaa" / "libtimsdata.so")
    for _ in range(5):
        assert resolve_bruker_sdk_path(str(tmp_path), platform="linux") == expected


def test_platform_directory_beats_general_search(fake_sdk):
    # aaa/ sorts before linux64/, so only the explicit platform-dir check keeps
    # the real SDK layout winning.
    decoy = fake_sdk / "aaa"
    decoy.mkdir()
    (decoy / "libtimsdata.so").write_bytes(b"")

    got = resolve_bruker_sdk_path(str(fake_sdk), platform="linux")
    assert got == str(fake_sdk / "linux64" / "libtimsdata.so")


def test_shallower_hit_beats_deeper(tmp_path):
    shallow = tmp_path / "zzz" / "libtimsdata.so"
    shallow.parent.mkdir(parents=True)
    shallow.write_bytes(b"")
    deep = tmp_path / "aaa" / "nested" / "libtimsdata.so"
    deep.parent.mkdir(parents=True)
    deep.write_bytes(b"")

    assert resolve_bruker_sdk_path(str(tmp_path), platform="linux") == str(shallow)


@pytest.mark.parametrize("value", [None, "", "   "])
def test_unspecified_returns_none(value):
    # The only path to the no-SDK approximation.
    assert resolve_bruker_sdk_path(value, platform="linux") is None


def test_quotes_are_stripped(fake_sdk):
    got = resolve_bruker_sdk_path(f'"{fake_sdk}"', platform="linux")
    assert got == str(fake_sdk / "linux64" / "libtimsdata.so")


def test_missing_path_raises(tmp_path):
    missing = tmp_path / "nope"
    with pytest.raises(JModError) as exc:
        resolve_bruker_sdk_path(str(missing), platform="linux")

    assert str(missing) in str(exc.value)
    assert "settings.json" in str(exc.value)


def test_directory_without_library_raises(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(JModError) as exc:
        resolve_bruker_sdk_path(str(tmp_path), platform="linux")
    assert "libtimsdata.so" in str(exc.value)


def test_wrong_platform_library_raises(fake_sdk):
    # linux64/libtimsdata.so is present, but a Windows run needs timsdata.dll.
    (fake_sdk / "win64" / "timsdata.dll").unlink()
    with pytest.raises(JModError) as exc:
        resolve_bruker_sdk_path(str(fake_sdk), platform="win32")
    assert "timsdata.dll" in str(exc.value)


def test_darwin_resolves_to_the_windows_library(fake_sdk):
    # Bruker publishes no macOS build; its Windows library runs under Wine.
    got = resolve_bruker_sdk_path(str(fake_sdk), platform="darwin")
    assert got == str((fake_sdk / "win64" / "timsdata.dll").resolve())


def test_darwin_unspecified_returns_none():
    assert resolve_bruker_sdk_path(None, platform="darwin") is None


@pytest.mark.parametrize("plat", ["linux", "win32", "darwin"])
def test_non_strict_returns_none_without_raising(tmp_path, plat):
    # The GUI validates candidate paths with strict=False: no exception.
    assert resolve_bruker_sdk_path(str(tmp_path / "nope"),
                                   platform=plat, strict=False) is None


def test_non_strict_still_resolves_a_good_path(fake_sdk):
    got = resolve_bruker_sdk_path(str(fake_sdk), platform="linux", strict=False)
    assert got == str(fake_sdk / "linux64" / "libtimsdata.so")


class TestResolveBrukerSetting:
    """CLI-vs-settings precedence and persistence in run_jmod."""

    @pytest.fixture
    def settings_file(self, tmp_path, monkeypatch):
        import src.utils.gui_utils as gui_utils

        path = tmp_path / "settings" / "settings.json"
        monkeypatch.setattr(gui_utils, "SETTINGS_DIR", path.parent)
        monkeypatch.setattr(gui_utils, "SETTINGS_FILE", path)
        return path

    @pytest.fixture(autouse=True)
    def _linux(self, monkeypatch):
        # Pin the platform so these run identically on a macOS dev box and in
        # the linux/amd64 container.
        import src.utils.io.bruker_d as bruker_d

        real = bruker_d.resolve_bruker_sdk_path
        monkeypatch.setattr(
            bruker_d,
            "resolve_bruker_sdk_path",
            lambda p, **kw: real(p, platform="linux"),
        )

    def _read(self, settings_file):
        import json

        return json.loads(settings_file.read_text())

    def test_cli_path_is_resolved_and_persisted(self, fake_sdk, settings_file):
        from src.utils.io.bruker_d import resolve_bruker_setting

        got = resolve_bruker_setting(str(fake_sdk))

        expected = str(fake_sdk / "linux64" / "libtimsdata.so")
        assert got == expected
        # The resolved file is stored, not the directory the user typed.
        assert self._read(settings_file)["bruker_sdk_path"] == expected

    def test_bad_cli_path_does_not_touch_settings(self, tmp_path, settings_file):
        from src.utils.io.bruker_d import resolve_bruker_setting

        with pytest.raises(JModError):
            resolve_bruker_setting(str(tmp_path / "nope"))

        # Regression: the old code persisted before validating, so a typo became
        # the stored default for every later run.
        assert not settings_file.exists()

    def test_stored_setting_used_when_no_cli_arg(self, fake_sdk, settings_file):
        import json

        from src.utils.io.bruker_d import resolve_bruker_setting

        lib = str(fake_sdk / "linux64" / "libtimsdata.so")
        settings_file.parent.mkdir(parents=True, exist_ok=True)
        settings_file.write_text(json.dumps({"bruker_sdk_path": lib}))

        assert resolve_bruker_setting(None) == lib

    def test_stored_setting_is_validated_too(self, tmp_path, settings_file):
        import json

        from src.utils.io.bruker_d import resolve_bruker_setting

        settings_file.parent.mkdir(parents=True, exist_ok=True)
        settings_file.write_text(json.dumps({"bruker_sdk_path": str(tmp_path / "gone")}))

        # A stale stored path fails loudly rather than degrading to the
        # approximation, which would silently produce non-matching m/z.
        with pytest.raises(JModError):
            resolve_bruker_setting(None)

    def test_nothing_specified_returns_none(self, settings_file):
        from src.utils.io.bruker_d import resolve_bruker_setting

        assert resolve_bruker_setting(None) is None

    def test_empty_cli_arg_clears_stored_setting(self, fake_sdk, settings_file):
        import json

        from src.utils.io.bruker_d import resolve_bruker_setting

        settings_file.parent.mkdir(parents=True, exist_ok=True)
        settings_file.write_text(
            json.dumps({"bruker_sdk_path": str(fake_sdk / "linux64" / "libtimsdata.so")})
        )

        assert resolve_bruker_setting("") is None
        assert self._read(settings_file)["bruker_sdk_path"] is None


# --- which command computes the calibration tables, per platform -----------

class _Done:
    returncode = 0
    stdout = "ok"
    stderr = ""


@pytest.fixture
def capture_run(monkeypatch):
    """Stub subprocess.run: record the command and write calibration.json."""
    import subprocess
    seen = {}

    def run(cmd, env=None, **kw):
        seen["cmd"], seen["env"] = cmd, env
        out = cmd[-1]
        if out.startswith("Z:"):        # Wine path back to the Mac path
            out = out[2:].replace("\\", "/")
        os.makedirs(out, exist_ok=True)
        open(os.path.join(out, "calibration.json"), "w").write("{}")
        return _Done()
    monkeypatch.setattr(subprocess, "run", run)
    return seen


@pytest.mark.parametrize("plat", ["linux", "win32"])
def test_linux_and_windows_run_the_sdk_natively(tmp_path, monkeypatch, capture_run, plat):
    from src.utils.io import bruker_d as bd
    monkeypatch.setattr(sys, "platform", plat)
    d = tmp_path / "run.d"; d.mkdir()
    tables = bd._sdk_calibration_tables(str(d), "/sdk/libtimsdata.so")
    cmd = capture_run["cmd"]
    assert cmd[0] == sys.executable and cmd[1] == bd._SDK_TABLES_SCRIPT
    assert cmd[2] == "/sdk/libtimsdata.so" and capture_run["env"] is None
    assert os.path.isfile(os.path.join(tables, "calibration.json"))


def test_macos_runs_the_windows_sdk_under_the_users_wine(tmp_path, monkeypatch, capture_run):
    # wine from PATH, the Windows python on the Wine prefix's PATH, and the
    # user's own WINEPREFIX passed through untouched
    import shutil
    from src.utils.io import bruker_d as bd
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/local/bin/wine" if name == "wine" else None)
    monkeypatch.setenv("WINEPREFIX", str(tmp_path / "prefix"))
    monkeypatch.setattr(sys, "platform", "darwin")
    d = tmp_path / "run.d"; d.mkdir()
    bd._sdk_calibration_tables(str(d), str(tmp_path / "sdk" / "timsdata.dll"))
    cmd = capture_run["cmd"]
    assert cmd[:2] == ["/usr/local/bin/wine", "python"]
    assert cmd[2] == bd._wine_path(bd._SDK_TABLES_SCRIPT)
    assert cmd[3] == bd._wine_path(str(tmp_path / "sdk" / "timsdata.dll"))
    assert capture_run["env"]["WINEPREFIX"] == str(tmp_path / "prefix")


def test_macos_without_wine_fails_with_the_requirements(tmp_path, monkeypatch, capture_run):
    import shutil
    from src.utils.io import bruker_d as bd
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setattr(sys, "platform", "darwin")
    d = tmp_path / "run.d"; d.mkdir()
    with pytest.raises(JModError, match="wine python --version"):
        bd._sdk_calibration_tables(str(d), "/sdk/timsdata.dll")
    assert "cmd" not in capture_run


@pytest.mark.parametrize("plat", ["linux", "win32", "darwin"])
def test_the_sdk_is_required(tmp_path, monkeypatch, capture_run, plat):
    from src.utils.io import bruker_d as bd
    monkeypatch.setattr(sys, "platform", plat)
    d = tmp_path / "run.d"; d.mkdir()
    with pytest.raises(JModError):
        bd._sdk_calibration_tables(str(d), None)
    assert "cmd" not in capture_run


def test_cached_tables_are_reused(tmp_path, capture_run):
    from src.utils.io import bruker_d as bd
    d = tmp_path / "run.d"; (d / bd._SDK_TABLES_DIR).mkdir(parents=True)
    (d / bd._SDK_TABLES_DIR / "calibration.json").write_text("{}")
    bd._sdk_calibration_tables(str(d), "/sdk/libtimsdata.so")
    assert "cmd" not in capture_run


# ---- A .d without peaks.parquet is read raw, with Bruker's calibration tables ----


def _cal(n_tof=5, n_scan=3):
    return {"mz_values": np.linspace(100.0, 200.0, n_tof),
            "mobility_values": np.linspace(1.4, 0.6, n_scan)}


def _write_tables(tables_dir, mz, ook0):
    os.makedirs(tables_dir, exist_ok=True)
    np.save(os.path.join(tables_dir, "mz.npy"), mz)
    np.save(os.path.join(tables_dir, "ook0.npy"), ook0)
    with open(os.path.join(tables_dir, "calibration.json"), "w") as f:
        f.write("{}")


def test_tables_replace_the_estimates(tmp_path):
    cal = _cal()
    mz = np.linspace(100.1, 200.1, 5)
    ook0 = np.linspace(1.41, 0.61, 3)
    _write_tables(tmp_path, mz, ook0)
    bd._load_sdk_tables(str(tmp_path), cal)
    assert np.array_equal(cal["mz_values"], mz)
    assert np.array_equal(cal["mobility_values"], ook0)


@pytest.mark.parametrize("mz, ook0", [
    (np.zeros(4), np.zeros(3)),                       # too few TOF indices
    (np.zeros(5), np.zeros(4)),                       # too many scans
    (np.zeros(5, dtype=np.float32), np.zeros(3)),     # wrong dtype
])
def test_tables_must_match_the_estimates_shape(tmp_path, mz, ook0):
    _write_tables(tmp_path, mz, ook0)
    with pytest.raises(ValueError, match="expected float64"):
        bd._load_sdk_tables(str(tmp_path), _cal())


def test_cached_tables_skip_the_sdk(tmp_path, monkeypatch):
    tables = tmp_path / bd._SDK_TABLES_DIR
    _write_tables(tables, np.zeros(5), np.zeros(3))
    monkeypatch.setattr("subprocess.run", lambda *a, **k: pytest.fail("recomputed"))
    assert bd._sdk_calibration_tables(str(tmp_path)) == str(tables)


@pytest.mark.skipif(os.name == "nt", reason="a macOS path, as only a Mac (running Wine) has them; "
                                           "on Windows os.path.abspath adds a drive letter")
def test_wine_path():
    assert bd._wine_path("/Users/me/run 1.d") == r"Z:\Users\me\run 1.d"


def _fake_d(tmp_path, parquet):
    d = tmp_path / "run_1.d"
    d.mkdir()
    for name in ("analysis.tdf", "analysis.tdf_bin") + (("peaks.parquet",) if parquet else ()):
        (d / name).write_bytes(b"")
    return d


@pytest.fixture
def stub_loader(monkeypatch):
    """Stub everything _load_d calls; record which peak source it chose."""
    calls = {}
    monkeypatch.setattr(bd, "_load_calibration", lambda p: dict(
        _cal(), frame_ids=None, ms_level=None, im_range_lower=0.6, im_range_upper=1.4))
    monkeypatch.setattr(bd, "_load_dia_windows", lambda *a: None)
    monkeypatch.setattr(bd, "_sdk_calibration_tables",
                        lambda d, sdk=None: calls.setdefault("tables", d) and "TABLES")
    monkeypatch.setattr(bd, "_load_sdk_tables",
                        lambda t, cal: calls.setdefault("loaded", t))

    class SF:
        ms1scans = ms2scans = []

    def _build(filepath, raw_d_path, cal, dia, bins):
        calls["build"] = raw_d_path
        return SF()

    monkeypatch.setattr(bd, "_build_spectrum_file", _build)
    return calls


def test_without_peaks_parquet_reads_raw_with_sdk_tables(tmp_path, stub_loader):
    d = _fake_d(tmp_path, parquet=False)
    bd._load_d(str(d) + "/")
    assert stub_loader["tables"] == str(d)
    assert stub_loader["loaded"] == "TABLES"
    assert stub_loader["build"] == str(d)
    assert not (d / "peaks.parquet").exists()


def test_a_peaks_parquet_is_ignored_and_the_raw_ions_are_read(tmp_path, stub_loader):
    # .d data is always read raw with Bruker's calibration; a centroided
    # peaks.parquet in the folder is not used.
    d = _fake_d(tmp_path, parquet=True)
    bd._load_d(str(d))
    assert stub_loader["tables"] == str(d)
    assert stub_loader["loaded"] == "TABLES"
    assert stub_loader["build"] == str(d)
