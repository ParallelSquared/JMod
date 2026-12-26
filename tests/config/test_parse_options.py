import datetime
import json
import os

import pytest

from src.config import parse_options
from src.utils.errors import JModError


def options(**changes):
    """parse_args' options for an empty command line, with *changes*."""
    args, _ = parse_options.parse_args([])
    vars(args).update(changes)
    return args


class TestParseArgs:
    def test_importing_reads_no_command_line(self):
        assert not hasattr(parse_options, "args") and not hasattr(parse_options, "cli_args")

    def test_every_option_and_the_typed_ones(self):
        args, typed = parse_options.parse_args(["--require_ms1", "-i", "a.mzML"])
        assert (args.require_ms1, args.mzml, args.fdr) == (True, ["a.mzML"], 0.01)
        assert typed == {"require_ms1": True, "mzml": ["a.mzML"]}  # no defaults for the rest

    def test_each_call_its_own_options(self):
        first, _ = parse_options.parse_args([])
        first.fdr = 0.5
        assert parse_options.parse_args([])[0].fdr == 0.01


class TestFdrFlag:
    def test_one_percent_by_default(self):
        assert parse_options.parser.parse_args([]).fdr == 0.01

    def test_given_as_a_fraction(self):
        assert parse_options.parser.parse_args(["--fdr", "0.05"]).fdr == 0.05


class TestOutputLevel:
    def test_1_by_default(self):
        assert parse_options.parser.parse_args([]).output_level == 1



class TestDataFileFlag:
    def test_repeated_i_gives_a_list(self):
        args = parse_options.parser.parse_args(["-i", "a.mzML", "-i", "b.mzML"])
        assert args.mzml == ["a.mzML", "b.mzML"]

    def test_no_i_gives_none(self):
        assert parse_options.parser.parse_args([]).mzml is None


class TestLoadConfigFromJson:
    def test_mzml_list_is_loaded(self, tmp_path):
        args = options()
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"mzml": ["a.mzML", "b.mzML"]}))
        parse_options.load_config_from_json(str(path), args, {})
        assert args.mzml == ["a.mzML", "b.mzML"]

    def test_unescaped_backslash_raises_with_hint(self, tmp_path):
        path = tmp_path / "config.json"
        path.write_text('{"mzml": "C:\\Users\\me\\run.mzML"}')  # single backslashes: invalid JSON
        with pytest.raises(JModError, match="forward slashes"):
            parse_options.load_config_from_json(str(path), options(), {})

    def test_recorded_config_json_is_not_loaded(self, tmp_path):
        # A JSON JMod wrote names the JSON its own run came from; that is not a setting
        path = tmp_path / "JMod_config.json"
        path.write_text(json.dumps({"config_json": "an/earlier/config.json"}))
        args = options(config_json=str(path))
        parse_options.load_config_from_json(str(path), args, {})
        assert args.config_json == str(path)

    def test_sdk_paths_in_the_json_are_not_loaded(self, tmp_path):
        # Where the computer that wrote the JSON had its SDKs; this one uses its settings
        args = options()
        path = tmp_path / "JMod_config.json"
        path.write_text(json.dumps({"rawfilereader_path": "C:/Users/equip/netstandard2.0",
                                    "bruker_sdk_path": "C:/Users/equip/timsdata"}))
        parse_options.load_config_from_json(str(path), args, {})
        assert args.rawfilereader_path is None
        assert args.bruker_sdk_path is None

    def test_sdk_paths_typed_on_the_command_line_still_win(self, tmp_path):
        args = options()
        path = tmp_path / "JMod_config.json"
        path.write_text(json.dumps({"rawfilereader_path": "C:/Users/equip/netstandard2.0"}))
        parse_options.load_config_from_json(str(path), args, {"rawfilereader_path": "D:/my/netstandard2.0"})
        assert args.rawfilereader_path == "D:/my/netstandard2.0"

    # Until c395306, no_ms1_req was true unless --no_ms1_req was passed, and true required MS1
    @pytest.mark.parametrize("old", [True, False])
    def test_old_no_ms1_req_is_read_as_require_ms1(self, tmp_path, old):
        args = options(require_ms1=not old)
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"no_ms1_req": old}))
        warnings = parse_options.load_config_from_json(str(path), args, {})
        assert args.require_ms1 is old
        assert not hasattr(args, "no_ms1_req")
        assert "no_ms1_req" in warnings[0]

    def test_additional_config_is_ignored_with_a_warning(self, tmp_path):
        args = options()
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"additional_config": {"rt_tol": 1}}))
        warnings = parse_options.load_config_from_json(str(path), args, {})
        assert not hasattr(parse_options, "rt_tol") and args.rt_tol == options().rt_tol
        assert "additional_config (rt_tol)" in warnings[0]

    @pytest.mark.parametrize("saved, warnings", [(datetime.datetime(2026, 8, 1), 1),
                                                 (datetime.datetime(2026, 10, 27), 2)])
    def test_old_no_ms1_req_saved_since_c395306_is_flagged(self, tmp_path, saved, warnings):
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"no_ms1_req": True}))
        os.utime(path, (saved.timestamp(), saved.timestamp()))
        assert len(parse_options.load_config_from_json(str(path), options(require_ms1=False), {})) == warnings

    def test_a_json_without_old_keys_has_no_warnings(self, tmp_path):
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"ppm": 20.0}))
        assert parse_options.load_config_from_json(str(path), options(), {}) == []

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(JModError, match="Could not open config JSON"):
            parse_options.load_config_from_json(str(tmp_path / "missing.json"), options(), {})


# A valid set of inputs
INPUTS = dict(config_json=None, speclib="lib.tsv", mzml=["a.mzML"], mzml_folder=None, tag="None", SILAC=None)


class TestSetup:
    def test_no_spectral_library_raises(self):
        with pytest.raises(JModError, match="No spectral library given"):
            parse_options.setup(options(**{**INPUTS, "speclib": None}), {})

    def test_no_data_files_raises(self):
        with pytest.raises(JModError, match="No data files given"):
            parse_options.setup(options(**{**INPUTS, "mzml": None}), {})

    def test_single_data_file_becomes_a_list(self):
        args = options(**{**INPUTS, "mzml": "a.mzML"})
        parse_options.setup(args, {})
        assert args.mzml == ["a.mzML"]

    @pytest.mark.parametrize("fdr", [0, -0.01, 1.5, 5])
    def test_an_fdr_outside_0_and_1_raises(self, fdr):
        with pytest.raises(JModError, match="--fdr must be above 0 and at most 1"):
            parse_options.setup(options(**INPUTS, fdr=fdr), {})

    def test_an_fdr_of_1_is_allowed(self):
        args = options(**INPUTS, fdr=1)
        parse_options.setup(args, {})
        assert args.fdr == 1.0

    def test_fdr_from_a_json_is_a_number(self):
        args = options(**INPUTS, fdr="0.05")
        parse_options.setup(args, {})
        assert args.fdr == 0.05

    @pytest.mark.parametrize("level", [0, 4, "debug"])
    def test_an_output_level_other_than_1_2_or_3_raises(self, level):
        with pytest.raises(JModError, match="--output_level must be 1, 2 or 3"):
            parse_options.setup(options(**INPUTS, output_level=level), {})

    def test_an_output_level_from_a_json_is_a_number(self):
        args = options(**INPUTS, output_level="3")
        parse_options.setup(args, {})
        assert args.output_level == 3

    def test_no_config_json_no_warnings(self):
        assert parse_options.setup(options(**INPUTS), {}) == []

    def test_the_config_json_is_loaded_under_the_typed_options(self, tmp_path):
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"ppm": 20.0, "fdr": 0.05, "no_ms1_req": True}))
        args = options(**{**INPUTS, "config_json": str(path)}, ppm=5.0)
        warnings = parse_options.setup(args, {"ppm": 5.0})
        assert (args.ppm, args.fdr) == (5.0, 0.05)
        assert "no_ms1_req" in warnings[0]


class TestDataFolder:
    @pytest.fixture
    def data_folder(self, tmp_path):
        """A folder with two data files and a Bruker .d folder, plus things
        that are not data files."""
        folder = tmp_path / "data"
        folder.mkdir()
        for name in ["b.mzML", "a.RAW", "notes.txt", "fake.d"]:  # fake.d is a file, not a .d folder
            (folder / name).write_text("")
        (folder / "c.d").mkdir()
        (folder / "sub").mkdir()
        (folder / "sub" / "deep.mzML").write_text("")  # subfolders are not searched
        return folder

    @staticmethod
    def _inputs(**changes):
        return options(**{**INPUTS, "mzml": None, **changes})

    def test_folder_gives_its_data_files_sorted(self, data_folder):
        args = self._inputs(mzml_folder=str(data_folder))
        parse_options.setup(args, {})
        assert [os.path.basename(f) for f in args.mzml] == ["a.RAW", "b.mzML", "c.d"]

    def test_folder_and_i_combine_without_duplicates(self, data_folder):
        args = self._inputs(mzml=["x.mzML", f"{data_folder}/b.mzML"], mzml_folder=str(data_folder))
        parse_options.setup(args, {})
        assert [os.path.basename(f) for f in args.mzml] == ["x.mzML", "b.mzML", "a.RAW", "c.d"]

    def test_missing_folder_raises(self, data_folder):
        with pytest.raises(JModError, match="Data folder not found"):
            parse_options.setup(self._inputs(mzml_folder=str(data_folder / "missing")), {})

    def test_folder_without_data_files_raises(self, data_folder):
        (data_folder / "empty").mkdir()
        with pytest.raises(JModError, match="No .mzML, .raw or .d data files"):
            parse_options.setup(self._inputs(mzml_folder=str(data_folder / "empty")), {})


class TestCommandLineOverrides:
    def test_typed_option_beats_the_json(self, tmp_path):
        args = options(ppm=5.0)
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"ppm": 20.0}))
        parse_options.load_config_from_json(str(path), args, {"ppm": 5.0})
        assert args.ppm == 5.0

    def test_i_replaces_the_json_files(self, tmp_path):
        args = options(mzml=["c.mzML"])
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"mzml": ["a.mzML", "b.mzML"]}))
        parse_options.load_config_from_json(str(path), args, {"mzml": ["c.mzML"]})
        assert args.mzml == ["c.mzML"]

    def test_folder_replaces_the_json_files(self, tmp_path):
        args = options(mzml_folder="new_data")
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"mzml": ["a.mzML", "b.mzML"]}))
        parse_options.load_config_from_json(str(path), args, {"mzml_folder": "new_data"})
        assert (args.mzml, args.mzml_folder) == (None, "new_data")
