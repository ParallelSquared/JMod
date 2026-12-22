import datetime
import json
import os

import pytest

import src.config as config
from src.utils.errors import JModError


class TestFdrFlag:
    def test_one_percent_by_default(self):
        assert config.parser.parse_args([]).fdr == 0.01

    def test_given_as_a_fraction(self):
        assert config.parser.parse_args(["--fdr", "0.05"]).fdr == 0.05


class TestOutputLevel:
    def test_1_by_default(self):
        assert config.parser.parse_args([]).output_level == 1

    @pytest.mark.parametrize("level, full, debug", [(1, False, False), (2, True, False), (3, True, True)])
    def test_what_each_level_writes(self, monkeypatch, level, full, debug):
        monkeypatch.setattr(config.args, "output_level", level)
        assert (config.full_output(), config.debug()) == (full, debug)


class TestDataFileFlag:
    def test_repeated_i_gives_a_list(self):
        args = config.parser.parse_args(["-i", "a.mzML", "-i", "b.mzML"])
        assert args.mzml == ["a.mzML", "b.mzML"]

    def test_no_i_gives_none(self):
        assert config.parser.parse_args([]).mzml is None


class TestLoadConfigFromJson:
    def test_mzml_list_is_loaded(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config.args, "mzml", None)
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"mzml": ["a.mzML", "b.mzML"]}))
        config.load_config_from_json(str(path))
        assert config.args.mzml == ["a.mzML", "b.mzML"]

    def test_unescaped_backslash_raises_with_hint(self, tmp_path):
        path = tmp_path / "config.json"
        path.write_text('{"mzml": "C:\\Users\\me\\run.mzML"}')  # single backslashes: invalid JSON
        with pytest.raises(JModError, match="forward slashes"):
            config.load_config_from_json(str(path))

    def test_recorded_config_json_is_not_loaded(self, tmp_path, monkeypatch):
        # A JSON JMod wrote names the JSON its own run came from; that is not a setting
        path = tmp_path / "JMod_config.json"
        path.write_text(json.dumps({"config_json": "an/earlier/config.json"}))
        monkeypatch.setattr(config.args, "config_json", str(path))
        config.load_config_from_json(str(path))
        assert config.args.config_json == str(path)

    def test_sdk_paths_in_the_json_are_not_loaded(self, tmp_path, monkeypatch):
        # Where the computer that wrote the JSON had its SDKs; this one uses its settings
        monkeypatch.setattr(config.args, "rawfilereader_path", None)
        monkeypatch.setattr(config.args, "bruker_sdk_path", None)
        monkeypatch.setattr(config, "cli_args", {})
        path = tmp_path / "JMod_config.json"
        path.write_text(json.dumps({"rawfilereader_path": "C:/Users/equip/netstandard2.0",
                                    "bruker_sdk_path": "C:/Users/equip/timsdata"}))
        config.load_config_from_json(str(path))
        assert config.args.rawfilereader_path is None
        assert config.args.bruker_sdk_path is None

    def test_sdk_paths_typed_on_the_command_line_still_win(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config.args, "rawfilereader_path", None)
        monkeypatch.setattr(config, "cli_args", {"rawfilereader_path": "D:/my/netstandard2.0"})
        path = tmp_path / "JMod_config.json"
        path.write_text(json.dumps({"rawfilereader_path": "C:/Users/equip/netstandard2.0"}))
        config.load_config_from_json(str(path))
        assert config.args.rawfilereader_path == "D:/my/netstandard2.0"

    # Until c395306, no_ms1_req was true unless --no_ms1_req was passed, and true required MS1
    @pytest.mark.parametrize("old", [True, False])
    def test_old_no_ms1_req_is_read_as_require_ms1(self, tmp_path, monkeypatch, old):
        monkeypatch.setattr(config.args, "require_ms1", not old)
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"no_ms1_req": old}))
        config.load_config_from_json(str(path))
        assert config.args.require_ms1 is old
        assert not hasattr(config.args, "no_ms1_req")
        assert "no_ms1_req" in config.config_warnings[0]

    def test_additional_config_is_ignored_with_a_warning(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "rt_width", 1.5)
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"additional_config": {"rt_width": 9}}))
        config.load_config_from_json(str(path))
        assert config.rt_width == 1.5
        assert "additional_config (rt_width)" in config.config_warnings[0]

    @pytest.mark.parametrize("saved, warnings", [(datetime.datetime(2026, 8, 1), 1),
                                                 (datetime.datetime(2026, 10, 27), 2)])
    def test_old_no_ms1_req_saved_since_c395306_is_flagged(self, tmp_path, monkeypatch, saved, warnings):
        monkeypatch.setattr(config.args, "require_ms1", False)
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"no_ms1_req": True}))
        os.utime(path, (saved.timestamp(), saved.timestamp()))
        config.load_config_from_json(str(path))
        assert len(config.config_warnings) == warnings

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(JModError, match="Could not open config JSON"):
            config.load_config_from_json(str(tmp_path / "missing.json"))


class TestSetup:
    @pytest.fixture
    def inputs(self, monkeypatch):
        """A valid set of inputs, restored after each test."""
        monkeypatch.setattr(config.args, "config_json", None)
        monkeypatch.setattr(config.args, "speclib", "lib.tsv")
        monkeypatch.setattr(config.args, "mzml", ["a.mzML"])
        monkeypatch.setattr(config.args, "mzml_folder", None)
        monkeypatch.setattr(config.args, "tag", "None")
        monkeypatch.setattr(config.args, "SILAC", None)

    def test_no_spectral_library_raises(self, inputs, monkeypatch):
        monkeypatch.setattr(config.args, "speclib", None)
        with pytest.raises(JModError, match="No spectral library given"):
            config.setup()

    def test_no_data_files_raises(self, inputs, monkeypatch):
        monkeypatch.setattr(config.args, "mzml", None)
        with pytest.raises(JModError, match="No data files given"):
            config.setup()

    def test_single_data_file_becomes_a_list(self, inputs, monkeypatch):
        monkeypatch.setattr(config.args, "mzml", "a.mzML")
        config.setup()
        assert config.args.mzml == ["a.mzML"]

    @pytest.mark.parametrize("fdr", [0, -0.01, 1.5, 5])
    def test_an_fdr_outside_0_and_1_raises(self, inputs, monkeypatch, fdr):
        monkeypatch.setattr(config.args, "fdr", fdr)
        with pytest.raises(JModError, match="--fdr must be above 0 and at most 1"):
            config.setup()

    def test_an_fdr_of_1_is_allowed(self, inputs, monkeypatch):
        monkeypatch.setattr(config.args, "fdr", 1)
        config.setup()
        assert config.args.fdr == 1.0

    def test_fdr_from_a_json_is_a_number(self, inputs, monkeypatch):
        monkeypatch.setattr(config.args, "fdr", "0.05")
        config.setup()
        assert config.args.fdr == 0.05

    @pytest.mark.parametrize("level", [0, 4, "debug"])
    def test_an_output_level_other_than_1_2_or_3_raises(self, inputs, monkeypatch, level):
        monkeypatch.setattr(config.args, "output_level", level)
        with pytest.raises(JModError, match="--output_level must be 1, 2 or 3"):
            config.setup()

    def test_an_output_level_from_a_json_is_a_number(self, inputs, monkeypatch):
        monkeypatch.setattr(config.args, "output_level", "3")
        config.setup()
        assert config.args.output_level == 3

    def test_modifications_added_by_an_earlier_experiment_are_forgotten(self, inputs):
        config.diann_mods["Label"] = 8.0
        config.setup()
        assert "Label" not in config.diann_mods


class TestDataFolder:
    @pytest.fixture
    def data_folder(self, tmp_path, monkeypatch):
        """A folder with two data files and a Bruker .d folder, plus things
        that are not data files; the inputs restored after each test."""
        monkeypatch.setattr(config.args, "config_json", None)
        monkeypatch.setattr(config.args, "speclib", "lib.tsv")
        monkeypatch.setattr(config.args, "mzml", None)
        monkeypatch.setattr(config.args, "mzml_folder", None)
        monkeypatch.setattr(config.args, "tag", "None")
        folder = tmp_path / "data"
        folder.mkdir()
        for name in ["b.mzML", "a.RAW", "notes.txt", "fake.d"]:  # fake.d is a file, not a .d folder
            (folder / name).write_text("")
        (folder / "c.d").mkdir()
        (folder / "sub").mkdir()
        (folder / "sub" / "deep.mzML").write_text("")  # subfolders are not searched
        return folder

    def test_folder_gives_its_data_files_sorted(self, data_folder, monkeypatch):
        monkeypatch.setattr(config.args, "mzml_folder", str(data_folder))
        config.setup()
        assert [os.path.basename(f) for f in config.args.mzml] == ["a.RAW", "b.mzML", "c.d"]

    def test_folder_and_i_combine_without_duplicates(self, data_folder, monkeypatch):
        monkeypatch.setattr(config.args, "mzml", ["x.mzML", f"{data_folder}/b.mzML"])
        monkeypatch.setattr(config.args, "mzml_folder", str(data_folder))
        config.setup()
        assert [os.path.basename(f) for f in config.args.mzml] == ["x.mzML", "b.mzML", "a.RAW", "c.d"]

    def test_missing_folder_raises(self, data_folder, monkeypatch):
        monkeypatch.setattr(config.args, "mzml_folder", str(data_folder / "missing"))
        with pytest.raises(JModError, match="Data folder not found"):
            config.setup()

    def test_folder_without_data_files_raises(self, data_folder, monkeypatch):
        (data_folder / "empty").mkdir()
        monkeypatch.setattr(config.args, "mzml_folder", str(data_folder / "empty"))
        with pytest.raises(JModError, match="No .mzML, .raw or .d data files"):
            config.setup()


class TestCommandLineOverrides:
    def test_only_typed_options_are_collected(self):
        given = vars(config._given_parser.parse_args(["--require_ms1", "-i", "a.mzML"]))
        assert given == {"require_ms1": True, "mzml": ["a.mzML"]}  # no defaults for the rest

    def test_typed_option_beats_the_json(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config.args, "ppm", config.args.ppm)
        monkeypatch.setattr(config, "cli_args", {"ppm": 5.0})
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"ppm": 20.0}))
        config.load_config_from_json(str(path))
        assert config.args.ppm == 5.0

    def test_i_replaces_the_json_files(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config.args, "mzml", None)
        monkeypatch.setattr(config, "cli_args", {"mzml": ["c.mzML"]})
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"mzml": ["a.mzML", "b.mzML"]}))
        config.load_config_from_json(str(path))
        assert config.args.mzml == ["c.mzML"]

    def test_folder_replaces_the_json_files(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config.args, "mzml", None)
        monkeypatch.setattr(config.args, "mzml_folder", None)
        monkeypatch.setattr(config, "cli_args", {"mzml_folder": "new_data"})
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"mzml": ["a.mzML", "b.mzML"]}))
        config.load_config_from_json(str(path))
        assert (config.args.mzml, config.args.mzml_folder) == (None, "new_data")
