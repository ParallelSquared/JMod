import copy

import pytest

import src.config as config
from src import constants
from src.default_dict import default_dict
from src.models.experiment import Experiment, settle
from src.models.spec_lib.spec_lib import mod_table, parse_mod_edits
from src.utils.errors import JModError


def make_experiment(**changes):
    """An Experiment of the default options (config.parser's) with *changes*:
    options by name, or what the experiment adds to them (experiment_dir,
    temp_folder, bruker_sdk, from_GUI, mass_tag, mass_tag_without_decoy,
    silac_label, mod_edits, mods).  The labels are given as such; the options
    naming them stay the defaults."""
    options = vars(config.parser.parse_args([]))
    return Experiment(**{**copy.deepcopy(options), "experiment_dir": None, "temp_folder": None,
                         "bruker_sdk": None, "from_GUI": False, "mass_tag": None,
                         "mass_tag_without_decoy": None, "silac_label": None,
                         "mod_edits": parse_mod_edits(None, None), "mods": mod_table(), **changes})


class TestExperiment:
    def test_options_read_by_name(self):
        assert make_experiment(ppm=15).ppm == 15

    def test_assigning_raises(self):
        experiment = make_experiment()
        with pytest.raises(AttributeError, match="read-only"):
            experiment.ppm = 15
        with pytest.raises(AttributeError, match="read-only"):
            experiment.new_setting = 1

    def test_deleting_raises(self):
        with pytest.raises(AttributeError, match="read-only"):
            del make_experiment().ppm

    def test_an_unknown_name_raises(self):
        with pytest.raises(AttributeError, match="not an Experiment setting"):
            make_experiment().ppmm  # typo

    def test_every_option_is_needed(self):
        values = dict(vars(make_experiment()))
        del values["ppm"]
        with pytest.raises(Exception, match="missing: \\['ppm'\\]"):
            Experiment(**values)

    def test_an_unknown_setting_is_refused(self):
        with pytest.raises(Exception, match="unknown: \\['ppmm'\\]"):
            make_experiment(ppmm=15)

    def test_what_is_added_to_the_options_is_not_one_of_them(self):
        assert not set(Experiment.WORKED_OUT) & set(default_dict)

    def test_options_are_the_options_alone(self):
        experiment = make_experiment(ppm=15, experiment_dir="experiment")
        options = experiment.options()
        assert set(options) == set(default_dict) and options["ppm"] == 15

    def test_every_default_option_is_held(self):
        experiment = make_experiment()
        assert all(hasattr(experiment, name) for name in default_dict)

    def test_replace_leaves_the_original(self):
        experiment = make_experiment(use_emp_rt=False)
        experiment_mbr = experiment.replace(use_emp_rt=True)
        assert (experiment.use_emp_rt, experiment_mbr.use_emp_rt) == (False, True)
        assert experiment_mbr.ppm == experiment.ppm

    def test_replace_is_what_the_configs_record(self):
        experiment = make_experiment(use_emp_rt=False)
        assert experiment.replace(use_emp_rt=True).options()["use_emp_rt"] is True
        assert experiment.options()["use_emp_rt"] is False

    @pytest.mark.parametrize("option, value", [("tag", "PSMtag_5plex"), ("strip_mod", "UniMod:4,C")])
    def test_replace_refuses_the_options_settle_makes_things_from(self, option, value):
        with pytest.raises(JModError, match="settle makes the labels and the mod table from them"):
            make_experiment().replace(**{option: value})

    def test_replace_refuses_an_unknown_setting(self):
        with pytest.raises(Exception, match="unknown: \\['ppmm'\\]"):
            make_experiment().replace(ppmm=15)


class TestSettle:
    def test_the_options_are_copied(self, monkeypatch):
        monkeypatch.setattr(config.args, "mzml", ["a.mzML"])
        experiment = settle(config.args)
        config.args.mzml.append("b.mzML")
        assert experiment.mzml == ["a.mzML"]

    def test_the_options_are_the_args(self):
        experiment = settle(config.args)
        assert all(getattr(experiment, name) == value for name, value in vars(config.args).items())

    def test_the_experiments_folders_and_flags(self):
        experiment = settle(config.args, "experiment", "temp", "timsdata.dll", from_GUI=True)
        assert (experiment.experiment_dir, experiment.temp_folder, experiment.bruker_sdk,
                experiment.from_GUI) == ("experiment", "temp", "timsdata.dll", True)

    def test_a_folder_not_given_is_none(self):
        experiment = settle(config.args)
        assert (experiment.experiment_dir, experiment.temp_folder, experiment.bruker_sdk,
                experiment.from_GUI) == (None, None, None, False)


class TestSettleLabels:
    def test_the_tag_is_searched_with_its_decoy_channel_and_kept_without(self, monkeypatch):
        monkeypatch.setattr(config.args, "tag", "PSMtag_5plex")
        monkeypatch.setattr(config.args, "channels", "0,4,8,12")
        monkeypatch.setattr(config.args, "decoy_channel", "auto")
        experiment = settle(config.args)
        assert experiment.mass_tag.decoy_channel == "16"
        assert experiment.mass_tag.channel_names == ["0", "4", "8", "12", "16"]
        assert experiment.mass_tag_without_decoy.decoy_channel is None
        assert experiment.mass_tag_without_decoy.channel_names == ["0", "4", "8", "12"]
        assert experiment.tag == "PSMtag_5plex"   # the option stays the name given

    def test_no_decoy_channel_when_none_is_asked_for(self, monkeypatch):
        monkeypatch.setattr(config.args, "tag", "PSMtag_5plex")
        monkeypatch.setattr(config.args, "decoy_channel", "none")
        experiment = settle(config.args)
        assert experiment.mass_tag.decoy_channel is None
        assert experiment.mass_tag.channel_names == experiment.mass_tag_without_decoy.channel_names

    def test_no_labels(self, monkeypatch):
        monkeypatch.setattr(config.args, "tag", "None")
        monkeypatch.setattr(config.args, "SILAC", None)
        experiment = settle(config.args)
        assert (experiment.mass_tag, experiment.mass_tag_without_decoy, experiment.silac_label) == (None, None, None)

    def test_a_silac_label(self, monkeypatch):
        from src.mass_tags import available_tags
        monkeypatch.setattr(config.args, "SILAC", "K_6C13")
        assert settle(config.args).silac_label is available_tags["K_6C13"]

    def test_a_silac_that_is_not_available_raises(self, monkeypatch):
        monkeypatch.setattr(config.args, "SILAC", "not_a_label")
        with pytest.raises(JModError, match="SILAC 'not_a_label' not found"):
            settle(config.args)

    def test_a_tag_that_is_not_available_raises(self, monkeypatch):
        monkeypatch.setattr(config.args, "tag", "not_a_tag")
        with pytest.raises(JModError, match="Tag 'not_a_tag' not in available tags"):
            settle(config.args)


class TestSettleMods:
    def test_the_mod_table_is_jmods_with_the_edits_masses(self, monkeypatch):
        monkeypatch.setattr(config.args, "add_fixed_mod", ["Label,8.0120,n"])
        monkeypatch.setattr(config.args, "strip_mod", ["DimethylNter,28.0313,n"])
        experiment = settle(config.args)
        assert experiment.mods["Label"] == 8.0120 and experiment.mods["DimethylNter"] == 28.0313
        assert experiment.mods["UniMod:4"] == constants.diann_mods["UniMod:4"]
        assert [spec.name for spec in experiment.mod_edits.add] == ["Label"]

    def test_no_edits_is_jmods_table_alone(self):
        experiment = settle(config.args)
        assert experiment.mods == dict(constants.diann_mods) and not experiment.mod_edits

    def test_the_table_is_the_experiments_own_copy(self, monkeypatch):
        monkeypatch.setattr(config.args, "define_mod", ["MyTag,42.0106"])
        first, second = settle(config.args), settle(config.args)
        first.mods["Spelled"] = 1.0
        assert "Spelled" not in second.mods and "Spelled" not in constants.diann_mods
        assert "MyTag" not in constants.diann_mods

    def test_an_edit_that_is_not_valid_raises(self, monkeypatch):
        monkeypatch.setattr(config.args, "max_variable_mods", 0)
        monkeypatch.setattr(config.args, "add_variable_mod", ["UniMod:35,M"])
        with pytest.raises(JModError, match="--max_variable_mods"):
            settle(config.args)
