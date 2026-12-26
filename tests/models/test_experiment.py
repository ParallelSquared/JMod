import copy

import pytest

from src.config import constants, parse_options
from src.config.default_dict import default_dict
from src.models.experiment import Experiment, make_experiment
from src.models.spec_lib.spec_lib import mod_table, parse_mod_edits
from src.utils.errors import JModError


def options(**changes):
    """parse_options.parse_args' options for an empty command line, with *changes*:
    what make_experiment is given."""
    args, _ = parse_options.parse_args([])
    vars(args).update(changes)
    return args


def default_experiment(**changes):
    """An Experiment of the default options (parse_options.parser's) with *changes*:
    options by name, or what the experiment adds to them (experiment_dir,
    temp_folder, bruker_sdk, from_GUI, mass_tag, mass_tag_without_decoy,
    silac_label, mod_edits, mods).  The labels are given as such; the options
    naming them stay the defaults."""
    options = vars(parse_options.parser.parse_args([]))
    return Experiment(**{**copy.deepcopy(options), "experiment_dir": None, "temp_folder": None,
                         "bruker_sdk": None, "from_GUI": False, "mass_tag": None,
                         "mass_tag_without_decoy": None, "silac_label": None,
                         "mod_edits": parse_mod_edits(None, None), "mods": mod_table(), **changes})


class TestExperiment:
    def test_options_read_by_name(self):
        assert default_experiment(ppm=15).ppm == 15

    def test_assigning_raises(self):
        experiment = default_experiment()
        with pytest.raises(AttributeError, match="read-only"):
            experiment.ppm = 15
        with pytest.raises(AttributeError, match="read-only"):
            experiment.new_setting = 1

    def test_deleting_raises(self):
        with pytest.raises(AttributeError, match="read-only"):
            del default_experiment().ppm

    def test_an_unknown_name_raises(self):
        with pytest.raises(AttributeError, match="not an Experiment setting"):
            default_experiment().ppmm  # typo

    def test_every_option_is_needed(self):
        values = dict(vars(default_experiment()))
        del values["ppm"]
        with pytest.raises(Exception, match="missing: \\['ppm'\\]"):
            Experiment(**values)

    def test_an_unknown_setting_is_refused(self):
        with pytest.raises(Exception, match="unknown: \\['ppmm'\\]"):
            default_experiment(ppmm=15)

    def test_what_is_added_to_the_options_is_not_one_of_them(self):
        assert not set(Experiment.WORKED_OUT) & set(default_dict)

    def test_options_are_the_options_alone(self):
        experiment = default_experiment(ppm=15, experiment_dir="experiment")
        options = experiment.options()
        assert set(options) == set(default_dict) and options["ppm"] == 15

    def test_every_default_option_is_held(self):
        experiment = default_experiment()
        assert all(hasattr(experiment, name) for name in default_dict)

    def test_replace_leaves_the_original(self):
        experiment = default_experiment(use_emp_rt=False)
        experiment_mbr = experiment.replace(use_emp_rt=True)
        assert (experiment.use_emp_rt, experiment_mbr.use_emp_rt) == (False, True)
        assert experiment_mbr.ppm == experiment.ppm

    def test_replace_is_what_the_configs_record(self):
        experiment = default_experiment(use_emp_rt=False)
        assert experiment.replace(use_emp_rt=True).options()["use_emp_rt"] is True
        assert experiment.options()["use_emp_rt"] is False

    @pytest.mark.parametrize("option, value", [("tag", "PSMtag_5plex"), ("strip_mod", "UniMod:4,C")])
    def test_replace_refuses_the_options_make_experiment_uses(self, option, value):
        with pytest.raises(JModError, match="make_experiment makes the labels and the mod table from them"):
            default_experiment().replace(**{option: value})

    def test_replace_refuses_an_unknown_setting(self):
        with pytest.raises(Exception, match="unknown: \\['ppmm'\\]"):
            default_experiment().replace(ppmm=15)


class TestMakeExperiment:
    def test_the_options_are_copied(self):
        args = options(mzml=["a.mzML"])
        experiment = make_experiment(args)
        args.mzml.append("b.mzML")
        assert experiment.mzml == ["a.mzML"]

    def test_the_options_are_the_args(self):
        args = options()
        experiment = make_experiment(args)
        assert all(getattr(experiment, name) == value for name, value in vars(args).items())

    def test_the_experiments_folders_and_flags(self):
        experiment = make_experiment(options(), "experiment", "temp", "timsdata.dll", from_GUI=True)
        assert (experiment.experiment_dir, experiment.temp_folder, experiment.bruker_sdk,
                experiment.from_GUI) == ("experiment", "temp", "timsdata.dll", True)

    def test_a_folder_not_given_is_none(self):
        experiment = make_experiment(options())
        assert (experiment.experiment_dir, experiment.temp_folder, experiment.bruker_sdk,
                experiment.from_GUI) == (None, None, None, False)


class TestMakeExperimentLabels:
    def test_the_tag_is_searched_with_its_decoy_channel_and_kept_without(self):
        experiment = make_experiment(options(tag="PSMtag_5plex", channels="0,4,8,12", decoy_channel="auto"))
        assert experiment.mass_tag.decoy_channel == "16"
        assert experiment.mass_tag.channel_names == ["0", "4", "8", "12", "16"]
        assert experiment.mass_tag_without_decoy.decoy_channel is None
        assert experiment.mass_tag_without_decoy.channel_names == ["0", "4", "8", "12"]
        assert experiment.tag == "PSMtag_5plex"   # the option stays the name given

    def test_no_decoy_channel_when_none_is_asked_for(self):
        experiment = make_experiment(options(tag="PSMtag_5plex", decoy_channel="none"))
        assert experiment.mass_tag.decoy_channel is None
        assert experiment.mass_tag.channel_names == experiment.mass_tag_without_decoy.channel_names

    def test_no_labels(self):
        experiment = make_experiment(options(tag="None", SILAC=None))
        assert (experiment.mass_tag, experiment.mass_tag_without_decoy, experiment.silac_label) == (None, None, None)

    def test_a_silac_label(self):
        from src.mass_tags import available_tags
        assert make_experiment(options(SILAC="K_6C13")).silac_label is available_tags["K_6C13"]

    def test_a_silac_that_is_not_available_raises(self):
        with pytest.raises(JModError, match="SILAC 'not_a_label' not found"):
            make_experiment(options(SILAC="not_a_label"))

    def test_a_tag_that_is_not_available_raises(self):
        with pytest.raises(JModError, match="Tag 'not_a_tag' not in available tags"):
            make_experiment(options(tag="not_a_tag"))


class TestMakeExperimentMods:
    def test_the_mod_table_is_jmods_with_the_edits_masses(self):
        experiment = make_experiment(options(add_fixed_mod=["Label,8.0120,n"], strip_mod=["DimethylNter,28.0313,n"]))
        assert experiment.mods["Label"] == 8.0120 and experiment.mods["DimethylNter"] == 28.0313
        assert experiment.mods["UniMod:4"] == constants.diann_mods["UniMod:4"]
        assert [spec.name for spec in experiment.mod_edits.add] == ["Label"]

    def test_no_edits_is_jmods_table_alone(self):
        experiment = make_experiment(options())
        assert experiment.mods == dict(constants.diann_mods) and not experiment.mod_edits

    def test_the_table_is_the_experiments_own_copy(self):
        args = options(define_mod=["MyTag,42.0106"])
        first, second = make_experiment(args), make_experiment(args)
        first.mods["Spelled"] = 1.0
        assert "Spelled" not in second.mods and "Spelled" not in constants.diann_mods
        assert "MyTag" not in constants.diann_mods

    def test_an_edit_that_is_not_valid_raises(self):
        with pytest.raises(JModError, match="--max_variable_mods"):
            make_experiment(options(max_variable_mods=0, add_variable_mod=["UniMod:35,M"]))
