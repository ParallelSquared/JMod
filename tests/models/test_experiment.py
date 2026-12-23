import copy

import pytest

import src.config as config
from src.default_dict import default_dict
from src.models.experiment import Experiment, settle


def make_experiment(**changes):
    """An Experiment of the default options (config.parser's) with *changes*:
    options by name, or what the experiment adds to them (experiment_dir,
    temp_folder, bruker_sdk, from_GUI)."""
    options = vars(config.parser.parse_args([]))
    return Experiment(**{**copy.deepcopy(options), "experiment_dir": None, "temp_folder": None,
                         "bruker_sdk": None, "from_GUI": False, **changes})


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
