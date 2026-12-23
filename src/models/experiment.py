#  Copyright (c) 2026 Parallel Squared Technology Institute
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#          http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

"""One experiment's settings, settled before any run starts (Experiment, settle)."""

import copy

from src.default_dict import default_dict
from src.utils.errors import JModError


class Experiment:
    """One experiment's settings: every option in default_dict at its value
    for this experiment (experiment.ppm, experiment.fdr), and what the
    experiment adds to them (WORKED_OUT).

    Read-only: assigning to any of them raises, so nothing one run does reaches
    the next run, or the next experiment.  A pass that searches differently
    (MBR's final pass) gets a copy of its own (replace).

    experiment_dir and temp_folder are the experiment's folders, bruker_sdk
    the Bruker SDK path its .d files are read with (None for none; the option
    --bruker_sdk_path is only what was asked for), and from_GUI is whether the
    GUI started the experiment, which switches on the progress lines meant for
    its panel.
    """
    # Not options: what the experiment adds to them
    WORKED_OUT = ("experiment_dir", "temp_folder", "bruker_sdk", "from_GUI")

    def __init__(self, **values):
        unknown = set(values) - set(default_dict) - set(self.WORKED_OUT)
        missing = (set(default_dict) | set(self.WORKED_OUT)) - set(values)
        if unknown or missing:
            raise JModError(f"Experiment settings unknown: {sorted(unknown)}, missing: {sorted(missing)}")
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def __setattr__(self, name, value):
        raise AttributeError(f"Experiment is read-only: {name} is settled before the runs start")

    def __delattr__(self, name):
        raise AttributeError(f"Experiment is read-only: {name} is settled before the runs start")

    def __getattr__(self, name):
        # Only reached for a name it does not hold
        raise AttributeError(f"{name!r} is not an Experiment setting")

    def replace(self, **changes):
        """A copy with *changes*; this one is left as it was."""
        return Experiment(**{**vars(self), **changes})

    def options(self):
        """The options alone, by name, as a new dict (not experiment_dir and
        the rest of WORKED_OUT): what the configs JMod writes record."""
        return {name: getattr(self, name) for name in default_dict}


def settle(args, experiment_dir=None, temp_folder=None, bruker_sdk=None, from_GUI=False):
    """The Experiment for the options *args* (config.args after config.setup),
    copied, with the folders and Bruker SDK path the experiment uses (None
    where it has none)."""
    return Experiment(**{**copy.deepcopy(vars(args)), "experiment_dir": experiment_dir,
                         "temp_folder": temp_folder, "bruker_sdk": bruker_sdk, "from_GUI": from_GUI})
