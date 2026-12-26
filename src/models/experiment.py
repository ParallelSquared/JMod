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

"""One experiment's settings, set before any run starts (Experiment, make_experiment)."""

import copy

from src.config.default_dict import default_dict
from src.mass_tags import available_tags, resolve_decoy_channel, set_config_tag
from src.models.spec_lib import spec_lib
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

    mass_tag and silac_label are the labels themselves, or None for none, not
    the names the options --tag and --SILAC give.  mass_tag is the tag searched,
    its decoy channel (--decoy_channel) included; mass_tag_without_decoy is the
    same tag before that channel was added, which a library's own tag is matched
    against (run_jmod.load_library).

    mod_edits are the modification edits the options give (--add_fixed_mod,
    --strip_mod, --add_variable_mod, --define_mod), parsed (spec_lib.parse_mod_edits).
    mods is the experiment's mod table (spec_lib.mod_table): the one value that
    changes afterwards, as loading the library adds each edit's name as the
    library spells it.  Each make_experiment makes its own; a copy (replace)
    shares it, so MBR's final pass knows the names the first pass added.
    """
    # Not options: what the experiment adds to them
    WORKED_OUT = ("experiment_dir", "temp_folder", "bruker_sdk", "from_GUI", "mass_tag",
                  "mass_tag_without_decoy", "silac_label", "mod_edits", "mods")
    # The options the labels and the mod table are made from: changing one would leave them as they were
    LABEL_AND_MOD_OPTIONS = ("tag", "channels", "decoy_channel", "SILAC", "add_fixed_mod", "strip_mod",
                             "add_variable_mod", "max_variable_mods", "define_mod")

    def __init__(self, **values):
        unknown = set(values) - set(default_dict) - set(self.WORKED_OUT)
        missing = (set(default_dict) | set(self.WORKED_OUT)) - set(values)
        if unknown or missing:
            raise JModError(f"Experiment settings unknown: {sorted(unknown)}, missing: {sorted(missing)}")
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def __setattr__(self, name, value):
        raise AttributeError(f"Experiment is read-only: {name} is set before the runs start")

    def __delattr__(self, name):
        raise AttributeError(f"Experiment is read-only: {name} is set before the runs start")

    def __getattr__(self, name):
        # Only reached for a name it does not hold
        raise AttributeError(f"{name!r} is not an Experiment setting")

    def replace(self, **changes):
        """A copy with *changes*; this one is left as it was.  Not the options
        the labels and the mod table are made from (LABEL_AND_MOD_OPTIONS): those
        take a new make_experiment."""
        stale = sorted(set(changes) & set(self.LABEL_AND_MOD_OPTIONS))
        if stale:
            raise JModError(f"Experiment.replace cannot change {stale}: make_experiment makes the labels and "
                            f"the mod table from them")
        return Experiment(**{**vars(self), **changes})

    def options(self):
        """The options alone, by name, as a new dict (not experiment_dir and
        the rest of WORKED_OUT): what the configs JMod writes record."""
        return {name: getattr(self, name) for name in default_dict}


def silac_label(name):
    """The SILAC label named *name* (--SILAC), or None for none.  Raises when
    it is not an available label."""
    if not name or name == "None":
        return None
    if name not in available_tags:
        raise JModError(f"SILAC '{name}' not found in available tags: {list(available_tags.keys())}")
    return available_tags[name]


def make_experiment(args, experiment_dir=None, temp_folder=None, bruker_sdk=None, from_GUI=False):
    """The Experiment for the options *args* (parse_options.parse_args' after parse_options.setup),
    copied, with the folders and Bruker SDK path the experiment uses (None
    where it has none), and the labels they name looked up: the tag, its decoy
    channel made (mass_tags.resolve_decoy_channel), and the SILAC label, and
    the modification edits parsed and their masses in its mod table.  Raises
    when a label named is not an available one, or an edit is not valid."""
    options = copy.deepcopy(vars(args))
    mass_tag_without_decoy = set_config_tag(available_tags, options["tag"], options["channels"])
    mod_edits = spec_lib.parse_mod_edits(options["add_fixed_mod"], options["strip_mod"],
                                         options["add_variable_mod"], options["max_variable_mods"],
                                         options["define_mod"])
    return Experiment(**options,
                      experiment_dir=experiment_dir,
                      temp_folder=temp_folder,
                      bruker_sdk=bruker_sdk,
                      from_GUI=from_GUI,
                      mass_tag=resolve_decoy_channel(mass_tag_without_decoy, options["decoy_channel"]),
                      mass_tag_without_decoy=mass_tag_without_decoy,
                      silac_label=silac_label(options["SILAC"]),
                      mod_edits=mod_edits,
                      mods=spec_lib.mod_table(mod_edits))
