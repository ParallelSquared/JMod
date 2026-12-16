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

"""The run's quant: MS1 (ms1_quant, the plex fit of every target precursor,
on ms1_cor_channels' fits) and the isolated-scan MS2 quant (ms2_quant); and
what the MS2 quant can write besides its quants -- every fit, for developing
the quant (ms2_quant_fits, --write_ms2_quant_fits), and the tables JPrism
needs (jprism_outputs, --prepare_for_JPrism).

Nothing is imported here, so a module that needs only one of them does not
load the rest.
"""
