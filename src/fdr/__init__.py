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

"""The run's FDR: the model behind every score and q-value (model); each ID
level's features and q-values -- the precursors label-free (fdr_precursor),
the plex sets with 2 or more channels (fdr_plexset), the channels against
the decoy channel (fdr_channel) and the proteins (fdr_protein); and the
scoring's plots (report, and the channel FDR's own: report_channel).

Nothing is imported here, so a module that needs only one of them (the
channel plots' worker processes, say) does not load the models.
"""
