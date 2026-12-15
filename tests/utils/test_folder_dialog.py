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

"""ask_directories: which native dialog it asks, how it reads the answer, and its fallback.
The dialogs themselves are not opened here."""

import subprocess
from unittest.mock import patch, MagicMock

import src.utils.folder_dialog as fd


def _completed(returncode=0, stdout="", stderr=""):
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


class TestMacOS:
    def test_reads_every_chosen_folder(self, tmp_path):
        out = "/Volumes/Lab/run_A.d/\n/Volumes/Lab/run_B.d/\n"
        with patch.object(fd.sys, "platform", "darwin"), \
                patch.object(fd.subprocess, "run", return_value=_completed(stdout=out)) as run:
            assert fd.ask_directories("Pick", str(tmp_path)) == ["/Volumes/Lab/run_A.d", "/Volumes/Lab/run_B.d"]
        args = run.call_args.args[0]
        assert args[0] == "osascript" and "with multiple selections allowed" in args[2]
        assert args[3:] == ["Pick", str(tmp_path)]   # passed as arguments, never pasted into the script

    def test_cancel_returns_nothing(self):
        cancelled = _completed(returncode=1, stderr="execution error: User canceled. (-128)")
        with patch.object(fd.sys, "platform", "darwin"), patch.object(fd.subprocess, "run", return_value=cancelled):
            assert fd.ask_directories("Pick") == []


class TestLinux:
    def test_zenity_when_installed(self):
        with patch.object(fd.sys, "platform", "linux"), \
                patch.object(fd.shutil, "which", return_value="/usr/bin/zenity"), \
                patch.object(fd.subprocess, "run", return_value=_completed(stdout="/data/a.d\n/data/b.d\n")) as run:
            assert fd.ask_directories("Pick") == ["/data/a.d", "/data/b.d"]
        assert "--multiple" in run.call_args.args[0] and "--directory" in run.call_args.args[0]

    def test_askdirectory_without_zenity(self):
        with patch.object(fd.sys, "platform", "linux"), patch.object(fd.shutil, "which", return_value=None), \
                patch.object(fd.filedialog, "askdirectory", return_value="/data/a.d/") as ask:
            assert fd.ask_directories("Pick") == ["/data/a.d"]
        ask.assert_called_once()


class TestFallback:
    def test_a_failing_native_dialog_falls_back_to_one_folder(self):
        with patch.object(fd.sys, "platform", "win32"), \
                patch.object(fd, "_windows", side_effect=OSError("CoCreateInstance failed")), \
                patch.object(fd.filedialog, "askdirectory", return_value="C:/data/a.d") as ask:
            assert fd.ask_directories("Pick") == ["C:/data/a.d"]
        ask.assert_called_once()

    def test_cancelled_fallback_returns_nothing(self):
        with patch.object(fd.sys, "platform", "win32"), patch.object(fd, "_windows", side_effect=OSError), \
                patch.object(fd.filedialog, "askdirectory", return_value=""):
            assert fd.ask_directories("Pick") == []

    def test_a_missing_initial_folder_is_dropped(self, tmp_path):
        native = MagicMock(return_value=[])
        with patch.object(fd.sys, "platform", "win32"), patch.object(fd, "_windows", native):
            fd.ask_directories("Pick", str(tmp_path / "gone"))
        assert native.call_args.args[1] is None
