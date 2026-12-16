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

"""JMod's local temporary folder, for files written and read back mid-run.

The output folder is often a network share (SMB), where the main search's
batch parquets, re-read many times by apex selection, are slow, and where the
library memory maps crashed a run with SIGBUS.  Those go here instead, on
local disk; only final results go to the output folder.

Layout, inside the folder given by --temp_dir (the system temporary folder by
default)::

    <temp_dir>/jmod_temp/                  JMod's own; the given folder is never deleted
        <pid>_<experiment>/                one per JMod process
            library_mmap/                  large non-iso libraries
            <run>_results/                 one per run: the main search's batches

At startup everything in jmod_temp/ is deleted except the folders of JMod
processes still running (another search on the same computer).  A run's folder
is deleted when the run ends, and the process's folder when the experiment
ends, whether they finished or failed.
"""

import os
import re
import shutil
import sys
import tempfile

from src.utils.logger import logger

JMOD_TEMP_NAME = "jmod_temp"
_PROCESS_FOLDER = re.compile(r"^(\d+)_")


def temp_root(temp_dir=None):
    """<temp_dir>/jmod_temp, the folder JMod owns inside *temp_dir* (the system
    temporary folder when None)."""
    return os.path.join(os.path.abspath(temp_dir or tempfile.gettempdir()), JMOD_TEMP_NAME)


def _process_running(pid):
    """Whether a process with this pid is running."""
    if pid == os.getpid():
        return True
    if sys.platform == "win32":
        # os.kill(pid, 0) on Windows sends CTRL_C_EVENT; ask the process table instead
        import ctypes
        PROCESS_QUERY_LIMITED_INFORMATION, STILL_ACTIVE = 0x1000, 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Exists, owned by another user
        return True
    return True


def _size(path):
    if os.path.isfile(path) or os.path.islink(path):
        return os.path.getsize(path)
    total = 0
    for folder, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(folder, f))
            except OSError:
                pass
    return total


def clear_stale(root):
    """Delete everything in *root* except the folders of JMod processes still
    running.  Returns the paths deleted."""
    if not os.path.isdir(root):
        return []
    removed = []
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        match = _PROCESS_FOLDER.match(name)
        if match and os.path.isdir(path) and _process_running(int(match.group(1))):
            logger.info(f"Temp folder of a running JMod process kept: {path}")
            continue
        size = _size(path)
        remove(path)
        logger.info(f"Cleared leftover temp files: {path} ({size / 1e9:.2f} GB)")
        removed.append(path)
    return removed


def start(temp_dir, experiment_dir):
    """Clear leftovers from <temp_dir>/jmod_temp and create this process's
    folder there.  Returns its path."""
    root = temp_root(temp_dir)
    os.makedirs(root, exist_ok=True)
    clear_stale(root)
    folder = os.path.join(root, f"{os.getpid()}_{os.path.basename(os.path.normpath(experiment_dir))}")
    os.makedirs(folder, exist_ok=True)
    free = shutil.disk_usage(root).free
    logger.info(f"Temp files at {folder} ({free / 1e9:.0f} GB free)")
    return folder


def run_folder(process_folder, results_folder):
    """A new, empty folder for one run's temp files, named like its results
    folder."""
    path = os.path.join(process_folder, os.path.basename(os.path.normpath(results_folder)))
    remove(path)
    os.makedirs(path)
    return path


def remove(path):
    """Delete *path*, a file or folder, if it exists."""
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path, ignore_errors=True)
    elif os.path.lexists(path):
        os.remove(path)
