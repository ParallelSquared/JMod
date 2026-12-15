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

"""Select several folders at once in the operating system's own folder dialog.

Tk's askdirectory returns one folder.  The dialogs it wraps can return several,
so this asks them directly:

- Windows: the Explorer "Select Folder" dialog (IFileOpenDialog) with
  multi-select on, through ctypes
- macOS: the Finder panel, through AppleScript's ``choose folder``
- Linux: zenity, when installed

Anywhere else, or if the native dialog fails, it falls back to askdirectory
(one folder).  No extra dependencies.
"""

import logging
import os
import shutil
import subprocess
import sys
from tkinter import filedialog

logger = logging.getLogger(__name__)


def ask_directories(title="Select Folders", initialdir=None, parent=None):
    """
    Ask for one or more folders.  Returns their paths (forward slashes, as
    askdirectory gives them), or an empty list if cancelled.
    """
    if initialdir and not os.path.isdir(initialdir):
        initialdir = None
    try:
        if sys.platform == "win32":
            return _windows(title, initialdir, parent)
        if sys.platform == "darwin":
            return _macos(title, initialdir)
        if shutil.which("zenity"):
            return _zenity(title, initialdir)
    except Exception:
        logger.exception("Native folder dialog failed; falling back to selecting one folder")
    folder = filedialog.askdirectory(title=title, initialdir=initialdir, parent=parent)
    return [folder.rstrip("/\\")] if folder else []


# ---- macOS: AppleScript `choose folder` (the Finder panel) ----

_APPLESCRIPT = """
on run argv
    set promptText to item 1 of argv
    if (count of argv) > 1 then
        set chosen to choose folder with prompt promptText default location (POSIX file (item 2 of argv)) with multiple selections allowed
    else
        set chosen to choose folder with prompt promptText with multiple selections allowed
    end if
    set out to ""
    repeat with f in chosen
        set out to out & POSIX path of f & linefeed
    end repeat
    return out
end run
"""


def _macos(title, initialdir):
    args = ["osascript", "-e", _APPLESCRIPT, title] + ([initialdir] if initialdir else [])
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode != 0:      # cancelled (error -128), or no folder chosen
        if "-128" not in result.stderr:
            logger.warning(f"Folder dialog: {result.stderr.strip()}")
        return []
    return [line.rstrip("/") for line in result.stdout.splitlines() if line.strip()]


# ---- Linux: zenity ----

def _zenity(title, initialdir):
    args = ["zenity", "--file-selection", "--directory", "--multiple", "--separator=\n", f"--title={title}"]
    if initialdir:
        args.append(f"--filename={initialdir.rstrip('/')}/")
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode != 0:      # cancelled
        return []
    return [line.rstrip("/") for line in result.stdout.splitlines() if line.strip()]


# ---- Windows: IFileOpenDialog through ctypes ----
# The COM interfaces are called through their vtables; the slot numbers follow
# the interface declarations in shobjidl_core.h (IUnknown's three methods first).

_FOS_PICKFOLDERS = 0x20
_FOS_FORCEFILESYSTEM = 0x40
_FOS_ALLOWMULTISELECT = 0x200
_FOS_PATHMUSTEXIST = 0x800
_SIGDN_FILESYSPATH = -2147123200          # 0x80058000 as a signed int
_ERROR_CANCELLED = -2147023673            # HRESULT_FROM_WIN32(ERROR_CANCELLED), 0x800704C7
_RPC_E_CHANGED_MODE = -2147417850         # COM already initialised multithreaded on this thread

# slots: IUnknown, then IModalWindow::Show, then IFileDialog, then IFileOpenDialog
_RELEASE, _SHOW = 2, 3
_SET_OPTIONS, _GET_OPTIONS, _SET_FOLDER, _SET_TITLE = 9, 10, 12, 17
_GET_RESULTS = 27
_ARRAY_GET_COUNT, _ARRAY_GET_ITEM_AT = 7, 8          # IShellItemArray
_ITEM_GET_DISPLAY_NAME = 5                           # IShellItem


def _windows(title, initialdir, parent):
    import ctypes
    from ctypes import wintypes, byref, c_void_p, c_long, c_ulong, c_wchar_p, POINTER, WINFUNCTYPE

    class GUID(ctypes.Structure):
        _fields_ = [("Data1", c_ulong), ("Data2", ctypes.c_ushort),
                    ("Data3", ctypes.c_ushort), ("Data4", ctypes.c_ubyte * 8)]

    ole32, shell32, user32 = ctypes.windll.ole32, ctypes.windll.shell32, ctypes.windll.user32
    ole32.CLSIDFromString.argtypes = [c_wchar_p, POINTER(GUID)]
    ole32.CoCreateInstance.argtypes = [POINTER(GUID), c_void_p, wintypes.DWORD, POINTER(GUID), POINTER(c_void_p)]
    ole32.CoTaskMemFree.argtypes = [c_void_p]
    shell32.SHCreateItemFromParsingName.argtypes = [c_wchar_p, c_void_p, POINTER(GUID), POINTER(c_void_p)]
    user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    user32.GetAncestor.restype = wintypes.HWND

    def guid(text):
        g = GUID()
        _check(ole32.CLSIDFromString(text, byref(g)), "CLSIDFromString")
        return g

    def method(obj, slot, *argtypes):
        vtable = ctypes.cast(obj, POINTER(POINTER(c_void_p)))[0]
        return lambda *args: WINFUNCTYPE(c_long, c_void_p, *argtypes)(vtable[slot])(obj, *args)

    def release(obj):
        if obj:
            WINFUNCTYPE(c_ulong, c_void_p)(ctypes.cast(obj, POINTER(POINTER(c_void_p)))[0][_RELEASE])(obj)

    CLSID_FileOpenDialog = guid("{DC1C5A9C-E88A-4DDE-A5A1-60F82A20AEF7}")
    IID_IFileOpenDialog = guid("{D57C7288-D4AD-4768-BE02-9D969532D960}")
    IID_IShellItem = guid("{43826D1E-E718-42EE-BC55-A1E261C37BFE}")

    hr = ole32.CoInitializeEx(None, 0x2)              # COINIT_APARTMENTTHREADED
    initialised = hr >= 0                             # S_OK or S_FALSE: must be balanced
    if hr < 0 and hr != _RPC_E_CHANGED_MODE:
        _check(hr, "CoInitializeEx")

    dialog = c_void_p()
    folder_item = c_void_p()
    results = c_void_p()
    try:
        _check(ole32.CoCreateInstance(byref(CLSID_FileOpenDialog), None, 1,   # CLSCTX_INPROC_SERVER
                                      byref(IID_IFileOpenDialog), byref(dialog)), "CoCreateInstance")
        options = c_ulong()
        _check(method(dialog, _GET_OPTIONS, POINTER(c_ulong))(byref(options)), "GetOptions")
        _check(method(dialog, _SET_OPTIONS, c_ulong)(
            options.value | _FOS_PICKFOLDERS | _FOS_FORCEFILESYSTEM | _FOS_ALLOWMULTISELECT | _FOS_PATHMUSTEXIST),
            "SetOptions")
        _check(method(dialog, _SET_TITLE, c_wchar_p)(title), "SetTitle")
        if initialdir:
            if shell32.SHCreateItemFromParsingName(os.path.normpath(initialdir), None,
                                                   byref(IID_IShellItem), byref(folder_item)) >= 0:
                method(dialog, _SET_FOLDER, c_void_p)(folder_item)

        owner = 0
        if parent is not None:
            owner = user32.GetAncestor(parent.winfo_id(), 2)          # GA_ROOT: the top-level window
        hr = method(dialog, _SHOW, wintypes.HWND)(owner)
        if hr == _ERROR_CANCELLED:
            return []
        _check(hr, "Show")

        _check(method(dialog, _GET_RESULTS, POINTER(c_void_p))(byref(results)), "GetResults")
        count = c_ulong()
        _check(method(results, _ARRAY_GET_COUNT, POINTER(c_ulong))(byref(count)), "GetCount")
        paths = []
        for i in range(count.value):
            item = c_void_p()
            _check(method(results, _ARRAY_GET_ITEM_AT, c_ulong, POINTER(c_void_p))(i, byref(item)), "GetItemAt")
            try:
                name = c_void_p()
                _check(method(item, _ITEM_GET_DISPLAY_NAME, c_long, POINTER(c_void_p))(
                    _SIGDN_FILESYSPATH, byref(name)), "GetDisplayName")
                paths.append(ctypes.wstring_at(name.value).replace("\\", "/").rstrip("/"))
                ole32.CoTaskMemFree(name)
            finally:
                release(item)
        return paths
    finally:
        release(results)
        release(folder_item)
        release(dialog)
        if initialised:
            ole32.CoUninitialize()


def _check(hr, what):
    if hr < 0:
        raise OSError(f"{what} failed: HRESULT 0x{hr & 0xFFFFFFFF:08X}")
