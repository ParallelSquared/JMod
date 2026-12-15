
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

# Update imports to relative imports
from ast import arg
import tkinter as tk
from tkinter import ttk
from sklearn import tree
from ttkthemes import ThemedTk
import sv_ttk
import tkinter.font as tkfont
from tkinter import filedialog, messagebox
import json
from idlelib.tooltip import Hovertip
import os
from src.config import parser, translate_old_keys
from src.default_dict import default_dict
import shlex
from pathlib import Path
import subprocess
from src.utils.chem import mass
import re
from src.utils.logger import logger, ElapsedFormatter
import logging
import threading
import tempfile
import platform
import multiprocessing
from logging.handlers import QueueHandler
import atexit
import sys
import webbrowser
from src.utils.gui_utils import load_settings, save_settings
from src.utils.folder_dialog import ask_directories






# Options removed from JMod that config JSONs written before then still list:
# loading such a JSON ignores them without a warning.
REMOVED_OPTIONS = {"use_rt", "use_features", "mTRAQ", "pp_file", "timspeak_file",
                   "initial_percentile", "user_percentile", "dummy_value",
                   "scoring", "plexDIA"}



def show_end(entry):
    """Scroll a text entry to the end of its text (for a long path, the file or folder
    name), with the cursor there. After the pending redraw, so a just-set value counts."""
    entry.icursor(tk.END)
    entry.after_idle(lambda: entry.xview_moveto(1.0))


def command_line_args(key, value):
    """The additional-commands text for a command-line-only option *key* set to
    *value*: the flag alone for an on/off option, the flag and value
    otherwise, and the flag once per value for a repeatable option given a
    list (e.g. --strip_mod a --strip_mod b)."""
    flag = default_dict[key]['flags'][0]
    if default_dict[key]['takes_value'] is False:
        return [flag]
    if default_dict[key].get('multiple', False):
        return [f'{flag} {shlex.quote(str(item))}' for item in (value if isinstance(value, list) else [value])]
    return [f'{flag} {value}']


def make_GUI(show=True):
    """
    Function to initialize and run the JMod GUI.
    This function is called when the JMod is ran from GUI
    """
    app = JModGUI()
    if app.tk.call("info", "patchlevel") in ["8.6.12"] and platform.system() in ["Darwin"]:
        os_name = "macOS" if platform.system() == "Darwin" else platform.system()
        messagebox.showwarning("Tkinter Version Warning", f'Tkinter Version [{app.tk.call("info", "patchlevel")}] poorly registers button clicks on [{os_name}].\nThis can be resolved by upgrading python.')
    if show:
        app.mainloop()
    else:
        app.withdraw()
        return app


class JModGUI(ThemedTk):
    """
    Define the GUI class. The GUI uses TKinter, and specifically the sv-ttk theme. See https://github.com/rdbende/Sun-Valley-ttk-theme
    """
    def __init__(self):
        super().__init__()  #theme='vista' is classic
        self.title("JMod")
        self.state('zoomed')

        sv_ttk.set_theme("light")
        caption_font = tkfont.nametofont("SunValleyCaptionFont")
        caption_font.configure(size=10)

        self.protocol("WM_DELETE_WINDOW", self.on_close)


        #tmp_file_handling
        self.tmp_files_created = [] ## a list of any tmpfiles created so we can remove them all on close
        atexit.register(self.cleanup_tempfiles)

        icon = tk.PhotoImage(file=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "JMod_icon.png"))
        self.iconphoto(True, icon)

        #Set icon topleft
        ico_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "JMod_icon.ico")
        try:
            self.iconbitmap(ico_path)
        except Exception:
            pass 

        #for tk dir handling modified so it doesnt try to open presets folder after it has been opened
        self.last_opened_dir = None



        """
        Organization of GUI Code

        frames:  1) Miscellaneous 2) Logging Frame 3) input frame, 4) presets frame  5) MS frame  6)multiplex frame  7)additional frame   8) Output frame    9) Queue

        functions 1) Miscellaneous Funcs 2) Logging Funcs 3) input funcs, 4) presets funcs  5) MS funcs  6) multiplex funcs 7) additional funcs  8) output funcs    9) Queue funcs
        """

        ####          Miscellaneous  #####

        #Info Button
        self.info_button = ttk.Button(self, text="?", command=self.show_info)
        self.info_button.grid(row=0, column=21, padx=0, pady=10, sticky="n")


        ####         Logging Frame      #######

        self.logging_frame = ttk.LabelFrame(self, text="Logging")
        self.logging_frame.grid(row=0, column=11, columnspan=10, rowspan=6, padx=10, pady=3, sticky="ew")

        self.text_widget = tk.Text(self.logging_frame, height=52, width=95)
        self.text_widget.pack(fill="both", expand=True)


        self.log_queue = multiprocessing.Queue()
        class TkinterHandler(logging.Handler):
            def __init__(self, text_widget):
                super().__init__()
                self.text_widget = text_widget

            def emit(self, record):
                if record.levelno == logging.DEBUG:
                    return
                msg = self.format(record)
                # Lines logged with extra={"highlight": True} (a new experiment, a new
                # run) show blue; errors show red, warnings orange.
                highlight = getattr(record, "highlight", False)
                self.text_widget.after(0, self.append, msg, record.levelno, highlight)

            def append(self, msg, levelno=logging.INFO, highlight=False):
                # Only auto-scroll when the view is already at the bottom, so
                # scrolling up to read old output isn't yanked back down by
                # every new line.
                at_bottom = self.text_widget.yview()[1] >= 1.0
                self.text_widget.config(state="normal")
                if "- INFO -" in msg and (msg.split("- INFO -")[1] == "" or msg.split("- INFO -")[1] == " "): #if log.info("") make an empty line in the GUI logger
                    self.text_widget.insert(tk.END, "\n")
                elif highlight:
                    self.text_widget.insert(tk.END, msg + "\n", "blue")
                elif levelno >= logging.ERROR:
                    self.text_widget.insert(tk.END, msg + "\n", "red")
                elif levelno >= logging.WARNING:
                    self.text_widget.insert(tk.END, msg + "\n", "orange")
                else:
                    self.text_widget.insert(tk.END, msg + "\n")
                if at_bottom:
                    self.text_widget.see(tk.END)
                self.text_widget.config(state="disabled")

            self.text_widget.tag_config(
                "blue",
                font=("Courier New", 10, "bold"),
                foreground="#0560B6"
            )
            self.text_widget.tag_config(
                "red",
                font=("Courier New", 10, "bold"),
                foreground="#EB0A06"
            )
            self.text_widget.tag_config(
                "orange",
                font=("Courier New", 10, "bold"),
                foreground="#E07000"
            )

        self.tk_handler = TkinterHandler(self.text_widget)
        self.tk_formatter = ElapsedFormatter("%(asctime)s - %(levelname)s - %(message)s")
        self.tk_handler.setFormatter(self.tk_formatter)
        self.tk_handler.setLevel(logging.INFO)

        # self.queue_listener = logging.handlers.QueueListener(self.log_queue, self.tk_handler)
        # self.queue_listener.start()

        self.after(100, self.poll_log_queue)

        gui_logger = logging.getLogger("GUI")
        gui_logger.setLevel(logging.INFO)
        gui_logger.addHandler(self.tk_handler)
        gui_logger.info("GUI logger started.\n")




        #######     input frame      #######

        ## Input frame and presets frame are bot put into the top_container frame to make their columns line up
        self.top_container = ttk.Frame(self)
        self.top_container.grid(row=0, column=0, rowspan=2, sticky="ew")
        self.top_container.columnconfigure(1, weight=1)

        self.input_frame = ttk.LabelFrame(self.top_container, text="Input Files")
        self.input_frame.grid(row=0, column=0, columnspan=3, padx=10, pady=3, sticky="ew")
        self.input_frame.columnconfigure(1, weight=1)


        # mzML and .d file input
        # Not saving this in default dict because we are only running one at a time
        self.mzml_label = ttk.Label(self.input_frame, text="Mass Spec Files:")
        self.mzml_label.grid(row=0, column=0, padx=10, pady=10, sticky="e")
        Hovertip(self.mzml_label, "Add any number of .mzML, .raw or Bruker .d files to be ran sequentially ")
        self.file_dropdown = FileListDropdown(self.input_frame)
        self.file_dropdown.grid(row=0, column=1, padx=10, pady=10, sticky="ew")
        self.mzml_button = ttk.Button(self.input_frame, text="Browse", style="Accent.TButton", command=self.select_mzml)
        self.mzml_button.grid(row=0, column=2, padx=10, pady=10)
        # .d is a directory, so it needs a folder dialog rather than the file dialog:
        # the system's own, with several folders selectable (ask_directories).
        self.d_button = ttk.Button(self.input_frame, text=".d", command=self.select_d_folder)
        self.d_button.grid(row=0, column=3, padx=(0, 10), pady=10)
        Hovertip(self.d_button, "Add Bruker timsTOF .d folders")
        # Add a "Clear All" button
        # self.clear_button = ttk.Button(self.input_frame, text="Clear All", command=lambda: self.file_dropdown.clear_all())
        # self.clear_button.grid(row=0, column=3, padx=10, pady=10)
    
        # Speclib file input
        self.tsv_label = ttk.Label(self.input_frame, text="Spectral Library:")
        self.tsv_label.grid(row=1, column=0, padx=10, pady=10, sticky="e")
        Hovertip(self.tsv_label, "Add a spectral library in .tsv or .parquet format to be used for all runs ")
        self.tsv_entry = ttk.Entry(self.input_frame, width=50)
        self.tsv_entry.grid(row=1, column=1, padx=10, pady=10)
        default_dict["speclib"]["tk_handle"] = self.tsv_entry
        self.tsv_button = ttk.Button(self.input_frame, text="Browse", style="Accent.TButton", command=self.select_tsv)
        self.tsv_button.grid(row=1, column=2, padx=10, pady=10)
        # In the .d column, and no wider than .d
        self.inspect_button = ttk.Button(self.input_frame, text="i", command=self.inspect_library)
        self.inspect_button.grid(row=1, column=3, padx=(0, 10), pady=10, sticky="ew")
        Hovertip(self.inspect_button, "Inspect the library: its modifications, and any problems loading it would raise ")

        ##### Presets Frame  ######

        self.presets_frame = ttk.LabelFrame(self.top_container, text="Presets")
        self.presets_frame.grid(row=1, column=0, columnspan=3, padx=10, pady=3, sticky="ew")
        self.presets_frame.columnconfigure(1, weight=1)

        #JSON Config input
        # Not saving this in default dict because once we have loaded in the JSON we don't care about it anymore
        self.json_label = ttk.Label(self.presets_frame, text="Configuration File:")
        self.json_label.grid(row=0, column=0, padx=10, pady=10, sticky="e")
        Hovertip(self.json_label, "Select Presets to load into GUI from default folder or from previous experiments.\nThis will populate the GUI with these parameters.\nAdditionally, any further changes within the GUI are taken into account at runtime.")
        self.presets_label = ttk.Label(self.presets_frame, text='')
        self.presets_label.grid(row=0, column=1, padx=10, pady=10)
        self.json_button_in = ttk.Button(self.presets_frame, text="Browse", style="Accent.TButton", command=lambda: self.select_json())
        self.json_button_in.grid(row=0, column=2, padx=10, pady=10)
        # An empty column as wide as Input Files' .d column, so this Browse lines up
        # under the Browse buttons above (the two frames lay out their columns
        # separately).  Kept in step with the .d button's actual width (+ its padding)
        self.d_button.bind("<Configure>", lambda event: self.presets_frame.columnconfigure(
            3, minsize=event.width + 10), add="+")

        ####         MS Frame      #######
        self.ms_frame = ttk.LabelFrame(self, text="MS Settings")
        self.ms_frame.grid(row=2, column=0, columnspan=10, padx=10, pady=3, sticky="ew")

        def on_combobox_select(event):
            event.widget.icursor("end")
            event.widget.selection_clear()

        # MS1 ppm
        self.ms1_lab = ttk.Label(self.ms_frame, text="MS1 ppm:")
        self.ms1_lab.grid(row=0, column=0, padx=5, pady=5, sticky="e")
        Hovertip(self.ms1_lab, "User specified MS1 ppm error tolerance. If 0, optimized value will be calculated. ")
        self.ms1_ppm_entry = ttk.Entry(self.ms_frame, width=4)
        self.ms1_ppm_entry.insert(0, "0.0")
        self.ms1_ppm_entry.grid(row=0, column=1, padx=5, pady=5, sticky="w")
        default_dict["ms1_ppm"]["tk_handle"] = self.ms1_ppm_entry

        # MS2 ppm
        self.ms2_ppm_lab = ttk.Label(self.ms_frame, text="MS2 ppm: ")
        self.ms2_ppm_lab.grid(row=1, column=0, padx=5, pady=5, sticky="e")
        Hovertip(self.ms2_ppm_lab, "MS2 ppm error tolerance ")
        self.ms2_ppm_entry = ttk.Entry(self.ms_frame, width=4)
        self.ms2_ppm_entry.insert(0, "10.0")
        self.ms2_ppm_entry.grid(row=1, column=1, padx=5, pady=5, sticky="w")
        default_dict["ppm"]["tk_handle"] = self.ms2_ppm_entry

        # Min Fragments (combobox)
        self.min_frag_lab = ttk.Label(self.ms_frame, text="Min Fragments:")
        self.min_frag_lab.grid(row=0, column=2, padx=20, pady=5, sticky="e")
        Hovertip(self.min_frag_lab, "Required number of fragments matched from top N fragments (N=10) ")
        self.min_frag_var = tk.IntVar(value=3)
        default_dict["atleast_m"]["tk_handle"] = self.min_frag_var
        self.min_frag_dropdown = ttk.Combobox(self.ms_frame, textvariable=self.min_frag_var, values=list(range(1, 11)), width=3, state="readonly")
        self.min_frag_dropdown.grid(row=0, column=3, padx=5, pady=5, sticky="w")
        self.min_frag_dropdown.bind("<<ComboboxSelected>>", on_combobox_select)

        # Empirical RT (label + checkbox)
        self.empirical_rt_lab = ttk.Label(self.ms_frame, text="Use Lib RT:")
        self.empirical_rt_lab.grid(row=2, column=5, padx=20, pady=5, sticky="e")
        Hovertip(self.empirical_rt_lab, "Don't attempt fine-tuning and use library retention time for search ")
        self.empirical_rt_var = tk.BooleanVar(value=False)
        default_dict["use_emp_rt"]["tk_handle"] = self.empirical_rt_var
        self.empirical_rt_cb = ttk.Checkbutton(self.ms_frame, variable=self.empirical_rt_var)
        self.empirical_rt_cb.grid(row=2, column=6, padx=5, pady=5, sticky="w")

        # Min Lib Intensity (label + entry)
        self.min_lib_int_lab = ttk.Label(self.ms_frame, text="Min Lib Match:")
        self.min_lib_int_lab.grid(row=1, column=2, padx=20, pady=5, sticky="e")
        Hovertip(self.min_lib_int_lab, "Minimum fraction of library intensity that must be matched ")
        self.min_lib_int_entry = ttk.Entry(self.ms_frame, width=6)
        self.min_lib_int_entry.grid(row=1, column=3, padx=5, pady=5, sticky="w")
        default_dict["lib_frac"]["tk_handle"] = self.min_lib_int_entry
        self.min_lib_int_entry.insert(0, "0.5")


        # RT Tolerance (label + checkbox + entry)
        self.rt_tolerance_lab = ttk.Label(self.ms_frame, text="RT Tolerance:")
        self.rt_tolerance_lab.grid(row=0, column=5, padx=20, pady=5, sticky="e")
        Hovertip(self.rt_tolerance_lab, "User specified retention time tolerance for alignment. If unselected, optimized value will be calculated. ")
        self.rt_tolerance_var = tk.BooleanVar(value=False)
        default_dict["user_rt_tol"]["tk_handle"] = self.rt_tolerance_var
        self.rt_tolerance_cb = ttk.Checkbutton(self.ms_frame, variable=self.rt_tolerance_var)
        self.rt_tolerance_cb.grid(row=0, column=6, padx=5, pady=10, sticky="w")
        self.rt_tolerance_entry = ttk.Entry(self.ms_frame, width=7)
        self.rt_tolerance_entry.grid(row=0, column=7, padx=5, pady=5, sticky="w")
        default_dict["rt_tol"]["tk_handle"] = self.rt_tolerance_entry
        self.rt_tolerance_entry.insert(0, "0.5")

        # Isotopes (label + checkbox + combobox)
        self.isotopes_lab = ttk.Label(self.ms_frame, text="MS2 Isotopes:")
        self.isotopes_lab.grid(row=1, column=5, padx=20, pady=5, sticky="e")
        Hovertip(self.isotopes_lab, "Select the number of MS2 isotopes (if any) to be used in the search ")
        self.isotopes_var = tk.BooleanVar(value=False)
        default_dict["iso"]["tk_handle"] = self.isotopes_var
        self.isotopes_cb = ttk.Checkbutton(self.ms_frame, variable=self.isotopes_var)
        self.isotopes_cb.grid(row=1, column=6, padx=5, pady=5, sticky="w")
        self.isotopes_count_var = tk.IntVar(value=2)
        default_dict["num_iso"]["tk_handle"] = self.isotopes_count_var
        self.isotopes_dropdown = ttk.Combobox(self.ms_frame, textvariable=self.isotopes_count_var, values=list(range(2, 11)), width=3, state="readonly")
        self.isotopes_dropdown.grid(row=1, column=7, padx=5, pady=5, sticky="w")
        self.isotopes_dropdown.bind("<<ComboboxSelected>>", on_combobox_select)

        # Match between runs (label + checkbox)
        self.mbr_lab = ttk.Label(self.ms_frame, text="MBR:")
        self.mbr_lab.grid(row=2, column=0, padx=20, pady=5, sticky="e")
        Hovertip(self.mbr_lab, "Match between runs: after every file is searched, search them all again against a library of their IDs, with retention times aligned across runs")
        self.mbr_var = tk.BooleanVar(value=False)
        default_dict["mbr"]["tk_handle"] = self.mbr_var
        self.mbr_cb = ttk.Checkbutton(self.ms_frame, variable=self.mbr_var)
        self.mbr_cb.grid(row=2, column=1, padx=5, pady=5, sticky="w")

        # Require MS1 (label + checkbox)
        self.require_ms1_lab = ttk.Label(self.ms_frame, text="Require MS1:")
        self.require_ms1_lab.grid(row=2, column=2, padx=20, pady=5, sticky="e")
        Hovertip(self.require_ms1_lab, "Require observation of an MS1 peak for consideration in the search. Recommended for large libraries")
        self.require_ms1_var = tk.BooleanVar(value=False)
        default_dict["require_ms1"]["tk_handle"] = self.require_ms1_var
        self.require_ms1_cb = ttk.Checkbutton(self.ms_frame, variable=self.require_ms1_var)
        self.require_ms1_cb.grid(row=2, column=3, padx=5, pady=5, sticky="w")

        ####         Multiplex Frame      #######
        self.multiplex_frame = ttk.LabelFrame(self, text="Multiplexing")
        self.multiplex_frame.grid(row=3, column=0, columnspan=10, padx=10, pady=3, sticky="ew")

        def combined_handler(event):
            on_combobox_select(event)
            self.update_masstag()
        
        # Tag label + dropdown
        self.tag_list = self.get_tag_list()
        self.tag_label = ttk.Label(self.multiplex_frame, text="Tag:")
        self.tag_label.grid(row=0, column=0, padx=10, pady=10, sticky="e")
        Hovertip(self.tag_label, "Select tag used for multiplexing ")
        self.tag_var = tk.StringVar(value='None')
        default_dict["tag"]["tk_handle"] = self.tag_var
        self.tag_dropdown = ttk.Combobox(self.multiplex_frame, textvariable=self.tag_var, values=self.tag_list, width=15, state="readonly")
        self.tag_dropdown.grid(row=0, column=1, padx=10, pady=10, sticky="w")
        self.tag_dropdown.bind("<<ComboboxSelected>>", combined_handler)
        self.channel_labels = []
        self.mass_labels = []
        self.tag_checkboxes = []
        self.tag_checkbox_list = []

        # Create New Tag button
        self.create_tag_button = ttk.Button(self.multiplex_frame, text="Create New Tag", style="Accent.TButton", command=self.create_new_tag, width=15)
        self.create_tag_button.grid(row=1, column=0, columnspan=2, padx=10, pady=10, sticky="ew")
        Hovertip(self.create_tag_button, "Create a custom tag for use in search ")


        # Timeplex label + dropdown
        self.timeplex_label = ttk.Label(self.multiplex_frame, text="timePlex:")
        self.timeplex_label.grid(row=2, column=0, padx=10, pady=10, sticky="e")
        Hovertip(self.timeplex_label, "Select the number of timeplexes (1 for no timeplexing) ")
        self.timeplex_count_var = tk.IntVar(value=0)
        default_dict["num_timeplex"]["tk_handle"] = self.timeplex_count_var
        self.timeplex_dropdown = ttk.Combobox(self.multiplex_frame, textvariable=self.timeplex_count_var, values=[0, 2, 3, 4, 5], width=15)
        self.timeplex_dropdown.grid(row=2, column=1, padx=10, pady=10, sticky="w")
        self.timeplex_dropdown.bind("<<ComboboxSelected>>", on_combobox_select)

        self.tagInfo_frame = ttk.LabelFrame(self.multiplex_frame, text="Mass Tag Info")
        self.tagInfo_frame.grid(row=0, column=2, columnspan=10, rowspan=6, padx=10, pady=10, sticky="ew")


        self.update_idletasks()
        self.tagInfo_canvas_width_coE = 0.5
        self.tagInfo_canvas_height_coE = 1.15
        self.tagInfo_canvas = tk.Canvas(self.tagInfo_frame, width=self.ms_frame.winfo_width()*self.tagInfo_canvas_width_coE, height=self.ms_frame.winfo_height()*self.tagInfo_canvas_height_coE)
        self.tagInfo_canvas.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")

        self.inner_frame = tk.Frame(self.tagInfo_canvas)
        self.tagInfo_canvas.create_window((0, 0), window=self.inner_frame, anchor="nw")

        def on_frame_configure(event):
            self.tagInfo_canvas.configure(scrollregion=self.tagInfo_canvas.bbox("all"))

        self.inner_frame.bind("<Configure>", on_frame_configure)

        self.inner_frame.grid_columnconfigure(0, weight=1)
        self.inner_frame.grid_columnconfigure(1, weight=1)

        self.massTag_font = ("Arial", 12)

        self.channel_Label = tk.Label(self.inner_frame, text="   Channel   ", borderwidth=1, relief="solid", font=self.massTag_font)
        self.channel_Label.grid(row=1, column=0, sticky='nsew')
        self.mass_Label = tk.Label(self.inner_frame, text="  Mass Shift  ", borderwidth=1, relief="solid", font=self.massTag_font)
        self.mass_Label.grid(row=1, column=1, sticky='nsew')
        self.rules_Label = tk.Label(self.inner_frame, text="Rules: " + "N/A")
        self.rules_Label.grid(row=0, column=0, sticky='nsew')
        self.base_mass_Label = tk.Label(self.inner_frame, text='  Base Mass: ' + "N/A")
        self.base_mass_Label.grid(row=0, column=1, sticky='nsew')
        channel_L = tk.Label(self.inner_frame, text=f"\u0394 N/A", borderwidth=1, relief="solid", font=self.massTag_font)
        channel_L.grid(row=2, column=0, sticky='nsew')
        mass_L = tk.Label(self.inner_frame, text="N/A", borderwidth=1, relief="solid", font=self.massTag_font)
        mass_L.grid(row=2, column=1, sticky='nsew')
        self.channel_labels.append(channel_L)
        self.mass_labels.append(mass_L)


        ####         Additional Frame      #######
        self.additional_frame = ttk.LabelFrame(self, text="Additional Commands")
        self.additional_frame.grid(row=4, column=0, columnspan=10, padx=10, pady=3, sticky="ew")

        # Large multi-line text box
        self.additional_text = tk.Text(self.additional_frame, wrap="word", height=5, width=50, font=("Courier New", 11))
        self.additional_text.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)

        # Make the frame resize nicely with window
        self.additional_frame.columnconfigure(0, weight=1)
        self.additional_frame.rowconfigure(0, weight=1)

        self.show_commands_button = ttk.Button(self.additional_frame, text="?", command=self.open_additional_command_pdf)
        self.show_commands_button.grid(row=0, column=1, padx=(0,5), pady=10, sticky="n")


        ####         Output Frame      #######
        self.output_frame = ttk.LabelFrame(self, text="Output")
        self.output_frame.grid(row=5, column=0, columnspan=10, padx=10, pady=3, sticky="ew")

        # Output Folder Label + Entry + Select Button
        self.output_folder_label = ttk.Label(self.output_frame, text="Output Folder:")
        self.output_folder_label.grid(row=0, column=0, padx=10, pady=10, sticky="e")
        Hovertip(self.output_folder_label, "The experiment's folder: a new or empty folder is used as it is; any other folder gets a JMod_Results folder inside it")

        self.output_folder_var = tk.StringVar()
        self.output_folder_entry = ttk.Entry(self.output_frame, textvariable=self.output_folder_var, width=50)
        self.output_folder_entry.grid(row=0, column=1, columnspan=5, padx=10, pady=10, sticky="ew")
        default_dict["output_folder"]["tk_handle"] = self.output_folder_entry

        self.select_output_button = ttk.Button(self.output_frame, text="Select", style="Accent.TButton", command=self.select_output_folder)
        self.select_output_button.grid(row=0, column=6, padx=10, pady=10)

        # Add to queue button
        self.queue_add_button = ttk.Button(self.output_frame, text="Queue", width=10, command=self.add_to_queue)
        self.queue_add_button.grid(row=1, column=0, padx=10, pady=10, sticky="e")
        Hovertip(self.queue_add_button, "Add the current configuration to the Queue")

        # Save Configuration Label + Save Button
        self.save_config_button = ttk.Button(self.output_frame, text="Save Presets", style="Accent.TButton", width=20, command=self.save_configuration)
        self.save_config_button.grid(row=1, column=1, padx=20, pady=10, sticky="e")
        Hovertip(self.save_config_button, "Save a configuration JSON file for the current settings ")

        # Run button
        self.run_button = ttk.Button(self.output_frame, text="Run JMod", style="Accent.TButton", width=20, command=self.begin_running)
        self.run_button.grid(row=1, column=2, padx=10, pady=10)

        #Stop button
        self.stop_button = ttk.Button(self.output_frame, text="Stop", command=self.end_main)
        self.stop_button.grid(row=1, column=6, padx=10, pady=10)

        ### Things that need to run after GUI is created:

        base_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(base_dir, "Presets", "Label_Free_DIA_Defaults.json")
        self.handle_json(file_path, update_log=False)


        ######    QUEUE Frame   ########
        #this is defined in a function. See Queue funcs
        self.run_queue_number = 1


        ## On Startup ##

        # settings = load_settings()
        # if not settings["seen_startup_message"]:
        #     self.show_rawfile_popup()
        #     settings["seen_startup_message"] = True
        #     save_settings(settings)


    ####### Miscellaneous Funcs ##########

    def show_rawfile_popup(self):
        open_page = messagebox.askyesno(
            "Raw File Processing",
            "Thermo .raw file processing requires Thermo RawFileReader.\n\n"
            "Alternatively, you can convert your files to mzML format.\n\n"
            "Would you like to open the download page in your web browser?"
        )

        if open_page:
            webbrowser.open("https://pnnl-comp-mass-spec.github.io/Thermo-Raw-File-Reader/")

    def locate_raw_path(self):
        response = messagebox.askyesno("RawFileReader", "Thermo .raw files require Thermo RawFileReader.\n\nHave you already downloaded RawFileReader?")

        if response is False:
            self.show_rawfile_popup()
            return None
        else:
            tk.messagebox.showinfo("Point to RawFileReader", "Navigate to the download and select the RawFileReader folder titled 'netstandard2.0'")
            folder = filedialog.askdirectory(title="Select the RawFileReader folder titled 'netstandard2.0'")
            if not folder:
                return None
            return folder
        

    def _rawfilereader_path_valid(self, path):
        p = Path(path) if path else None
        if not p or not p.exists():
            return False
        return (p / "ThermoFisher.CommonCore.Data.dll").exists()


    BRUKER_SDK_URL = "https://www.bruker.com/en/services/software-downloads/mass-spectrometry.html"

    def locate_bruker_sdk_path(self):
        """Prompt for the Bruker timsdata SDK folder. Returns a path or None."""
        dlg = tk.Toplevel(self)
        dlg.title("Bruker SDK")
        dlg.transient(self)
        dlg.resizable(False, False)

        frame = ttk.Frame(dlg, padding=20)
        frame.grid(sticky="nsew")
        ttk.Label(
            frame,
            text="Bruker .d centroiding uses the timsdata SDK.\n"
                 "Select the unzipped SDK folder (the one containing win64/ and linux64/).",
            justify="left",
        ).grid(row=0, column=0, columnspan=2, sticky="w")

        link = ttk.Label(frame, text="Download the Bruker SDK",
                         foreground="#0a66c2", cursor="hand2")
        link.grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 16))
        link.bind("<Button-1>", lambda _e: webbrowser.open(self.BRUKER_SDK_URL))

        chosen = {"path": None}

        def _select():
            folder = filedialog.askdirectory(title="Select the Bruker timsdata SDK folder")
            if folder:
                chosen["path"] = folder
                dlg.destroy()

        ttk.Button(frame, text="Select folder...", style="Accent.TButton",
                   command=_select).grid(row=2, column=0, sticky="e", padx=(0, 8))
        ttk.Button(frame, text="Cancel", command=dlg.destroy).grid(row=2, column=1, sticky="w")

        dlg.grab_set()
        self.wait_window(dlg)
        return chosen["path"]

    def _bruker_sdk_path_resolved(self, path):
        """The timsdata library ``path`` resolves to, or None.

        Defers to the resolver the search itself uses, so the GUI cannot
        disagree with it about what counts as a valid SDK location.
        """
        if not path:
            return None
        from src.utils.io import bruker_d
        return bruker_d.resolve_bruker_sdk_path(path, strict=False)


    # Info button
    def show_info(self):
        """
        When the info button is clicked, open a menu with button links to various help objects
        """
        if hasattr(self, "show_info_window") and self.show_info_window.winfo_exists():
            self.show_info_window.destroy()
        self.show_info_window = tk.Toplevel(self)
        self.show_info_window.title("Info")
        self.show_info_window.geometry("200x150")
        center_on_parent(self.show_info_window, self)

        tutorial_button = ttk.Button(self.show_info_window, text="Tutorial PDF", width=12, command=self.open_tutorial)
        tutorial_button.grid(row=0, column=0, padx=42, pady=(10, 0))

        video_button = ttk.Button(self.show_info_window, text="Tutorial Video", width=12, command=self.open_tutorial_video)
        video_button.grid(row=1, column=0, padx=42)

        outputs_button = ttk.Button(self.show_info_window, text="Outputs PDF", width=12, command=self.open_outputs)
        outputs_button.grid(row=2, column=0, padx=42)

        github_button = ttk.Button(self.show_info_window, text="GitHub", width=12, command=self.open_github)
        github_button.grid(row=3, column=0, padx=42)

    def open_tutorial(self):  ##TODO Update tutorial with final tutorial
        self.open_folder_file("Help", "JMod_Tutorial.pdf")

    def open_tutorial_video(self):  ##TODO Update link to go to tutorial video
        link = "https://www.youtube.com/@ParallelSquared"
        try:
            import webbrowser
            webbrowser.open(link)
        except:
            print(f"Failed to open video. Try Navigating to:\n{link}")
            self.show_info_window.focus()

    def open_outputs(self):  ##TODO Update outputs.pdf to go to an output pdf explanation
        self.open_folder_file("Help", "outputs.pdf")

    def open_github(self):
        link = "https://github.com/ParallelSquared/JMod"
        try:
            import webbrowser
            webbrowser.open(link)
        except:
            print(f"Failed to open GitHub Page. Try Navigating to:\n{link}")
            self.show_info_window.focus()

    def open_folder_file(self, foldername, filename):
        """
        Open foldername/filename on various filesystems. Used (for now) only for opening info PDFs
        """
        script_dir = Path(__file__).resolve().parent
        project_root = script_dir.parent
        open_path = project_root / foldername / filename
        if not open_path.exists():
            messagebox.showerror("Error", f"Could not find:\n\n{open_path}\n\nThis can be found on GitHub in the Help Folder")
            if hasattr(self, "show_info_window") and self.show_info_window.winfo_exists():
                self.show_info_window.focus()
            return
        
        if sys.platform.startswith("win"):
            os.startfile(open_path)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", open_path])
        else:
            subprocess.Popen(["xdg-open", open_path])


    def cleanup_tempfiles(self):
        """
        Remove all tempfiles created on this run
        Called on Tkinter X out or atexit
        """
        for f in getattr(self, "tmp_files_created", []):
            try:
                if os.path.exists(f):
                    os.remove(f)
            except:
                pass

    def cleanup_stale_tempfiles(self):
        """
        Remove leftover temp JSON files from previous JMod runs.
        Called at GUI startup
        """
        temp_dir = tempfile.gettempdir()
        suffix = "_JMod_json.json"

        for name in os.listdir(temp_dir):
            if name.endswith(suffix):
                path = os.path.join(temp_dir, name)
                try:
                    os.remove(path)
                except Exception:
                    pass


        
    ####         Logging Funcs      #######

    def poll_log_queue(self):
        self.drain_log_queue()
        self.after(100, self.poll_log_queue)

    def drain_log_queue(self):
        """Show every record waiting in the log queue"""
        while True:
            try:
                record = self.log_queue.get_nowait()
            except Exception:
                break
            try:
                self.tk_handler.emit(record)
            except Exception:
                pass


    #######     input funcs      #######

    def select_mzml(self):
        """
        Open filedialog for mzML
        Button: Browse button for mzML
        """
        files = filedialog.askopenfilenames(title="Select .mzML or .raw Files", filetypes=[("Mass Spec Files", "*.mzML *.raw"), ("mzML files", "*.mzML"), ("Thermo Raw files", "*.raw")], initialdir=self.last_opened_dir)
        if files:
            self._add_mzml_or_raw(files)

    def _add_mzml_or_raw(self, files):
        """
        Add .mzML and .raw files to the file list, skipping any already there.
        A .raw needs Thermo's RawFileReader: if its path is not set, ask for it
        once, and leave all the .raw files out if there is still none.
        Called by: select_mzml, _offer_json_data_files
        """
        files = [f for f in files if f not in self.file_dropdown.files]
        raw = [f for f in files if os.path.splitext(f)[1].lower() == ".raw"]

        #check if user has path for RawFileReader
        if raw:
            settings = load_settings()
            if not settings["rawfilereader_path"] or not self._rawfilereader_path_valid(settings["rawfilereader_path"]):
                new_path = self.locate_raw_path()
                if new_path and self._rawfilereader_path_valid(new_path):
                    settings["rawfilereader_path"] = new_path
                elif new_path is None:
                    settings["rawfilereader_path"] = None
                else:
                    tk.messagebox.showerror("RawFileReader Error", f"{new_path} does not contain 'ThermoFisher.CommonCore.Data.dll'")
                    settings["rawfilereader_path"] = None
                save_settings(settings)

            if not settings["rawfilereader_path"]:
                tk.messagebox.showinfo("Files not added", f"{len(raw)} raw file(s) could not be added due to absence of RawFileReader" + (":\n\n" + "\n".join(raw) if len(raw) < 5 else ""))
                files = [f for f in files if f not in raw]

        if files:
            self.file_dropdown.add_files(files)
            self.last_opened_dir = os.path.dirname(files[-1])

    def select_d_folder(self):
        """
        Open the system's folder dialog for Bruker .d folders, several at once
        (Ctrl/Shift-click, or Cmd-click on macOS).
        Button: Browse .d button
        """
        folders = ask_directories(title="Select Bruker .d folders",
                                  initialdir=self.last_opened_dir, parent=self)
        if not folders:
            return
        d_folders = [f for f in folders if os.path.splitext(f)[1].lower() == ".d"]
        not_d = [f for f in folders if f not in d_folders]
        if not_d:
            tk.messagebox.showerror(
                "Not .d folders",
                "Not Bruker .d folders, so not added:\n\n" + "\n".join(not_d[:10])
                + (f"\n... and {len(not_d) - 10} more" if len(not_d) > 10 else ""))
        self._add_d_folders(d_folders)

    def _add_d_folders(self, folders):
        """
        Add Bruker .d folders to the file list, skipping any already there.
        Reading .d data needs the Bruker SDK: if its path is not set, ask for it
        once for all of them, and add none without it.
        Called by: select_d_folder, _offer_json_data_files
        """
        folders = [f for f in folders if f not in self.file_dropdown.files]
        if not folders:
            return

        # Only needed to centroid a .d that has no peaks.parquet yet; an already
        # centroided folder is read without it.
        # .d data is always read raw with Bruker's calibration, so the SDK is
        # always needed, whether or not the folder holds a peaks.parquet.
        # if not os.path.exists(os.path.join(folder, "peaks.parquet")):
        if True:
            settings = load_settings()
            if not self._bruker_sdk_path_resolved(settings.get("bruker_sdk_path")):
                new_path = self.locate_bruker_sdk_path()
                resolved = self._bruker_sdk_path_resolved(new_path)
                if new_path and not resolved:
                    tk.messagebox.showerror(
                        "Bruker SDK Error",
                        f"No timsdata library found in {new_path}.")
                settings["bruker_sdk_path"] = resolved
                save_settings(settings)

            # Without the SDK the run fails at start (_prepare_readers), so the
            # folder is not added.
            # if not settings.get("bruker_sdk_path"):
            #     proceed = messagebox.askyesno(
            #         "Continue without the Bruker SDK?",
            #         "Without the SDK, m/z and 1/K0 are approximated from "
            #         "analysis.tdf and will not match an SDK-centroided run.\n\n"
            #         "Add this file anyway?")
            #     if not proceed:
            #         return
            if not settings.get("bruker_sdk_path"):
                messagebox.showerror(
                    "Bruker SDK required",
                    "Reading .d data needs the Bruker timsdata SDK. "
                    f"Select the SDK folder to add {'these files' if len(folders) > 1 else 'this file'}.")
                return

        self.file_dropdown.add_files(folders)
        self.last_opened_dir = os.path.dirname(folders[-1])

    

    def select_tsv(self):
        """
        Open filedialog for tsv and parquet
        Button: Browse button for specLib
        """
        file_path = filedialog.askopenfilename(
            title="Select .tsv or .parquet File", filetypes=[("Spectral Library", "*.tsv *.parquet"), ("TSV files", "*.tsv"), ("Parquet files", "*.parquet")], initialdir=self.last_opened_dir
        )
        if file_path:
            self.tsv_entry.delete(0, tk.END)
            self.tsv_entry.insert(0, file_path)
            show_end(self.tsv_entry)
            self.last_opened_dir = os.path.dirname(file_path)


    def inspect_library(self):
        """
        Show the spectral library's modifications, what the --strip_mod /
        --add_fixed_mod / --add_variable_mod in the additional commands would do to
        them, and what would stop JMod loading it with the selected tag
        (spec_lib.inspect_library), in a window of their own.  The library is read
        in a background thread so the GUI stays responsive.
        Button: "i" button for specLib
        """
        path = self.tsv_entry.get().strip()
        if not path:
            tk.messagebox.showerror("No Spectral Library", "Select a spectral library file first.")
            return
        if not os.path.isfile(path):
            tk.messagebox.showerror("Spectral Library Not Found", f"File not found:\n{path}")
            return
        tag_name = self.tag_var.get()
        additional_commands = self.additional_text.get("1.0", tk.END)

        window = tk.Toplevel(self)
        window.title("Spectral Library")
        text = tk.Text(window, width=110, height=18, wrap="none", font=("Consolas", 10))
        scroll_y = ttk.Scrollbar(window, orient="vertical", command=text.yview)
        scroll_x = ttk.Scrollbar(window, orient="horizontal", command=text.xview)
        text.configure(yscrollcommand=scroll_y.set, xscrollcommand=scroll_x.set)
        text.grid(row=0, column=0, sticky="nsew")
        scroll_y.grid(row=0, column=1, sticky="ns")
        scroll_x.grid(row=1, column=0, sticky="ew")
        window.columnconfigure(0, weight=1)
        window.rowconfigure(0, weight=1)
        text.insert("end", f"Reading {path} ...")
        text.configure(state="disabled")
        center_on_parent(window, self)

        result = {}

        def read():
            try:
                from src.models.spec_lib import spec_lib
                from src.mass_tags import refresh_tags
                mass_tag = None if tag_name in ("", "None") else refresh_tags().get(tag_name)
                # The mod edits in the additional commands, as a run would apply them
                args, _ = parser.parse_known_args(shlex.split(additional_commands))
                edits = spec_lib.parse_mod_edits(args.add_fixed_mod, args.strip_mod,
                                                 args.add_variable_mod, args.max_variable_mods,
                                                 args.define_mod)
                result["lines"] = spec_lib.format_library_report(spec_lib.inspect_library(path, mass_tag, edits))
            # SystemExit: argparse exits on a malformed command
            except (Exception, SystemExit) as e:
                result["lines"] = [f"Could not inspect {path}:", "", str(e)]

        def show():
            if not window.winfo_exists():
                return
            if "lines" not in result:
                self.after(200, show)
                return
            text.configure(state="normal")
            text.delete("1.0", "end")
            text.insert("end", "\n".join(result["lines"]))
            text.configure(state="disabled")

        threading.Thread(target=read, daemon=True).start()
        self.after(200, show)



    def select_json(self):
        """
        Select a JSON config file, initially opening the presets dir to do so. If selected, handle_json
        Button: Browse button for presets
        """
        initial_dir = os.path.join(os.path.dirname(__file__), "Presets")
        file_path = filedialog.askopenfilename(
            title="Select JSON Config File", filetypes=[("JSON files", "*.json")], initialdir=initial_dir)
        if file_path:
            self.handle_json(file_path)
        else:
            pass

    def handle_json(self, file_path, update_log=True):
        """
        Wrapper for import_json. Set displays and logs related to it
        """
        basename = os.path.basename(file_path)
        if len(basename) > 50:
            display_name = f"...{basename[-50:]}"
        else:
            display_name = basename
        imported_properly = self.import_json(file_path)
        if imported_properly:
            self.presets_label.config(text=display_name)
            if update_log:
                logging.getLogger("GUI").info(f"Loaded Presets from {file_path}")
        else:
            logging.getLogger("GUI").info(f"Failed to Load Presets from {file_path}")
            


    def import_json(self, file_path): 
        """Load configuration parameters from a JSON file and import them into the GUI"""
        
        try:
            args_list = []
            with open(file_path, 'r') as f:
                config_data = json.load(f)
            for warning in translate_old_keys(config_data, file_path):
                logging.getLogger("GUI").warning(warning)
            
            # Update args with values from JSON
            for key, value in config_data.items():
                if key in default_dict.keys():
                    if key in ["mzml", "i", "timeplex", "diaPASEF", "rawfilereader_path", "bruker_sdk_path", "config_json", "channels"]: ##does not allow file input from JSON (mzml is offered separately, _offer_json_data_files). timeplex and diaPASEF are not explicit lines in the GUI because we are inferring them from other objects. config_json is where the JSON's own run was loaded from, not a setting. channels are the tag's checkboxes (update_masstag)
                        continue
                    if key == "speclib" or key == "output_folder":
                        if value is None or value == "":
                            continue
                    if default_dict[key]['in_GUI'] is True:  ##if key is part of GUI
                        if default_dict[key]['widget'] == 'checkbutton':
                            try:
                                default_dict[key]['tk_handle'].set(value)
                            except Exception as e:
                                tk.messagebox.showerror("JSON Read Error", f"Error reading '{key}':\n\n {e}\n\n Ensure '{value}' can be converted to boolean")
                        elif default_dict[key]['widget'] == 'dropdown':
                            if default_dict[key]['type'] == 'int':
                                try:
                                    default_dict[key]['tk_handle'].set(int(value))
                                except Exception as e:
                                    tk.messagebox.showerror("JSON Read Error", f"Error reading '{key}':\n\n {e}\n\nEnsure '{value}' can be converted to integer")
                            elif default_dict[key]['type'] == 'str':
                                try:
                                    default_dict[key]['tk_handle'].set(str(value))
                                except Exception as e:
                                    tk.messagebox.showerror("JSON Read Error", f"Error reading '{key}':\n\n {e}\n\nEnsure '{value}' can be converted to string")
                            elif default_dict[key]['type'] == 'float':
                                try:
                                    default_dict[key]['tk_handle'].set(float(value))
                                except Exception as e:
                                    tk.messagebox.showerror("JSON Read Error", f"Error reading '{key}':\n\n {e}\n\nEnsure '{value}' can be converted to float")
                        elif default_dict[key]['widget'] == 'entry':
                            try:
                                default_dict[key]['tk_handle'].delete(0, tk.END)
                                default_dict[key]['tk_handle'].insert(0, str(value))
                                show_end(default_dict[key]['tk_handle'])
                            except Exception as e:
                                tk.messagebox.showerror("JSON Read Error", f"Error reading '{key}':\n\n {e}\n\nEnsure '{value}' can be converted to string")
                    elif default_dict[key]['in_GUI'] is False:  ##if key is only a command line key
                        if value != default_dict[key]['default']:  ##only add to command line interface if different from default
                            args_list += command_line_args(key, value)
                elif key in REMOVED_OPTIONS:  ##options JMod no longer has, still listed in older JSONs
                    continue
                else:
                    tk.messagebox.showwarning("JSON Read Warning", f"Unknown configuration key in JSON: {key}")

            self.additional_text.delete("1.0", tk.END)
            for arg in args_list:
                self.additional_text.insert(tk.END, f"{arg} ")

            self._offer_json_data_files(config_data.get("mzml"))

        except json.JSONDecodeError as e:
            tk.messagebox.showerror("Failed to Decode JSON File", f"Failed to decode JSON file:\n\nCheck JSON file for formatting errors\n\n {e}")
            return False
        except Exception as e:
            tk.messagebox.showerror("JSON Read Error", f"Unknown Error loading JSON configuration: \n\n {e}")
            return False
        self.refresh_tag_dropdown()
        self.update_masstag(config_data.get("channels"))
        return True

    # How each kind of data file is named in _offer_json_data_files' question
    _DATA_FILE_KINDS = ((".mzml", ".mzml Files"), (".raw", ".raw Files"), (".d", ".d Folders"))

    def _offer_json_data_files(self, mzml):
        """
        Ask whether to add the data files a configuration JSON lists (the mzml
        of a previous experiment), and add them if so, with the same checks as
        the Browse buttons.  Presets list none, so nothing is asked for them.
        Files already in the list are skipped, and so are files that no longer
        exist, with one warning listing those.
        Called by: import_json
        """
        if not mzml:
            return
        paths = [mzml] if isinstance(mzml, str) else list(mzml)
        extension = lambda path: os.path.splitext(path.rstrip("/\\"))[1].lower()
        counts = {ext: sum(extension(p) == ext for p in paths) for ext, _ in self._DATA_FILE_KINDS}
        lines = [f"{counts[ext]} {name}" for ext, name in self._DATA_FILE_KINDS if counts[ext]]
        if not lines:
            return
        add = messagebox.askyesno(
            "Add Data Files?",
            "Configuration File Contains:\n\n" + "\n".join(lines) + "\n\nDo you want to add these?",
            default=messagebox.YES)
        if not add:
            return

        missing, ms_files, d_folders = [], [], []
        for path in paths:
            if extension(path) not in counts:
                continue
            if not os.path.exists(path):
                missing.append(path)
            elif extension(path) == ".d":
                d_folders.append(path.rstrip("/\\"))
            else:
                ms_files.append(path)
        self._add_d_folders(d_folders)
        self._add_mzml_or_raw(ms_files)
        if missing:
            shown = "\n".join(missing[:10]) + (f"\n... and {len(missing) - 10} more" if len(missing) > 10 else "")
            tk.messagebox.showwarning("Files Not Found",
                                      f"{len(missing)} file(s) in the configuration no longer exist "
                                      f"and were not added:\n\n{shown}")


    ####         MS Funcs      #######



    ####         Multiplex Funcs      #######

    def get_tag_list(self):
        """Re-read the MassTags folder and return the tags for the dropdown (also the tag values that pass validation)"""
        from src.mass_tags import refresh_tags
        tag_list = ['None'] + list(refresh_tags().keys())
        default_dict["tag"]["values"] = tag_list
        return tag_list

    def refresh_tag_dropdown(self):
        """Pick up tags saved since the GUI opened (Create New Tag, or a file added to MassTags)"""
        self.tag_list = self.get_tag_list()
        self.tag_dropdown['values'] = self.tag_list

    def create_new_tag(self): 
        """
        Create the first window for create new tag (base atomic composition and number of channels)
        Button: Create New Tag
        """
        if hasattr(self, "new_tag_window") and self.new_tag_window.winfo_exists():
            self.new_tag_window.destroy()
        self.new_tag_window = tk.Toplevel(self)
        self.new_tag_window.title("Create New Mass Tag")
        self.new_tag_window.geometry("281x260")
        center_on_parent(self.new_tag_window, self)


        #Num Channels
        tk.Label(self.new_tag_window, text="Number of Channels:").grid(row=0, column=0, padx=5, pady=5)
        self.num_channels_var = tk.StringVar()
        self.num_channels_entry = tk.Entry(self.new_tag_window, textvariable=self.num_channels_var, width=5)
        self.num_channels_entry.grid(row=0, column=1, padx=5, pady=5)

        #Go Button
        self.go_button = ttk.Button(self.new_tag_window, text="Go", style="Accent.TButton", command=self.make_second_tag_window)
        self.go_button.grid(row=0, column=2, padx=5, pady=5)

        #Atomic Composition Label
        tk.Label(self.new_tag_window, text="Base Atomic Composition:").grid(row=1, column=0, padx=5, pady=5)

        #C
        tk.Label(self.new_tag_window, text="C:").grid(row=2, column=0, padx=5, pady=5)
        self.atomic_composition_c = tk.StringVar(value="")
        self.atomic_composition_c_entry = tk.Entry(self.new_tag_window, textvariable=self.atomic_composition_c, width=5)
        self.atomic_composition_c_entry.grid(row=2, column=1, padx=5, pady=5)

        #H
        tk.Label(self.new_tag_window, text="H:").grid(row=3, column=0, padx=5, pady=5)
        self.atomic_composition_h = tk.StringVar(value="")
        self.atomic_composition_h_entry = tk.Entry(self.new_tag_window, textvariable=self.atomic_composition_h, width=5)
        self.atomic_composition_h_entry.grid(row=3, column=1, padx=5, pady=5)

        #N
        tk.Label(self.new_tag_window, text="N:").grid(row=4, column=0, padx=5, pady=5)
        self.atomic_composition_n = tk.StringVar(value="")
        self.atomic_composition_n_entry = tk.Entry(self.new_tag_window, textvariable=self.atomic_composition_n, width=5)
        self.atomic_composition_n_entry.grid(row=4, column=1, padx=5, pady=5)

        #O
        tk.Label(self.new_tag_window, text="O:").grid(row=5, column=0, padx=5, pady=5)
        self.atomic_composition_o = tk.StringVar(value="")
        self.atomic_composition_o_entry = tk.Entry(self.new_tag_window, textvariable=self.atomic_composition_o, width=5)
        self.atomic_composition_o_entry.grid(row=5, column=1, padx=5, pady=5)

        tk.Label(self.new_tag_window, text="This is the modification formula.\nI.e. Unmodified peptide + x = Tagged Composition").grid(row=6, column=0, padx=5, pady=5, columnspan=3)


    def make_second_tag_window(self):
        """
        Make the second tag window, where individual channel comps are defined and the tag is saved.
        Also defines some functions in here that are used in this process.
        Button: Go button in first make new tag window
        """
        if hasattr(self, "second_window") and self.second_window.winfo_exists():
            self.second_window.destroy()
        try:
            self.n_channels = int(self.num_channels_var.get())
        except Exception as e:
            tk.messagebox.showerror("Channel Error", f"Channel Error: Please enter a valid integer number of channels.\n\n{e}")
            self.new_tag_window.focus()
            return
        try:
            totals = {
                "C": int(self.atomic_composition_c.get()),
                "H": int(self.atomic_composition_h.get()),
                "N": int(self.atomic_composition_n.get()),
                "O": int(self.atomic_composition_o.get()),
            }
        except Exception as e:
            tk.messagebox.showerror("Atomic Composition Error", f"Atomic Composition Error: Please enter valid numbers for atomic composition.\n\n{e}")
            self.new_tag_window.focus()
            return

        self.new_tag_window.destroy()

        self.second_window = tk.Toplevel()
        self.second_window.title("Define Channels")
        self.second_window.geometry("600x400")
        center_on_parent(self.second_window, self)

        #this list can easily be added to if we want to add S or any other element. 
        #Only complications would stem from an element with >2 isotopes used
        self.iso_pairs = {
            "C": "C[13]",
            "H": "H[2]",
            "N": "N[15]",
            "O": "O[18]"
        }

        self.rev_iso_pairs = {v: k for k, v in self.iso_pairs.items()}

        def on_entry_event(varname, index, mode):  ##when isotope entrybox is updated to x, set the other equal to total - x
            for tab, entry_vars in self.frame_dict_entryvars.items():
                for name, sv in entry_vars.items():
                    if str(sv) == varname:
                        if sv.get() == "":
                            return

                        if name in self.iso_pairs.keys():  #atom
                            isotope_name = self.iso_pairs[name]
                            if int(entry_vars[isotope_name].get()) != totals[name]-int(sv.get()):
                                entry_vars[isotope_name].set(totals[name]-int(sv.get()))
                        elif name in self.rev_iso_pairs.keys(): #isotope
                            atom_name = self.rev_iso_pairs[name]
                            if int(entry_vars[atom_name].get()) != totals[atom_name]-int(sv.get()):
                                entry_vars[atom_name].set(totals[atom_name]-int(sv.get()))

        def validate_number(text):  #make sure isotope entryboxes can only take numbers
            return text.isdigit() or text == ""
        vcmd = (self.register(validate_number), "%P")

        def on_focus_out(entry_var): #when moving away from an isotope entrybox, if it has nothing put a 0 in it, this will force on_entry_event and make sure totals add up
            if entry_var.get() == "":
                entry_var.set("0")
            if entry_var.get().strip() == "-":
                entry_var.set("0")
            try:
                int(entry_var.get())
            except:
                entry_var.set("0")

        notebook = ListboxNotebook(self.second_window) #custom widget
        notebook.pack(fill="both", expand=True)

        self.frame_dict_entryvars = {}
        self.frame_dict_channels = {}
        for i in range(1, self.n_channels+1):
            frame = tk.Frame(notebook.content_frame, bg="white")
            notebook.add(f"Channel {i}", frame) 

            tk.Label(frame, text=f"Channel Name:").grid(row=0, column=0, padx=5, pady=5, sticky="e")
            channel_entry = tk.Entry(frame)
            channel_entry.grid(row=0, column=1, padx=5, pady=5)
            self.frame_dict_channels[i] = channel_entry

            if i == 1:
                tk.Label(frame, text="This channel will be used to calculate base mass").grid(row=len(self.iso_pairs)+1, column=0, columnspan=5, padx=5, pady=5, sticky="w")

            entry_vars = {}
            for j, (atom, isotope) in enumerate(self.iso_pairs.items(), start=1):
                total = totals[atom]
                entry_vars[atom] = tk.StringVar(value=str(total))
                tk.Label(frame, text=f"{atom}:").grid(row=j, column=0, padx=5, pady=5, sticky="e")
                atom_entry = tk.Entry(frame, textvariable=entry_vars[atom], validate="key", validatecommand=vcmd)
                atom_entry.grid(row=j, column=1, padx=5, pady=5)
                atom_entry.bind("<FocusOut>", lambda e, sv=entry_vars[atom]: on_focus_out(sv))
                entry_vars[atom].trace_add("write", on_entry_event)
                entry_vars[isotope] = tk.StringVar(value="0")
                tk.Label(frame, text=f"{isotope}:").grid(row=j, column=2, padx=5, pady=5, sticky="e")
                isotope_entry = tk.Entry(frame, textvariable=entry_vars[isotope], validate="key", validatecommand=vcmd)
                isotope_entry.grid(row=j, column=3, padx=5, pady=5)
                isotope_entry.bind("<FocusOut>", lambda e, sv=entry_vars[isotope]: on_focus_out(sv))
                entry_vars[isotope].trace_add("write", on_entry_event)
            self.frame_dict_entryvars[i] = entry_vars

        self.tag_saveas_frame = tk.Frame(notebook.content_frame, bg="white")
        notebook.add(f"Save As", self.tag_saveas_frame) 

        tk.Label(self.tag_saveas_frame, text="Mass Tag Name:").grid(row=0, column=0, padx=5, pady=5, sticky="e")
        self.tag_saveas_entry = tk.Entry(self.tag_saveas_frame)
        self.tag_saveas_entry.grid(row=0, column=1, padx=5, pady=5)
        tk.Label(self.tag_saveas_frame, text="Rules:").grid(row=1, column=0, padx=5, pady=5, sticky="e")
        self.tag_rules_entry = tk.Entry(self.tag_saveas_frame, width=10)
        self.tag_rules_entry.grid(row=1, column=1, padx=5, pady=5)
        self.tag_rules_entry.insert(0, "nK")
        Hovertip(self.tag_rules_entry,"n: N-terminus, capital letters: amino acids (e.g. nK, R, STY)")
        massTag_save_button = ttk.Button(self.tag_saveas_frame, text="Save Mass Tag", command=self.save_masstag, style="Accent.TButton")
        massTag_save_button.grid(row=2, column=0, columnspan=2, padx=5, pady=5)

    def save_masstag(self):
        """
        From the second masstag window, save the masstag to a JSON and update the massTag in the dropdown
        Button: Save Mass Tag Button in second create mass tag popup
        """
        from src.mass_tags import tag_rules_error
        rules = self.tag_rules_entry.get().strip()
        rules_error = tag_rules_error(rules)
        if rules_error:
            tk.messagebox.showerror("Tag Rules Error", rules_error)
            self.second_window.focus()
            return
        base_composition = {}
        for element in list(self.iso_pairs.keys()) + list(self.rev_iso_pairs.keys()):
            base_composition[element] = int(self.frame_dict_entryvars[1][element].get())
        base_mass = mass.calculate_mass(base_composition)


        compositions = {}
        for i in range(1, self.n_channels+1):
            channel_name = self.frame_dict_channels[i].get()
            if channel_name == "":
                tk.messagebox.showerror("Channel Name Error", f"Channel Name Error: In tab {i} the channel is unnamed.")
                self.second_window.focus()
                return
            if channel_name in compositions.keys():
                tk.messagebox.showerror("Duplicate Channel Error", f"Duplicate Channel Error: Tab {i} has the same channel name as another channel")
                self.second_window.focus()
                return
            # The search reads channels back out of sequences with f"{tag.name}-(\d+)"
            if not channel_name.isdigit():
                tk.messagebox.showerror("Channel Name Error", f"Channel Name Error: In tab {i} the channel name '{channel_name}' is not a number.")
                self.second_window.focus()
                return
            compositions[channel_name] = {}
            for element in list(self.iso_pairs.keys()) + list(self.rev_iso_pairs.keys()):
                compositions[channel_name][element] = int(self.frame_dict_entryvars[i][element].get())

        name = self.tag_saveas_entry.get().strip()
        name = re.sub(r'[<>:"/\\|?*\n\r\t]', '_', name)

        if name == "" or name == "None" or name is None:
            tk.messagebox.showerror("Tag Name Error", f"Tag Name Error. Tag must have a name, and the name cannot be 'None'")
            self.second_window.focus()
            return
        
        delta = [mass.calculate_mass(compositions[channel_name]) - base_mass for channel_name in compositions]
        delta_zero_count = delta.count(0)
        if delta_zero_count > 1:
            tk.messagebox.showerror("Mass Shift Error", f"Mass Shift Error. {delta_zero_count} channels have a mass shift of 0. This must be 1 or less. Check compositions and try again.")
            self.second_window.focus()
            return
        
        if len(delta) != len(set(delta)):
            continue_on = tk.messagebox.askyesno("Mass Shift Warning", f"Some channels have identical mass shifts. Continue anyways?", default="no")
            if not continue_on:
                self.second_window.focus()
                return

        mass_tag_dict = {
            "rules": rules,
            "base_mass": base_mass,
            "delta": delta,
            "channel_names": list(compositions.keys()),
            "name": name,
            "compositions": compositions
        }

        mass_tags_dir = Path(__file__).parent / "MassTags"
        filename = mass_tags_dir / (name + ".json")
        if os.path.exists(filename):
            overwrite_file = tk.messagebox.askyesno("Tag already exists", f"{name} already exists. Are you sure you want to overwrite it?", default='no')
            if not overwrite_file:
                self.second_window.focus()
                return
        with open(filename, 'w') as f:
            json.dump(mass_tag_dict, f, indent=4)
        tk.messagebox.showinfo("Tag Saved", f"{name} has been saved")
        self.refresh_tag_dropdown()
        default_dict['tag']['tk_handle'].set(name)
        self.update_masstag()


    def update_masstag(self, channels=None):
        """
        Find the path to the massTag entered, then call update_mass_tag_viewer to update the viewer with
        only *channels* ("0,4", as the config JSON has them) checked (all if None)
        Called by: 1) Changing the mass tag in the dropdown    2) Creating a new mass_tag     3) Loading in a config JSON
        """
        filename = default_dict['tag']['tk_handle'].get()
        if isinstance(channels, str):
            channels = channels.split(",")
        if filename == "None" or filename == "":
            self.update_mass_tag_viewer([], [], None, None, None)
            return
        if not filename.endswith(".json"):
            filename += ".json"
        mass_tags_dir = Path(__file__).parent / "MassTags"
        mass_tag_files = set(os.listdir(mass_tags_dir))
        if filename in mass_tag_files:
            mass_tag_json = (os.path.join(mass_tags_dir,filename))
            if mass_tag_json:
                with open(mass_tag_json, 'r') as f:
                    mass_tag_data = json.load(f)
                from src.mass_tags import tag_rules_error
                rules_error = tag_rules_error(mass_tag_data['rules'])
                if rules_error:
                    tk.messagebox.showerror("Mass Tag Error", f"Invalid mass tag rules in file '{filename}'.\n\n {rules_error}")
                    default_dict['tag']['tk_handle'].set("None")
                    self.update_mass_tag_viewer([], [], None, None, None)
                    return
                try:
                    float(mass_tag_data["base_mass"])
                except Exception as e:
                    tk.messagebox.showerror("Mass Tag Error", f"Invalid base mass in file '{filename}'.\n\n {mass_tag_data['base_mass']} could not be converted to float")
                    default_dict['tag']['tk_handle'].set("None")
                    self.update_mass_tag_viewer([], [], None, None, None)
                    return
                try:
                    for delta in mass_tag_data["delta"]:
                        float(delta)
                except Exception as e:
                    tk.messagebox.showerror("Mass Tag Error", f"Invalid mass shift in file '{filename}'.\n\n {delta} could not be converted to float")
                    default_dict['tag']['tk_handle'].set("None")
                    self.update_mass_tag_viewer([], [], None, None, None)
                    return
                if len(mass_tag_data["channel_names"]) != len(mass_tag_data["delta"]):
                    tk.messagebox.showerror("Mass Tag Error", f"Channel names and delta values length mismatch in file '{filename}'.\n\n {len(mass_tag_data['channel_names'])} != {len(mass_tag_data['delta'])}")
                    default_dict['tag']['tk_handle'].set("None")
                    self.update_mass_tag_viewer([], [], None, None, None)
                    return
                self.update_mass_tag_viewer(mass_tag_data["channel_names"], mass_tag_data["delta"], mass_tag_data["base_mass"], mass_tag_data["rules"], channels)
            else:
                tk.messagebox.showerror("Mass Tag Error", f"Mass tag file '{filename}' is empty or not found.")
                default_dict['tag']['tk_handle'].set("None")
                self.update_mass_tag_viewer([], [], None, None, None)
        else:
            tk.messagebox.showerror("Mass Tag Error", f"Mass tag file '{filename}' not found in MassTags directory.")
            default_dict['tag']['tk_handle'].set("None")
            self.update_mass_tag_viewer([], [], None, None, None)


    def update_mass_tag_viewer(self, channels, deltas, base_mass, rules, checked_channels):
        """
        Update the mass tag view with basic information about the tag
        This happens when update_masstag is called
        """
        for label in self.channel_labels:
            label.destroy()
        for label in self.mass_labels:
            label.destroy()
        for cbutton in self.tag_checkboxes:
            cbutton.destroy()
        self.tag_checkbox_list.clear()
        self.channel_labels.clear()
        self.mass_labels.clear()
        if hasattr(self, "tagInfo_canvas"):
            self.tagInfo_canvas.destroy()
        if hasattr(self, 'inner_frame'):
            self.inner_frame.destroy()
        if hasattr(self, 'massTag_scrollbar'):
            self.massTag_scrollbar.destroy()
        if hasattr(self, 'rules_Label'):
            self.rules_Label.destroy()
        if hasattr(self, 'base_mass_Label'):
            self.base_mass_Label.destroy()

        self.update_idletasks()
        self.tagInfo_canvas = tk.Canvas(self.tagInfo_frame, width=self.ms_frame.winfo_width()*self.tagInfo_canvas_width_coE, height=self.ms_frame.winfo_height()*self.tagInfo_canvas_height_coE)
        self.tagInfo_canvas.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")

        self.inner_frame = tk.Frame(self.tagInfo_canvas)
        self.tagInfo_canvas.create_window((0, 0), window=self.inner_frame, anchor="nw")

        def on_frame_configure(event):
            self.tagInfo_canvas.configure(scrollregion=self.tagInfo_canvas.bbox("all"))

        self.inner_frame.bind("<Configure>", on_frame_configure)
        self.inner_frame.grid_columnconfigure(0, weight=1)
        self.inner_frame.grid_columnconfigure(1, weight=1)

        self.channel_Label = tk.Label(self.inner_frame, text="   Channel   ", borderwidth=1, relief="solid", font=self.massTag_font)
        self.channel_Label.grid(row=1, column=0, sticky='nsew')
        self.mass_Label = tk.Label(self.inner_frame, text="  Mass Shift  ", borderwidth=1, relief="solid", font=self.massTag_font)
        self.mass_Label.grid(row=1, column=1, sticky='nsew')

        if rules:
            self.rules_Label = tk.Label(self.inner_frame, text="Rules: " + rules)
            self.rules_Label.grid(row=0, column=0, sticky='nsew')
            Hovertip(self.rules_Label, "n: N-terminus, capital letters: amino acids")
        if base_mass:
            self.base_mass_Label = tk.Label(self.inner_frame, text='  Base Mass: ' + format(round(base_mass, 8), ".8f") if base_mass else '')
            self.base_mass_Label.grid(row=0, column=1, sticky='nsew')
            Hovertip(self.base_mass_Label, base_mass)

        if default_dict['tag']['tk_handle'].get() == "None":
            self.rules_Label = tk.Label(self.inner_frame, text="Rules: " + "N/A")
            self.rules_Label.grid(row=0, column=0, sticky='nsew')
            self.base_mass_Label = tk.Label(self.inner_frame, text='  Base Mass: ' + "N/A")
            self.base_mass_Label.grid(row=0, column=1, sticky='nsew')
            channel_L = tk.Label(self.inner_frame, text=f"\u0394 N/A", borderwidth=1, relief="solid", font=self.massTag_font)
            channel_L.grid(row=2, column=0, sticky='nsew')
            mass_L = tk.Label(self.inner_frame, text="N/A", borderwidth=1, relief="solid", font=self.massTag_font)
            mass_L.grid(row=2, column=1, sticky='nsew')
            self.channel_labels.append(channel_L)
            self.mass_labels.append(mass_L)
        
        
        
        if len(channels) > 5:
            self.massTag_scrollbar = tk.Scrollbar(self.tagInfo_frame, orient="vertical", command=self.tagInfo_canvas.yview)
            self.massTag_scrollbar.grid(row=0, column=2, sticky="ns")
            self.tagInfo_canvas.configure(yscrollcommand=self.massTag_scrollbar.set)


        for i, (channel, delta) in enumerate(zip(channels, deltas), start=2):
            channel_L = tk.Label(self.inner_frame, text=f"\u0394{channel}", borderwidth=1, relief="solid", font=self.massTag_font)
            channel_L.grid(row=i, column=0, sticky='nsew')
            mass_L = tk.Label(self.inner_frame, text=format(round(float(delta), 8), ".8f"), borderwidth=1, relief="solid", font=self.massTag_font)
            mass_L.grid(row=i, column=1, sticky='nsew')
            checkbutton_var = tk.BooleanVar(value=True)
            channel_checkbox = ttk.Checkbutton(self.inner_frame, variable=checkbutton_var, padding=(5, 0,), takefocus=0)
            channel_checkbox.grid(row=i, column=2, sticky='nsew')
            if checked_channels is not None and str(channel) not in checked_channels:
                checkbutton_var.set(False)
            self.channel_labels.append(channel_L)
            self.mass_labels.append(mass_L)
            self.tag_checkboxes.append(channel_checkbox)
            self.tag_checkbox_list.append(checkbutton_var)
            Hovertip(mass_L, delta)
        self.tag_channels = [str(channel) for channel in channels]
            
    
    ####         Additional Funcs      #######


    def read_additional_funcs(self):
        """
        Parse the additional command args with the shlex parser and return filtered_args if successful, else False
        Called by: make_config_dict  (when the JSON file is being created for any reason)
        """
        try:
            user_input = self.additional_text.get("1.0", tk.END).strip()
            args_list = shlex.split(user_input)
            flag_to_key = {flag: key for key, data in default_dict.items() for flag in data['flags']}
            for arg in args_list:   ##catches error of unknown flags
                if arg.startswith('-') and arg not in flag_to_key:
                    tk.messagebox.showerror("Additional Commands Error", f"Unknown flag: {arg}")
                    return False
            for i, arg in enumerate(args_list): #missing or incorrect value errors
                if arg in [flag for _, data in default_dict.items() if data['takes_value'] for flag in data['flags']]: #catches error of missing value
                    if i + 1 >= len(args_list) or args_list[i+1].startswith('-'):
                        tk.messagebox.showerror("Additional Commands Error",f"Argument {arg} requires a value.")
                        return False
                    
                    val = args_list[i+1] #incorrect value errors
                    if default_dict[flag_to_key[arg]]['type'] == 'int':
                        try:
                            int(val)
                        except ValueError:
                            tk.messagebox.showerror("Error", f"Argument {arg} expects an integer, got '{val}'.")
                            return False
                    elif default_dict[flag_to_key[arg]]['type'] == 'float':
                        try:
                            float(val)
                        except ValueError:
                            tk.messagebox.showerror("Error", f"Argument {arg} expects a number, got '{val}'.")
                            return False
                        
            args, unknown = parser.parse_known_args(args_list)
            if unknown:  #catches errors like random strings in additional commands
                tk.messagebox.showerror(
                    "Additional Commands Error", f"Failed to parse additional commands. Ensure they are formatted correctly.\n\nError: {' '.join(unknown)}"
                )
                return False
            args_dict = vars(args) #make into dictionary
            for key in args_dict.keys(): #tell user if they have specified something that is already set in the GUI
                if default_dict[key]['in_GUI']:
                    if any(flag in args_list for flag in default_dict[key]['flags']):
                        tk.messagebox.showwarning("Additional Commands Warning", f"Argument {key}/{'/'.join(default_dict[key]['flags'])} is already set in the GUI and will be ignored.")
            for key in args_dict.keys():  ##No explicit setting of timeplex, diaPASEF
                if key in ["timeplex", "diaPASEF"]:
                    if any(flag in args_list for flag in default_dict[key]['flags']):
                        tk.messagebox.showwarning("Additional Commands Warning", f"Argument {key}/{'/'.join(default_dict[key]['flags'])} is not explicitly settable in GUI and will be ignored.")
            filtered_args = {k: v for k, v in args_dict.items() if default_dict[k]['in_GUI'] is False and default_dict[k]['default'] != v}
            return filtered_args
        except Exception as e:
            tk.messagebox.showerror("Unknown Additional Commands Error", f"Unknown Additional Commands Error.\n\nError: {e}")
            return False

    def open_additional_command_pdf(self):  ##TODO Update commands.pdf to go to command list
        self.open_folder_file("Help", "commands.pdf")

    ####         Output Funcs      #######

    def save_configuration(self):
        """
        Save current GUI configuration to a JSON
        Called by: Save Presets Button
        """
        config_args_dict = self.make_config_dict(None, run=False)
        if config_args_dict is None:
            return
        logging.getLogger("GUI").info("Saving Configuration")
        initial_dir = os.path.join(os.path.dirname(__file__), "Presets")
        filename = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON files", "*.json")], title="Save Configuration As", initialdir = initial_dir)
        if filename:
            try:
                with open(filename, 'w') as json_file:
                    json.dump(config_args_dict, json_file, indent=4)
                tk.messagebox.showinfo("Configuration Saved", f"Configuration saved successfully to {filename}")
                logging.getLogger("GUI").info(f"Configuration saved successfully to {filename}")
            except Exception as e:
                tk.messagebox.showerror("JSON Error", f"Failed to write JSON file: {e}")
                logging.getLogger("GUI").warning(f"Failed to write JSON file: {e}")
        else:
            logging.getLogger("GUI").warning(f"No path given to save JSON file")

    def select_output_folder(self):
        """
        Select an output folder for searches
        Button: Browse button for Output Folder
        """
        folder_selected = filedialog.askdirectory(initialdir=self.last_opened_dir)
        if folder_selected:
            self.output_folder_var.set(folder_selected)
            show_end(self.output_folder_entry)
            self.last_opened_folder = folder_selected

    def disable_buttons(self):
        """While JMod runs, disable run and queue related buttons"""
        self.run_button.config(state="disabled")
        if hasattr(self, "queue_listbox"):
            self.queue_listbox.config(state="disabled")
        if hasattr(self, "remove_button"):
            self.remove_button.config(state="disabled")
        if hasattr(self, "clear_button"):
            self.clear_button.config(state="disabled")
        if hasattr(self, "queue_add_button"):
            self.queue_add_button.config(state="disabled")


    def enable_buttons(self):
        """When JMod finishes running (properly or by failure), re-enable run and queue related buttons"""
        self.run_button.config(state="normal")
        if hasattr(self, "queue_listbox"):
            self.queue_listbox.config(state="normal")
        if hasattr(self, "remove_button"):
            self.remove_button.config(state="normal")
        if hasattr(self, "clear_button"):
            self.clear_button.config(state="normal")
        if hasattr(self, "queue_add_button"):
            self.queue_add_button.config(state="normal")


    def check_process(self, p, experiment_idx):
        """
        While an experiment is running as a process, check every 1 second whether it is still running.
        Errors reach the log panel through the log queue.
        When it has ended, start the next experiment; after the last, make run button clickable
        """
        if p.is_alive():
            self.after(1_000, lambda: self.check_process(p, experiment_idx))
            return
        # main reports its own errors, so a non-zero exit code means the process
        # itself died (e.g. killed for running out of memory)
        if p.exitcode != 0 and not self._stop_requested:
            self.drain_log_queue()  # the experiment's last lines come before this one
            logging.getLogger("GUI").error(
                f"Experiment {experiment_idx} of {self._n_experiments} stopped unexpectedly "
                f"(exit code {p.exitcode})")
        if self._pending_experiments:
            self.start_next_experiment()
        else:
            self.enable_buttons()


    def begin_running(self):
        """
        Begin the JMod run procedure

        get temp_filenames (JSONs) to run: Either create them with the function or get them from the queue

        Reset logger start time
        Run each experiment in its own process, one after another (start_next_experiment)

        Button: Run JMod

        """
        if not hasattr(self, "queue_data") or self.queue_data == []: #JMod ran without Queue
            tmp_filenames = self.get_tmp_filenames()
        else: ## JMod ran from Queue
            tmp_filenames= [filename for _, filename in self.queue_data]

        if tmp_filenames == []:
            return

        for handler in logger.handlers:
            if isinstance(handler.formatter, ElapsedFormatter):
                handler.formatter.reset_start_time()
        self.tk_formatter.reset_start_time()

                
        self.disable_buttons()
        self._pending_experiments = list(enumerate(tmp_filenames, start=1))
        self._n_experiments = len(tmp_filenames)
        self._stop_requested = False
        self.start_next_experiment()

    def start_next_experiment(self):
        """
        Run the next pending experiment in a new process of its own, so nothing one
        experiment sets (config.args, additional_config's module globals) reaches the next
        """
        experiment_idx, tmp_filename = self._pending_experiments.pop(0)
        self.proc = multiprocessing.Process(
            target=run_main_process,
            args=(tmp_filename, self.log_queue, experiment_idx, self._n_experiments))
        self.proc.start()
        self.check_process(self.proc, experiment_idx)

    def get_tmp_filenames(self):
        """
        1) Error checking: mzml_and_lib_error_check
        2) Get list of JSON to be ran with prepare_to_run

        called by: Run Button, also add to queue
        """
        if not self.mzml_and_lib_error_check():
            return []

        tmp_filenames = self.prepare_to_run()
        return tmp_filenames

    def on_close(self):
        """When TK window is closed, kill the process"""
        self.end_main(show_message=False)
        self.cleanup_tempfiles()
        self.destroy()

    def end_main(self, show_message=True):
        """
        Terminate the process, and drop the experiments still waiting to run
        Called by: Stop button or closing TK window
        """
        self._pending_experiments = []
        self._stop_requested = True
        if show_message is True:
            logging.getLogger("GUI").info("")
            logging.getLogger("GUI").info("Process Manually Terminated.\n", extra={"highlight": True})
        if hasattr(self, 'proc') and self.proc.is_alive():
            self.proc.terminate()
            self.proc.join()



    def prepare_to_run(self):
        """
        Use make_config_dict to generate one config JSON for the whole experiment -- every
        selected data file with the current settings -- and return it in a list ([] on error)
        """
        mzml_files = self.file_dropdown.files
        config_args_dict = self.make_config_dict(mzml_paths=mzml_files, run=True)
        if config_args_dict is None:
            return []
        try:
            with tempfile.NamedTemporaryFile(mode='w', suffix="_JMod_json.json", delete=False) as tmp_file:
                json.dump(config_args_dict, tmp_file)
                tmp_filename = tmp_file.name

        except Exception as e:
            tk.messagebox.showerror("JSON Error", f"Failed to write JSON file: {e}")
            return []

        self.tmp_files_created.append(tmp_filename)
        return [tmp_filename]

    def mzml_and_lib_error_check(self):
        """Ensure mzml, speclib, and output folder exist and are the right file types"""
        mzml_files = self.file_dropdown.files
        tsv_path = self.tsv_entry.get().strip()

        if not mzml_files:
            messagebox.showerror("Missing mzML or .d Files", "Please select mzML or .raw files before running or adding to queue.")
            return False
        if not tsv_path:
            messagebox.showerror("Missing Library File", "Please select Spectral Library file before running or adding to queue.")
            return False
        for mzml_path in mzml_files:
            if os.path.exists(mzml_path) is False:
                tk.messagebox.showerror("Data File Not Found", f"Data File not found: {mzml_path}")
                return False
            mass_spec_filetypes = [".mzml", ".d", ".raw"]
            # .d is a directory, so match it the way FileReader._detect_format does
            # rather than via splitext, which returns "" for a trailing separator.
            if mzml_path.replace("\\", "/").rstrip("/").endswith(".d"):
                mass_spec_filetype = ".d"
            else:
                mass_spec_filetype = os.path.splitext(mzml_path)[1].lower()
            if mass_spec_filetype not in mass_spec_filetypes:
                tk.messagebox.showerror("Data File Type Error", f"Data File type ({mass_spec_filetype}) not in supported: {mass_spec_filetypes}")
                return False
        if os.path.exists(tsv_path) is False:
            tk.messagebox.showerror("Speclib Not Found", f"Speclib not found: {tsv_path}")
            return False
        speclib_filetypes = [".tsv", ".parquet"]
        if os.path.splitext(tsv_path)[1].lower() not in speclib_filetypes:
            tk.messagebox.showerror("Speclib Type Error", f"Speclib filetype type ({os.path.splitext(tsv_path)[1].lower()}) not in supported filetypes: {speclib_filetypes}")
            return False
        if self.output_folder_var.get().strip() == "":
            tk.messagebox.showerror("Output Folder Error", "Output Folder Error: Please Specify an Output Folder")
            return False
        # The run makes the folder if it is new (see run_jmod.experiment_folder): the
        # folder it goes in must exist, which catches a mistyped path
        chosen = os.path.abspath(self.output_folder_var.get().strip())
        if not (os.path.isdir(chosen) or os.path.isdir(os.path.dirname(chosen))):
            tk.messagebox.showerror("Output Folder Error", "Output Folder Error: Please make sure output folder exists")
            return False
        return True
    

        
    def make_config_dict(self, mzml_paths=None, run=True):
        """
        From the GUI, make the config_dict that will be used to create the config JSON

        For every key in default_dict:
            do some things for special cases
            If its not in the GUI, if its in the command line args get the value, else get the value from default dict
            If it is in the GUI, retrieve the value

        Ensure all values are within parameters set by default_dict (i.e. positive only, in ['a', 'b', 'c'], etc)
        Set channels if only some of the tag's channels are checked

        return config_args_dict
        """
        handles_map = {k: v['tk_handle'] for k, v in default_dict.items()}
        filtered_args = self.read_additional_funcs()  ##get additional args from text box
        if filtered_args is False:
            return None
        config_args_dict = {}
        for key, data in default_dict.items():
            if key == 'mzml':  #hardcoded mzml: every data file in the experiment
                if run is True:
                    config_args_dict[key] = [str(mzml_path) for mzml_path in mzml_paths]
                else:
                    config_args_dict[key] = None
            elif key == 'diaPASEF':  ##Hardcoded diaPASEF because it relies on the data files
                if mzml_paths:
                    config_args_dict[key] = any(os.path.splitext(mzml_path)[1].lower() == ".d"
                                                for mzml_path in mzml_paths)
                else:
                    config_args_dict[key] = False
            elif key in ('rawfilereader_path', 'bruker_sdk_path'):
                settings = load_settings()
                config_args_dict[key] = settings[key]
            elif callable(data['special_upload']):  ##if special upload function is defined
                try:
                    config_args_dict[key] = data['special_upload'](data['tk_handle'], handles_map)
                except Exception as e:
                    tk.messagebox.showerror("Read Error", f"Failed to read data: {key}:\n\nError: {e}")
                    return None
            elif data['in_GUI'] is False: #Non GUI element from command line
                if key in filtered_args.keys():
                    try:
                        config_args_dict[key] = filtered_args[key]
                    except Exception as e:
                        tk.messagebox.showerror("Read Error", f"Failed to read data from additional commands: {key}:\n\nError: {e}")
                        return None
                else:
                    try:
                        config_args_dict[key] = data['default']
                    except Exception as e:
                        tk.messagebox.showerror("Read Error", f"Failed to read data from additional commands: {key}:\n\nError: {e}")
                        return None
            else:  ## In GUI special upload not required
                if data['widget'] == 'checkbutton':
                    try:
                        config_args_dict[key] = data['tk_handle'].get()
                    except Exception as e:
                        tk.messagebox.showerror("Checkbutton Error", f"Failed to get value from {key} checkbutton:\n\n'{data['tk_handle'].get()}\n\nError: {e}")
                        return None
                elif data['widget'] == 'dropdown':
                    if data['type'] == 'int':
                        try:
                            config_args_dict[key] = int(data['tk_handle'].get())
                        except Exception as e:
                            tk.messagebox.showerror("Dropdown Error", f"Failed to convert {key} dropdown value to integer:\n\n'{data['tk_handle'].get()}\n\nError: {e}")
                            return None
                    elif data['type'] == 'float':
                        try:
                            config_args_dict[key] = float(data['tk_handle'].get())
                        except Exception as e:
                            tk.messagebox.showerror("Dropdown Error", f"Failed to convert {key} dropdown value to float:\n\n'{data['tk_handle'].get()}\n\nError: {e}")
                            return None
                    elif data['type'] == 'str':
                        try:
                            config_args_dict[key] = str(data['tk_handle'].get())
                        except Exception as e:
                            tk.messagebox.showerror("Dropdown Error", f"Failed to convert {key} dropdown value to string:\n\n'{data['tk_handle'].get()}\n\nError: {e}")
                            return None
                elif data['widget'] == 'entry':
                    if data['type'] == 'int':
                        try:
                            config_args_dict[key] = int(data['tk_handle'].get())
                        except Exception as e:
                            tk.messagebox.showerror("Entry Error", f"Failed to convert {key} entry value to integer:\n\n'{data['tk_handle'].get()}\n\nError: {e}")
                            return None
                    elif data['type'] == 'float':
                        try:
                            config_args_dict[key] = float(data['tk_handle'].get())
                        except Exception as e:
                            tk.messagebox.showerror("Entry Error", f"Failed to convert {key} entry value to float:\n\n'{data['tk_handle'].get()}\n\nError: {e}")
                            return None
                    elif data['type'] == 'str':
                        try:
                            config_args_dict[key] = str(data['tk_handle'].get())
                        except Exception as e:
                            tk.messagebox.showerror("Entry Error", f"Failed to convert {key} entry value to string:\n\n'{data['tk_handle'].get()}\n\nError: {e}")
                            return None

            if data['values'] == 'any':  ##while we know data are the right type, now make sure they are valid given specific parameters for each command
                continue
            elif type(data['values']) == list:
                if config_args_dict[key] not in data['values']:
                    tk.messagebox.showerror("Invalid Value", f"Value for {key} is not in the allowed list:\n\n{data['values']}\n\nValue: '{config_args_dict[key]}'")
                    return None
            elif data['values'].startswith('+<'):
                if config_args_dict[key] > float(data['values'].lstrip('+<')):
                    tk.messagebox.showerror("Invalid Value", f"Value for {key} must be less than or equal to {data['values'].lstrip('+<')}\n\nValue: {config_args_dict[key]}")
                    return None
            elif data['values'] == '+':
                if config_args_dict[key] < 0:
                    tk.messagebox.showerror("Invalid Value", f"Value for {key} must be positive: \n\nValue: {config_args_dict[key]}")
                    return None
        if config_args_dict['tag'] != "None" and not all(x.get() for x in self.tag_checkbox_list):  ##only some tag channels checked
            config_args_dict['channels'] = ",".join(c for c, x in zip(self.tag_channels, self.tag_checkbox_list) if x.get())
            if not config_args_dict['channels']:
                tk.messagebox.showerror("No Channels", "Check at least one of the tag's channels.")
                return None

        # Match between runs needs runs to match between.  (From the command line
        # one file only warns and skips MBR; here the user can still fix it.)
        if run and config_args_dict['mbr'] and len(mzml_paths) < 2:
            tk.messagebox.showerror(
                "Match Between Runs",
                f"Match between runs needs two or more data files, but {len(mzml_paths)} "
                f"{'is' if len(mzml_paths) == 1 else 'are'} selected.\n\n"
                "Add more files, or turn MBR off.")
            return None
        return config_args_dict
    


    ######    QUEUE FUNCS    #######

    def define_queue_frame(self):
        """
        Make the queue frame and move the log frame down
        """
        self.queue_frame = ttk.LabelFrame(self, text="Queue")
        self.queue_frame.grid(row=0, column=11, columnspan=10, rowspan=2, padx=10, pady=3, sticky="ew")
        
        # Configure grid weights for proper expansion
        self.queue_frame.rowconfigure(0, weight=1)
        self.queue_frame.columnconfigure(0, weight=1)
        
        # Create frame to hold listbox and scrollbar
        list_frame = ttk.Frame(self.queue_frame)
        list_frame.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
        list_frame.rowconfigure(0, weight=1)
        list_frame.columnconfigure(0, weight=1)
        
        # Create listbox
        self.queue_listbox = tk.Listbox(list_frame, height=7)
        self.queue_listbox.grid(row=0, column=0, sticky="nsew")
        
        # Create scrollbar
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=self.queue_listbox.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.queue_listbox.config(yscrollcommand=scrollbar.set)

        # Button frame for actions
        button_frame = ttk.Frame(self.queue_frame)
        button_frame.grid(row=1, column=0, padx=5, pady=5, sticky="ew")
        
        self.remove_button = ttk.Button(button_frame, text="Remove Selected", command=self.remove_from_queue)
        self.remove_button.grid(row=0, column=0, padx=2)
        self.clear_button = ttk.Button(button_frame, text="Clear All", command=self.clear_queue)
        self.clear_button.grid(row=0, column=1, padx=2)
        
        # Store queue data: list of tuples (display_name, tmp_filename)
        self.queue_data = []
        
        # Move Logging frame down when queue is added
        self.logging_frame.grid(row=2, column=11, columnspan=10, rowspan=4, padx=10, pady=3, sticky="ew")
        self.text_widget.config(height=39)
        

    def add_items_to_queue(self, tmp_filenames, run_queue_number):
        """
        For each experiment JSON from current GUI params, add to the queue index of the added queue (run_queue_number)
        """
        for idx, tmp_filename in enumerate(tmp_filenames):
            with open(tmp_filename, 'r') as f:
                cfg = json.load(f)
            mzml_paths = cfg["mzml"]
            first_file = os.path.basename(mzml_paths[0])
            files_label = first_file if len(mzml_paths) == 1 else f"{first_file} + {len(mzml_paths) - 1} more"
            # named by where it goes: the output folder's last two parts, e.g. results/my_exp
            output = "/".join((cfg.get("output_folder") or "").replace("\\", "/").rstrip("/").split("/")[-2:])
            display_name = f"Queue {run_queue_number} - {files_label}   -> {output}"
            self.queue_data.append((display_name, tmp_filename))
            self.queue_listbox.insert(tk.END, display_name)
        self.queue_listbox.see(tk.END)

        # Setup hover tooltips if not already done
        if not hasattr(self, '_listbox_tooltip_setup'):
            self._setup_listbox_tooltips()
            self._listbox_tooltip_setup = True

    def _setup_listbox_tooltips(self):
        """Setup hover tooltips for listbox items"""
        self.current_tooltip = None
        
        def show_tooltip(event):
            # Get the index of the item under the mouse
            index = self.queue_listbox.nearest(event.y)
            
            # Check if we're actually over an item
            bbox = self.queue_listbox.bbox(index)
            if bbox is None or not (bbox[1] <= event.y <= bbox[1] + bbox[3]):
                hide_tooltip()
                return
            
            # Get the full path from queue_data
            if 0 <= index < len(self.queue_data):
                display_name, tmp_filename = self.queue_data[index]
                
                # Read the experiment's data files from the config
                with open(tmp_filename, 'r') as f:
                    cfg = json.load(f)
                full_path = "\n".join(cfg["mzml"])
                
                # Create or update tooltip
                if self.current_tooltip is None or self.current_tooltip.winfo_exists() == 0:
                    self.current_tooltip = tk.Toplevel(self.queue_listbox)
                    self.current_tooltip.wm_overrideredirect(True)
                    self.current_tooltip.wm_geometry(f"+{event.x_root + 10}+{event.y_root + 10}")
                    
                    label = tk.Label(self.current_tooltip, text=full_path, 
                                background="#ffffe0", relief="solid", 
                                borderwidth=1, padx=5, pady=2)
                    label.pack()
        
        def hide_tooltip(event=None):
            if self.current_tooltip is not None:
                self.current_tooltip.destroy()
                self.current_tooltip = None
        
        self.queue_listbox.bind("<Motion>", show_tooltip)
        self.queue_listbox.bind("<Leave>", hide_tooltip)

    def remove_from_queue(self):
        """Remove selected item from queue"""
        selected_indices = self.queue_listbox.curselection()
        if not selected_indices:
            return
        
        # Remove from back to front to maintain correct indices
        for index in reversed(selected_indices):
            self.queue_listbox.delete(index)
            del self.queue_data[index]

    def clear_queue(self):
        """Remove all items from queue and reset the run_queue_number"""
        self.queue_listbox.delete(0, tk.END)
        self.queue_data.clear()
        self.run_queue_number = 1

    def add_to_queue(self):
        """
        Add items to queue

        1) Make JSONs for current GUI params
        2) If queue frame does not exist, define it
        3) Add the JSONS to the queue and iterate run_queue_number
        """
        tmp_filenames = self.get_tmp_filenames()
        if tmp_filenames == []:
            return

        if not hasattr(self, "queue_frame") or not self.queue_frame.winfo_exists():
            self.define_queue_frame()

        self.add_items_to_queue(tmp_filenames, self.run_queue_number)

        self.run_queue_number += 1














def run_main_process(tmp_filename, log_queue, experiment_idx, n_experiments):
    """
    Run one experiment (its config JSON, *tmp_filename*) in a separate process.
    The GUI starts a new process for each experiment, so every one begins from freshly
    imported modules. This is a standalone function so it can be safely used with multiprocessing.
    """
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    # from src.run_jmod import main
    from src.utils.logger import logger

    logger = logging.getLogger("appLogger")
    # logger.handlers.clear()


    qh = QueueHandler(log_queue)
    logger.addHandler(qh)
    logger.setLevel(logging.DEBUG)

    if experiment_idx > 1:
        logger.info("")
    logger.info(f"Running JMod: Experiment {experiment_idx} of {n_experiments}\n",
                extra={"highlight": True})
    # main logs its own errors to this panel and returns "failed"; this only
    # catches what escapes it, such as a failure importing the pipeline
    try:
        import src.config as config
        from src.run_jmod import main
        config.ran_from_GUI = True  # switches on the progress lines meant for the GUI panel
        main(tmp_filename)
    except Exception:
        logger.error("JMod stopped: unexpected error", exc_info=True)

    if experiment_idx == n_experiments:
        logger.info ("")
        logger.info("JMod Finished") #if no exceptions



##### Beneath this is special GUI functions and widgets not native to TKinter

# After creating a popup, call center_on_parent to make it center on its parent window (and be on its monitor)
def center_on_parent(win, parent=None):
    win.update_idletasks()
    if parent is None:
        parent = win.master
    if parent is None:
        parent = win  # fallback to itself

    # get parent geometry
    parent_x = parent.winfo_rootx()
    parent_y = parent.winfo_rooty()
    parent_w = parent.winfo_width()
    parent_h = parent.winfo_height()

    # get window size
    win_w = win.winfo_reqwidth()
    win_h = win.winfo_reqheight()

    # compute center
    x = parent_x + (parent_w // 2 - win_w // 2)
    y = parent_y + (parent_h // 2 - win_h // 2)

    win.geometry(f"+{x}+{y}")

###### Custom Widgets

## file list dropdown for entering multiple and removing files (mzml)
class FileListDropdown(tk.Frame):
    def __init__(self, master, max_visible=5):
        super().__init__(master)
        self.files = []
        self.expanded = False
        self.max_visible = max_visible

        self.toggle_btn = ttk.Button(self, text="No files selected ▼", command=self.toggle_dropdown)
        self.toggle_btn.pack(fill="x")

        # Frame for scrollable area
        self.container_frame = ttk.Frame(self)
        self.canvas = tk.Canvas(self.container_frame, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(self.container_frame, orient="vertical", command=self.canvas.yview)
        self.scroll_frame = ttk.Frame(self.canvas)

        self.scroll_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )

        self.canvas.create_window((0, 0), window=self.scroll_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

    def toggle_dropdown(self):
        if self.expanded:
            self.container_frame.pack_forget()
            self.expanded = False
        else:
            self.container_frame.pack(fill="x", pady=2)

            # Calculate height: min(number of files, max_visible) * 25 pixels per row
            visible_count = min(len(self.files), self.max_visible)
            height = max(visible_count * 30, 50)
            self.canvas.config(height=height)

            self.canvas.pack(side="left", fill="x", expand=True)
            self.scrollbar.pack(side="right", fill="y")

            self.refresh_list()
            self.expanded = True
        self.update_button_label()


    def update_button_label(self):
        count = len(self.files)
        arrow = "▲" if self.expanded else "▼"
        self.toggle_btn.config(text=f"{count} file{'s' if count != 1 else ''} selected {arrow}")

    def refresh_list(self):
        for widget in self.scroll_frame.winfo_children():
            widget.destroy()

        for i, f in enumerate(self.files):
            row = ttk.Frame(self.scroll_frame)
            row.pack(fill="x", pady=1)

            # Truncate filename if too long
            max_chars = 50
            display_name = self.truncate_middle(f, max_chars)

            label = ttk.Label(row, text=display_name, anchor="w")
            label.pack(side="left", fill="x", expand=True)

            Hovertip(label, f)

            remove_btn = ttk.Button(row, text="X", width=2, style="Red.TButton", command=lambda idx=i: self.remove_file(idx))
            remove_btn.pack(side="right", padx=10)

    def add_files(self, filepaths):
        self.files.extend(filepaths)
        self.update_button_label()
        if self.expanded:
            self.refresh_list()

    def remove_file(self, idx):
        del self.files[idx]
        self.update_button_label()
        if self.expanded:
            self.refresh_list()
            
    def clear_all(self):
        self.files = []
        self.update_button_label()
        if self.expanded:
            self.refresh_list()


    # def truncate_middle(self, text, max_len):
    #     if len(text) <= max_len:
    #         return text
    #     half = (max_len - 3) // 2
    #     return text[:half] + "..." + text[-half:]

    def truncate_middle(self, text, max_len):
        text = os.path.basename(text)
        if len(text) <= max_len:
            return text
        
        else:
            return "..." + text[-(max_len-3):]


#The custom widget used for page 2 of create new tag dropdown
class ListboxNotebook(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent)

        # Left: List of "tabs"
        self.listbox = tk.Listbox(self, height=20, exportselection=False)
        self.listbox.pack(side="left", fill="y")

        # Right: Content area
        self.content_frame = tk.Frame(self, bg="white")
        self.content_frame.pack(side="right", fill="both", expand=True)

        # Storage for frames
        self.frames = {}

        # When listbox selection changes
        self.listbox.bind("<<ListboxSelect>>", self.show_frame)

    def add(self, name, frame):
        """Add a new 'tab' (frame)"""
        index = self.listbox.size()
        self.listbox.insert(index, name)
        self.frames[name] = frame
        frame.place(in_=self.content_frame, x=0, y=0, relwidth=1, relheight=1)
        frame.lower()  # keep hidden initially

        if index == 0:  # first one gets shown
            self.listbox.selection_set(0)
            self.show_frame()

    def show_frame(self, event=None):
        """Show the selected frame"""
        selection = self.listbox.curselection()
        if selection:
            name = self.listbox.get(selection[0])
            frame = self.frames[name]
            frame.lift()
        
