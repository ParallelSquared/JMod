# JMod

**JMod is an open and flexible software for increasing the throughput of sensitive proteomics by supporting multiplexing in the mass and time domains.**

###
## Reference

**JMod: Joint modeling of mass spectra for empowering multiplexed DIA proteomics**

Kevin McDonnell, Daniel J. Geiszler, Nathan Wamsley, Jason Derks, Sarah Sipe, Zachary A. Cohen, Lina Kozhaya Warinner, Maddy Yeh, Eunice Koo,  Andrew Leduc, Theodore J. Zwang, Harrison Specht,  Nikolai Slavov
*bioRxiv* 2025.05.22.655512; doi: [10.1101/2025.05.22.655512](https://doi.org/10.1101/2025.05.22.655512)

###
## Table of Contents
- [Setting up JMod](#setting-up-jmod)
  - [Windows Setup](#windows-setup)
  - [Linux/MacOS Setup](#linuxmacos-setup)
  - [Thermo Raw File Support](#thermo-raw-file-support)
  - [Unimod](#unimod)
- [Running a Search](#running-a-search)
  - [File Conversion](#file-conversion)
  - [Library Structure](#library-structure)
  - [Graphical User Interface (GUI)](#running-jmod-with-the-graphical-user-interface-gui)
  - [Command Line Interface (CLI)](#running-jmod-with-the-command-line-interface-cli)
- [Output Files](#output-files)

###
## Setting up JMod

### Windows Setup

<!-- TODO: Windows-specific section on launching the GUI directly from the .bat; the file is launch_JMod.bat, not launch.bat (step 2) -->

<details>
<summary><strong> Setup Steps </strong>
</summary>

JMod has a `.bat` executable that is only compatible with Windows computers. Follow the instructions below to launch the JMod GUI via the `.bat`.

1. Download the JMod repository. The most recent release of JMod can be downloaded [here.](https://github.com/ParallelSquared/JMod/releases/tag/v2.0.0)

2. Navigate to the JMod directory. Inside that directory is a `launch.bat` file. Double-click on the file to open the JMod GUI.
    - If this is the first time the computer is setting up a UV environment, it might take a few minutes to download all dependencies and packages.
3. The JMod GUI should open in a new window.

If you would like to set up the UV environment with the command line, please follow the instructions below in [Linux/MacOS Setup](#linuxmacos-setup).

</details>


### Linux/MacOS Setup

<!-- TODO: a Linux/macOS launcher like launch_JMod.bat (install/update UV, uv sync, open the GUI). The executable bit gets lost on download, so document it as 'bash launch_JMod.sh' (needs only read permission), with chmod +x as the optional step for double-clicking -->

<details>
<summary><strong> Setup Steps </strong>
</summary>

1. Download the JMod repository. The most recent release of JMod can be downloaded [here.](https://github.com/ParallelSquared/JMod/releases/tag/v2.0.0)


2. It is recommended to use the UV package manager when running JMod. To set up a UV environment for JMod, run the following command:

    ```pip install uv``` 
 
    or [via wget/curl](https://docs.astral.sh/uv/getting-started/installation/#standalone-installer) if it is not already installed. JMod needs UV 0.13 or newer. To update an existing UV, run

    ```uv self update```

    or, if UV was installed with pip, ```pip install -U uv```.

<!-- TODO: add a separate step for navigating to the JMod directory (cd path/to/JMod), and run uv self update right before uv sync -->
3. Open a new terminal and navigate to the JMod directory. The directory contains a `pyproject.toml` that lists all required packages and dependencies. Run the following command to install the environment: 

    ```uv sync```

4. You can now launch the JMod GUI with ```uv run python run_jmod_from_GUI.py``` or run a search using the command line with ```uv run python run_jmod.py <args>```.

</details>

<!-- TODO: review this -->

<!-- TODO: a macOS section on reading .d data: it runs Bruker's Windows timsdata library under Wine, so users need wine on PATH and a Windows Python installed in their Wine prefix (WINEPREFIX, default ~/.wine) and on its PATH, so that 'wine python --version' works (see _MAC_WINE_REQUIREMENTS in src/utils/io/bruker_d.py) -->

### Thermo Raw File Support

<details>
<summary><strong> Setup Steps </strong>
</summary>

JMod supports direct processing of Thermo `.raw` files using Thermo's RawFileReader libraries. Thermo's RawFileReader requires .NET Core Framework 4.7.2, 4.4, 4.8.1, or 8.x and newer on Windows or Mono 6.12 or newer on Linux. It does not work with .NET Core 2.x or 3.x on Windows.

To enable `.raw` file support, please download the latest RawFileReader release, which can be found [here](https://pnnl-comp-mass-spec.github.io/Thermo-Raw-File-Reader/).

When using the JMod GUI, you will be prompted to point to the `netstandard2.0` directory. If running JMod with the command line, use `--rawfilereader_path path/netstandard2.0`. Both of these options will save this path to `data/settings.json` which will be used in future runs unless `--rawfilereader_path` is specified.

If running JMod on Linux/MacOS, `mono` will need to be downloaded. This can be done with the following command:

`brew install mono`

If homebrew is not installed, it can be installed with the following command:

`/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"`


Thermo RawFileReader is developed and distributed by Pacific Northwest National Laboratory (PNNL) and Thermo Fisher Scientific and is licensed and distributed separately from JMod.

</details>

### Unimod

JMod ships a copy of the [Unimod](https://www.unimod.org) modification database, `data/unimod.xml`. Unimod is copyright 2002-2006 Unimod and distributed under the Design Science License, in `data/unimod.xml.LICENSE`. To update the copy to the latest from unimod.org, run `uv run python scripts/update_unimod.py`.

###
## Running a Search

To run a JMod search, both a spectrum file (either `.raw` or `.mzML`) and a .tsv spectral library are required. If you would like to convert `.raw` files to `.mzML` to run with JMod, please follow the instructions below.

### File Conversion 

JMod currently supports `.mzML` and `.raw` files. Direct support for `.d` files will be added in future releases. To convert `.raw` files to `.mzML` files, please make sure the data is centroided. This can be done with MSConvert with the command `--filter peakPicking true 1-`

###
### Library Structure  

<details>
<summary><strong> Description of Library Columns </strong></summary>


| Column | Definition | Req/Opt |
|---|---|---|
| ModifiedPeptide | Peptide sequence including modifications | Req |
| StrippedPeptide | Peptide sequence not including modifications | Req |
| PrecursorCharge | Charge of the precursor | Req |
| RT | Retention time of the precursor | Req |
| PrecursorMz | m/z of the precursor | Req |
| FragmentMz | m/z of the fragment | Req |
| RelativeIntensity | Intensity of the fragment | Req |
| FragmentType | Fragment type (b, y) | Req |
| FragmentCharge | Fragment charge (1, 2, etc.) | Req |
| FragmentSeriesNumber | Fragment series number (12, 9, 5, etc.) | Req |
| FragmentLossType | Fragment loss type (noloss, NH3, H2O) | Opt |
| ProteinID | All proteins that contain the fragment's precursor | Opt |
| ProteinGroup | Inferred proteins | Req |
| ProteinName | Names of proteins in ProteinGroup | Opt |
| Genes | Gene names mapping to proteins in ProteinGroup | Opt |
| IonMobility | Ion mobility of the precursor | Opt |

</details>

 An example library with the required columns can also be found [here](/data/filtered_library.tsv).

###
### Running JMod with the Graphical User Interface (GUI)

![alt text](/Help/JMod_GUI.jpeg "JMod GUI Image")

The GUI can be launched with the `launch_JMod.bat` file on Windows computers. 

If not on a Windows computer, the GUI can be launched with the following command:

```
uv run python path/to/run_jmod_from_GUI.py 
```

More detailed instructions on how to run JMod from the GUI can be found
[here.](/Help/JMod_Tutorial.pdf)


###
### Running JMod with the Command Line Interface (CLI) 

JMod can be run through the command line with various search parameters. An example command is shown below:


```
uv run python path/to/run_jmod.py -l path/to/library.tsv -i path/to/file_to_search.mzML
```

To search multiple files with one library, repeat `-i` or give a folder of data files with `--mzml_folder`:

```
uv run python path/to/run_jmod.py -l path/to/library.tsv -i path/to/file_1.mzML -i path/to/file_2.mzML
uv run python path/to/run_jmod.py -l path/to/library.tsv --mzml_folder path/to/data_folder
```

Some commonly used search parameters are listed below. A more extensive list of commands can be found [here](/Help/commands.pdf).

<details>
<summary><strong> Search Parameters </strong></summary>

```
-i, --mzml
  Input file in mzML format. Repeat to search multiple files
--mzml_folder
  Search every .mzML, .raw and .d file in this folder
-o, --output_folder
  Specify an output folder to send search results
  default = location of files being searched
--temp_dir
  Local folder for files written and read back during a run (the main search
  output, library memory maps). JMod works in a jmod_temp folder it makes
  inside it, clears leftovers there at startup, and deletes each run's files
  when the run ends. Keep it on local disk, not a network share
  default = the system temporary folder
--output_level
  How much each run writes. 1: its ID tables, QC report, ID summary, config and params. 2: also all_precursors_full.parquet (every scored precursor with every column) and search_candidates.parquet (every candidate the main search fitted). 3: also debug files and diagnostic figures, into debug/
  default = 1
-l, --speclib
  Spectrum library in DIANN output format (must be .tsv or .parquet)
-t, --threads
  Number of threads to be used for the search
  default = the number of cores
--ms1_ppm
  User provided MS1 ppm error tolerance.
-p --ppm
  MS2 matching tolerance in parts per million.
  default = 10
--iso
  Use MS2 isotopes in search.
  default = False
--num_iso
  Number of MS2 isotopes to consider if using them
  default = 2
-m --atleast_m
  Required number of fragments matched from top N fragments (N=10)
  default = 3
--require_ms1
  Require observation of an MS1 peak for consideration in the search.
  default = False
--apex_jitter
  Allow center scan for MS1 quant to slide this many scans if intensity is monotonically increasing.
  default = 0
--protein_groups
  How IDs are rolled up to protein groups. Each group is scored by the probability that at least one of its peptides is right, 1 - the product of the peptides' PEPs.
  default = restricted (each Protein.Ids string, less the proteins parsimony leaves out: precursors of A, B and A;B make 3 groups)
  other options: parsimony (groups inferred by parsimony from the library's Protein.Ids), library (the library's protein groups as written, as DIA-NN's --no-prot-inf)
--fdr
  The FDR threshold for reporting IDs, selecting precursors for training/scoring by Channel FDR, and MS1 quantification
  default = 0.01 (1% FDR)

--free_apex
  Allow channels to be quantified in different scans. For example, useful for non-coeluting channels caused by deuterium.
  default = False
--additional_scans
  If free-apex; Each channel apex is selected within this number of scans from the plex group center. 
  default = 0
--plex_area_scan_radius
  Number of MS1 scans on either side of the apex summed for plex_Area.
  default = 1
--timeplex
  Use timePlex mode for search
  default = False
--num_timeplex
  Number of time offset injections for timePlex search
  default = 0
--tag
  Tag used in the experiment, if any. See mass_tags.py for details.
  default = None
--channels
  Comma-separated channels of --tag to search (e.g. --tag dimethyl --channels 0,4). 
  default = None (all channels)
--decoy_channel
  Decoy channel used as the null for the channel-level FDR. 
  default = auto (one channel past the last, if more than 1 channel, else none)
  other options: none (do not perform channel level FDR), int (the channel to be used as the decoy)
--SILAC
  Adds stable isotope label
  default = False
--use_emp_rt
  Force use of library retention time for alignment.
  default = False
--user_rt_tol
  Force use of provided retention time tolerance.
  default = False
--rt_tol
  User provided retention time tolerance.
--mbr
  Match between runs. Requires two or more files.
  default = False
--rawfilereader_path
  Path to the ThermoRawFileParser if using .raw files
--bruker_sdk_path
  Path to the Bruker tdf-sdk if using .d timsTOF files
  ```

</details>

<details>
<summary><strong> Library Modifications </strong></summary>

Modifications can be added to, or removed from, precursors in the library when it is loaded. The library file itself is not changed. When --tag is given, the library may have one modification JMod does not know, and it is read as the tag. Any other library modification must be in UniMod, built into JMod, or given its mass with --define_mod. To check a library before searching, run --inspect_library with the same --tag and modification options, or use the ‘i’ button next to the library loader in the GUI.

```
--add_fixed_mod NAME,SITES  or  NAME,MASS,SITES
  Add a modification at every one of SITES: n for the peptide N-terminus, plus any residues, e.g. nK.
  MASS is required if the mod is not in UniMod.
  Sites that already carry this mod are left as they are.
  Sites that carry a different mod are skipped, with a warning.
  End with ,stack to add it on top of the other mod (e.g. a SILAC label on a dimethylated K).
--add_variable_mod NAME,SITES  or  NAME,MASS,SITES
  Add copies of each precursor with the mod at every combination of SITES.
  Copies keep their parent's retention time, ion mobility and fragment intensities.
  ,stack works as for --add_fixed_mod.
--max_variable_mods
  Most variable mods added to one precursor.
  default = 1
--strip_mod NAME  or  NAME,MASS  or  NAME,SITES  or  NAME,MASS,SITES
  Remove a modification from every site, or only from SITES.
  MASS is required if the mod is not in UniMod.
--define_mod NAME,MASS
  Give the mass of a modification the library already has but JMod does not know, e.g. MyTag,42.0106.
  The library is not changed.
```

- Use UniMod names (e.g. `UniMod:4`) whenever the modification is in UniMod. JMod then looks up its mass and its isotopic composition. Give MASS for a modification UniMod does not have.
- Each option can be repeated. Strips are applied first, then fixed modifications, then variable copies.
- A name has one mass: giving the same name two different masses, in one option or across them, is an error.
- Check what the options will do before searching with `--inspect_library` or the 'i' button in the GUI next to the library loader.
- In the GUI, add these options in the Additional Commands box.

For example, to remove carbamidomethylation from cysteines, add heavy lysine (SILAC Lys8, single channel) to every lysine, and allow oxidation of methionine as a variable modification:

```
--strip_mod UniMod:4,C --add_fixed_mod UniMod:259,K,stack --add_variable_mod UniMod:35,M
```

</details>


####
JMod can also be run using a configuration file. Each JMod search produces its own configuration file which can be used to initialize other searches. An example configuration can be found in ```data/default_config.json```, and a sample command can be found here:

```
uv run python path/to/run_jmod.py --config_json path/to/config.json
```

Options given on the command line override those in the configuration file.


<details>
<summary><strong> Running JMod with Sample Demo Data </strong></summary>

We have provided a small .mzML file and a small library to run a quick JMod search to check that all dependencies and environment variables are working properly. The raw file and library can be found in data/test_mode_filtered.mzML and data/filtered_library.tsv respectively. This quick search can be run on the command line with the following command:

```
cd path/to/JMod-Main

uv run python run_jmod.py -i data/test_mode_filtered.mzML -l data/filtered_library.tsv
```

</details>


<details>
<summary><strong> Standalone Commands </strong></summary>

These commands run on their own, without a search.

```
--inspect_library path/to/library
  Report the library's modifications, what any --strip_mod, --add_fixed_mod, --add_variable_mod
  and --define_mod given would do to them, and whether JMod can load it (with the --tag given, if any).
  The "i" button next to the spectral library in the GUI shows the same report.
--make_library path/to/experiment_folder
  Build the match between runs library from a finished search's experiment folder.
--combine_results path/to/experiment_folder
  Combine the results of a finished search's experiment folder again.
```

For example:

```
uv run python path/to/run_jmod.py --inspect_library path/to/library.parquet --tag PSMtag_5plex
```

</details>


###
## Output Files


JMod produces multiple output files. Each search writes them to a folder determined by -o or 'Output Folder' in the GUI, with one results folder per searched file. Below is a brief description of the main outputs alongside an example directory structure. A more comprehensive description of each output file can be found [here.](/Help/outputs.pdf)

- ```combined_filtered_IDs.parquet```: IDs from all searched files filtered at the FDR threshold
- ```combined_proteins.parquet```: Protein groups in every run and channel, with their MaxLFQ quantities and q-values
- ```experiment_report.pdf```: Figures comparing the searched files: IDs, intensity and missed cleavages per run, and data completeness
- ```experiment_qc_report.pdf```: Every searched run's QC page
- ```JMod_config.json```: Configuration file for this current search
- ```JMod_log.log```: Log of the search
- ```filtered_IDs.parquet```: IDs filtered at the FDR threshold with select columns
- ```all_precursors.parquet```: Every scored precursor (targets and decoys, not FDR controlled) with the same columns
- ```all_precursors_full.parquet```: Every scored precursor with every column (with `--output_level` 2 or 3)
- ```search_candidates.parquet```: Every candidate the main search fitted, per scan (with `--output_level` 2 or 3)
- ```id_summary.txt```: Summary of precursor & protein identifications
- ```config.json```: The run's configuration
- ```params.txt```: JMod fitted tolerances and target/decoy ratio

With `--mbr`, the first search of each file is in `first_pass/` and the match between runs library is `mbr_library.parquet`

#### Channel-level FDR

With a tag searching two or more channels, JMod also searches a decoy channel (`--decoy_channel`). Its IDs are the null for a model that scores each channel of a plex set (`ChannelScore`) and gives it a q-value of its own against the decoy channel (`Channel_Qvalue`).


A comprehensive list of all output columns and descriptions for each one can be found below:

<details>
<summary><strong> JMod Output Columns </strong></summary>

 | Column | Description |
|---|---|
| `coeff` | Coefficient estimated for the precursor |
| `spec_id` | MS2 spectrum ID where the precursor was found |
| `Ms1_spec_id` | Closest MS1 spectrum to the MS2 spectrum |
| `seq` | Precursor sequence |
| `z` | Precursor charge |
| `window_mz` | Center of the MS2 isolation window |
| `rt` | Retention time of the MS2 spectrum |
| `num_lib` | Number of library fragments matched |
| `frac_lib_int` | Fraction of the library intensity matched |
| `frac_dia_int` | Fraction of the observed intensity matched to the precursor |
| `mz_error` | Relative MS1 m/z error |
| `rt_error` | Retention time error (empirical RT - library RT) |
| `frac_int_matched` | Fraction of the total spectrum intensity with any match (any precursor) |
| `frac_int_pred` | Fraction of the total spectrum intensity predicted by all precursors |
| `spec_r2` | Pearson correlation for the predictions and observed spectrum |
| `prec_r2` | Pearson correlation for the predicted precursor and matched spectrum peaks |
| `prec_r2_uniq` | Pearson correlation for the predicted precursor and uniquely matched peaks |
| `frac_int_uniq` | Fraction of library intensity uniquely matched |
| `frac_int_uniq_pred` | Fraction of total spectrum intensity uniquely predicted |
| `hyperscore` | Sum of matched intensities times factorial(#b ions) times factorial(#y ions) |
| `b_counts` | Number of b ions matched |
| `y_counts` | Number of y ions matched |
| `longest_y_ions` | Index of largest y ion matched |
| `scribe_scores` | Scribe score as described [here](https://pubs.acs.org/doi/abs/10.1021/acs.jproteome.2c00672) |
| `max_unmatched_residuals` | Maximum residual for unmatched peaks, normalized and log-transformed |
| `max_matched_residuals` | Maximum residual for matched peaks, normalized and log-transformed |
| `gof_stats` | Goodness-of-fit score for each precursor (log2 of residuals/fitted) |
| `manhattan_distances` | Manhattan distances between precursor peaks and observed peaks (normalized and log-transformed) |
| `fitted_spectral_contrasts` | Spectral contrast angles for each precursor |
| `frac_int_matched_pred` | Fraction of the matched spectrum intensity predicted by all precursors |
| `frac_int_matched_pred_sigcoeff` | Fraction of spectrum intensity predicted by precursors with coeff > 1 |
| `spectrum_cosine` | Similarity between predicted spectra and observed intensities |
| `mz` | Precursor m/z |
| `tic` | Total ion current |
| `file_name` | Name of the file searched |
| `protein` | Protein associated with the precursor |
| `is_decoy` | Is this a decoy peptide |
| `n_scans` | Number of scans where that precursor was identified |
| `manhattan_distances_nearby_max` | Maximum manhattan_distances of nearby scans |
| `max_matched_residuals_nearby_min` | Minimum max_matched_residuals of nearby scans |
| `gof_stats_nearby_min` | Minimum gof_stats of nearby scans |
| `scribe_scores_nearby_min` | Minimum scribe_scores of nearby scans |
| `smoothness` | The smoothness of coeffs for that precursor |
| `stripped_seq` | Amino acid sequence without tags or mods |
| `pep_len` | Peptide sequence length |
| `sq_rt_error` | Square root of the rt_error |
| `sq_mz_error` | Square root of the mz_error |
| `untag_seq` | Peptide sequence without the tag (contains mods) |
| `untag_prec` | Untag_seq and charge combined |
| `channels_matched` | Number of channels from the plex set matched |
| `median_[feature]_stats` | Median of [feature] across channels |
| `diff_[feature]_from_median` | Difference between channel [feature] and the median [feature] value across channels |
| `frac_shared_intensity` | Fraction of shared intensity between channels |
| `channel` | Channel name of the precursor |
| `silac_channel` | SILAC channel |
| `med_frag_error` | Median absolute m/z error of the matched fragments |
| `n_corr_scans` | Number of scans used in correlation calculation |
| `n_corr_frags` | Number of fragments used in correlation calculation |
| `mean_frag_corr` | Mean correlation between fragments |
| `median_frag_corr` | Median fragment correlations between fragments for the same precursor |
| `max_frag_corr` | Maximum fragment correlations between fragments for the same precursor |
| `min_frag_corr` | Minimum fragment correlation between fragments for the same precursor |
| `std_frag_corr` | Standard deviation of fragment correlations |
| `mean_top3_frag_corr` | Mean of the top 3 fragment correlations |
| `frac_corr_above_0p5` | Fraction of fragments with correlation above 50% |
| `mean_frag_mean_corr` | *(no description provided)* |
| `top_[n]_frag_mean_corr` | Mean of top [n] fragment correlations |
| `top_[n]_frag_sum_corr` | Sum of top [n] fragment correlations |
| `top_[n]_pair_corr` | Top [n] correlations between fragments |
| `mean_prec_frag_corr` | Mean precursor to fragment correlation |
| `max_prec_frag_corr` | Maximum precursor to fragment correlation |
| `PredVal` | Score from the target-decoy classifier (1 is target): of the plex set with two or more channels, of the precursor label-free |
| `Qvalue` | Run-level q-value, from PredVal: of the plex set with two or more channels, of the precursor label-free |
| `is_decoy_channel` | Is this precursor in the decoy channel (`--decoy_channel`) |
| `ChannelScore` | Channel FDR model score for this channel of the plex set |
| `Channel_Qvalue` | Channel-level q-value: this channel against the decoy channel (none for the decoy channel itself) |
| `Protein_Channel_Qvalue` | Channel-level protein q-value: the protein in this channel against the decoy channel |
| `gauss_r2_joint` | Fit of one Gaussian elution peak to the MS1 and MS2 traces together (mean R^2 of the two) |
| `MS1_quality` | How far to trust the MS1 quant (plex_Area): percentile of ChannelScore (without a channel-level FDR, PredVal) and gauss_r2_joint; x 0.01 without an MS1 quant |
| `Global_Qvalue` | (combined_filtered_IDs) Q-value of the precursor over every run |
| `Protein_Global_Qvalue` | (combined_filtered_IDs) Q-value of the protein over every run |
| `Protein_MaxLFQ` | (combined_proteins) MaxLFQ quantity of the protein group in this run and channel, from its precursors' plex_Area; NaN where MaxLFQ gives none (e.g. a group seen in one sample only) |
| `Protein_Channel_MaxLFQ` | (combined_proteins) As Protein_MaxLFQ, from the precursors that also pass Channel_Qvalue (with a decoy channel only) |
| `N_Precursors_Global` | (combined_proteins) The protein group's precursors at Global_Qvalue below the FDR threshold |
| `plexfitMS1` | Fitted MS1 coefficient at max |
| `plexfitMS1_p` | Correlation of theoretical MS1 isotope distribution with observed peaks |
| `plexfittrace` | Fitted MS1 coefficients of elution trace (list, one per MS1 scan of the fit window) |
| `plexfit_ps` | Correlation of theoretical MS1 isotope distribution with observed peaks for each fit in elution trace (list; 0 where nothing was fitted) |
| `plexfittrace_spec_all` | All MS1 spectra used for MS1 fitting (list of scan numbers) |
| `plexfittrace_all` | All fitted MS1 coefficients (list) |
| `plexfittrace_ps_all` | Correlation of theoretical MS1 isotope distribution with observed peaks for each fit (list; NaN where nothing was fitted) |
| `plex_Area` | Area under fitted MS1 coefficients |
| `ms1_apex_scan` | MS1 apex scan selected for MS quantitation |
| `ms1_cor` | Correlation between MS2 coefficients and monoisotopic trace |
| `traceproduct` | Product of MS1xMS1 correlations |
| `iso_cor` | Correlation between theoretical and observed MS1 isotopes |
| `MS1_Int` | Observed intensity of MS1 monoisotopic peak at max |
| `all_ms1_specs` | MS1 spectra searched for monoisotopic peak (list of scan numbers) |
| `MS1_Area` | Area under elution trace of MS1 monoisotopic trace |
| `all_ms1_iso[n]vals` | Observed MS1 intensities for the [n]th isotopic peak (0 being the monoisotopic peak): its fit row's summed intensity at each scan (list) |
| `last_aa` | Last amino acid in the peptide sequence |
| `seq_len` | Length of the amino acid sequence |
| `run_chan` | Sample run and channel concatenated |
| `Protein_Qvalue` | Protein q-value |
| `frag_names` | Names of fragments matched |
| `frag_errors` | m/z errors of fragments matched |
| `frag_mz` | Theoretical m/z of fragments matched |
| `frag_int` | Library intensity of fragments matched |
| `obs_int` | Observed intensity of fragments matched |
| `unique_frag_mz` | Fragments that uniquely matched a peak |
| `unique_obs_int` | Intensities for fragments that uniquely matched a peak |

</details>

####

### Structure of Results Directory:

```text
experiment_folder (-o, or 'Output Folder' entry in GUI)

├── combined_filtered_IDs.parquet
├── combined_proteins.parquet
├── JMod_config.json
├── JMod_log.log
├── experiment_report.pdf
├── experiment_qc_report.pdf
└── [file]_results/
    ├── filtered_IDs.parquet
    ├── all_precursors.parquet
    ├── search_qc_report.pdf  (the run's figures, one page)
    ├── id_summary.txt
    ├── config.json
    ├── params.txt
    ├── all_precursors_full.parquet  (--output_level 2 or 3)
    ├── search_candidates.parquet    (--output_level 2 or 3)
    └── debug/                       (--output_level 3)
        ├── firstSearch.parquet
        ├── rt_spl, mz_func, im_spl, im_model.pt   (the RT, m/z and IM calibrations)
        ├── plex_set_features.parquet   (two or more channels)
        ├── channel_features.parquet    (with a decoy channel)
        └── plots/
            └── [debug_plots].png

```


