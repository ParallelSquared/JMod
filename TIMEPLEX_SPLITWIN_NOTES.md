# Branch `timePlex_beta_splitwin`

This branch has two parts.

| Part | What it is | Notes |
|---|---|---|
| 1. `splitwin_ms1env` | `dev` plus the split-window search (`--split_win`) and the MS1 envelope features (`--ms1_envelope`) | [SPLITWIN_NOTES.md](SPLITWIN_NOTES.md) |
| 2. This branch | `splitwin_ms1env` merged with the timePlex beta (branch `timePlex_beta`, tag `v2.0.0_timePlex_beta`), plus the new features described below | this document |

Against the timePlex beta, precursor IDs rise 23 to 46% per sample across the IO benchmark, with no loss of error control or quant accuracy. Searches take longer.

---

## 1. What is new

Everything in this table is new against both `splitwin_ms1env` and the timePlex beta.

| Feature | What it does | Applies to | Default | Turn off or change with |
|---|---|---|---|---|
| MS2 mass calibration | Corrects each run's MS2 m/z error and learns per-peak fragment windows | all modes | on | `--no_ms2_auto_calib` |
| MS1 apex features | Gives the scorer MS1 elution evidence at each row's apex | all modes | on | `--no_ms1_apex_features` |
| MS1 isotope features | Adds the MS1 isotope envelope to that evidence | all modes | on | `--no_ms1_isotope_features` |
| Feature time windows | Sets the time windows of those features from each run's peak width | all modes | `auto` | `--feature_rt_windows fixed` |
| Decoy time channel (tP_decoy) | Adds an empty time channel; its rows train the scorer and measure propagation between time channels | timePlex | on | `--no_tP_decoy_channel` (also turns off the two below) |
| Sibling scores | Second scoring pass using the precursor's first-pass scores in its other time channels | timePlex | on | `--no_sibling_scores` |
| Implied-RT features | Measures the row's own channel at the RT its confident other time channels imply | timePlex | on | `--no_implied_rt_features` |
| Weight of the decoy time channel | Each of its rows counts in training as much as the real time channels it stands for | timePlex | `auto` | `--tP_decoy_weight 1` |
| Reported scan | Picks the scan each precursor is reported and quantified at | all modes | `pc1` | `--apex_scan coeff` |

Carried in from the two lines:

- **From `splitwin_ms1env`:** `--split_win` and `--ms1_envelope`, both opt-in. A search without `--split_win` does not use the split-window code at all (section 9).
- **From `dev`:** plexDIA searches an empty decoy tag channel for channel-level FDR. `--decoy_channel none` turns it off, which is the timePlex beta's behaviour.
- **From the timePlex beta:** the options listed in section 8.

---

## 2. Running it

Use the README's `uv` setup: Python 3.11 and `peppy_sage` 0.2 or newer.

**Label-free**
```bash
python run_jmod.py -i RUN.mzML -l LIB.tsv -m 2 --iso --lib_frac 0.2
```

**plexDIA (mTRAQ):** the label-free command plus `--plexDIA --tag mTRAQ`.

**timePlex (3 time channels)**
```bash
python run_jmod.py -i RUN.mzML -l LIB.tsv -m 2 --iso --lib_frac 0.2 --timeplex --num_timeplex 3 --ms1_fwhm
```

**plexDIA × timePlex (9-plex):** the timePlex command plus `--plexDIA --tag mTRAQ`, without `--ms1_fwhm`.

**Data with narrow, non-overlapping isolation windows:** add `--split_win --ms1_envelope` (section 9).

Other common options:
- `-o OUTPUT_FOLDER`. **Give every run its own new output folder, or search the runs as one experiment.** `-o` is the experiment folder. If it already holds the log or configuration of an earlier experiment, JMod writes to a date-stamped copy of it (`OUTPUT_FOLDER_<date>_<time>`) and says so at the top of the log.
- `--threads N` (default 10): threads of the main search.
- `--decoy_channel none`: plexDIA only; turns off the empty tag channel.
- `--config_json path/to/config.json` to rerun a saved configuration.

**Commands written for the timePlex beta** need two changes. `-r` and `--no_ms1_req` are not accepted: `-r` did nothing, and searching without an MS1 requirement is now the default (`--require_ms1` turns the requirement on). The other changes:

| earlier command | this branch |
|---|---|
| `--threads N` | now sets the threads of the main search (on `dev` the main search used 3 whatever was passed) |
| `--lib_int_tune` | accepted, logs a warning, does nothing (section 11) |
| plexDIA | an empty tag channel is searched by default for channel-level FDR (`dev` behaviour). `--decoy_channel none` gives the timePlex beta's behaviour. On a full plexDIA × timePlex run the decoy tag channel costs 1.1% of precursors at the same tP_decoy rate |
| (none) | new: `--apex_scan pc1` (default) or `--apex_scan coeff` picks the scan each precursor is reported and quantified at (section 3.8) |
| `--split_win` output | new column `split_own_frac`; `coeff_ChannelUnique` and the area / common-apex coefficients are divided by it (section 9) |

A `config.json` written by the timePlex beta still loads: `no_ms1_req` is translated to `require_ms1`.

You do not pass the new features: they are on. Their `--X` spellings (`--ms2_auto_calib`, `--ms1_apex_features`, `--tP_decoy_channel`, `--sibling_scores`, `--implied_rt_features`) are accepted and change nothing.

Check the log for these lines, which show that each feature ran:

| Feature | Log line |
|---|---|
| MS2 calibration | `--ms2_auto_calib:` with the calibration fit and the chosen terms |
| Per-peak MS2 windows | `--ms2_tol_mode intensity_mz:` with the window range |
| MS1 apex features | `--ms1_apex_features: ... MS1 apex peak (prominence > 1) in X of target rows, Y of decoy rows` |
| Feature time windows | `--ms1_apex_features: time windows set from this run. ... median peak FWHM [...] min (first search) ...` and the same line for `--implied_rt_features` |
| Decoy time channel and its weight | `--tP_decoy_channel: N tP_decoy target rows as training negatives, weight 3 each; q-values over the N real-channel rows` |
| Second scoring pass, with the isotope features at the implied RT | `second scoring pass: pass 1 IDs at 1% N; rescoring with [..., 'xt_imp_iso_corr', 'xt_imp_iso_r1_err', 'xt_imp_iso_any', 'xt_imp_iso_m1']` |
| Decoy time channel rate | `--tP_decoy_channel: N of M tP_decoy rows of in-sample precursors clear the 1% score cut (tP_decoy rate X%...)` |
| Split-window, when asked for | the lines listed in [SPLITWIN_NOTES.md](SPLITWIN_NOTES.md), and `--split_win: ... divided by the share of the isotope envelope ...` |

A warning that starts `feature time windows: no peak width from the first search` means the windows fell back to a less reliable estimate (section 3.4).

---

## 3. The new features

### 3.1 MS2 mass calibration and per-peak windows (`src/ms2_calibration.py`)

**Problem.** The Exploris 240 IO runs have MS2 fragment m/z errors of +3 to +10 ppm that drift within the run. The fixed ±10 ppm window partly cut off the true matches.

**Calibration**
1. The first (alignment) search uses a ±20 ppm fragment window (`--first_ms2_ppm`), so the uncorrected error is fully visible.
2. On the confident first-search PSMs, the fragment error is modelled as a constant plus RT, m/z and intensity trends.
   - Each trend is kept only if it improves the error on held-out peptides.
   - The log reports the fit, for example `true-match centre +5.90 ppm`, `terms ['constant', 'rt', 'mz', 'int']`.
3. Every MS2 peak is corrected before the main search.

**Per-peak windows** (`--ms2_tol_mode intensity_mz`)
- Each MS2 peak gets its own tolerance, learned per run for its intensity.
  - The calibrated fragment errors of each intensity (× m/z) cell are fitted as a narrow Gaussian (centroid error), a broad Gaussian (overlapping and neighbouring peaks) and a flat background (chance matches).
  - The window is `--ms2_tol_core_k` (default 3.5) × the narrow component's SD. The narrow SD falls from about 3 ppm for dim fragments to about 0.5 ppm for bright ones, so windows run from about 10 ppm (dim) to about 2 ppm (bright); no window is below 1.5 ppm.
  - `--ms2_tol_core_k 0` gives the earlier rule: the width that keeps 99% (`--ms2_tol_cov`) of all matches above the chance background. That counts the broad component as real and gives 15 to 20 ppm windows at every intensity.
  - `--ms2_tol_max_ppm` (default 15) is a ceiling on every window; 0 = none.
- The window also scales with (m/z / median m/z)^beta.
  - With `--ms2_tol_mz_beta auto`, beta is chosen per run on held-out peptides as the value with the fewest chance matches (with the 99% coverage rule).
  - If too few fragment pairs are available, beta falls back to the analyser in the mzML header: 0 for TOF/Astral, 0.5 for Orbitrap.
- The windows are used in the spectral fit only.
  - MS2 quant extraction and fragment correlations use the run's median window.
  - `--ms2_quant_peak_windows` would use per-peak windows there too. It is off and not recommended: dim peaks get the widest windows, which pulls neighbouring signal into dim channels and compresses MS2 ratios.
- The median window, used for the quant extraction, is set by the dim fragments, which are most of each scan. With k = 3.5 it is about 9 to 10 ppm on PSMtag runs (Orbitrap and Astral); with the 99% coverage rule it was 15 ppm (the ceiling).
- Tighter windows trade MS2 quant accuracy for precision and coverage. Measured with k = 3 (the default 3.5 lies between k = 3 and k = 4): against the 15 ppm ceiling, k = 3 raised the yeast `coeff_ChannelUnique_Area_rtnorm` ratio slope from 0.80 to 0.88 (Orbitrap 9-plex) and from 0.75 to 0.93 (Astral 3 × 9-plex), widened the yeast ratio IQR by 0 to 9%, and left about 10 percentage points more channels without an MS2 value. Proteins at 1% protein FDR rose 2% (Orbitrap) and 5% (Astral). `--ms2_tol_mode fixed` keeps `--ppm`.

**Benefit:** all modes. This is the largest single gain; see the middle column of the table in section 4.1.

**Related options**
- `--ms2_tol_mode {auto, fixed, intensity, intensity_mz}`. The default `auto` means `intensity_mz` with calibration on and `fixed` (one `--ppm` window) with `--no_ms2_auto_calib`.
- `--first_ms2_ppm`: fragment tolerance of the first search only. The default is 20 ppm with calibration on and 10 ppm with `--no_ms2_auto_calib`.
- `--ms2_tol_sd`: sets `--ppm` to this many SDs of the calibrated error. The default 0 keeps `--ppm`.
- `--ms1_tol_sd` (default 4, previously hard-coded) and `--ms1_tol_cov`: alternative ways to set the MS1 tolerance. `--ms1_ppm` overrides both.
- `--ms2_ppm_shift X`: a constant MS2 m/z shift in ppm. Superseded by the calibration.

### 3.2 MS1 apex features (`src/timeplex_implied.py`)

**Problem.** The scorer had no MS1 evidence: the MS1 columns (`iso_cor`, `ms1_cor`, `MS1_Int`) were dropped or absent at scoring time. MS1 was used only to decide whether a candidate is created, and without an MS1 requirement not even that.

**Fix.** Two features are added at each row's own apex:
- `xo_ms1_prom`: prominence of the MS1 monoisotopic peak (M0) over the flanks of the peak.
- `xo_ms1_corr`: co-elution of the MS1 trace with the top-8 library fragments.

The MS1 m/z window is self-calibrated on the confident rows and capped at 1.5× JMod's optimised MS1 tolerance.

**Benefit:** all modes, largest in timePlex.

### 3.3 MS1 isotope features (`src/timeplex_implied.py`)

Measured where the MS1 apex features and the implied-RT features already look: at the row's own apex (`xo_iso_*`, any mode) and at the RT the precursor's confident other time channels imply (`xt_imp_iso_*`, timePlex).

| Feature | Meaning |
|---|---|
| `*_iso_corr` | mean correlation of the M+1 and M+2 traces with the M0 trace |
| `*_iso_r1_err` | absolute log2 of observed M+1 / M0 over the averagine expectation, in the M0 apex scan |
| `*_iso_any` | 1 when M+1 or M+2 is present in the M0 apex scan |
| `*_iso_m1` | log2 of M−1 / M0 when a peak one neutron lighter exists, which means the candidate M0 is an isotope of something else |

None of them reports the M0 intensity itself, so a precursor is not penalised for being low in one channel. They take about 30 s per timePlex search, and are inert when both `--no_ms1_apex_features` and `--no_implied_rt_features` are given.

### 3.4 Feature time windows (`--feature_rt_windows`)

The MS1 apex, isotope and implied-RT features are measured in three time windows around a retention time: a centre, two flanks and a wider profile for the correlations. With `--feature_rt_windows auto`, each run and each time channel uses:

- its median chromatographic peak width (FWHM) from the first search, the same value that sets the RT tolerance;
- its scan intervals (MS2 per isolation window, and MS1);
- for the implied-RT features, the spread of the difference between a row's RT error and that of its confident other time channels.

| Window | Rule |
|---|---|
| centre | ± the largest of 0.6 FWHM, one scan, and (implied-RT features only) that spread |
| flanks | 1.5 to 3 FWHM from the centre, at least 3 scans on each side |
| profile, for the correlations | ±1.5 FWHM |

A 0.1 min peak gives ±0.06 min, 0.15 to 0.30 min and ±0.15 min. `--feature_rt_windows fixed` uses those values for every run, which is right only for peaks about 0.1 min wide. Rows of the decoy time channel use the run-wide values.

**The peak width comes from the first search, not from the candidate rows.** Before scoring, nothing says which rows are real, and in a crowded multiplexed run most rows with a high coefficient are not. On a single-cell run (9 tags × 3 time channels), the fragment traces of the top fifth of target rows read 0.009 to 0.011 min and those of first-pass identifications 0.021 to 0.022 min, where the first search measured 0.030 to 0.039 min. On a bulk run all three agree at about 0.10 min. Only when the first search gives no width is it measured on the rows, with the warning quoted in section 2; fewer than 50 measurable peaks give the fixed windows.

The full description is at the top of `src/timeplex_implied.py`.

### 3.5 Decoy time channel, tP_decoy (`src/tP_decoy.py`)

**Problem.** Features that use a precursor's other time channels can call a precursor in a channel where it is absent. On JD0483, which has a Human-only channel, an early feature set of that kind took Human-only-channel yeast IDs from 1,698 to 6,440 while decoy-based FDR and Arabidopsis entrapment both looked fine. Ordinary decoys cannot see this error.

**Fix.** JMod adds one extra time channel, one local channel spacing before channel 0, where nothing elutes.
- Library targets in it look like "present in the other channels, absent here". They are used as **training negatives** for the scorer.
- They are never siblings of real rows.
- They are excluded from q-values and dropped after scoring, so they never appear in `filtered_IDs`.
- The share of them that would still pass 1% FDR is the **tP_decoy rate**: a direct estimate of how often a precursor present elsewhere but absent in a channel is still called there.
  - It is logged, for example `tP_decoy rate 3.78%`.
  - It is written to `tP_decoy_check.json` in the results folder.

**Weight** (`--tP_decoy_weight`). There is one decoy time channel however many real time channels there are. With `auto`, each of its target rows has the weight of that many rows, in all three training iterations, so that its share of the training does not shrink as the plex grows. With one vote per row (`--tP_decoy_weight 1`) the decoy channel has a third of the say in a 3-timePlex and a tenth in a 10-timePlex. q-values are still computed over the real channels only, from reversed-sequence decoys.

**Requirements and limits**
- Applies to timePlex with two or more time channels only.
- `--no_tP_decoy_channel` also turns off sibling scores and implied-RT features, because they are only error-controlled with it. Without it, those features propagate IDs into channels where the precursor is absent (about 15% of absent-here precursors called on JD0483).

### 3.6 Sibling scores

The second scoring pass adds three features per row, from the precursor's first-pass scores in its other time channels:
- `xsib_max_pred`: the best score;
- `xsib_n_conf`: how many of those channels are confident;
- `xsib_n_channels`: how many exist.

First-pass scores are inputs only; they are never reused as features.

### 3.7 Implied-RT features (`src/timeplex_implied.py`)

**Idea.** In timePlex the channels are fixed RT offsets of the same sample. Once a precursor is confidently found in some channels, they imply where it should elute in this channel.

**Features.** In the same second pass, the row's own channel is measured at that implied RT:
- RT residual to the siblings: `xt_drt`, `xt_drt_abs`;
- MS2 top-8 fragment projection there: prominence, cosine, fragment count, fragment correlation, apex offset;
- MS1 M0 prominence and MS1–MS2 correlation there, and the isotope features of section 3.3.

Siblings contribute only a retention time, never an abundance.

**Benefit:** timePlex and 9-plex.

### 3.8 Reported scan (`--apex_scan`)

The main search reports each precursor at one scan, and every quant column is taken there. `pc1` (the default) is the scan that scores best on `dev`'s match features; `coeff` is the scan with the highest coefficient, which is the timePlex beta's rule. `pc1` identifies more precursors (0.7% more on label-free and timePlex, 4.7% more on plexDIA); `coeff` gives 3 to 6% lower quant error on label-free and timePlex.

### 3.9 Other

- `--decoy_rt {parent, shuffle}` (default `parent`): where decoys are searched in RT.
- `--test_mode` works with MS2 calibration: test mode rebuilds its MS2 scan lookups after trimming scans.
- `--ms1_ppm` is honoured on timePlex runs; before, only the search without timePlex read it.
- **MS1 tolerance on timePlex runs:** 4 × the SD of the narrow component of a zero-mean two-Gaussian fit, as without timePlex. The timePlex beta fitted one Gaussian, which also takes in the chance MS1 matches of wrong first-search IDs; on Astral and single-cell timePlex runs it gave 25 to 37 ppm windows where the narrow component gives 3.5 to 5 ppm. The log line `MS1 m/z error SD ... (narrow component of a zero-mean 2-GMM)` shows it.
- **Speed:** the MS2 pre-scoring chunks run in separate processes (at most `--threads`), fragment isotope patterns are cached, and the per-channel RT fine-tuning runs one process per time channel with a fixed seed. A 3-timePlex mTRAQ run went from 1 h 42 to 1 h 25 with identical results.
- **Output:** the wide tables are written as Parquet (`filtered_IDs_all_columns.parquet`, `outputs/all_IDs.parquet`); `--write_csv` also writes the CSVs.

---

## 4. Results

JD0483 is a timePlex × 3 run in which one time channel holds a human-only sample, so yeast called in that channel is false, searched with an Arabidopsis entrapment library. JD0434 is a timePlex × 3 run with a known yeast spike-in in every channel. JD0407 is a label-free run.

Two terms used below:
- **Pre-merge build:** the timePlex beta code with the features of sections 3.1, 3.2 and 3.5 to 3.7 added, before it was merged with `splitwin_ms1env`. It was never published on its own. Sections 4.1 to 4.4 were measured on it; section 4.5 shows that this branch reproduces it.
- **Offline:** the scoring was rerun on the saved candidates of a finished search, with only the item in question changed.

### 4.1 Precursors per sample, against the timePlex beta

IO set, Exploris 240: 11 label-free, 9 plexDIA, 9 timePlex and 3 plexDIA × timePlex runs.

| method | timePlex beta | + MS2 calibration (+ tP_decoy, sibling scores) | + MS1 apex and implied-RT features | change |
|---|---|---|---|---|
| LF | 37,616 | 45,053 | 46,405 | +23% |
| 3-plexDIA | 33,018 | 44,936 | 45,901 | +39% |
| 3-timePlex (LF) | 34,263 | 40,690 | 43,200 | +26% |
| 3-plexDIA × 3-timePlex | 24,378 | 34,801 | 35,675 | +46% |

- The decoy time channel and sibling scores apply to timePlex only.
- The timePlex/LF ratio went from 0.903 to 0.931.
- Median per-run gain from the MS1 apex and implied-RT features alone: timePlex +6.4%, LF +3.0%, plexDIA +1.5%, 9-plex +2.3%.

### 4.2 Error control

- **JD0483:** entrapment FDP went from 0.43% to 0.36%, and Human-only-channel yeast was unchanged (1,246 → 1,256). So the timePlex gains are not propagation.
- **tP_decoy rate:** 2.4 to 3.8% on the label-free timePlex runs (JD0434: 1,028 of 27,231 rows, 3.78%).
- **Not entrapment-checked on the Exploris runs:** label-free and plexDIA. Their gains come from MS2 calibration and MS1 apex features, which use no cross-channel information. On Orbitrap Astral label-free data the entrapment FDP is unchanged.

### 4.3 Quant

Median MS1 and MS2 ratio errors are unchanged (within 0.01 log2).

### 4.4 Run time

Median minutes per search:

| mode | timePlex beta | with the new features |
|---|---|---|
| LF | 24.7 | 29.3 |
| plexDIA | 28.5 | 33.2 |
| timePlex | 42.9 | 62.5 |
| 9-plex | 55.7 | 115.0 |

The timePlex beta searches ran one at a time with 10 threads. The others ran three at a time with 4 threads each on a 14-core machine, so part of the difference is machine load. Within those searches:
- `--implied_rt_features` and `--ms1_apex_features` add about 4 min per timePlex search and about 11 min per 9-plex search.
- MS2 calibration and the second scoring pass account for most of the rest.
- Disk: a 9-plex search peaks at about 26 GB.

### 4.5 This branch against the pre-merge build

Precursors at 1% FDR.

| run | pre-merge build | this branch |
|---|---|---|
| label-free (JD0407) | 55,288 | 55,614 |
| timePlex × 3 (JD0434) | 126,158 | 126,933 |
| timePlex × 3, entrapment (JD0483) | 157,633 at 0.362% entrapment FDP | 160,313 at 0.367% |
| plexDIA, `--decoy_channel none` | 134,795 | 140,579 |
| Orbitrap Astral 1 ng, label-free, plain | not run | 66,676 |
| same, `--split_win --ms1_envelope` | not run | 69,311 |

These searches were run before the MS1 isotope features, the weight of the decoy time channel and the per-run feature windows were added (section 4.6).

### 4.6 MS1 isotope features, weight of the decoy time channel, feature time windows

**MS1 isotope features**, offline, added to the other features:

| run | precursors at 1% FDR | tP_decoy rate | yeast precursors in the human-only channel |
|---|---|---|---|
| JD0483 | 155,833 → 157,068 (+0.8%) | 2.70% → 2.53% | 1,277 → 1,262 |
| JD0434 | 123,957 → 124,873 (+0.7%) | not measured | no such channel; yeast ratio medians unchanged |

They have not been measured on label-free or plexDIA-only data.

**Weight of the decoy time channel**, offline on JD0483, weight 3 (the default for three time channels) against weight 1:

| scoring features | precursors at 1% FDR | tP_decoy rate | yeast precursors in the human-only channel |
|---|---|---|---|
| all but the isotope features | 155,833 → 154,536 (−0.8%) | 2.70% → 2.14% | 1,277 → 1,178 (−8%) |
| sibling scores only | 148,924 → 147,272 (−1.1%) | 2.83% → 2.11% | 1,312 → 1,192 (−9%) |

- Arabidopsis entrapment FDP is unchanged (0.383% and 0.389% in the first row).
- The default was chosen on principle, not for the size of this effect (section 3.5). A plex larger than three has not been tested.
- Weighting costs no training time (39 s per fold with and without it).

**Feature time windows**, `auto` against `fixed`:

| run | median peak FWHM | windows chosen | result against the fixed windows |
|---|---|---|---|
| JD0483 (bulk, timePlex × 3) | 0.087 to 0.100 min | the same as the fixed ones | offline: the features correlate 0.91 to 0.99 with the fixed-window versions |
| a single-cell run (9 tags × 3 time channels) | 0.030 to 0.039 min | centre ±0.018 to 0.024 min, about a third of the fixed ones | full searches: proteins per cell 2,296 → 2,307, precursors per cell 7,615 → 7,647, tP_decoy rate 0.73% → 0.72% |

On the single-cell run the difference is 0.4 to 0.5% on one run, so read it as "no worse", not as a gain. The point of the change is that the windows are no longer a constant that is right for one kind of run only.

### 4.7 Full searches with this branch

Single-cell runs (9 tags × 3 time channels, 40 variable windows) and Orbitrap Astral runs (2 Th windows) are being re-searched with this branch. In the single-cell searches finished so far, the log lines of section 2 show the weight (3), the windows taken from the first search and the isotope features in the second pass. Those searches run without `--split_win`.

---

## 5. Turning features off and coming close to the timePlex beta

Each new feature has a switch (section 1). To turn off everything that is new in scoring and calibration:

```bash
python run_jmod.py ... --no_ms2_auto_calib --no_ms1_apex_features --no_tP_decoy_channel
```

- On the pre-merge build this matched the timePlex beta within ±15 precursors on JD0407 (49,172 against 49,157).
- On this branch the search underneath is `dev`'s, so the result is close to the beta but not identical (49,770 on the same run).
- `--no_ms1_isotope_features --tP_decoy_weight 1 --feature_rt_windows fixed` gives the scoring that the comparisons of section 4.5 were run with.

How the related settings follow these switches:
- With calibration on, `--first_ms2_ppm` defaults to 20 and `--ms2_tol_mode` to `intensity_mz`.
- With `--no_ms2_auto_calib` they fall back to 10 ppm and `fixed`, unless you set them explicitly.
- `--no_tP_decoy_channel` also turns off sibling scores and implied-RT features.
- The resolved values are written to `outputs/config.json`, so a new run's config reproduces it exactly.
- A `config.json` from an older run does not list the new options, so rerunning it uses the new defaults (features on).

---

## 6. Output files

Same as before, plus:

| file | when | contents |
|---|---|---|
| `tP_decoy_check.json` | timePlex, unless `--no_tP_decoy_channel` | tP_decoy channel index, tP_decoy target rows, rows of in-sample precursors, rows above the 1% cut, `tP_decoy_rate`, real-channel IDs at 1% |
| `first_search/ms2_calibration.tsv` + `.png` | calibration on | which error terms were kept, with their held-out SDs |
| `first_search/ms2_calibration_pairs.parquet` | calibration on | the fragment–peak pairs used for the fit (~5 MB) |
| `first_search/ms2_tolerance_curve.tsv` + `.png` | calibration on | the learned per-peak window by intensity |
| column `split_own_frac` in the results | with `--split_win` | the share of the precursor's isotope envelope in its own window (section 9) |

---

## 7. Flag-parsing pitfalls

**MS1 requirement**
- This branch has `--require_ms1`, off by default: a candidate does not need an MS1 peak. Passing `--require_ms1` requires one.
- The timePlex beta had `--no_ms1_req` instead, with the opposite default (an MS1 peak was required unless the flag was passed). The IO benchmark was searched without the requirement, which is the default here.
- `--no_ms1_req` is not accepted in this branch.

**Older default-on options where both spellings turn the option OFF:**
- `--ms2_channel_unique` / `--no_ms2_channel_unique`
- `--ms2_prescoring` / `--no_ms2_prescoring`
- `--ms2_areas` / `--no_ms2_areas`
- `--rt_norm` / `--no_rt_norm`
- `--rt_norm_two_stage` / `--no_rt_norm_two_stage`
- `--ms2_weighted_common_apex`, `--unfiltered_quant`

Pass none of these unless you want the option off.

**`-r` and `-f`** (`use_rt`, `use_features`) had no effect on the search and are removed in this branch.

The switches of the new features don't have this problem: `--X` is a harmless no-op and `--no_X` turns it off.

---

## 8. Inherited from the timePlex beta (unchanged)

On by default:
- per-channel RT-dependent quant normalization (`--rt_norm`, `loess_cap`, two-stage);
- channel-unique MS2 quant (`--ms2_channel_unique`);
- MS2 prescoring;
- MS2 areas (±1 adjacent scan);
- proportional splitting of shared fragments (`--ms2_shared_frags proportional`);
- weighted common apex;
- unfiltered quant.

Opt-in:
- `--ms1_fwhm`: Gaussian fit of the MS1 elution profile, used in the timePlex command;
- `--reqminTimeOffset --minTimeOffset X`: for runs where a time channel exists only late in the gradient.

---

## 9. Split-window on this branch

- **It is off unless `--split_win` is given.** It needs `--iso` and non-overlapping isolation windows, and is not built for ion-mobility data; otherwise the search logs a warning and runs without it. Windows count as overlapping when they share more than 0.05 Th, so it does not apply to the single-cell method of section 4.7, whose 40 variable windows overlap by 0.5 Th.
- **How much it has to work on depends on the window width.** For the precursors of that single-cell run, the window holding the monoisotopic peak leaves out 1.6% of the isotope envelope on average. With contiguous 2 Th windows it would leave out 21.6%.
- **It costs about twice the main-search time.** A 90 Th slice of an Astral run with 2 Th windows took about 2 h plain and 4 h with `--split_win` at 8 threads.
- **What it gives on a multiplexed Astral run** (9 tags × 3 time channels, 2 Th windows, m/z 630 to 720 slice): precursors at 1% FDR 115,020 → 116,863 (+1.6%), tP_decoy rate 1.02% → 0.86%; against the known spike-in, `coeff_ChannelUnique` has 3.8% lower error and a 3.7% narrower human ratio spread than the plain search. On the 1 ng Astral runs: label-free 66,676 → 69,311, `new_tag` 68,414 → 72,428, both with `--split_win --ms1_envelope`.
- **Output:** `coeff_ChannelUnique` and the area and common-apex coefficients are divided by `split_own_frac`, so they describe the whole precursor.

Details and measurements: [SPLITWIN_NOTES.md](SPLITWIN_NOTES.md).

---

## 10. What changed in the code

**New modules**
- `src/ms2_calibration.py`: MS2 m/z calibration and per-peak windows.
- `src/tP_decoy.py`: the decoy time channel, its weight, sibling scores, and tP_decoy rate reporting.
- `src/timeplex_implied.py`: MS1 apex, isotope and implied-RT features, and their time windows.

**Changed modules**
- `src/run_jmod.py`
- `src/fdr_analysis.py`: second scoring pass, tP_decoy negatives
- `src/spectral_fitting.py` and `src/fragment_correlation.py`: per-peak windows
- `src/rt_alignment.py`: first-search tolerance, PSMs kept for calibration, the per-channel peak width
- `src/ms2_prescoring.py`, `src/ms2_xchannel_lib.py`, `src/ms2_unique_quant.py`: tP_decoy rows are never siblings; own-window peaks with `--split_win`
- `src/split_windows.py`: MS2 refits put on the whole precursor
- `src/config.py` and `src/default_dict.py`: defaults and `--no_` switches
- `src/run_jmod_from_GUI.py`: a loaded JSON with a feature off becomes `--no_X`

**Tests:** `pytest tests`: see the count in the commit message. New test files: `tests/test_tP_decoy.py`, `tests/test_default_switches.py`, `tests/test_ms1_isotope_features.py`, `tests/test_feature_rt_windows.py`, `tests/test_ms2_core_tol.py`.

---

## 11. Limits and open points

- **Not checked:** ion-mobility data, SILAC, the GUI.
- **`--lib_int_tune`** (experimental, label-free): accepted, logs a warning and does nothing. The library is prepared once for all runs before any search, so a per-run re-weighting has no place to go.
- **Test mode on timePlex** needs an RT window with channel-0 IDs, for example `--test_rt_min 20 --test_rt_max 50 --test_mz_max 900`. With the default 0 to 10 min window, the timePlex fit fails.
- **Run time** is higher than the timePlex beta's, about +50% for timePlex and about 2× for 9-plex under the benchmark load.
- **Threads.** On an 18-core machine the main search kept about 3 cores busy with `-t 12`; its threads spend most of their time waiting on one another. Two searches side by side took about 1.2 times as long each as one alone.
- **Memory.** A single-cell search with 27 channels and 2.5 million library precursors peaked at about 105 GB in the first search and 50 to 90 GB in scoring.
- **The weight and the isotope features were measured offline only.** The full searches run so far have both on; there is no pair of full searches that differs in one of them alone.
- **The MS1 apex features do not separate targets from decoys on the single-cell run.** An MS1 peak is found at the apex in 42.3% of target rows and 41.1% of decoy rows, with any choice of windows. On the bulk run it is 38.7% against 22.0%.
- **Thin flanks when the implied RT is less precise than the peak is wide.** On the single-cell run the spread of own-minus-sibling RT error is 0.09 to 0.11 min against peaks of 0.03 min. The centre of the implied-RT features is then that spread, and the flanks are a 3-scan band just outside it. The rule was left as it is.
- **Single-cell timePlex: early-gradient precursors are searched at guessed times.** The per-channel RT curves are fitted on peptides seen in every time channel. On a single-cell run the early gradient has too few of them, so the curve there is an extrapolation. Precursors with library RT below that range are searched at guessed times, and the sibling and implied-RT features still carry some through (about 4% of reported rows on one run; the timePlex beta reports calls in the same region). A fix is in testing and is not in this branch.
- **MS2 window width is a trade-off** (section 3.1): k = 3.5 was chosen between k = 3 and k = 4 on one Orbitrap 9-plex and one Astral 3 × 9-plex run; it has not been entrapment-checked on its own.
- **Open from the merge:** the choice of reported scan (`--apex_scan`, section 3.8), the channel q-value on plexDIA × timePlex (with the decoy tag channel it keeps far fewer precursors than on plexDIA alone), and the sensitivity of a 9-plex search to the per-channel RT sigmas.
