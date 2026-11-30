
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

import copy
import subprocess
import numpy as np
from mzmlpy import Mzml
from mzmlpy.constants import SpectrumMSAccession, TimeUnitAccession
import os
import matplotlib.pyplot as plt
import re
import pickle
from src.logger import logger
import peppy_sage as ps

# Peak-array dtypes for Spectrum, all float32. m/z at f32 carries 0.06 ppm
# quantization (24-bit mantissa), 100-300x finer than the 3-20 ppm matching
# tolerances, and matches peppy_sage's Rust index (f32 internally) so
# ps.core.Spectrum borrows the buffers zero-copy instead of copying every
# scan. Intensity and mobility likewise: a timsTOF .d run can hold >1e9 peak
# entries after IM-band denormalization, where each float64 array costs ~9 GB
# (1/K0 spans ~0.7-1.3 against IM tolerances of ~1e-2; intensities are used
# relatively). Sum intensities with ``dtype=np.float64`` to keep float32
# accumulation error out of TIC-style reductions.
PEAK_MZ_DTYPE = np.float32
PEAK_INT_DTYPE = np.float32
PEAK_MOB_DTYPE = np.float32


# NB this may not work for all mzml files!!!
class Spectrum:

    def __init__(self,scan=None,raw_scan=None):
        self.id = None
        self.level=None
        self.RT=None
        self.mz=None
        self.intens=None
        self.mobility=None
        self.collision_energy = None
        self.TIC=None
        self.isolation_window = None
        self.im_lo = None
        self.im_hi = None

        if scan:
            self.get_vals(scan)
        if raw_scan:
            self.get_vals_raw(raw_scan)

    def get_vals(self,scan):
        # extract values from mzml spectrum
        self.id = scan["id"]
        self.scan_num = int(re.search("scan=(\d+)",self.id)[1])
        self.level=scan["ms level"]
        self.RT = scan['scanList']['scan'][0]["scan start time"]
        self.injection_time = 1.0
        if "ion injection time" in scan["scanList"]["scan"][0]:
            self.injection_time = scan["scanList"]["scan"][0]["ion injection time"]/1000 # assume milliseconds
        # Normalized to the peak dtypes at ingest, as the .d reader already does,
        # so every path hands downstream the same types and no consumer has to
        # re-cast (which for a large run means a second copy of every peak).
        self.mz = np.ascontiguousarray(scan["m/z array"], dtype=PEAK_MZ_DTYPE)
        self.intens = np.ascontiguousarray(scan["intensity array"], dtype=PEAK_INT_DTYPE)#/self.injection_time # Normalize by injection time
        self.scanwindow = [scan["scanList"]["scan"][0]["scanWindowList"]["scanWindow"][0][i] for i in ["scan window lower limit","scan window upper limit"]]
        if self.level==2:
            if "collision energy" in scan["precursorList"]["precursor"][0]["activation"]:
                self.collision_energy = scan["precursorList"]["precursor"][0]["activation"]["collision energy"]
            self.isolation_window = scan["precursorList"]["precursor"][0]["isolationWindow"]
            self.prec_mz = self.isolation_window["isolation window target m/z"]
            self.ms1window = self.isolation_window["isolation window target m/z"]+np.array([-1,1])*[self.isolation_window['isolation window lower offset'],self.isolation_window['isolation window upper offset']]
        self.TIC = scan["total ion current"]

    def get_vals_raw(self, raw_scan):
        """Extract values from a Thermo RawFileReader scan (parallel to get_vals).
        Mirrors ProteoWizard's RawFile.cpp: reads MSOrder/MassAnalyzer/precursor info
        from an IScanFilter (built via CreateFilterFromScanEvent on a bulk-fetched
        scan event), not from GetScanEventForScanNumber().GetReaction().
        """
        from ThermoFisher.CommonCore.Data.Business import Scan  # type: ignore
        from ThermoFisher.CommonCore.Data.FilterEnums import MSOrderType, MassAnalyzerType  # type: ignore

        scan_number = raw_scan["scan_number"]
        scan_stats = raw_scan["scan_stats"]
        scan_filter = raw_scan["scan_filter"]
        ms_order = raw_scan["ms_order"]

        self.id = f"scan={scan_number}"
        self.scan_num = scan_number
        self.level = 1 if ms_order == MSOrderType.Ms else 2
        self._is_ftms = scan_filter.MassAnalyzer == MassAnalyzerType.MassAnalyzerFTMS

        self.scanwindow = [scan_stats.LowMass, scan_stats.HighMass]

        if self.level == 2:
            # index into the filter's precursor list the same way pwiz does: i = msOrder - 2
            i = int(ms_order) - 2
            precursor_mz = scan_filter.GetMass(i)
            isolation_width = scan_filter.GetIsolationWidth(i)

            self.collision_energy = scan_filter.GetEnergy(i)
            self.isolation_window = {
                "isolation window target m/z": precursor_mz,
                "isolation window lower offset": isolation_width / 2.0,
                "isolation window upper offset": isolation_width / 2.0,
            }
            self.prec_mz = precursor_mz
            self.ms1window = precursor_mz + np.array([-1, 1]) * [
                isolation_width / 2.0, isolation_width / 2.0,
            ]

        self.TIC = scan_stats.TIC

    def read_file_values_raw(self, raw_file):
        """Per-scan file reads deferred from get_vals_raw: RT, injection time,
        and peak arrays. Runs on a worker thread with its own reader instance —
        peak data dominates .raw load time and pythonnet releases the GIL
        during .NET calls, so N readers over disjoint scan ranges parallelize
        the (network) I/O.
        """
        from ThermoFisher.CommonCore.Data.Business import Scan  # type: ignore

        scan_number = self.scan_num
        # Minutes, as RawFileReader gives it.  TODO: harmonize retention time
        # units across vendors (see _VENDOR_RT_UNITS)
        self.RT = raw_file.RetentionTimeFromScanNumber(scan_number)

        trailer = raw_file.GetTrailerExtraInformation(scan_number)
        self.injection_time = 1.0
        for label, value in zip(trailer.Labels, trailer.Values):
            if "Ion Injection Time" in label:
                self.injection_time = float(value) / 1000  # assume milliseconds
                break

        # Centroiding: FTMS uses vendor centroid stream; everything else (including
        # Astral) falls through to Scan.ToCentroid, exactly mirroring pwiz's getMassList.
        centroid_stream = raw_file.GetCentroidStream(scan_number, True) if self._is_ftms else None

        if centroid_stream is not None and centroid_stream.Length > 0:
            self.mz = np.array(list(centroid_stream.Masses), dtype=PEAK_MZ_DTYPE)
            self.intens = np.array(list(centroid_stream.Intensities), dtype=PEAK_INT_DTYPE)
        else:
            scan = Scan.FromFile(raw_file, scan_number)
            # pwiz guard: degenerate scans get an empty spectrum, not an exception
            if scan.SegmentedScanAccess.Positions.Length == 0 or scan.ScanStatistics.BasePeakIntensity == 0:
                self.mz = np.array([], dtype=PEAK_MZ_DTYPE)
                self.intens = np.array([], dtype=PEAK_INT_DTYPE)
            else:
                centroided = Scan.ToCentroid(scan)
                self.mz = np.array(list(centroided.SegmentedScanAccess.Positions), dtype=PEAK_MZ_DTYPE)
                self.intens = np.array(list(centroided.SegmentedScanAccess.Intensities), dtype=PEAK_INT_DTYPE)

    def closest_peak(self, target_mz):
        """
        Find the index and m/z of the peak closest to the target m/z.
        Assumes self.mz is sorted.

        Parameters
        ----------
        target_mz : float
            The m/z value to match.

        Returns
        -------
        closest_idx : int
            Index of the closest peak in self.mz
        closest_mz : float
            m/z value of the closest peak
        intensity : float
            Intensity of the closest peak
        """
        mz_array = self.mz
        idx = np.searchsorted(mz_array, target_mz)

        if idx == 0:
            closest_idx = 0
        elif idx >= len(mz_array):
            closest_idx = len(mz_array) - 1
        else:
            before = mz_array[idx - 1]
            after = mz_array[idx]
            if abs(target_mz - before) <= abs(target_mz - after):
                closest_idx = idx - 1
            else:
                closest_idx = idx

        return closest_idx, mz_array[closest_idx], self.intens[closest_idx]

    def peak_list(self):
        return(np.array([self.mz,self.intens]))

    def to_rust_spectrum(self):
        #proton_mass = 1.0072764
        rs = ps.core.Spectrum(id=self.id,
                              file_id=0, # placeholder
                              scan_start_time=self.RT,
                              mz_array=self.mz,#[mz - proton_mass for mz in self.mz],
                              intensity_array=self.intens,
                              precursors=[
                                  ps.core.Precursor(self.prec_mz,
                                                    1, # will sweep whole window in WWA mode
                                                    (-1*self.isolation_window['isolation window lower offset'],
                                                    self.isolation_window['isolation window upper offset'])
                                                    )
                                  ],
                              total_ion_current=self.TIC,
                              # None for data with no mobility dimension (e.g. mzML);
                              # peppy_sage treats that as the no-mobility case.
                              mobility_array=self.mobility,
                              )
        return rs

    @staticmethod
    def extract_scannum(scanname):
        return int(re.search("scan=(\d+)", scanname)[1])

    
# Source file formats in an mzML's fileDescription, and the retention time unit
# JMod reads that vendor's data in: Thermo .raw in minutes (RawFileReader),
# Bruker .d in seconds (analysis.tdf).
# TODO: harmonize retention time units across vendors (one unit for all input).
_VENDOR_RT_UNITS = {
    "MS:1000563": "minute",  # Thermo RAW format
    "MS:1000768": "minute",  # Thermo nativeID format
    "MS:1002817": "second",  # Bruker TDF format
    "MS:1002818": "second",  # Bruker TDF nativeID format
}
_TIME_UNIT_NAMES = {
    TimeUnitAccession.SECOND: "second",
    TimeUnitAccession.MINUTE: "minute",
}


def _mzml_rt_unit(run):
    """The retention time unit JMod reads this mzML's source vendor in, or
    None when the source is not Thermo or Bruker."""
    description = run.file_description
    for source in (description.source_files if description is not None else ()):
        for accession, unit in _VENDOR_RT_UNITS.items():
            if source.has_cv_param(accession):
                return unit
    return None


def _scan_start_time(scan, rt_unit):
    """A scan's start time in *rt_unit* ("minute" or "second"), or as the file
    records it when *rt_unit* is None."""
    param = scan.get_cv_param(SpectrumMSAccession.SCAN_START_TIME)
    value = scan.cv_float(SpectrumMSAccession.SCAN_START_TIME)
    if param is None or value is None or rt_unit is None:
        return value
    if _TIME_UNIT_NAMES.get(param.unit_accession) == rt_unit:
        return value
    seconds = scan.rt  # mzmlpy converts any recorded time unit to seconds
    return seconds / 60 if rt_unit == "minute" else seconds


def _mzml_scans(mzml_file):
    """The spectra of an mzML file, as dicts with the keys and nesting
    Spectrum.get_vals reads (pyteomics' layout).

    Read with mzmlpy, which needs no lxml: lxml would turn the GIL back on.
    Scan start time is in the unit of the instrument the file was converted
    from (see _mzml_rt_unit).
    """
    with Mzml(mzml_file) as run:
        rt_unit = _mzml_rt_unit(run)
        for spec in run.spectra:
            scan = spec.scans[0]
            window = scan.scan_windows[0]
            entry = {
                "scan start time": _scan_start_time(scan, rt_unit),
                "scanWindowList": {"scanWindow": [{
                    "scan window lower limit": window.lower_mz,
                    "scan window upper limit": window.upper_mz,
                }]},
            }
            if scan.ion_injection_time is not None:
                entry["ion injection time"] = scan.ion_injection_time  # milliseconds
            out = {
                "id": spec.id,
                "ms level": spec.ms_level,
                "scanList": {"scan": [entry]},
                "m/z array": spec.mz,
                "intensity array": spec.intensity,
                "total ion current": spec.total_ion_current,
            }
            if spec.ms_level == 2:
                precursor = spec.precursors[0]
                activation = precursor.activation
                window = precursor.isolation_window
                out["precursorList"] = {"precursor": [{
                    "activation": ({"collision energy": activation.collision_energy}
                                   if activation is not None and activation.collision_energy is not None else {}),
                    "isolationWindow": {
                        "isolation window target m/z": window.isolation_mz,
                        "isolation window lower offset": window.lower_offset,
                        "isolation window upper offset": window.upper_offset,
                    },
                }]}
            yield out


# Split MS1: a method that measures the precursor range in several MS1 scans per
# cycle, each over its own m/z range (e.g. 480-665 then 665-920), is read as one
# full-range MS1 scan per cycle, so everything downstream sees the usual one MS1
# per cycle.


def _window_key(spec):
    """An MS1 scan's scan window as a hashable (lower, upper) m/z pair."""
    return (round(float(spec.scanwindow[0]), 4), round(float(spec.scanwindow[1]), 4))


def _split_ms1_ranges(windows):
    """The m/z range each split-MS1 window contributes to the merged scan, as
    {window: (lower, upper)}, or None when the windows can't be merged.

    Each window keeps only its own scan window, since transmission outside it
    is not reliable.  Windows that touch or leave a gap between them are kept
    whole.  Overlapping windows are not supported: they are cut at the middle of
    each overlap, so every m/z comes from exactly one scan, with a warning.  A
    window inside another can't be cut that way, and nothing is merged.
    """
    ordered = sorted(windows)
    cuts = []
    for (lo_a, hi_a), (lo_b, hi_b) in zip(ordered, ordered[1:]):
        if lo_b < hi_a:
            if hi_b <= hi_a:
                logger.warning(f"MS1 scan window {lo_b}-{hi_b} lies inside {lo_a}-{hi_a}; "
                               f"nested MS1 windows are not supported, MS1 scans are not merged")
                return None
            cut = (lo_b + hi_a) / 2
            logger.warning(f"MS1 scan windows {lo_a}-{hi_a} and {lo_b}-{hi_b} overlap; overlapping "
                           f"MS1 windows are not supported, the overlap is split at m/z {cut:.4f}")
        else:
            cut = None      # touching or apart: each keeps its whole window
        cuts.append(cut)
    ranges = {}
    for i, (lo, hi) in enumerate(ordered):
        lower = lo if i == 0 or cuts[i - 1] is None else cuts[i - 1]
        upper = hi if i == len(ordered) - 1 or cuts[i] is None else cuts[i]
        ranges[(lo, hi)] = (lower, upper)
    return ranges


def _trim_to(spec, lower, upper, include_upper):
    """*spec*'s peaks within [lower, upper) ([lower, upper] with include_upper)."""
    keep = (spec.mz >= lower) & ((spec.mz <= upper) if include_upper else (spec.mz < upper))
    return spec.mz[keep], spec.intens[keep]


def _merged_ms1_scans(ms1scans):
    """The MS1 scans with each cycle's split-MS1 scans merged into one.

    *ms1scans* in acquisition order.  When they record more than one scan
    window, consecutive scans are grouped
    into cycles, a new cycle starting when a window repeats, and each cycle's
    scans become one scan: every scan contributes only the peaks inside its own
    m/z range (_split_ms1_ranges), and the merged scan takes the first scan's
    id, scan number and retention time, so it is a real scan of the file.  A
    cycle missing a window (at the ends of the run) keeps its scans, each
    trimmed to its own range.  Returns (scans, n_merged): the input list
    unchanged and 0 when there is nothing to merge.
    """
    if len(ms1scans) < 2:
        return ms1scans, 0
    windows = list(dict.fromkeys(_window_key(s) for s in ms1scans))
    if len(windows) == 1:
        return ms1scans, 0
    ranges = _split_ms1_ranges(windows)
    if ranges is None:
        return ms1scans, 0
    top = max(windows)

    def piece(spec):
        lower, upper = ranges[_window_key(spec)]
        return _trim_to(spec, lower, upper, include_upper=_window_key(spec) == top)

    def finish(group):
        if len(group) < len(windows):
            for spec in group:
                spec.mz, spec.intens = piece(spec)
            return group, 0
        pieces = [piece(s) for s in sorted(group, key=_window_key)]
        merged = copy.copy(group[0])
        merged.mz = np.concatenate([p[0] for p in pieces]).astype(PEAK_MZ_DTYPE, copy=False)
        merged.intens = np.concatenate([p[1] for p in pieces]).astype(PEAK_INT_DTYPE, copy=False)
        order = np.argsort(merged.mz, kind="stable")
        merged.mz, merged.intens = merged.mz[order], merged.intens[order]
        merged.scanwindow = [min(w[0] for w in windows), max(w[1] for w in windows)]
        merged.TIC = sum(s.TIC for s in group if s.TIC is not None)
        return [merged], 1

    out, n_merged, group, seen = [], 0, [], set()
    for spec in ms1scans:
        key = _window_key(spec)
        if key in seen:
            scans, n = finish(group)
            out.extend(scans); n_merged += n
            group, seen = [], set()
        group.append(spec)
        seen.add(key)
    scans, n = finish(group)
    out.extend(scans); n_merged += n
    logger.info(f"Split MS1: {len(windows)} MS1 scan windows "
                f"({', '.join(f'{lo:g}-{hi:g}' for lo, hi in sorted(windows))}); merged "
                f"{len(ms1scans)} MS1 scans into {len(out)} ({n_merged} full cycles, "
                f"{len(out) - n_merged} scans from incomplete cycles)")
    return out, n_merged


class SpectrumFile:

    def __init__(self, mzml_file=None, raw_file=None):
        self.filename = None
        self.ms2_to_ms1_map = None
        self._ms2_flat = None
        self.has_ion_mobility = False

        if mzml_file:
            self.load_spectra(mzml_file)
        elif raw_file:
            self.load_spectra_raw(raw_file)

    def flatten_ms2_peaks(self):
        """Return the MS2 peaks as CSR-style flat arrays, built at most once.

        Returns ``(peak_mz, peak_int, peak_mob, offsets)``, where scan ``i``'s peaks
        are ``peak_mz[offsets[i]:offsets[i+1]]``. ``peak_mob`` is zero-length when the
        data has no ion mobility (e.g. mzML); callers must gate on that before using
        it. Consumers that need float64 should upcast the slice they actually touch.

        This does not merely copy: as each scan is written into the flat buffer, that
        scan's ``mz`` / ``intens`` / ``mobility`` are repointed at the corresponding
        *views*, dropping the last reference to the standalone per-scan arrays. Peak
        extra memory is therefore one scan, not a second copy of the run — which for a
        timsTOF .d holding ~1e9 MS2 peak entries is the difference between ~19 GB and
        an OOM kill. Values, dtypes and shapes are unchanged, so the repointing is
        invisible to every other consumer of ``ms2scans``.

        The result is cached on the instance; the first caller pays for it. Not
        safe to call concurrently from multiple threads on the same instance.
        """
        if self._ms2_flat is not None:
            return self._ms2_flat

        scans = self.ms2scans
        n = len(scans)
        lengths = np.fromiter((len(s.mz) for s in scans), dtype=np.int64, count=n)
        offsets = np.zeros(n + 1, dtype=np.int64)
        if n:
            np.cumsum(lengths, out=offsets[1:])
        total = int(offsets[-1])

        peak_mz = np.empty(total, dtype=PEAK_MZ_DTYPE)
        peak_int = np.empty(total, dtype=PEAK_INT_DTYPE)
        has_mob = n > 0 and getattr(scans[0], "mobility", None) is not None
        peak_mob = np.empty(total if has_mob else 0, dtype=PEAK_MOB_DTYPE)

        for i, s in enumerate(scans):
            off = int(offsets[i])
            ln = int(lengths[i])
            end = off + ln
            if ln:
                peak_mz[off:end] = s.mz
                peak_int[off:end] = s.intens
                if has_mob and getattr(s, "mobility", None) is not None:
                    peak_mob[off:end] = s.mobility
            # Adopt views; the per-scan arrays are released here.
            s.mz = peak_mz[off:end]
            s.intens = peak_int[off:end]
            if has_mob and getattr(s, "mobility", None) is not None:
                s.mobility = peak_mob[off:end]

        self._ms2_flat = (peak_mz, peak_int, peak_mob, offsets)
        return self._ms2_flat

    def load_spectra(self,mzml_file):
        self.filename = mzml_file
        
        # this may need to be optimised better and probably should be in the init block
        self.scan_pos = {}
        self.ms1scans = []
        self.ms2scans = []
        self.ms1_by_id = {}
        self.ms2_by_id = {}

        for scan in _mzml_scans(mzml_file):
            if scan["ms level"] == 1:
                spec = Spectrum(scan)
                idx = len(self.ms1scans)
                self.ms1scans.append(spec)
                self.ms1_by_id[spec.scan_num] = idx
                self.scan_pos[spec.scan_num] = [scan["ms level"],len(self.ms1scans)-1]
            if scan["ms level"] == 2:
                spec = Spectrum(scan)
                idx = len(self.ms2scans)
                self.ms2scans.append(spec)
                self.ms2_by_id[spec.scan_num] = idx
                self.scan_pos[spec.scan_num] = [scan["ms level"],len(self.ms2scans)-1]

        self.merge_split_ms1()
        self.build_ms2_to_ms1_map()

    def load_spectra_raw(self, raw_file):
        """Load Thermo .raw data via the RawFileReader .NET SDK (parallel to load_spectra)."""
        from ThermoFisher.CommonCore.RawFileReader import RawFileReaderAdapter  # type: ignore
        from ThermoFisher.CommonCore.Data.Business import Device  # type: ignore
        from ThermoFisher.CommonCore.Data.FilterEnums import MSOrderType  # type: ignore

        self.filename = raw_file

        self.scan_pos = {}
        self.ms1scans = []
        self.ms2scans = []
        self.ms1_by_id = {}
        self.ms2_by_id = {}

        # FileFactory does not throw on a missing/locked/corrupt file; it
        # returns a reader with IsError set. A truncated file can also open
        # cleanly and list an MS device, then fail in SelectInstrument with an
        # opaque "Instrument index not available" error. Turn all of these
        # into one readable IOError.
        reader = RawFileReaderAdapter.FileFactory(raw_file)
        problem = None
        if reader.IsError or not reader.IsOpen:
            if not os.path.isfile(raw_file):
                problem = "file not found"
            elif os.path.getsize(raw_file) == 0:
                problem = "file is empty"
            else:
                thermo_msg = reader.FileError.ErrorMessage.strip().splitlines() if reader.IsError else []
                problem = "file could not be opened; it may be corrupt or truncated"
                if thermo_msg:
                    problem += f". Thermo: {thermo_msg[0]}"
        elif reader.GetInstrumentCountOfType(Device.MS) < 1:
            problem = "file contains no MS data; it may be corrupt or truncated"
        else:
            try:
                reader.SelectInstrument(Device.MS, 1)
            except Exception as e:  # .NET exceptions surface as Python exceptions
                problem = ("MS data could not be read; the file may be corrupt or truncated. "
                           f"Thermo: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}")
        if problem:
            if reader.IsOpen and not reader.IsError and reader.InAcquisition:
                problem += " (the file is still being acquired)"
            reader.Dispose()
            raise IOError(f"Could not read Thermo .raw file {raw_file}: {problem}")

        try:
            first_scan = reader.RunHeaderEx.FirstSpectrum
            last_scan = reader.RunHeaderEx.LastSpectrum

            # Scan events are fetched in bulk: GetFilterForScanNumber reads
            # each scan-event record with one random file access, which on a
            # network mount costs several ms per scan (~90% of load time for
            # a large run). GetScanEvents reads the same records in one
            # sequential pass; CreateFilterFromScanEvent is in-memory and
            # yields the same IScanFilter.
            chunk_size = 50000
            for chunk_first in range(first_scan, last_scan + 1, chunk_size):
                chunk_last = min(chunk_first + chunk_size - 1, last_scan)
                events = reader.GetScanEvents(chunk_first, chunk_last)
                n_expected = chunk_last - chunk_first + 1
                if len(events) != n_expected:
                    raise IOError(
                        f"GetScanEvents({chunk_first}, {chunk_last}) returned "
                        f"{len(events)} events, expected {n_expected}: scan "
                        f"numbers would misalign")

                for i in range(n_expected):
                    scan_number = chunk_first + i
                    event = events[i]
                    ms_order = event.MSOrder
                    if ms_order not in (MSOrderType.Ms, MSOrderType.Ms2):
                        continue
                    scan_filter = reader.CreateFilterFromScanEvent(event)

                    raw_scan = {
                        "scan_number": scan_number,
                        "scan_stats": reader.GetScanStatsForScanNumber(scan_number),
                        "scan_filter": scan_filter,
                        "ms_order": ms_order,
                    }

                    if ms_order == MSOrderType.Ms:
                        spec = Spectrum(raw_scan=raw_scan)
                        idx = len(self.ms1scans)
                        self.ms1scans.append(spec)
                        self.ms1_by_id[spec.scan_num] = idx
                        self.scan_pos[spec.scan_num] = [1, idx]
                    elif ms_order == MSOrderType.Ms2:
                        spec = Spectrum(raw_scan=raw_scan)
                        idx = len(self.ms2scans)
                        self.ms2scans.append(spec)
                        self.ms2_by_id[spec.scan_num] = idx
                        self.scan_pos[spec.scan_num] = [2, idx]
        finally:
            reader.Dispose()

        # Phase 2: RT / injection time / peak arrays, read in parallel. Peak
        # data dominates load time; pythonnet releases the GIL during .NET
        # calls, so worker threads with one reader instance each overlap the
        # per-scan I/O (measured ~3x on a network mount, more on local disk).
        import threading
        from tqdm import tqdm

        all_specs = sorted(self.ms1scans + self.ms2scans, key=lambda s: s.scan_num)
        n_workers = min(12, os.cpu_count() or 4, max(1, len(all_specs)))
        progress = tqdm(total=len(all_specs), desc="Reading spectra", unit="scan",
                        leave=False, miniters=1000)
        errors = []

        def _read_range(specs):
            worker_reader = RawFileReaderAdapter.FileFactory(raw_file)
            try:
                worker_reader.SelectInstrument(Device.MS, 1)
                for spec in specs:
                    spec.read_file_values_raw(worker_reader)
                    progress.update(1)
            except Exception as e:  # noqa: BLE001 - propagated after join
                errors.append(e)
            finally:
                worker_reader.Dispose()

        # Contiguous scan ranges per worker keep each reader's access sequential
        bounds = np.linspace(0, len(all_specs), n_workers + 1, dtype=int)
        threads = [
            threading.Thread(target=_read_range, args=(all_specs[bounds[i]:bounds[i + 1]],))
            for i in range(n_workers)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        progress.close()
        if errors:
            raise errors[0]

        self.merge_split_ms1()
        self.build_ms2_to_ms1_map()

    def merge_split_ms1(self):
        """Merge each cycle's split-MS1 scans into one (see _merged_ms1_scans)
        and drop the merged-away scans from ms1_by_id and scan_pos."""
        merged, n_merged = _merged_ms1_scans(self.ms1scans)
        if not n_merged:
            self.ms1scans = merged
            return
        kept = {s.scan_num for s in merged}
        for spec in self.ms1scans:
            if spec.scan_num not in kept:
                self.scan_pos.pop(spec.scan_num, None)
        self.ms1scans = merged
        self.ms1_by_id = {s.scan_num: i for i, s in enumerate(merged)}
        for i, s in enumerate(merged):
            self.scan_pos[s.scan_num] = [1, i]

    
    def get_by_idx(self,idx):
        level, level_idx = self.scan_pos[idx]
        if level==1:
            return self.ms1scans[level_idx]
        elif level==2:
            return self.ms2scans[level_idx]

    def build_ms2_to_ms1_map(self):
        """Precompute the nearest-RT MS1 scan index for each MS2 scan.

        MS1 is one spectrum per frame (peaks carry per-peak mobility), so the
        pairing is purely nearest-RT; any IM-window restriction is applied later
        at query time using the MS2 band's (im_lo, im_hi). Vectorized over all
        MS2 scans at once (the old per-scan key-miss fallback was O(n_ms2*n_ms1)).
        """
        self._im_bin_to_ms1 = None
        n_ms1 = len(self.ms1scans)
        n_ms2 = len(self.ms2scans)
        ms1_nums = np.array([s.scan_num for s in self.ms1scans])

        if n_ms1 == 0 or n_ms2 == 0:
            self.ms2_to_ms1_map = np.zeros(n_ms2, dtype=int)
            self.ms2_to_ms1_scan_num = (
                ms1_nums[self.ms2_to_ms1_map] if n_ms1 > 0
                else np.zeros(n_ms2, dtype=int))
            return

        ms1_rts = np.array([s.RT for s in self.ms1scans])  # sorted ascending
        ms2_rts = np.array([s.RT for s in self.ms2scans])
        if n_ms1 == 1:
            nearest = np.zeros(n_ms2, dtype=int)
        else:
            pos = np.clip(np.searchsorted(ms1_rts, ms2_rts), 1, n_ms1 - 1)
            left_closer = np.abs(ms2_rts - ms1_rts[pos - 1]) <= np.abs(ms2_rts - ms1_rts[pos])
            nearest = np.where(left_closer, pos - 1, pos).astype(int)

        self.ms2_to_ms1_map = nearest
        self.ms2_to_ms1_scan_num = ms1_nums[nearest]  # parallel array for convenience

    def get_nearest_ms1_for_scan(self, scan_id_or_num):
        """Return the closest MS1 Spectrum to the given MS2 scan (by ID or number)."""
        # Normalize to scan number
        if isinstance(scan_id_or_num, str):
            match = re.search(r"scan=(\d+)", scan_id_or_num)
            if not match:
                raise ValueError(f"Could not parse scan number from ID '{scan_id_or_num}'")
            scan_num = int(match.group(1))
        else:
            scan_num = scan_id_or_num

        if scan_num not in self.ms2_by_id:
            raise KeyError(f"MS2 scan {scan_num} not found")

        ms2_idx = self.ms2_by_id[scan_num]
        ms1_idx = self.ms2_to_ms1_map[ms2_idx]
        return self.ms1scans[ms1_idx]

    def reband_ms1_to_ms2_bands(self, im_tol):
        """Re-band the full-range MS1 frames to mirror the MS2 watershed bands.

        For each distinct MS2 band ``(im_lo, im_hi)`` (taken from ``ms2scans``),
        draw peaks from that band's nearest-RT full-range MS1 frame that fall
        within ``[im_lo - im_tol, im_hi + im_tol]`` and emit a paired MS1 band
        spectrum carrying the *same* ``(im_lo, im_hi)`` key. Peaks are
        denormalized: a peak within ``im_tol`` of two overlapping bands appears
        in each band's MS1 spectrum. Downstream, ``im_bin_ms1`` keyed by
        ``(im_lo, im_hi)`` then resolves each MS2 band to its matching MS1 band.

        Must run after the preliminary search (so ``im_tol`` = the run's fitted
        ``RunState.opt_im_precision`` is known) and before the main search. No-op if MS1 lacks per-peak mobility.
        """
        if len(self.ms1scans) == 0 or len(self.ms2scans) == 0:
            return
        if self.ms1scans[0].mobility is None:
            return  # non-IM data; nothing to band

        # nearest full-range MS1 frame per MS2 scan (RT-based)
        self.build_ms2_to_ms1_map()
        source_ms1 = self.ms1scans

        next_scan = max(max(self.ms1_by_id, default=0),
                        max(self.ms2_by_id, default=0)) + 1

        new_ms1 = []
        new_ms1_by_id = {}
        seen = {}  # (source_idx, im_lo, im_hi) -> None, dedup identical bands
        for ms2_idx, m2 in enumerate(self.ms2scans):
            im_lo = getattr(m2, "im_lo", None)
            if im_lo is None:
                continue
            im_hi = m2.im_hi
            src_idx = int(self.ms2_to_ms1_map[ms2_idx])
            ckey = (src_idx, im_lo, im_hi)
            if ckey in seen:
                continue
            seen[ckey] = None

            base = source_ms1[src_idx]
            if base.mobility is None or base.mz.size == 0:
                continue
            mask = (base.mobility >= im_lo - im_tol) & (base.mobility <= im_hi + im_tol)
            if not mask.any():
                continue  # no MS1 signal in this band; skip (rare)

            b = Spectrum()
            b.scan_num = next_scan
            b.id = f"scan={next_scan}"
            next_scan += 1
            b.level = 1
            b.RT = base.RT
            b.mz = base.mz[mask]            # base.mz is m/z-sorted; mask preserves order
            b.intens = base.intens[mask]
            b.mobility = base.mobility[mask]
            b.TIC = float(b.intens.sum(dtype=np.float64))
            b.injection_time = getattr(base, "injection_time", 1.0)
            b.collision_energy = None
            b.isolation_window = None
            b.im_lo = im_lo
            b.im_hi = im_hi
            b.scanwindow = [float(b.mz[0]), float(b.mz[-1])]

            new_ms1_by_id[b.scan_num] = len(new_ms1)
            new_ms1.append(b)

        if not new_ms1:
            return

        # replace MS1 frames with the banded spectra; refresh maps
        self.scan_pos = {k: v for k, v in self.scan_pos.items() if v[0] != 1}
        self.ms1scans = new_ms1
        self.ms1_by_id = new_ms1_by_id
        for scan_num, idx in new_ms1_by_id.items():
            self.scan_pos[scan_num] = [1, idx]
        self.build_ms2_to_ms1_map()
        logger.info(
            f"Re-banded MS1: {len(new_ms1)} band spectra "
            f"(im_tol={im_tol:.5f}) paired to MS2 watershed bands"
        )



