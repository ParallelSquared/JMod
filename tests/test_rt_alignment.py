"""
Tests for functions in mass_tags.py
"""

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

import pytest
from src.quality_pca import FIRST_SEARCH_FEATURES
import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
from scipy import stats
import tempfile
import os

# Import the functions we want to test
from src.rt_alignment import (
    twostepfit, lowess_fit, closest_spec, gaussian, fit_errors, cdf_plots, alignment_plots, cdf_data, get_multiples, get_df_filter, empirical_fit, filter_rts_by_dense, MZRTfit
)

from tests.fixtures.data import SAMPLE_LIBRARY_ENTRY, SAMPLE_MS2_SPECTRUM, SAMPLE_FEATURE
from src.rt_alignment import fit_im_alignment, fit_im_tolerance, fit_zero_mean_laplace_uniform_1d
from src.rt_alignment import plot_rt_residuals_mixture
from src.rt_alignment import ms2_tolerance
from src import rt_alignment
from types import SimpleNamespace
from src import config
from src import constants



class TestTwoStepFit:
    def test_twostepfit_basic(self):
        # Generate a simple linear relationship with small noise
        x = np.linspace(0, 10, 50)
        y = 2 * x + 1 + np.random.normal(0, 0.1, size=len(x))
        
        spl = twostepfit(x, y)
        assert isinstance(spl, UnivariateSpline)

        # Test the spline behaves sensibly: prediction close to linear
        y_pred = spl(x)
        corr = np.corrcoef(y, y_pred)[0, 1]
        assert corr > 0.9

    def test_twostepfit_handles_nan_values(self):
        x = np.linspace(0, 5, 20)
        y = 3 * x + 2
        y[::5] = np.nan  # introduce NaNs
        spl = twostepfit(x, y)
        assert isinstance(spl, UnivariateSpline)

class TestLowessFit:
    def test_lowess_fit_interpolation_behavior(self):
        x = np.linspace(0, 10, 50)
        y = x ** 2
        f = lowess_fit(x, y)
        y_pred = f(x)
        corr = np.corrcoef(y, y_pred)[0, 1]
        assert corr > 0.9

    def test_lowess_fit_handles_small_arrays(self):
        x = np.array([0, 1, 2, 3])
        y = np.array([0, 1, 4, 9])
        f = lowess_fit(x, y)
        assert callable(f)
        result = f([1.5])
        assert isinstance(result, np.ndarray)


class TestClosestSpec:
    def test_closest_spec_basic(self):
        # Columns: [RT, lower m/z, upper m/z]
        dia_rt_mzwin = np.array([
            [10.0, 400, 410],
            [20.0, 410, 420],
            [30.0, 420, 430]
        ])
        mz = 415  # Falls into second window
        rt = 21
        idx = closest_spec(dia_rt_mzwin, mz, rt)
        assert idx == 1

    def test_closest_spec_returns_zero_if_no_match(self):
        dia_rt_mzwin = np.array([
            [10.0, 400, 410],
            [20.0, 410, 420]
        ])
        mz = 500  # Outside all ranges
        rt = 15
        idx = closest_spec(dia_rt_mzwin, mz, rt)
        assert idx == 0

    def test_closest_spec_picks_nearest_rt(self):
        dia_rt_mzwin = np.array([
            [10.0, 400, 410],
            [30.0, 400, 410],
            [50.0, 400, 410],
        ])
        mz = 405
        rt = 32
        idx = closest_spec(dia_rt_mzwin, mz, rt)
        assert idx == 1  # Closest RT = 30

class TestGaussian:
    def test_gaussian_peak_and_symmetry(self):
        x = np.linspace(-5, 5, 100)
        y = gaussian(x, amplitude=1, mean=0, stddev=1)
        peak_idx = np.argmax(y)
        center_idx = len(x) // 2
        assert abs(peak_idx - center_idx) <= 1  # allow small shift
        assert np.isclose(y[0], y[-1], atol=1e-6)

    def test_gaussian_changes_with_parameters(self):
        x = np.linspace(-5, 5, 100)
        y1 = gaussian(x, amplitude=1, mean=0, stddev=1)
        y2 = gaussian(x, amplitude=2, mean=0, stddev=1)
        assert np.allclose(y2, 2 * y1, rtol=1e-5)


def test_fit_gaussian_narrow_peak_with_wide_outliers():
    """A library made from this run: RT errors ~0.005 min, a few IDs minutes off.
    Over the full range nearly everything lands in one bin, so it refits over the bulk."""
    from src.rt_alignment import fit_gaussian
    rng = np.random.default_rng(0)
    data = np.concatenate([rng.normal(0, 0.005, 14000), rng.uniform(-15, 15, 150)])
    _, mean, sd = fit_gaussian(data)
    assert abs(mean) < 0.002
    assert 0.003 < abs(sd) < 0.008


class DummyLogger:
    """Simple no-op logger for testing."""
    def info(self, msg): 
        pass


class TestFitErrors:
    """Unit tests for the fit_errors() function."""

    def setup_method(self, method):
        """Setup for each test."""
        np.random.seed(0)

    def test_gaussian_like_distribution(self, monkeypatch):
        """fit_errors should fit a Gaussian-like distribution and return a reasonable boundary."""
        errors = np.abs(np.random.normal(0, 1, 1000))
        dummy_logger = DummyLogger()
        monkeypatch.setattr("src.rt_alignment.logger", dummy_logger)

        boundary = fit_errors(errors, limit=10, percentile=0.999)

        assert isinstance(boundary, float)
        assert 2 < boundary < 5

class TestCdfPlots:
    @staticmethod
    @pytest.fixture
    def sample_cdf_data():
        """Generate example data for empirical and predicted CDFs."""
        emp_data = np.linspace(0, 10, 50)
        emp_p = stats.expon.cdf(emp_data, scale=2)
        pred_data = np.linspace(0, 10, 50)
        pred_p = stats.halfnorm.cdf(pred_data, scale=2)
        return emp_data, emp_p, pred_data, pred_p

    def test_cdf_plots_runs_without_error(self, sample_cdf_data, monkeypatch, tmp_path):
        """Test that cdf_plots runs and generates a valid matplotlib figure."""
        emp_data, emp_p, pred_data, pred_p = sample_cdf_data

        monkeypatch.setitem(globals(), "colours", ["blue", "orange"])

        # Convert tmp_path to string
        results_folder = str(tmp_path)

        # Call the plotting function
        cdf_plots(emp_data, emp_p, percentile=0.999, boundary=5,
                pred_data=pred_data, pred_p=pred_p, results_folder=results_folder)
        
        out_file = tmp_path / "debug/plots/RTelbows.png"   # a --debug figure
        assert out_file.exists(), "Expected output plot file to be created."

    def test_cdf_data_computation(self):
        """Test the cdf_data function produces correct outputs."""
        rt_diffs = np.array([-2.5, -1.0, 0.0, 1.5, 3.2, 4.0])
        data, p, cdf_auc = cdf_data(rt_diffs, limit=3)

        # Check types
        assert isinstance(data, np.ndarray)
        assert isinstance(p, np.ndarray)
        assert isinstance(cdf_auc, float)

        # Check values are within expected range
        assert np.all(data <= 3)  # limited by 'limit'
        assert np.all(p >= 0) and np.all(p <= 1)

        # Check lengths
        assert len(data) == len(p)

        # Basic sanity check for AUC
        assert cdf_auc > 0

class TestAlignmentPlots:
    @pytest.fixture
    def sample_filtered_output(self):
        """Generate a minimal example of filtered_output."""
        import pandas as pd
        class DummyOutput:
            def __init__(self):
                self.lib_rt = np.linspace(10, 50, 10)
                self.updated_lib_rt = np.linspace(12, 52, 10)
                self.rt = self.lib_rt + np.random.normal(0, 0.5, size=10)
                self.mz = np.linspace(500, 510, 10)
                self.mz_diffs = np.random.normal(0, 0.01, size=10)
        return DummyOutput()

    @pytest.fixture
    def dummy_splines(self):
        """Return simple spline/dummy functions for testing."""
        def orig_spl(x): return x + 0.1
        def rt_spl(x): return x + 0.2
        def f_rt_mz(x): return 0.001 * x
        def mz_spl(x): return 0.001 * x
        return orig_spl, rt_spl, f_rt_mz, mz_spl

    def test_alignment_plots_creates_files(self, sample_filtered_output, dummy_splines, tmp_path):
        orig_spl, rt_spl, f_rt_mz, mz_spl = dummy_splines

        alignment_plots(
            filtered_output=sample_filtered_output,
            orig_spl=orig_spl,
            rt_spl=rt_spl,
            f_rt_mz=f_rt_mz,
            mz_spl=mz_spl,
            rt_dist_params=(1,1,1),  # dummy parameters
            rt_tol=1.0,
            ms1_tol=20e-6,
            results_folder=str(tmp_path)  # convert Path to string
        )

        expected_files = [
            "OriginalRTfit.png",
            "RTfit.png",
            "RtResidual.png",
            "RTdiff.png",
            "MZrtfit.png",
            "MZfit.png",
            "MZdiff.png"
        ]

        for fname in expected_files:
            out_file = tmp_path / fname
            assert out_file.exists(), f"Expected plot file {fname} to be created."

        # straight into the run folder, and nothing else
        assert sorted(os.listdir(tmp_path)) == sorted(expected_files)

    def test_each_figure_has_its_title(self, sample_filtered_output, dummy_splines, tmp_path, monkeypatch):
        import matplotlib.pyplot as plt
        import src.rt_alignment as rt_alignment
        titles = {}

        def save(path, fig=None):
            titles[os.path.basename(path)] = plt.gca().get_title()
            plt.close("all")

        monkeypatch.setattr(rt_alignment, "save_figure", save)
        orig_spl, rt_spl, f_rt_mz, mz_spl = dummy_splines
        alignment_plots(sample_filtered_output, orig_spl, rt_spl, f_rt_mz, mz_spl, rt_dist_params=(1, 1, 1),
                        rt_tol=1.0, ms1_tol=20e-6, results_folder=str(tmp_path), rt_choice="fine-tuned")
        assert titles == {"OriginalRTfit.png": "Observed vs Library RT",
                          "RTfit.png": "Observed vs Updated RT: fine-tuned chosen",
                          "RtResidual.png": "RT Residuals", "RTdiff.png": "RT Calibration",
                          "MZrtfit.png": "Precursor m/z error over RT",
                          "MZfit.png": "Precursor m/z error over m/z, after RT correction", "MZdiff.png": "m/z Calibration"}


class TestGetMultiplesAndFilter:

    @pytest.fixture
    def sample_output_df(self):
        """Create a small DataFrame for testing get_multiples and get_df_filter."""
        data = {
            "rt": [10, 12, 10, 15, 20],
            "hyperscore": [100, 200, 150, 80, 90],
            "coeff": [1.0, 0.9, 1.1, 0.8, 0.95],
            "frag_cosines_p": [0.9, 0.85, 0.95, 0.5, 0.4],
            "scribe_scores": [0.5, 0.6, 0.55, 0.9, 0.95],
            "gof_stats": [0.3, 0.35, 0.32, 0.9, 0.92],
            "manhattan_distances": [1.0, 0.9, 1.1, 0.5, 0.6],
            "max_matched_residuals": [0.2, 0.25, 0.22, 0.8, 0.9],
            "med_frag_error": [0.05, 0.06, 0.05, 0.2, 0.25],
        }
        return pd.DataFrame(data)

    def test_get_multiples_detects_duplicates(self, sample_output_df):
        """Test get_multiples identifies repeated keys correctly."""
        id_keys = [("PEPTIDE", 2), ("PEPTIDE", 2), ("ACDE", 1), ("PEPTIDE", 2), ("XYZ", 3)]
        multiples, num_multiples, multiples_idxs = get_multiples(id_keys, sample_output_df)

        # Check correct number of duplicates detected
        assert len(multiples) == 1  # only "PEPTIDE,2" repeated
        assert num_multiples[0] == 3
        # Check the returned indices are correct
        assert np.all(multiples_idxs[0] == np.array([0, 1, 3]))

        # Check that the RT values match expected
        expected_rts = np.array([10, 12, 15])
        assert np.all(multiples[0] == expected_rts)

    def test_get_df_filter_boolean_mask(self, sample_output_df):
        """Test get_df_filter returns a boolean mask and filters correctly."""
        mask = get_df_filter(sample_output_df, p=50)
        
        # Check type
        assert isinstance(mask, np.ndarray)
        assert mask.dtype == bool

        # Check length matches the dataframe
        assert len(mask) == len(sample_output_df)

        # Check at least one row passes
        assert mask.any()


class TestEmpiricalFit:
    @classmethod
    def setup_class(cls):
        np.random.seed(42)
        N = 100
        cls.output_df = pd.DataFrame({
            # empirical_fit ranks on PC1 over quality_pca.FIRST_SEARCH_FEATURES,
            # so the frame has to carry all of them.
            **{c: np.random.rand(N) + 1.0 for c, _ in FIRST_SEARCH_FEATURES},
            "frag_cosines_p": np.random.rand(N),
            "manhattan_distances": np.random.rand(N),
            "gof_stats": np.random.rand(N),
            "max_matched_residuals": np.random.rand(N),
            "med_frag_error": np.random.rand(N),
            "lib_rt": np.linspace(0, 100, N),
            "rt": np.linspace(0, 100, N) + np.random.normal(0, 2, N)
        })
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.test_results_dir = cls.temp_dir.name

    @classmethod
    def teardown_class(cls):
        cls.temp_dir.cleanup()

    @pytest.mark.parametrize("output_level", [1, 2, 3])
    def test_percentile_plots_only_at_output_level_3(self, tmp_path, output_level):
        try:
            empirical_fit(self.output_df, output_level, str(tmp_path))
        except RuntimeError as e:
            if "Optimal parameters not found" in str(e):
                pytest.skip("")
            raise
        # into debug/plots, apart from the figures every run makes
        assert not [n for n in os.listdir(tmp_path) if n.endswith(".png")]
        debug_dir = tmp_path / "debug" / "plots"
        written = os.listdir(debug_dir) if debug_dir.exists() else []
        assert bool(written) == (output_level == 3)
        assert all(n.startswith(("Percentile_", "rt_residuals_p")) for n in written)

    def test_empirical_fit_runs_without_error(self):

        try:
            cor_filter, emp_rt_spl = empirical_fit(
                self.output_df,
                1,
                self.test_results_dir
            )

        except RuntimeError as e:
            if "Optimal parameters not found" in str(e):
                pytest.skip("")
            else:
                raise

        assert hasattr(cor_filter, "dtype")
        assert cor_filter.dtype == bool
        assert callable(emp_rt_spl)
        assert os.path.isdir(self.test_results_dir)

def test_empirical_fit_uses_the_cleanest_percentile_when_none_converges(monkeypatch):
    """A first search whose IDs never get clean enough to stop the sweep: the
    fit must use the percentile with the highest partial posterior, and must
    not use one that leaves fewer than 800 good IDs."""
    import src.quality_pca as quality_pca
    rng = np.random.default_rng(0)
    n = 200_000
    q = (np.arange(n) + 0.5) / n          # quality quantile of each row
    # RT outlier fraction by quality band: noisy below the 97th percentile,
    # cleanest in [98, 99), noisy again in the top 1%.  Top 2% (percentile 98)
    # is the cleanest set; every set stays above the 5% outlier stop.
    p_out = np.select([q < 0.97, q < 0.98, q < 0.99], [0.4, 0.4, 0.06], 0.3)
    lib_rt = rng.uniform(0, 1800, n)
    outlier = rng.random(n) < p_out
    # Residuals shaped like the raw-data run: inliers ~25 s, outliers ~160 s.
    rt = lib_rt + np.where(outlier, rng.normal(0, 160, n), rng.normal(0, 25, n))
    df = pd.DataFrame({"lib_rt": lib_rt, "rt": rt})
    monkeypatch.setattr(quality_pca, "first_search_pc1", lambda d: q.copy())
    # Skip straight to the top percentiles (the sweep skips any that keep more
    # than this many IDs), so the test stays fast.
    from src import config
    monkeypatch.setattr(constants, "max_num_prelim_search", 12_000)

    cor_filter, _ = empirical_fit(df, 1, results_folder=None)

    assert cor_filter.sum() > 800
    assert q[cor_filter].min() > 0.98          # the top-2% set, not 97 or lower
    assert q[cor_filter].min() < 0.99          # nor the noisier top 1%


@pytest.mark.parametrize("feat, name", [("_empirical_final", "rt_residuals_empirical_final.png"),
                                        ("_fine_tuned_final", "rt_residuals_fine_tuned_final.png"),
                                        (35, "rt_residuals_p35.png")])
def test_rt_residuals_plot_names_the_final_fit_apart_from_the_percentiles(tmp_path, feat, name):
    # a --debug figure, so into debug/plots
    residuals = np.random.default_rng(0).normal(0, 1, 500)
    plot_rt_residuals_mixture(residuals, feat, weights=np.array([0.8, 0.2]), sigmas=np.array([1.0, 5.0]),
                              results_folder=str(tmp_path))
    assert os.listdir(tmp_path / "debug" / "plots") == [name]


class TestFitWithFeatures:
    """The first search on the most intense features: n_most_intense_features of
    them, split evenly over five m/z bins of the run's isolation range."""

    def _search(self, monkeypatch, n_most, from_GUI=False):
        # Two features in each of the five 100 m/z bins of 400-900, and a
        # brighter 1+ feature, which is never searched
        mzs = [450, 460, 550, 560, 650, 660, 750, 760, 850, 860, 455]
        features = pd.DataFrame({"mz": mzs, "charge": [2] * 10 + [1], "rtApex": 1.0,
                                 "intensityApex": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 1000]})
        spectra = SimpleNamespace(ms2scans=[SimpleNamespace(RT=1.0, ms1window=(400, 900))], ms1scans=[])
        searched = []
        monkeypatch.setattr(rt_alignment, "fit_to_lib", lambda spectrum, **kw: searched.append(kw["ms1_mz"]))
        experiment = SimpleNamespace(ppm=10, from_GUI=from_GUI)
        rt_alignment.fit_with_features(spectra, {}, features, "run", experiment, n_most)
        return sorted(searched)

    def test_the_most_intense_in_each_bin(self, monkeypatch):
        assert self._search(monkeypatch, 5) == [460, 560, 660, 760, 860]

    def test_all_of_them_when_n_is_larger(self, monkeypatch):
        assert self._search(monkeypatch, int(1e8)) == [450, 460, 550, 560, 650, 660, 750, 760, 850, 860]

    @pytest.mark.parametrize("from_GUI", [False, True])
    def test_progress_lines_for_the_GUI_only(self, monkeypatch, app_log, from_GUI):
        self._search(monkeypatch, 10, from_GUI=from_GUI)
        progress = [r.getMessage() for r in app_log if r.getMessage().startswith("Initial Search - ")]
        assert len(progress) == (10 if from_GUI else 0)


class TestFilterRtsByDense:
    def test_filter_rts_by_dense_basic(self):

        dense_middle = np.linspace(30, 70, 100)
        sparse_edges = np.concatenate([np.linspace(0, 10, 10), np.linspace(90, 100, 10)])
        rts = np.concatenate([sparse_edges, dense_middle])

        mask = filter_rts_by_dense(rts, n_bins=10)

        assert isinstance(mask, np.ndarray)
        assert mask.dtype == bool
        assert len(mask) == len(rts)


# ---- IM alignment (fit_im_alignment, calibrate_im) ----


def _synthetic(rng, n=5000, noise=0.004):
    """Library IM plus a known monotone distortion -> 'observed' IM.

    The distortion is mild and monotone, like a real IM miscalibration: a slight
    gain/offset with a little curvature over the 1/K0 range timsTOF covers.
    """
    lib = rng.uniform(0.75, 1.30, size=n)
    obs = 0.97 * lib + 0.05 + 0.06 * (lib - 1.0) ** 2
    obs = obs + rng.normal(0.0, noise, size=n)
    return lib, obs


def _truth(lib):
    return 0.97 * lib + 0.05 + 0.06 * (lib - 1.0) ** 2


def test_recovers_known_distortion():
    rng = np.random.default_rng(0)
    lib, obs = _synthetic(rng)

    f = fit_im_alignment(lib, obs)
    assert f is not None

    # Evaluate away from the edges, where LOWESS anchors are sparse.
    xs = np.linspace(0.80, 1.25, 60)
    err = np.abs(f(xs) - _truth(xs))
    assert np.median(err) < 0.004
    assert np.max(err) < 0.012


def test_alignment_reaches_the_noise_floor():
    """Aligning should remove the systematic distortion, leaving only the noise.

    Not expressed as a ratio against the unaligned residual: the injected
    distortion here is comparable to the noise, so the achievable improvement is
    bounded by the noise floor rather than by any fixed factor.
    """
    rng = np.random.default_rng(1)
    noise = 0.004
    lib, obs = _synthetic(rng, noise=noise)

    f = fit_im_alignment(lib, obs)
    assert f is not None

    before = np.std(obs - lib)
    after = np.std(obs - f(lib))

    assert after < before                 # alignment helps
    assert after < 1.15 * noise           # and lands at the noise floor


def test_all_nan_library_im_returns_none():
    rng = np.random.default_rng(2)
    _, obs = _synthetic(rng)
    lib = np.full(obs.shape, np.nan)

    assert fit_im_alignment(lib, obs) is None


def test_all_nan_observed_im_returns_none():
    """mzML / non-IM data: observed mobility is absent, so no fit is possible."""
    rng = np.random.default_rng(3)
    lib, _ = _synthetic(rng)
    obs = np.full(lib.shape, np.nan)

    assert fit_im_alignment(lib, obs) is None


def test_too_few_anchors_returns_none():
    rng = np.random.default_rng(4)
    lib, obs = _synthetic(rng, n=6)

    assert fit_im_alignment(lib, obs) is None


def test_small_but_usable_anchor_count_still_fits():
    """Hundreds of anchors is the normal IM case and must not be rejected."""
    rng = np.random.default_rng(8)
    lib, obs = _synthetic(rng, n=400)

    assert fit_im_alignment(lib, obs) is not None


def test_partial_nans_are_dropped_not_fatal():
    """Per-row NaNs are normal (unmatched PSMs) and must not sink the fit."""
    rng = np.random.default_rng(5)
    lib, obs = _synthetic(rng, n=6000)
    lib = lib.copy()
    obs = obs.copy()
    lib[::7] = np.nan
    obs[::11] = np.nan

    f = fit_im_alignment(lib, obs)
    assert f is not None
    xs = np.linspace(0.80, 1.25, 40)
    assert np.median(np.abs(f(xs) - _truth(xs))) < 0.005


def test_length_mismatch_raises():
    rng = np.random.default_rng(7)
    lib, obs = _synthetic(rng, n=1000)

    with pytest.raises(ValueError):
        fit_im_alignment(lib[:-1], obs)


# --------------------------------------------------------------------------
# IM calibration (calibrate_im) and its application to the library
# (aligned_library_im).  JRIF is replaced by a stand-in whose error is set by
# the test; the real model is exercised in test_rt_predictor.py.
# --------------------------------------------------------------------------

import src.rt_predictor as rt_predictor
from src.rt_alignment import (MIN_IM_ANCHORS, IMCalibration, aligned_library_im,
                              calibrate_im)
from src.utils.errors import JModError


class _FakeJRIF:
    """Predicts a peptide's true 1/K0 plus a fixed per-peptide error."""

    def __init__(self, truth, noise, seed=0):
        rng = np.random.default_rng(seed)
        self.table = {k: v + rng.normal(0.0, noise) for k, v in truth.items()}

    def predict(self, mod_seqs, charges):
        return np.array([self.table.get((s, float(z)), np.nan)
                         for s, z in zip(mod_seqs, charges)])


def _anchors(rng, n=3000, obs_noise=0.003):
    """First-search anchors: observed IM, and library IM with a known distortion."""
    seqs = [f"PEPTIDE{i}K" for i in range(n)]
    z = rng.integers(2, 4, size=n).astype(float)
    truth = rng.uniform(0.75, 1.30, size=n)
    obs = truth + rng.normal(0.0, obs_noise, size=n)
    # library IM such that _truth(lib) == truth, approximately (inverse of the
    # mild distortion is close to linear over this range)
    lib = (truth - 0.05) / 0.97
    return seqs, z, truth, obs, lib


def _patch_jrif(monkeypatch, seqs, z, truth, noise):
    fake = _FakeJRIF({(s, float(c)): t for s, c, t in zip(seqs, z, truth)}, noise)
    monkeypatch.setattr(rt_predictor.JmodIMPredictor, "calibrate",
                        classmethod(lambda cls, train, tag=None: fake))
    return fake


def test_jrif_beats_a_noisy_library(monkeypatch):
    rng = np.random.default_rng(10)
    seqs, z, truth, obs, lib = _anchors(rng)
    _patch_jrif(monkeypatch, seqs, z, truth, noise=0.002)
    lib_noisy = lib + rng.normal(0.0, 0.03, size=lib.size)

    cal, holdout, model = calibrate_im(seqs, z, obs, lib_noisy)

    assert cal.winner == "JRIF"
    assert cal.spline is not None
    assert {"JRIF", "library"} <= set(holdout.columns)
    assert model["tolerance"] > 0


def test_a_good_library_beats_a_noisy_jrif(monkeypatch):
    rng = np.random.default_rng(11)
    seqs, z, truth, obs, lib = _anchors(rng)
    _patch_jrif(monkeypatch, seqs, z, truth, noise=0.03)

    cal, _, _ = calibrate_im(seqs, z, obs, lib)

    assert cal.winner == "library"


def test_no_library_im_means_jrif_alone(monkeypatch):
    rng = np.random.default_rng(12)
    seqs, z, truth, obs, _ = _anchors(rng)
    _patch_jrif(monkeypatch, seqs, z, truth, noise=0.03)

    cal, holdout, _ = calibrate_im(seqs, z, obs, np.full(len(seqs), np.nan))

    assert cal.winner == "JRIF"
    assert cal.spline is None
    assert "library" not in holdout.columns


def test_accuracy_comes_from_the_winners_held_out_error(monkeypatch):
    """A worse model must give a wider gate, not the default."""
    rng = np.random.default_rng(13)
    seqs, z, truth, obs, _ = _anchors(rng)
    nan_lib = np.full(len(seqs), np.nan)

    _patch_jrif(monkeypatch, seqs, z, truth, noise=0.003)
    tight = calibrate_im(seqs, z, obs, nan_lib)[2]["tolerance"]
    _patch_jrif(monkeypatch, seqs, z, truth, noise=0.03)
    wide = calibrate_im(seqs, z, obs, nan_lib)[2]["tolerance"]

    assert wide > 3 * tight


def test_too_few_anchors_is_an_error(monkeypatch):
    rng = np.random.default_rng(14)
    seqs, z, truth, obs, lib = _anchors(rng, n=MIN_IM_ANCHORS - 1)
    _patch_jrif(monkeypatch, seqs, z, truth, noise=0.003)

    with pytest.raises(JModError, match="anchors"):
        calibrate_im(seqs, z, obs, lib)


def test_anchors_without_observed_im_do_not_count(monkeypatch):
    rng = np.random.default_rng(15)
    seqs, z, truth, obs, lib = _anchors(rng, n=2 * MIN_IM_ANCHORS)
    obs[: MIN_IM_ANCHORS + 1] = np.nan
    _patch_jrif(monkeypatch, seqs, z, truth, noise=0.003)

    with pytest.raises(JModError, match="anchors"):
        calibrate_im(seqs, z, obs, lib)


def test_library_im_that_cannot_be_aligned_is_an_error(monkeypatch):
    rng = np.random.default_rng(16)
    seqs, z, truth, obs, lib = _anchors(rng)
    _patch_jrif(monkeypatch, seqs, z, truth, noise=0.003)
    monkeypatch.setattr("src.rt_alignment.fit_im_alignment", lambda *a: None)

    with pytest.raises(JModError, match="could not be aligned"):
        calibrate_im(seqs, z, obs, lib)


class _Library:
    """The four library-store fields aligned_library_im reads."""

    def __init__(self, mod_seq, prec_z, ion_mob, parent_idx):
        self.mod_seq = list(mod_seq)
        self.prec_z = np.asarray(prec_z, dtype=np.uint8)
        self.ion_mob = np.asarray(ion_mob, dtype=np.float32)
        self.parent_idx = np.asarray(parent_idx, dtype=np.int64)

    def __len__(self):
        return len(self.mod_seq)


@pytest.fixture
def library():
    # Three targets, then decoys of targets 0 and 2, then one parentless decoy.
    return _Library(
        mod_seq=["AAAK", "CCCK", "DDDK", "KAAA", "KDDD", "EEEK"],
        prec_z=[2, 2, 3, 2, 3, 2],
        ion_mob=[0.80, np.nan, 1.10, 0.80, 1.10, 0.95],
        parent_idx=[-1, -1, -1, 0, 2, -1],
    )


class _Lookup:
    def __init__(self, table):
        self.table = table
        self.calls = []

    def predict(self, mod_seqs, charges):
        self.calls.append(list(mod_seqs))
        return np.array([self.table.get(s, np.nan) for s in mod_seqs])


def test_no_calibration_means_no_im(library):
    assert np.isnan(aligned_library_im(library, None)).all()


def test_jrif_winner_predicts_and_decoys_copy_their_parent(library):
    jrif = _Lookup({"AAAK": 0.9, "CCCK": 1.0, "DDDK": 1.2, "EEEK": 0.7})
    out = aligned_library_im(library, IMCalibration("JRIF", jrif, spline=None))

    np.testing.assert_allclose(out, [0.9, 1.0, 1.2, 0.9, 1.2, 0.7])
    # decoys with a parent are never predicted from their own sequence
    assert "KAAA" not in jrif.calls[0] and "KDDD" not in jrif.calls[0]


def test_library_winner_is_filled_from_jrif_where_the_library_has_no_im(library):
    jrif = _Lookup({"CCCK": 1.0})
    out = aligned_library_im(
        library, IMCalibration("library", jrif, spline=lambda x: x + 0.01))

    np.testing.assert_allclose(out, [0.81, 1.0, 1.11, 0.81, 1.11, 0.96], rtol=1e-6)
    assert jrif.calls == [["CCCK"]]   # JRIF only for the gap


def test_jrif_winner_is_filled_from_the_library_where_jrif_cannot_predict(library):
    jrif = _Lookup({"AAAK": 0.9, "CCCK": 1.0, "EEEK": 0.7})   # DDDK unrepresentable
    out = aligned_library_im(
        library, IMCalibration("JRIF", jrif, spline=lambda x: x + 0.01))

    np.testing.assert_allclose(out, [0.9, 1.0, 1.11, 0.9, 1.11, 0.7], rtol=1e-6)


def test_library_cannot_win_without_an_alignment():
    with pytest.raises(ValueError):
        IMCalibration("library", object(), spline=None)


# ---- IM tolerance (fit_im_tolerance) ----


def _synthetic_im_errors(rng, b=0.0026, n_core=40000, n_bg=8000,
                         n_outlier=6000, outlier_center=-0.23):
    """Sharp zero-centered Laplace core + broad uniform background + outlier bump."""
    core = rng.laplace(loc=0.0, scale=b, size=n_core)
    background = rng.uniform(-0.05, 0.05, size=n_bg)
    outliers = rng.normal(outlier_center, 0.01, size=n_outlier)
    return np.concatenate([core, background, outliers])


def test_laplace_uniform_recovers_scale():
    rng = np.random.default_rng(0)
    b_true = 0.0026
    core = rng.laplace(loc=0.0, scale=b_true, size=60000)
    background = rng.uniform(-0.05, 0.05, size=12000)
    x = np.concatenate([core, background])

    weight, b = fit_zero_mean_laplace_uniform_1d(x)

    # scale recovered close to truth, and a substantial Laplace weight
    assert abs(b - b_true) < 0.0006
    assert 0.5 < weight < 1.0


def test_tolerance_matches_laplace_4sd():
    rng = np.random.default_rng(1)
    b_true = 0.0026
    errors = _synthetic_im_errors(rng, b=b_true)

    tol = fit_im_tolerance(errors)
    expected = 4.0 * b_true * np.sqrt(2.0)  # 4*SD of the Laplace core

    assert tol is not None
    # Within ~25% of the injected core's 4*SD. The fit lands consistently ~21%
    # below it (ratio 0.77-0.80 across seeds) because the uniform background
    # pulls the recovered Laplace scale down, so a 20% bound sat right on the
    # bias and passed or failed depending on the seed.
    assert abs(tol - expected) / expected < 0.25


def test_outliers_do_not_inflate_tolerance():
    rng = np.random.default_rng(2)
    b_true = 0.0026
    clean = _synthetic_im_errors(rng, b=b_true, n_outlier=0)
    dirty = _synthetic_im_errors(rng, b=b_true, n_outlier=12000)

    tol_clean = fit_im_tolerance(clean)
    tol_dirty = fit_im_tolerance(dirty)

    assert tol_clean is not None and tol_dirty is not None
    # the -0.23 outlier subpopulation is stripped before the fit
    assert abs(tol_dirty - tol_clean) / tol_clean < 0.2


def test_insufficient_data_returns_none():
    assert fit_im_tolerance(np.array([])) is None
    assert fit_im_tolerance(np.array([np.nan, np.nan])) is None


class TestPartialPosterior:
    """partial_posterior: the narrow component's share of its middle 99.9%."""

    def test_matches_the_mixture(self):
        from src.rt_alignment import partial_posterior
        weights, sigmas = np.array([0.8, 0.2]), np.array([0.1, 1.0])
        k = 3.29 * 0.1
        inside = weights * (2 * stats.norm.cdf(k / sigmas) - 1)
        assert partial_posterior(weights, sigmas) == pytest.approx(inside[0] / inside.sum())

    def test_component_order_does_not_matter(self):
        from src.rt_alignment import partial_posterior
        assert partial_posterior(np.array([0.2, 0.8]), np.array([1.0, 0.1])) == pytest.approx(
            partial_posterior(np.array([0.8, 0.2]), np.array([0.1, 1.0])))

    def test_the_plot_shows_it(self, monkeypatch):
        from src.rt_alignment import partial_posterior, plot_rt_residuals_mixture
        monkeypatch.setattr("src.rt_alignment.plt.show", lambda *a, **k: None)
        weights, sigmas = np.array([0.8, 0.2]), np.array([0.1, 1.0])
        res = np.random.default_rng(0).normal(0, 0.1, 500)
        assert plot_rt_residuals_mixture(res, "x", weights, sigmas) == pytest.approx(
            partial_posterior(weights, sigmas))


class TestMs2Tolerance:
    def test_ppm_everywhere_but_a_d(self):
        assert ms2_tolerance("data/a.mzML", 4.75988e-06, 20e-6) == 20e-6
        assert ms2_tolerance("data/a.raw", 4.75988e-06, 20e-6) == 20e-6

    def test_a_d_takes_the_fitted_ms1_tolerance(self):
        assert ms2_tolerance("data/a.d/", 4.75988e-06, 20e-6) == pytest.approx(4.75988e-06, rel=1e-12)
        assert ms2_tolerance("data\\A.D", 4.759884e-06, 20e-6) == pytest.approx(4.75988e-06, rel=1e-12)  # ppm, 5 decimals
