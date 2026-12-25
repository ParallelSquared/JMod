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

import os
import sys

import numpy as np
import pandas as pd
import re
import matplotlib.pyplot as plt
import tqdm
from src import constants
from src.spectral_fitting import fit_to_lib

from scipy.interpolate import LSQUnivariateSpline as spline
from scipy.stats import norm
#from scipy.optimize import isotonic_regression
from statistics import quantiles
from src.utils.misc_functions import within_tol
from scipy import signal
from scipy.optimize import curve_fit
from scipy import stats
from sklearn.metrics import auc
from threadpoolctl import threadpool_limits
import dill
dill.settings['recurse'] = True
import copy

from scipy.interpolate import interp1d
import statsmodels.api as sm
from statsmodels.nonparametric.smoothers_lowess import lowess

#from src.mass_tags import tag_library, mTRAQ, mTRAQ_678, mTRAQ_02468, diethyl_6plex, tag6

from src.utils.misc_functions import within_tol,moving_average, \
    closest_ms1spec, closest_peak_diff, unstring_floats, fragment_cor


from src.rt_predictor import JmodRTPredictor
from src.utils.io.read_output import names, dtypes
from src.utils.figures import BLUE, ORANGE, debug_files_folder, debug_folder, panel, save_figure

from src.utils.logger import logger


class _OwnIRT:
    """A library with an iRT column of its own.

    MZRTfit replaces library iRTs with fine-tuned predictions.  Rather than
    copying the whole library to hold them, entries read everything from the
    library except iRT, which lives in ``.iRT`` -- a private copy of the
    column, row-aligned with the library.  Only iRT can be written.
    """

    __slots__ = ('_library', 'iRT')

    def __init__(self, library):
        self._library = library
        self.iRT = np.array(library.iRT[:len(library)], dtype=np.float64)

    def __len__(self):
        return len(self._library)

    def __iter__(self):
        return iter(self._library)

    def __contains__(self, key):
        return key in self._library

    def keys(self):
        return iter(self._library)

    def __getitem__(self, key):
        return _OwnIRTEntry(self, key)


class _OwnIRTEntry:
    __slots__ = ('_owner', '_key')

    def __init__(self, owner, key):
        self._owner = owner
        self._key = key

    def _row(self):
        return self._owner._library.key_to_idx[self._key]

    def __getitem__(self, field):
        if field == 'iRT':
            value = self._owner.iRT[self._row()]
            return None if np.isnan(value) else float(value)
        return self._owner._library[self._key][field]

    def __setitem__(self, field, value):
        if field != 'iRT':
            raise TypeError(f"only iRT can be written, not {field!r}")
        self._owner.iRT[self._row()] = value

colours = ["tab:blue","tab:orange","tab:green","tab:red",
'tab:purple',
'tab:brown',
'tab:pink',
'tab:gray',
'tab:olive',
'tab:cyan']


def twostepfit(x,y,n_knots=2,z=None,k1=1):
    """
    Get spline that maps x to y in 2 steps. Outliers are removed after first step

    Parameters
    ----------
    x : array
        Series of x values.
    y : array
        Series of x values.
    n_knots : int, optional
        How many knots in the spline. The default is 2.
    z : array, optional
        If present, attributes used to weight the spline fitting. The default is None.
    k1 : int, optional
        Degree of spline. The default is 1.

    Returns
    -------
    spl2 : scipy.interpolate.UnivariateSpline
        Spline mapping x to y.

    """
    
    if z is None:
        z= np.ones_like(x)
    y_exists = np.isfinite(y)
    x_exists = np.isfinite(x)*y_exists
    x=np.array(x)[x_exists]
    y=np.array(y)[x_exists]
    z=np.array(z)[x_exists]
    y_range = np.max(y)-np.min(y)
    sorted_idxs = np.argsort(x)
    sort_x = np.array(x)[sorted_idxs]
    sort_y = np.array(y)[sorted_idxs]
    sort_z = np.array(z)[sorted_idxs]
    knots = quantiles(sort_x,n=n_knots)
    spl = spline(sort_x,sort_y,knots,w=sort_z,k=k1)
    # plt.scatter(x,y,s=1)
    # plt.scatter(x,spl(x),s=1)
    # find outliers and remove; points over 1/4 of the y range away from prediction
    _bool = abs(spl(sort_x)-sort_y)<(y_range/4)
    spl2 = spline(sort_x[_bool],sort_y[_bool],knots,w=sort_z[_bool])
    # plt.scatter(sort_x[_bool],sort_y[_bool],c=np.log10(sort_z[_booxl]),s=1)
    # plt.scatter(sort_x[_bool],spl2(sort_x[_bool]),s=1)
    # plt.scatter(x,y,s=1)
    # plt.scatter(x,spl2(x),s=1)
    return spl2



def lowess_fit(x,y,frac=.2, it=3):
    
    """    
    Fit LOWESS regression line mapping x to y
    
    Parameters
    ----------
    x : array
        Series of x values.
    y : array
        Series of y values.
    frac : float, optional
        Fraction of the data used for each estimate . The default is .2.
    it : int, optional
        Number of rewightings to perform. The default is 3.

    Returns
    -------
    f: scipy.interpolate.interp1d
    Mapping from x to y

    """
    # plt.scatter(x,y,s=1)
    
    lowess = sm.nonparametric.lowess(y, x, frac=frac,it=it)
    
    # unpack the lowess smoothed points to their values
    lowess_x = list(zip(*lowess))[0]
    lowess_y = list(zip(*lowess))[1]
    
    # run scipy's interpolation. There is also extrapolation I believe
    f = interp1d(lowess_x, lowess_y, bounds_error=False,fill_value=(min(lowess_y),max(lowess_y)))
    
    return f


def fast_modal_lowess(x, y,
                      local_frac=0.2,
                      grid_size=100,
                      anchors=200,
                      post_smooth_frac=0.1):

    x = np.asarray(x)
    y = np.asarray(y)

    # Sort
    # order = np.argsort(x)
    order = np.lexsort((y, x))
    x = x[order]
    y = y[order]
    n = len(x)

    # window size
    w = max(5, int(local_frac * n))

    # choose anchor positions
    anchor_idx = np.linspace(0, n - 1, anchors).astype(int)

    modal_vals = np.zeros(len(anchor_idx))

    # Silverman bandwidth (fixed)
    bw = 1.06 * np.std(y) * n ** (-1 / 5)

    from scipy.stats import norm

    for k, i in enumerate(anchor_idx):

        start = max(0, i - w // 2)
        end = min(n, i + w // 2)
        y_win = y[start:end]

        y_min, y_max = y_win.min(), y_win.max()
        y_range = y_max - y_min

        # small grid
        grid = np.linspace(y_min - 0.05 * y_range,
                           y_max + 0.05 * y_range,
                           grid_size)

        # fast KDE
        diff = (grid[None, :] - y_win[:, None]) / bw
        density = norm.pdf(diff).sum(axis=0)

        modal_vals[k] = grid[np.argmax(density)]

    # interpolate modal values to full x-grid
    modal_full = np.interp(x, x[anchor_idx], modal_vals)

    # Post smooth
    smooth = lowess(modal_vals, x[anchor_idx], frac=post_smooth_frac, it=0)[:, 1]

    # Build interpolator
    itp = interp1d(
        x[anchor_idx], smooth,
        bounds_error=False,
        fill_value=(modal_full.min(), modal_full.max())
    )
    # Expose raw anchors for diagnostic plotting (pre-smoothing modal estimates)
    itp.anchor_x = x[anchor_idx]
    itp.anchor_y = modal_vals
    return itp

    
    
def closest_spec(dia_rt_mzwin, mz, rt):
    """
    Find which window is closest to the desired m/z and RT 

    Parameters
    ----------
    dia_rt_mzwin : array
        3D Array of bottom of mz window, top of mz window, mz window retention time.
    mz : float
        Desired mz.
    rt : float
        Desired retention time.

    Returns
    -------
    int
        Index of the closest window/spectrum.

    """
    contender_idxs = np.where((dia_rt_mzwin[:,1] < mz) & (mz < dia_rt_mzwin[:,2]))[0]
    
    if contender_idxs.size == 0:  # More efficient size check
        return 0
    
    contenders = dia_rt_mzwin[contender_idxs, 0]  # Extract only necessary column
    closest_idx = contender_idxs[np.argmin(np.abs(contenders - rt))]
    
    return closest_idx
    
def gaussian(x, amplitude, mean, stddev):
    """
    Get y values for gaussian distribution

    Parameters
    ----------
    x : array
        Array of x values.
    amplitude : float
        Scale factor for amplitude of distribution.
    mean : float
        Mean of gaussian distribution.
    stddev : float
        Standard deviation of gaussia distribution.

    Returns
    -------
    array
        y values correspond to the input x values for the gaussian with parameters given.

    """
    return (amplitude/ (np.abs(stddev) * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mean) / stddev) ** 2)


# NB: Need to make the folowing changes to this code
## if there is a background uniform distribution, it will not fit the gaussian well
# therefore we can subtract the min val in all bins fram all bins and then fit
### This seems to work for some data but need to robustly test
def fit_gaussian(data,init_std=None,bin_n=50,hist_range=None):
    """
    Given a distribution of data points, try to fit a gaussian, then return the parameters that define it

    Parameters
    ----------
    data : array
        Distribution of points that aproximate a gaussian distribution.
    init_std : float, optional
        Initial guess at the standard deviation of the gaussian. The default is None.
    bin_n : int, optional
        Number of bins used to fit the distribution. The default is 50.
    hist_range : (float, float), optional
        Range the bins span. The default is None, the data's full range.

    Returns
    -------
    list
        Parameters defing the fitted gaussian; amplitude, mean, standard deviation

    """
    data = np.array(data)
    data = data[~np.isnan(data)]
    # Create a histogram
    hist, bin_edges = np.histogram(data, bins=bin_n, range=hist_range, density=True)

    # Outliers can stretch the bins until nearly all the data falls in one (e.g. a library
    # made from this run, so lib RT ~= RT): the fit then fails or lands anywhere. Bin the
    # bulk of the data instead, median +- 10 robust SDs.
    def refit_over_bulk():
        median = np.median(data)
        robust_sd = 1.4826 * np.median(np.abs(data - median))
        if hist_range is not None or robust_sd == 0:
            return None
        return fit_gaussian(data, bin_n=bin_n, hist_range=(median - 10*robust_sd, median + 10*robust_sd))

    if (hist * np.diff(bin_edges)).max() > 0.9:
        fit_params = refit_over_bulk()
        if fit_params is not None:
            return fit_params

    ### Need to test
    # background = np.min(hist)
    # hist-=background
    
    # Find peaks in the histogram
    # peaks, _ = signal.find_peaks(hist, height=0.01, distance=10)
    peaks, _ = signal.find_peaks(hist, height=max(hist)*0.5, distance=10)
    
    # Find the highest peak
    highest_peak_index = np.argmax(hist[peaks])
    highest_peak_height = hist[peaks][highest_peak_index]
    highest_peak_x = bin_edges[peaks][highest_peak_index]
    
    # Calculate the width of the highest peak using Gaussian fit
    # split bins in 2 to get x values
    x_data = (bin_edges[:-1] + bin_edges[1:]) / 2
    y_data = hist
    
    if init_std is None:
        init_std = 2*np.subtract(*bin_edges[1::-1])

    # Use single-threaded execution for reproducibility
    try:
        with threadpool_limits(limits=1):
            fit_params, _ = curve_fit(gaussian, x_data, y_data, p0=[highest_peak_height, highest_peak_x, init_std])
    except RuntimeError:
        fit_params = refit_over_bulk()
        if fit_params is None:
            raise

    return fit_params#, background



def fit_errors(errors,limit=10,percentile=.999):
    """
    Given a distribution of errors, find if if is best explained by gaussian/exponential.
    When best, return the boundary that defines the provided percentile.

    Parameters
    ----------
    errors : array
        Array of errors.
    limit : float, optional
        Maximum error that is considered. The default is 10.
    percentile : float [0,1], optional
        Percentile to define the boundary. The default is .999.

    Returns
    -------
    boundary : float
        Value below which 'percentile' errors fall.

    """
    ### try to fit half gaussian or exponential to absolute rt errors
    
    # TODO: filters signed errors (errors < limit, not abs(errors) < limit), so every
    # negative error passes the cutoff, then fits half-normal and exponential CDFs as
    # if the errors were absolute.  Check whether the callers pass |errors|.
    errors_filtered = np.array(errors)[np.array(errors)<limit]
    errors_filtered = np.sort(np.append(errors_filtered,limit))
    
    p = np.arange(len(errors_filtered)) / (len(errors_filtered) - 1)
    ### MAD
    mad = np.median(np.abs(errors_filtered-np.median(errors_filtered)))
    
    #### gaussian
    g_cdf = stats.halfnorm.cdf(np.abs(errors_filtered),loc=0,scale=mad*1.4826)
    g_cdf_sq_err = np.sum(np.power(g_cdf-p,2))
    
    ## exponential
    e_cdf = stats.expon.cdf(np.abs(errors_filtered),loc=0,scale=mad/np.log(2))
    e_cdf_sq_err = np.sum(np.power(e_cdf-p,2))
    
    ### pick best and return boundary
    if e_cdf_sq_err<g_cdf_sq_err:
        scale_param = mad/np.log(2)
        boundary = stats.expon.ppf(percentile,loc=0,scale=scale_param)
        logger.info("Fitted Exponential to RT errors")
    else:
        scale_param = mad*1.4826
        boundary = stats.halfnorm.ppf(percentile,loc=0,scale=scale_param)
        logger.info("Fitted Gaussian to RT errors")
        
    # logger.info(boundary)
    return boundary

    
    




##################################################################################################################################
##################################################################################################################################
##################################################################################################################################


def fit_with_features(dia_spectra, librarySpectra, dino_features, file_name, experiment, n_most_intense_features):
    # TODO just search all of them, make sure the output is appropriate and has like MS1 intensities, etc
    # biosaur gets used in
    #   1. finding apex
    #       do we have to know the apex? can we just sort by intensity and then only take the first instance of each pep?
    #   2. selecting most intense peaks
    #       do we need this for later processing? Or are intensities recalculated later?
    #


    all_keys = list(librarySpectra)
    rt_mz = np.array([[i["iRT"], i["prec_mz"]] for i in librarySpectra.values()])
    
    all_dia_rt = [i.RT for i in dia_spectra.ms2scans]
    all_dia_windows = np.array([i.ms1window for i in dia_spectra.ms2scans])
    lowest_mz = np.min(all_dia_windows,0)[0] # assume window span is constant over time
    largest_mz = np.max(all_dia_windows,0)[1]
    mz_bins = np.linspace(lowest_mz,largest_mz,6)
    
    ## remove charge 1+ features
    dino_features = dino_features[dino_features["charge"]!=1]
    dino_features = dino_features.reset_index(drop=True)
    sorted_features = np.argsort(-np.array(dino_features.intensityApex))
    sorted_mz = dino_features.mz[sorted_features]
    large_feature_indices = sorted_features[np.array(np.logical_and(sorted_mz>lowest_mz,sorted_mz<largest_mz))][:n_most_intense_features] 
    
    sorted_feature_mz_bins = [sorted_features[np.logical_and(sorted_mz>mz_bins[i],sorted_mz<mz_bins[i+1])] for i in range(len(mz_bins)-1)]
    large_feature_indices = [j for i in sorted_feature_mz_bins for j in i[:(n_most_intense_features//(len(mz_bins)-1))]]
    
    lf_rt = np.array(dino_features.rtApex[large_feature_indices])
    lf_mz = np.array(dino_features.mz[large_feature_indices])
    # logger.info("Finding correct spectra")
    # lf_spectra = [np.argmin(np.abs(np.array(all_dia_rt)-i)) for i in lf_rt]
    dia_rt_mzwin = np.array([[i.RT,*i.ms1window] for i in dia_spectra.ms2scans])
    lf_spectra = [closest_spec(dia_rt_mzwin,i,j) for i,j in zip(lf_mz,lf_rt)] 
    
    fit_outputs=[]
    frags = []
    GUI_print_idxs = [int(((len(lf_spectra)-1)/10)*y) for y in range(1,11)]
    for idx in tqdm.trange(len(lf_spectra)):
        if experiment.from_GUI:
            if idx in GUI_print_idxs:
                frac_done = (GUI_print_idxs.index(idx)+1) * 10
                logger.info(f"Initial Search - {frac_done}%")

        fit_output = fit_to_lib(dia_spectra.ms2scans[int(lf_spectra[idx])],
                                    library=librarySpectra,
                                    rt_mz=rt_mz,
                                    all_keys=all_keys,
                                    dino_features=None,
                                    rt_filter=False,
                                    ms1_mz=lf_mz[idx],
                                    ms1_spectra = dia_spectra.ms1scans,
                                    frac_matched=.8, ## NB: this may be selcting for smaller peptides
                                    rt_tol = constants.rt_tol,
                                    ms1_tol = constants.ms1_tol,
                                    mz_tol = (experiment.ppm * 1e-6),
                                    file_name = file_name,
                                    experiment = experiment
                                    )
        fit_outputs.append(fit_output)
        
    top_n_spectra = [dia_spectra.ms2scans[i] for i in lf_spectra]
    
    return fit_outputs, top_n_spectra, large_feature_indices, lf_mz


def process_prelim_search(fit_outputs,
                          librarySpectra,
                          top_n_spectra,
                          dino_features,
                          large_feature_indices,
                          lf_mz
                          ):
    
    dia_rt = []
    lib_rt = []
    output=[]
    max_ids=[]
    lc_frags_errors=[]
    lc_frags=[]
    feature_mzs = []
    feature_idxs = []
    for idx,fit_output in enumerate(fit_outputs):    
        if fit_output[0][0]!=0:
            lib_rt.append([librarySpectra[(i[3],i[4])]["iRT"] for i in fit_output])
            dia_rt.append(top_n_spectra[idx].RT)
            output.append(fit_output)
            max_id = np.argmax([i[0] for i in fit_output])
            max_ids.append(max_id)
            # if ms2:
            #     lc_frags_errors.append(frags[idx][0][max_id])
            #     lc_frags.append(frags[idx][1][max_id])
            if dino_features is not None:
                feature_mzs.append(lf_mz[idx])
                feature_idxs.append(large_feature_indices[idx])
    # max_ids = [np.argmax([i[0] for i in j]) for j in output]
    ms1windows = [i.ms1window for i in top_n_spectra]
    id_keys = [(i[j][3],i[j][4]) for i,j in zip(output,max_ids)]
    id_mzs = [librarySpectra[i]["prec_mz"] for i in id_keys]
    
    # plt.hist(np.log10([i[j][0] for i,j in zip(output,max_ids)]),np.arange(1,9,.3))
    # plt.xlabel("log10(Coefficients)")
    # plt.ylabel("Frequency")
    
    # plt.scatter(dino_features.mz,dino_features.rtApex,s=.1)
    # plt.ylabel("Retention time")
    # plt.xlabel("m/z")
    
    min_int = 100#np.median([j[0] for i in output for j in i])
    
    all_id_rt = [[(i[j][3],i[j][4]),i[j][6]] for i in output for j in range(len(i)) if i[j][0]>min_int]
    all_coeff = [i[j][0] for i in output for j in range(len(i)) if i[j][0]>min_int]
    all_id_mzs = [librarySpectra[i[0]]["prec_mz"] for i in all_id_rt]
    
    all_hyper = [i[j][19] for i in output for j in range(len(i)) if i[j][0]>min_int]
    
    def max_coeff_rt(outputs):
        max_id = np.argmax([i[0] for i in outputs])
        # if outputs[0][0]==0:
        #     return np.nan
        # else:
        return librarySpectra[(outputs[max_id][3],outputs[max_id][4])]["iRT"]

    timeplex_cols = ["coeff", "spec_id", "Ms1_spec_id",
         "seq", "z", "window_mz", "rt",
         "num_lib",
         "frac_lib_int",
         "frac_dia_int",
         "mz_error",
         "rt_error",
         "frac_int_matched",
         "frac_int_pred",
         "spec_r2",
         "prec_r2",
         "prec_r2_uniq",
         "frac_int_uniq",
         "frac_int_uniq_pred",
         "hyperscore",
         "b_counts",
         "y_counts",
         "longest_y_ions",
         "scribe_scores",
         "max_unmatched_residuals",
         "max_matched_residuals",
         "gof_stats",
         "manhattan_distances",
         "fitted_spectral_contrasts",
         "frac_int_matched_pred",
         "frac_int_matched_pred_sigcoeff",
         "spectrum_cosine",
         "mz",
         "frag_names",
         "frag_errors",
         "frag_mz",
         "frag_int",
         "obs_int",
         "file_name",
         "protein"]
    
    # all_output_df = pd.DataFrame([j for i in output for j in i if j[0]>min_int],columns=names[:len(output[0][0])])
    all_output_df = pd.DataFrame([j for i in output for j in i if j[0]>min_int],columns=timeplex_cols[:len(output[0][0])])
    all_output_df["lib_rt"] = np.array([librarySpectra[i[0]]["iRT"] for i in all_id_rt])
    
    all_frag_cosines = np.array([fragment_cor(all_output_df,i) for i in range(len(all_output_df))])
    all_frag_cosines_p = np.array([fragment_cor(all_output_df,i,fn="p") for i in range(len(all_output_df))])
    # plt.scatter(all_lib_rts,[i[1] for i in all_id_rt],label="Original_RT",s=1)
    all_output_df["frag_cosines"] = all_frag_cosines
    all_output_df["frag_cosines_p"] = all_frag_cosines_p

    all_frag_errors = [unstring_floats(mz) for mz in all_output_df.frag_errors]
    all_median  = np.median(np.concatenate([i for i in all_frag_errors]))
    all_output_df["med_frag_error"] = [np.median(np.abs(all_median-i)) for i in all_frag_errors]
    all_output_df["stripped_seq"]=np.array([re.sub("Decoy_","",re.sub(r"\(.*?\)","",i)) for i in all_output_df["seq"]])
    all_output_df["last_aa"]=[i[-1] for i in all_output_df.stripped_seq]

    #output_df = pd.DataFrame([i[j] for i,j in zip(output,max_ids)],columns=names[:len(output[0][0])])
    output_df = pd.DataFrame([i[j] for i,j in zip(output,max_ids)],columns=timeplex_cols[:len(output[0][0])])
    output_df["lib_rt"] = np.array([max_coeff_rt(i) for i in output])
    
    frag_cosines = np.array([fragment_cor(output_df,i) for i in range(len(output_df))])
    frag_cosines_p = np.array([fragment_cor(output_df,i,fn="p") for i in range(len(output_df))])

    # plt.scatter(all_lib_rts,[i[1] for i in all_id_rt],label="Original_RT",s=1)
    output_df["frag_cosines"] = frag_cosines
    output_df["frag_cosines_p"] = frag_cosines_p

    frag_errors = [unstring_floats(mz) for mz in output_df.frag_errors]
    median  = np.median(np.concatenate([i for i in frag_errors]))
    output_df["med_frag_error"] = [np.median(np.abs(median-i)) for i in frag_errors]
    
    output_df["stripped_seq"]=np.array([re.sub("Decoy_","",re.sub(r"\(.*?\)","",i)) for i in output_df["seq"]])
    output_df["last_aa"]=[i[-1] for i in output_df.stripped_seq]

    return output_df, all_output_df, id_keys, feature_mzs

def empirical_fit(output_df, output_level, results_folder=None):
    """
    Filter data by confidence then fit LOWESS to empirical RT

    Parameters
    ----------
    output_df : pd.DataFrame
        Dataframe of IDs from the preliminary search.

    Returns
    -------
    cor_filter : np.ndarray(bool)
        DESCRIPTION.
    emp_rt_spl : TYPE
        DESCRIPTION.

    """

    logger.info("")
    logger.info("Filtering IDs from initial search")

    # Rank on PC1 over every quality feature the first search computed
    import src.quality_pca as quality_pca
    pc1 = quality_pca.first_search_pc1(output_df)

    # Every 5th percentile, then finer steps at the top for first searches
    # whose IDs are mostly noise even in the best 5%.
    percentiles = list(range(20, 100, 5)) + [96, 97, 98, 99, 99.5, 99.9]
    converged = False
    tested = []  # (partial posterior, percentile, cor_filter, rt diffs, rt tolerance)

    for feature_percentile in percentiles:

        cor_filter = pc1 > np.percentile(pc1, feature_percentile)

        ## Only fit when fewer than this many peaks
        if sum(cor_filter)>constants.max_num_prelim_search:
            continue
        
        f = fast_modal_lowess(output_df.lib_rt[cor_filter],
                        output_df.rt[cor_filter],
                        .01,
                        anchors=1000,
                        grid_size=1000,
                        post_smooth_frac=0.01)

        # The fit at each percentile tried (--output_level 3)
        if results_folder is not None and output_level >= 3:
            plt.subplots()
            plt.scatter(output_df.lib_rt[cor_filter],
                        output_df.rt[cor_filter], s=1,alpha=.2)
            plt.scatter(output_df.lib_rt[cor_filter],
                        f(output_df.lib_rt[cor_filter]),edgecolor="none", s=1)
            plt.scatter(f.anchor_x, f.anchor_y, color="red", s=8, edgecolor="none")
            plt.title(str(feature_percentile))
            save_figure(debug_folder(results_folder) + f"/Percentile_{feature_percentile}.png")

        first_rt_diffs = f(output_df.lib_rt) - output_df.rt

        rt_amplitude, rt_mean, rt_stddev = fit_gaussian(first_rt_diffs[cor_filter])
        first_rt_tolerance = 4 * np.abs(rt_stddev)

        bad_IDs = (
                np.abs(first_rt_diffs) >
                np.min([first_rt_tolerance, np.ptp(output_df.rt) / 5])
        )[cor_filter]
        outside_ratio = bad_IDs.sum() / len(bad_IDs)

        # GMM on residuals from current filter
        res = first_rt_diffs[cor_filter]
        weights, sigmas = fit_zero_mean_gmm_1d(res, n_components=2)

        order = np.argsort(sigmas)
        sigmas = sigmas[order]
        weights = weights[order]

        posterior = partial_posterior(weights, sigmas)

        # rt error + mixture plot, saved per percentile (--output_level 3)
        if output_level >= 3:
            plot_rt_residuals_mixture(
                residuals=res,
                feat=feature_percentile,
                weights=weights,
                sigmas=sigmas,
                results_folder=results_folder
            )
        

        logger.info(
            f"Testing Percentile: {feature_percentile}, "
            f"Ratio: {outside_ratio:.4f}, #IDs: {cor_filter.sum()}, Partial Posterior: {posterior:.4f}"
        )

        # Too few good IDs left to calibrate on: stop, and do not use this one
        # if any earlier percentile kept enough.
        if (cor_filter.sum() - bad_IDs.sum()) < 800:
            break
        tested.append((posterior, feature_percentile, cor_filter,
                       first_rt_diffs, first_rt_tolerance))
        if posterior >= 0.99 or outside_ratio < 0.05:
            converged = True
            break

    # No percentile met the stopping criteria: use the one whose IDs were
    # cleanest, by partial posterior.
    if not converged and tested:
        best = max(tested, key=lambda t: t[0])
        _, feature_percentile, cor_filter, first_rt_diffs, first_rt_tolerance = best
        logger.info(f"Using Percentile: {feature_percentile} (highest Partial Posterior, "
                    f"{best[0]:.4f})")
    del tested

    cor_filter = np.logical_and(
        cor_filter,
        np.abs(first_rt_diffs) < first_rt_tolerance
    )

    emp_rt_spl = fast_modal_lowess(
        np.array(output_df.lib_rt)[cor_filter],
        np.array(output_df.rt)[cor_filter],
        .01,
        anchors=1000,
        grid_size=1000,
        post_smooth_frac=0.01
    )

    return cor_filter, emp_rt_spl


def fit_zero_mean_gmm_1d(x, n_components=2, max_iter=200, tol=1e-6):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = x.shape[0]

    # init by splitting on |x| to define narrow and wide components
    abs_x = np.abs(x)
    split = np.median(abs_x)
    resp = np.zeros((n, n_components))
    resp[:, 0] = abs_x <= split
    resp[:, 1] = abs_x > split
    resp /= resp.sum(axis=1, keepdims=True)

    weights = resp.mean(axis=0)
    variances = np.array([
        np.sum(resp[:, k] * x**2) / np.sum(resp[:, k])
        for k in range(n_components)
    ])
    sigmas = np.sqrt(variances)

    def log_likelihood():
        pdfs = np.stack(
            [weights[k] * norm.pdf(x, loc=0.0, scale=sigmas[k])
             for k in range(n_components)],
            axis=1,
        )
        return np.sum(np.log(pdfs.sum(axis=1) + 1e-300))

    prev_ll = log_likelihood()

    # iterate until convergence
    for _ in range(max_iter):
        pdfs = np.stack(
            [weights[k] * norm.pdf(x, loc=0.0, scale=sigmas[k])
             for k in range(n_components)],
            axis=1,
        )
        denom = pdfs.sum(axis=1, keepdims=True) + 1e-300
        resp = pdfs / denom

        weights = resp.mean(axis=0)
        variances = np.array([
            np.sum(resp[:, k] * x**2) / np.sum(resp[:, k])
            for k in range(n_components)
        ])
        sigmas = np.sqrt(variances)

        ll = log_likelihood()
        if abs(ll - prev_ll) < tol:
            break
        prev_ll = ll

    return weights, sigmas


def fit_zero_mean_laplace_uniform_1d(x, max_iter=200, tol=1e-6):
    """
    Fit a zero-centered Laplace + uniform mixture to 1D data by EM.

    The Laplace component captures the sharp, zero-centered core of the error
    distribution; the uniform component absorbs the residual flat background left
    after outlier removal, so the recovered Laplace scale ``b`` reflects only the
    core. Mirrors ``fit_zero_mean_gmm_1d`` in structure.

    Parameters
    ----------
    x : array
        Errors (assumed roughly zero-centered).

    Returns
    -------
    (weight_laplace, b) : tuple of float
        Mixture weight of the Laplace component and its scale parameter ``b``.
        Returns ``(nan, nan)`` when the data has no spread.
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = x.shape[0]

    span = np.max(x) - np.min(x) if n > 0 else 0.0
    if n == 0 or span <= 0:
        return np.nan, np.nan
    uniform_pdf = 1.0 / span

    abs_x = np.abs(x)

    # Floor the Laplace scale at half the data's own resolution.  Mobility is
    # quantised to the TIMS scan grid, so |x| has an atom at zero; without a floor
    # the EM can drive b -> 0 to put infinite density on that atom, which is a
    # degenerate maximum and returns NaN rather than a usable width.
    _nonzero = abs_x[abs_x > 0.0]
    min_scale = 0.5 * float(_nonzero.min()) if _nonzero.size else 0.0
    if min_scale <= 0.0:
        return np.nan, np.nan

    # init: split on the median of |x| into core (Laplace) vs background (uniform)
    split = np.median(abs_x)
    resp_l = (abs_x <= split).astype(float)
    w = resp_l.mean()
    b = np.sum(resp_l * abs_x) / (np.sum(resp_l) + 1e-300)
    if b < min_scale:
        b = min_scale

    def laplace_pdf(scale):
        return np.exp(-abs_x / scale) / (2.0 * scale)

    def log_likelihood():
        mix = w * laplace_pdf(b) + (1.0 - w) * uniform_pdf
        return np.sum(np.log(mix + 1e-300))

    prev_ll = log_likelihood()

    for _ in range(max_iter):
        # E-step
        l_term = w * laplace_pdf(b)
        u_term = (1.0 - w) * uniform_pdf
        denom = l_term + u_term + 1e-300
        resp_l = l_term / denom

        # M-step
        w = resp_l.mean()
        b = np.sum(resp_l * abs_x) / (np.sum(resp_l) + 1e-300)
        if b < min_scale:
            b = min_scale

        ll = log_likelihood()
        if abs(ll - prev_ll) < tol:
            break
        prev_ll = ll

    return w, b


def _im_error_model(im_error):
    """
    Shared fit behind the IM tolerance and its diagnostic plot.

    Removes outliers with a Gaussian 4-sigma cut (mirroring the ``4x`` multiple the
    RT/MS1 fits use), then models the cleaned core with a zero-centered Laplace +
    uniform mixture. Returns ``None`` when there is insufficient data.
    """
    errors = np.asarray(im_error, dtype=float)
    errors = errors[~np.isnan(errors)]
    if errors.shape[0] < 2:
        return None

    # Gaussian outlier removal: fit a Gaussian, drop |error| >= 4*sigma
    try:
        _, _, sigma = fit_gaussian(errors)
    except Exception:
        logger.info("IM tolerance: Gaussian outlier-removal fit failed; skipping")
        return None
    sigma = np.abs(sigma)
    cut = 4.0 * sigma
    clean = errors[np.abs(errors) < cut]
    if clean.shape[0] < 2:
        return None

    # Laplace + uniform mixture on the cleaned core
    weight, b = fit_zero_mean_laplace_uniform_1d(clean)
    if not np.isfinite(b) or b <= 0:
        return None

    # 99% central coverage of the zero-mean Laplace core: P(|x| <= t) = 1-exp(-t/b),
    # so t = -b*ln(0.01) = b*ln(100) = 4.605*b (= 3.26 core SD).
    #
    # Not the 4*SD (= 5.657*b, 99.65%) idiom the RT/MS1 tolerances use.  Coverage
    # of the core is the criterion that matters here: matching is far more damaged
    # by dropping real co-mobile fragments than by admitting a few interferers, so
    # the tolerance is set by how much genuine signal it keeps, not by how likely
    # a fragment at the boundary is to be real (at 99% coverage that is only ~20%).
    tolerance = float(b * np.log(100.0))
    return {"errors": errors, "sigma": sigma, "cut": cut, "clean": clean,
            "weight": weight, "b": b, "tolerance": tolerance}


def fit_im_tolerance(im_error):
    """ #TODO what is this function even for?
    Derive an ion-mobility (1/K0) tolerance from per-PSM IM errors.

    Follows the RT/MS1 tolerance pattern: Gaussian 4-sigma outlier removal, then a
    zero-centered Laplace + uniform mixture on the cleaned core, returning
    4*SD of the Laplace core (SD = b*sqrt(2)) as the tolerance.

    Parameters
    ----------
    im_error : array
        Per-PSM IM error (median matched-fragment 1/K0 minus precursor 1/K0).

    Returns
    -------
    float or None
        The optimized IM tolerance, or ``None`` when there is insufficient IM data.
    """
    model = _im_error_model(im_error)
    if model is None:
        return None
    return model["tolerance"]


def _im_loess(x, y):
    """Robust LOESS through (library 1/K0, observed 1/K0), as an interpolator."""
    frac = min(0.95, max(0.15, 2000 / len(x)))
    fitted = lowess(y, x, frac=frac, it=2, delta=0.002, return_sorted=True)
    # collapse duplicate x (discrete TIMS grid) for interp1d
    xu, idx = np.unique(fitted[:, 0], return_index=True)
    yu = fitted[idx, 1]
    return interp1d(xu, yu, bounds_error=False, fill_value=(yu[0], yu[-1]))


def fit_im_alignment(lib_im, obs_im):
    """
    Calibrate library ion mobility onto observed 1/K0.

    The wrong-match population (cross-charge pairs offset well above the
    band) can be the local majority in sparse regions, where any local
    estimator gets captured by it.  Globally it never is -- so it is removed
    globally first: residual from the band trendline as the split axis, a
    2-component mixture on that residual, and the upper component excised
    when it is a separated minority.  A robust LOESS (local linear,
    bisquare iterations) is then fit through the cleaned band, followed by
    the usual trim-and-refit against the curve.  Local-linear fitting has
    no boundary bias, so sparse tails follow whatever trend the band has
    there.  Everything is O(n) or runs on a bounded subsample.

    Distinct from ``fit_im_tolerance``, which measures the spread of *observed* IM
    (matched-fragment median minus precursor 1/K0) and never looks at the library.

    Parameters
    ----------
    lib_im, obs_im : array
        Per-PSM library IM and observed 1/K0, same length.

    Returns
    -------
    callable or None
        ``f(library_im) -> observed_im``, or ``None`` when there is nothing to fit.
    """
    from sklearn.mixture import GaussianMixture

    lib = np.asarray(lib_im, dtype=float)
    obs = np.asarray(obs_im, dtype=float)
    if lib.shape != obs.shape:
        raise ValueError(
            f"lib_im and obs_im differ in length: {lib.shape} vs {obs.shape}")

    good = np.isfinite(lib) & np.isfinite(obs)
    n = int(good.sum())
    if n < 10:
        logger.info(f"IM alignment: {n} usable anchors; skipping")
        return None

    x, y = lib[good], obs[good]

    # Global cloud gate: split axis = residual from the band trendline
    # (O(n) least squares -- the cloud shifts the intercept, not the
    # direction), then a 2-component Gaussian mixture on the residual.
    # The +1/cross-charge population is always present in this data, so the
    # upper-mean component is always excised.
    coeffs = np.linalg.lstsq(np.column_stack([x, np.ones_like(x)]), y, rcond=None)[0]
    resid = y - (coeffs[0] * x + coeffs[1])
    sub = resid[:: max(1, n // 10_000)].reshape(-1, 1)
    gm = GaussianMixture(2, random_state=0, n_init=1).fit(sub)
    lo = int(np.argmin(gm.means_.ravel()))
    band = gm.predict(resid.reshape(-1, 1)) == lo
    if int(band.sum()) < 10:
        return None

    spl = _im_loess(x[band], y[band])

    # Trim against the curve and refit on survivors
    diffs = spl(x[band]) - y[band]
    sd = 1.4826 * np.median(np.abs(diffs - np.median(diffs)))
    keep = np.abs(diffs) < 4 * sd if sd > 0 else np.ones(int(band.sum()), dtype=bool)
    if int(keep.sum()) < 10:
        return spl

    return _im_loess(x[band][keep], y[band][keep])


# Below this many anchors the model choice and the accuracy fit are scored on a
# handful of held-out rows (20% of 100 is 20), which says nothing about the
# calibration.  An IM run with fewer is broken upstream, so it is an error.
MIN_IM_ANCHORS = 100


class IMCalibration:
    """This run's ion-mobility calibration: two predictors and the winner.

    ``jrif`` predicts observed 1/K0 from (sequence, charge) and is always
    present.  ``spline`` maps the library's own IM onto observed 1/K0 and is
    None when the library has no IM.  ``winner`` ("JRIF" or "library") is the
    one that scored better on held-out anchors; the other fills the winner's
    gaps in :func:`aligned_library_im`.
    """

    def __init__(self, winner, jrif, spline=None):
        if winner not in ("JRIF", "library"):
            raise ValueError(f"unknown IM model {winner!r}")
        if winner == "library" and spline is None:
            raise ValueError("library IM cannot win without a library-IM alignment")
        self.winner = winner
        self.jrif = jrif
        self.spline = spline


def calibrate_im(mod_seqs, charges, obs_im, lib_im, *, tag=None,
                 holdout_fraction=0.2, seed=42):
    """Calibrate IM prediction on this run's anchors and choose a model.

    JRIF is calibrated on (sequence, charge, observed 1/K0).  When the library
    carries IM, the library-IM alignment is fitted on the same training rows,
    and both are scored on the same held-out rows by median absolute error --
    robust to the false-match tail the anchors always carry.  The winner's
    held-out residuals set the run's IM accuracy.

    Nothing here falls back: too few anchors, an alignment that cannot fit a
    library that has IM, or an accuracy fit that fails all raise.

    Returns ``(im_cal, holdout, resid_model)``: the calibration, the held-out
    anchors with each model's prediction, and the accuracy fit
    (``_im_error_model``) on the winner's residuals.
    """
    from src.rt_predictor import JmodIMPredictor
    from src.utils.errors import JModError

    anchors = pd.DataFrame({
        "mod_seq": list(mod_seqs),
        "z": np.asarray(charges, dtype=float),
        "im": np.asarray(obs_im, dtype=float),
        "lib_im": np.asarray(lib_im, dtype=float),
    })
    anchors = anchors[np.isfinite(anchors["im"]) & np.isfinite(anchors["z"])]
    if len(anchors) < MIN_IM_ANCHORS:
        raise JModError(
            f"Ion mobility data, but only {len(anchors)} first-search anchors carry an "
            f"observed 1/K0 (need {MIN_IM_ANCHORS}); cannot calibrate IM")

    holdout = anchors.sample(frac=holdout_fraction, random_state=seed)
    train = anchors.drop(holdout.index)
    holdout = holdout.copy()

    jrif = JmodIMPredictor.calibrate(train, tag=tag)
    holdout["JRIF"] = jrif.predict(holdout["mod_seq"].tolist(), holdout["z"].to_numpy())

    spline = None
    if np.isfinite(anchors["lib_im"]).any():
        spline = fit_im_alignment(train["lib_im"].to_numpy(), train["im"].to_numpy())
        if spline is None:
            raise JModError(
                "The library has ion mobility, but it could not be aligned to the "
                f"observed 1/K0 of {len(train)} training anchors")
        lib = holdout["lib_im"].to_numpy()
        pred = np.full(len(holdout), np.nan)
        pred[np.isfinite(lib)] = spline(lib[np.isfinite(lib)])
        holdout["library"] = pred

    models = ["JRIF"] + (["library"] if spline is not None else [])
    scored = np.logical_and.reduce([np.isfinite(holdout[m].to_numpy()) for m in models])
    if not scored.any():
        raise JModError(f"No held-out anchor has a prediction from every IM model ({models})")
    obs = holdout["im"].to_numpy()[scored]
    scores = {m: float(np.median(np.abs(holdout[m].to_numpy()[scored] - obs))) for m in models}
    winner = min(scores, key=scores.get)
    logger.info("Fine-tuned ion mobilities chosen" if winner == "JRIF" else "Empirical ion mobilities chosen")

    resid = (holdout["im"] - holdout[winner]).to_numpy()
    resid_model = _im_error_model(resid[np.isfinite(resid)])
    if resid_model is None:
        raise JModError(
            f"Could not fit the IM accuracy from {int(np.isfinite(resid).sum())} "
            f"held-out {winner} residuals")

    return IMCalibration(winner, jrif, spline), holdout, resid_model


def aligned_library_im(library, im_cal):
    """Every library entry's 1/K0 in this run's observed units.

    Uses the chosen model of *im_cal*, filling its gaps from the other model
    (an entry with no library IM, or a peptide JRIF cannot represent).  Decoys
    take their parent's value -- unlike m/z there is no decoy offset, since
    shifting it would reject decoys systematically and break FDR; decoys with
    no parent are predicted from their own sequence.

    All-NaN only when *im_cal* is None, i.e. the data has no ion mobility.
    """
    n = len(library)
    if im_cal is None:
        return np.full(n, np.nan, dtype=np.float64)

    parents = np.asarray(library.parent_idx)
    own = np.flatnonzero(parents < 0)  # targets, and decoys with no parent

    from_library = np.full(own.size, np.nan)
    if im_cal.spline is not None:
        lib_im = np.asarray(library.ion_mob, dtype=np.float64)[own]
        ok = np.isfinite(lib_im)
        from_library[ok] = im_cal.spline(lib_im[ok])

    # JRIF only where it is needed: everywhere when it won, else the gaps.
    need = np.ones(own.size, dtype=bool) if im_cal.winner == "JRIF" else ~np.isfinite(from_library)
    from_jrif = np.full(own.size, np.nan)
    if need.any():
        idx = own[need]
        from_jrif[need] = im_cal.jrif.predict([library.mod_seq[i] for i in idx],
                                              np.asarray(library.prec_z)[idx])

    first, second = ((from_jrif, from_library) if im_cal.winner == "JRIF"
                     else (from_library, from_jrif))
    values = np.where(np.isfinite(first), first, second)

    aligned = np.full(n, np.nan, dtype=np.float64)
    aligned[own] = values
    has_parent = parents >= 0
    aligned[has_parent] = aligned[parents[has_parent]]

    n_filled = int((~np.isfinite(first) & np.isfinite(second)).sum())
    n_missing = int((~np.isfinite(aligned)).sum())
    # TODO: keep this log line?  RT has no counterpart.
    logger.info(f"Library IM from {im_cal.winner} for {n} entries"
                + (f" ({n_filled} filled from the other model)" if n_filled else "")
                + f", range {np.nanmin(aligned):.4f}-{np.nanmax(aligned):.4f}")
    if n_missing:
        logger.warning(f"{n_missing} of {n} library entries have no IM prediction "
                       f"and pass the IM candidate gate unchecked")
    return aligned


def plot_im_prediction(obs_im, pred_im, results_folder=None, label="JRIF"):
    """Observed against predicted 1/K0 on held-out anchors (IMfit.png).

    The sequence-model counterpart of plot_im_alignment's IMfit.png, whose x
    axis is the library's own IM and so does not exist for this model.
    """
    if results_folder is None:
        return
    obs = np.asarray(obs_im, dtype=float)
    pred = np.asarray(pred_im, dtype=float)
    good = np.isfinite(obs) & np.isfinite(pred)
    obs, pred = obs[good], pred[good]
    if obs.size == 0:
        return

    fig, ax = panel()
    ax.scatter(pred, obs, s=2, alpha=0.3, edgecolors="none", color="tab:blue")
    lo = min(pred.min(), obs.min())
    hi = max(pred.max(), obs.max())
    ax.plot([lo, hi], [lo, hi], color="grey", linestyle=":", linewidth=1, label="identity")
    ax.set_xlabel(f"predicted 1/K0 ({label})")
    ax.set_ylabel("observed 1/K0 (held out)")
    ax.set_title("IM prediction")
    ax.legend()
    save_figure(os.path.join(results_folder, "IMfit.png"), fig)


def plot_im_error_mixture(im_error, results_folder=None, grid_delta=0.00127,
                          filename="im_precision.png",
                          xlabel="fragment 1/K0 - PSM fragment median",
                          title="IM Precision (fragment spread)"):
    """
    Histogram of IM errors with the fitted Laplace core and derived tolerance.

    Mirrors ``plot_rt_residuals_mixture``. ``grid_delta`` jitter smears the discrete
    TIMS-scan-grid comb so the underlying continuous shape is visible.
    """
    model = _im_error_model(im_error)
    if model is None or results_folder is None:
        return

    errors = model["clean"]
    b = model["b"]
    weight = model["weight"]
    tol = model["tolerance"]

    # jitter to smear the discrete TIMS grid (doc section 7)
    if grid_delta and grid_delta > 0:
        jitter = np.linspace(-grid_delta / 2.0, grid_delta / 2.0, errors.shape[0])
        plot_vals = errors + jitter
    else:
        plot_vals = errors

    max_abs = np.percentile(np.abs(errors), 99) if errors.size else model["cut"]
    bins = np.linspace(-max_abs, max_abs, 80)

    panel()
    plt.hist(plot_vals, bins=bins, density=True, alpha=0.5,
             edgecolor="black", linewidth=0.5)

    x = np.linspace(-max_abs, max_abs, 500)
    laplace_pdf = weight * np.exp(-np.abs(x) / b) / (2.0 * b)
    plt.plot(x, laplace_pdf, linewidth=2, label=f"Laplace core (b={b:.4f})")

    ax = plt.gca()
    ax.axvline(0, color="black", linewidth=1)
    ax.axvline(tol, color="red", linestyle="--", linewidth=1,
               label=f"tol = {tol:.4f}")
    ax.axvline(-tol, color="red", linestyle="--", linewidth=1)

    plt.legend()
    plt.xlabel(xlabel)
    plt.ylabel("density")
    plt.title(title)
    save_figure(os.path.join(results_folder, filename))


def plot_im_error_vs_intensity(frag_mobility_lists, frag_intensity_lists,
                               results_folder=None, tol=None):
    """IM error against fragment intensity.

    Each matched fragment contributes one point: its deviation from its own PSM's
    median 1/K0 (the quantity the precision tolerance gates on) against its
    observed intensity. The question this answers is whether IM error is
    intensity-dependent -- weak fragments are measured over fewer mobility scans,
    so if their spread is materially wider, a single flat tolerance is either too
    loose for strong fragments or too tight for weak ones.

    Overlays the per-decile 95th percentile of |deviation| so the trend is
    readable through the density.
    """
    if results_folder is None:
        return

    devs, ints = [], []
    for vals, intens in zip(frag_mobility_lists, frag_intensity_lists):
        if vals is None or intens is None:
            continue
        m = np.array([v if v is not None else np.nan for v in vals], dtype=float)
        w = np.array([v if v is not None else np.nan for v in intens], dtype=float)
        if m.shape != w.shape:
            continue
        ok = np.isfinite(m) & np.isfinite(w) & (w > 0)
        if ok.sum() < 2:
            continue
        m = m[ok]
        devs.append(m - np.median(m))
        ints.append(w[ok])
    if not devs:
        return
    devs = np.concatenate(devs)
    ints = np.concatenate(ints)
    if devs.size == 0:
        return

    log_int = np.log10(ints)
    y_max = np.percentile(np.abs(devs), 99)
    y_max = y_max if y_max > 0 else 0.01
    if tol is not None and np.isfinite(tol):
        y_max = max(y_max, tol * 1.2)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    hb = ax.hexbin(log_int, devs, gridsize=60,
                   extent=(log_int.min(), log_int.max(), -y_max, y_max),
                   bins="log", cmap="Blues", mincnt=1)
    fig.colorbar(hb, ax=ax, label="fragments (log count)")

    # Per-decile spread: 95th percentile of |deviation| within each intensity bin
    edges = np.percentile(log_int, np.linspace(0, 100, 11))
    edges = np.unique(edges)
    if edges.size >= 3:
        centers, spreads = [], []
        for lo_e, hi_e in zip(edges[:-1], edges[1:]):
            sel = (log_int >= lo_e) & (log_int <= hi_e)
            if sel.sum() < 20:
                continue
            centers.append(0.5 * (lo_e + hi_e))
            spreads.append(np.percentile(np.abs(devs[sel]), 95))
        if centers:
            ax.plot(centers, spreads, color="darkorange", marker="o", markersize=3,
                    linewidth=1.5, label="95th pct |deviation| per intensity decile")
            ax.plot(centers, -np.array(spreads), color="darkorange", marker="o",
                    markersize=3, linewidth=1.5)

    ax.axhline(0, color="black", linewidth=1)
    if tol is not None and np.isfinite(tol):
        ax.axhline(tol, color="red", linestyle="--", linewidth=1,
                   label=f"precision tol = {tol:.4f}")
        ax.axhline(-tol, color="red", linestyle="--", linewidth=1)
    ax.set_ylim(-y_max, y_max)
    ax.set_xlabel("log10(fragment intensity)")
    ax.set_ylabel("fragment 1/K0 - PSM fragment median")
    ax.set_title(f"IM error vs fragment intensity (n={devs.size})")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    save_figure(debug_folder(results_folder) + "/im_error_vs_intensity.png", fig)


def plot_im_alignment(lib_im, obs_im, im_spl, output_level, results_folder=None,
                      grid_delta=0.00127, resid_model=None):
    """
    Diagnostics for the library-IM -> observed-IM calibration.

    Writes IMfit.png (observed vs library 1/K0 with the fitted curve, mirroring
    RTfit.png) and IMdiff.png (residual histogram).  The residuals are jittered
    by +/- grid_delta/2, as plot_im_error_mixture does, so the discrete TIMS scan
    grid doesn't render as a comb.
    """
    if results_folder is None:
        return

    lib = np.asarray(lib_im, dtype=float)
    obs = np.asarray(obs_im, dtype=float)
    good = np.isfinite(lib) & np.isfinite(obs)
    lib, obs = lib[good], obs[good]
    if lib.size == 0:
        return

    # Fit the residual mixture once; every panel below reports the same accuracy
    # tolerance from it.  This is the error of the *library's* prediction, which
    # is what these figures are about -- distinct from config.opt_im_precision,
    # the spread of a precursor's fragments, which belongs on im_precision.png.
    if resid_model is None:
        resid_all = obs - im_spl(lib)
        resid_model = _im_error_model(resid_all[np.isfinite(resid_all)])
    acc_tol = resid_model["tolerance"] if resid_model is not None else np.nan

    # Panel 1: the fit itself
    fig, ax = panel()
    ax.scatter(lib, obs, s=2, alpha=0.15, edgecolors="none", color="tab:blue")
    xs = np.linspace(lib.min(), lib.max(), 500)
    ax.plot(xs, im_spl(xs), color="red", linewidth=1.5, label="modal LOWESS fit")
    lo = min(lib.min(), obs.min())
    hi = max(lib.max(), obs.max())
    ax.plot([lo, hi], [lo, hi], color="grey", linestyle=":", linewidth=1,
            label="identity")
    ax.set_xlabel("library 1/K0")
    ax.set_ylabel("observed 1/K0")
    ax.set_title(f"IM alignment (n={lib.size})")
    ax.legend()
    save_figure(os.path.join(results_folder, "IMfit.png"), fig)

    # Panel 2 (--output_level 3): residuals vs library IM, with the tolerance band -- the analogue of
    # RtResidual.png.  Structure here (a trend rather than a flat band) is what
    # would show a single global fit is not enough, e.g. a per-charge dependence.
    if output_level >= 3:
        resid_vs_x = obs - im_spl(lib)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(lib, resid_vs_x, s=1,
                   alpha=min(1.0, 5.0 / ((lib.size // 1000) + 1)))
        lo_x, hi_x = float(lib.min()), float(lib.max())
        ax.plot([lo_x, hi_x], [0, 0], color="r", linestyle="--", alpha=.5)
        if np.isfinite(acc_tol):
            ax.plot([lo_x, hi_x], [acc_tol] * 2, color="g", linestyle="--",
                    alpha=.5, label=f"library IM accuracy = {acc_tol:.4f}")
            ax.plot([lo_x, hi_x], [-acc_tol] * 2, color="g", linestyle="--", alpha=.5)
        span = np.percentile(np.abs(resid_vs_x[np.isfinite(resid_vs_x)]), 98)
        if np.isfinite(acc_tol):
            span = max(span, acc_tol * 1.5)
        ax.set_ylim(-span, span)
        ax.set_xlabel("library 1/K0")
        ax.set_ylabel("IM residual (observed - aligned)")
        ax.set_title("IM alignment residuals vs library 1/K0")
        ax.legend()
        fig.tight_layout()
        save_figure(debug_folder(results_folder) + "/IMresidual.png", fig)

    # Panel 3: residuals after alignment, with the Laplace + uniform mixture.
    # The residuals are a sharp core (correctly aligned PSMs) on a flat background
    # of false matches whose IM is unrelated to the library, so a plain SD reports
    # the background rather than the calibration.  Same decomposition
    # plot_im_error_mixture applies to the tolerance errors.
    resid = obs - im_spl(lib)
    resid = resid[np.isfinite(resid)]
    if resid.size == 0:
        return

    model = resid_model
    if model is None:
        return

    errors = model["clean"]
    b = model["b"]
    weight = model["weight"]

    if grid_delta and grid_delta > 0:
        jitter = np.linspace(-grid_delta / 2.0, grid_delta / 2.0, errors.shape[0])
        plot_vals = errors + jitter
    else:
        plot_vals = errors

    max_abs = np.percentile(np.abs(errors), 99) if errors.size else model["cut"]
    # Keep the tolerance line inside the axes; otherwise it can sit beyond the
    # 99th percentile of the residuals and simply not be drawn.
    max_abs = max(max_abs, model["tolerance"] * 1.1)
    bins = np.linspace(-max_abs, max_abs, 80)

    fig, ax = panel()
    # Before/after overlay, as RTdiff.png does: unaligned (observed - raw library)
    # against aligned, so the correction is visible rather than implied.
    before = obs - lib
    ax.hist(before[np.abs(before) <= max_abs], bins=bins, density=True, alpha=0.4,
            edgecolor="black", linewidth=0.5, label="unaligned")
    ax.hist(plot_vals, bins=bins, density=True, alpha=0.5,
            edgecolor="black", linewidth=0.5, label="aligned")
    xs = np.linspace(-max_abs, max_abs, 500)
    ax.plot(xs, weight * np.exp(-np.abs(xs) / b) / (2.0 * b), linewidth=2,
            label=f"Laplace core (b={b:.4f}, w={weight:.2f})")
    ax.axvline(0, color="black", linewidth=1)
    # Lines mark the tolerance (4 x core SD), matching plot_im_error_mixture, so
    # a red dashed line means the same thing in both IM figures: where a gate
    # built on this distribution would cut. The core SD stays in the label.
    core_sd = b * np.sqrt(2.0)
    tol = model["tolerance"]
    ax.axvline(tol, color="red", linestyle="--", linewidth=1,
               label=f"tol = {tol:.4f} (core SD {core_sd:.4f})")
    ax.axvline(-tol, color="red", linestyle="--", linewidth=1)
    ax.set_xlabel("observed - aligned library 1/K0")
    ax.set_ylabel("density")
    ax.set_title("IM alignment residuals")
    ax.legend()
    save_figure(os.path.join(results_folder, "IMdiff.png"), fig)


def partial_posterior(weights, sigmas):
    """The narrow component's share of the middle 99.9% of the two-component
    zero-mean mixture (*weights*, *sigmas*): within 3.29 of its sigmas of 0.
    empirical_fit's stopping criterion."""
    order = np.argsort(sigmas)
    weights, sigmas = weights[order], sigmas[order]
    k = 3.29 * sigmas[0]
    num = weights * (2.0 * norm.cdf(k / sigmas) - 1.0)
    return num[0] / num.sum()


def plot_rt_residuals_mixture(residuals,
                              feat,
                              weights=None,
                              sigmas=None,
                              results_folder=None):
    """
    Make the RT residual histogram + 2-comp zero-mean GMM overlay and partial
    posterior text (partial_posterior).
    """
    res = np.asarray(residuals, dtype=float)
    res = res[~np.isnan(res)]

    # sort so comp 0 is narrow
    order = np.argsort(sigmas)
    sigmas = sigmas[order]
    weights = weights[order]

    posterior = partial_posterior(weights, sigmas)

    max_abs = np.percentile(np.abs(res), 99)
    bins = np.linspace(-max_abs, max_abs, 80)

    plt.figure(figsize=(6, 4))

    counts, edges, _ = plt.hist(
        res,
        bins=bins,
        density=True,
        alpha=0.5,
        edgecolor="black",
        linewidth=0.5,
    )

    x = np.linspace(edges[0], edges[-1], 500)

    comp_pdfs = [
        weights[k] * norm.pdf(x, loc=0.0, scale=sigmas[k])
        for k in range(2)
    ]
    mixture_pdf = comp_pdfs[0] + comp_pdfs[1]

    plt.plot(x, mixture_pdf, label="mixture", linewidth=2)
    plt.plot(x, comp_pdfs[0], linestyle="--",
             label=f"comp 1 (σ={sigmas[0]:.3f})")
    plt.plot(x, comp_pdfs[1], linestyle="--",
             label=f"comp 2 (σ={sigmas[1]:.3f})")

    ax = plt.gca()
    ax.axvline(0, color="black", linewidth=1)

    ax.text(
        0.98, 0.95,
        f"Partial posterior = {posterior:.4f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=12,
        bbox=dict(facecolor="white", alpha=0.6, edgecolor="none"),
    )

    plt.legend()
    plt.xlabel("fit_rt - rt")
    plt.ylabel("density")
    plt.title(f"RT Residuals After Alignment {feat}")
    plt.tight_layout()

    # A --output_level 3 figure.  The final fit (_empirical_final, _fine_tuned_final) by
    # name, a percentile tried as p<percentile>
    if results_folder is not None:
        folder = debug_folder(results_folder)
        if isinstance(feat, str):
            save_figure(folder + f"/rt_residuals{feat}.png")
        else:
            save_figure(folder + f"/rt_residuals_p{feat}.png")

    else:
        plt.close()

    return posterior


def cdf_data(rt_diffs,limit=3):
    """
    Convert differnces to format for cdf cacluation    

    Parameters
    ----------
    rt_diffs : array
        Retention time errors.
    limit : float, optional
        Exclude errors greater than this value. The default is 3.

    Returns
    -------
    data : array
        Filtered and ordered retention time errors.
    p : array
        Corresponding proportions less than each error.
    cdf_auc : float
        Area under the CDF described by data and p.

    """
    data = np.sort(np.abs(rt_diffs)[np.abs(rt_diffs) < limit])
    data = np.append(data,limit)
    p = np.arange(len(data)) / (len(data) - 1)
    cdf_auc = auc(data,p)
    
    return data, p, cdf_auc
        

def _data_points(x, y):
    """The data of a fit plot: small blue points, fainter the more there are,
    so dense regions show their density and the fit drawn over them stays clear."""
    x = np.asarray(x, dtype=float)
    alpha = min(0.8, max(0.1, 5 / ((x.size // 1000) + 1)))
    plt.scatter(x, np.asarray(y, dtype=float), s=3, alpha=alpha, color=BLUE, edgecolors="none", zorder=2)


def _fit_line(x, fit):
    """A fitted curve over its data: a thin orange line through its values at
    the data's x, in x order."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x)
    plt.plot(x[order], np.asarray(fit, dtype=float)[order], color=ORANGE, linewidth=1.2, zorder=3)


def alignment_plots(filtered_output, 
                    orig_spl, 
                    rt_spl,
                    f_rt_mz,
                    mz_spl,
                    rt_dist_params,
                    rt_tol,
                    ms1_tol,
                    results_folder=None,
                    rt_choice=None):
        """The first search's RT and m/z alignment figures, for the run's report
        page.  *rt_choice* ("empirical" or "fine-tuned"), the RT model chosen, is
        named in RTfit's title."""
        # TODO: no RT unit in these titles and axes: once RT units are standardized
        # across vendors (minutes on .raw/.mzML, seconds on .d), put the unit here.
        ##plot RT alignment
        panel()
        _data_points(filtered_output.lib_rt, filtered_output.rt)
        _fit_line(filtered_output.lib_rt, orig_spl(filtered_output.lib_rt))
        # plt.legend()
        plt.title("Observed vs Library RT")
        plt.xlabel("Library RT")
        plt.ylabel("Observed RT")
        # plt.show()
        if results_folder is not None:
            save_figure(os.path.join(results_folder, "OriginalRTfit.png"))
        
        
        ##plot RT alignment
        panel()
        _data_points(filtered_output.updated_lib_rt, filtered_output.rt)
        _fit_line(filtered_output.updated_lib_rt, rt_spl(filtered_output.updated_lib_rt))
        # plt.legend()
        plt.title("Observed vs Updated RT" + (f": {rt_choice} chosen" if rt_choice else ""))
        plt.xlabel("Updated Library RT")
        plt.ylabel("Observed RT")
        # plt.show()
        if results_folder is not None:
            save_figure(os.path.join(results_folder, "RTfit.png"))
        
        
        panel()
        plt.scatter(filtered_output.updated_lib_rt,
                    (filtered_output.rt-rt_spl(filtered_output.updated_lib_rt)),label="Original_RT",s=.1)
        min_rt = np.min(filtered_output.updated_lib_rt)
        max_rt = np.max(filtered_output.updated_lib_rt)
        plt.plot([min_rt,max_rt],[0,0],color="r",linestyle="--",alpha=.5)
        plt.plot([min_rt,max_rt],[rt_tol,rt_tol],color="g",linestyle="--",alpha=.5)
        plt.plot([min_rt,max_rt],[-rt_tol,-rt_tol],color="g",linestyle="--",alpha=.5)
        # plt.scatter(output_rts,rt_spl(output_rts),label="Predicted_RT",s=1)
        # plt.legend()
        lims = plt.ylim()
        y_lim = min(10,np.max(np.abs(lims)))
        # plt.ylim(-y_lim,y_lim)
        plt.title("RT Residuals")
        plt.xlabel("Updated Library RT")
        plt.ylabel("RT Residuals")
        # plt.show()
        if results_folder is not None:
            save_figure(os.path.join(results_folder, "RtResidual.png"))
        
        
        panel()
        vals,bins,_ = plt.hist((filtered_output.rt-orig_spl(filtered_output.lib_rt)),100,density=True,alpha=.5,label="Original RT")
        vals,bins,_ = plt.hist((filtered_output.rt-rt_spl(filtered_output.updated_lib_rt)),100,density=True,alpha=.5,label="Updated RT")
        plt.plot(np.linspace(-rt_tol,rt_tol,100),gaussian(np.linspace(-rt_tol,rt_tol,100), *rt_dist_params),label="Updated RT fit")
        plt.vlines([-rt_tol,rt_tol],0,max(vals),color="r")
        # plt.vlines([-4*rt_stddev,4*rt_stddev],0,max(vals),color="g")
        plt.text(rt_tol,max(vals),np.round(rt_tol,2))
        plt.title("RT Calibration")
        plt.xlabel("RT difference")
        plt.ylabel("Frequency")
        plt.legend()
        # plt.show()
        if results_folder is not None:
            save_figure(os.path.join(results_folder, "RTdiff.png"))
        

        ##plot mz rt alignment
        panel()
        _data_points(filtered_output.updated_lib_rt, filtered_output.mz_diffs)
        _fit_line(filtered_output.updated_lib_rt, f_rt_mz(filtered_output.updated_lib_rt))
        # plt.legend()
        plt.title("Precursor m/z error over RT", pad=14)   # above the 1e-5
        plt.xlabel("Updated RT")
        plt.ylabel("m/z difference (relative)")
        # plt.show()
        if results_folder is not None:
            save_figure(os.path.join(results_folder, "MZrtfit.png"))
        

        ##plot mz alignment
        panel()
        _data_points(filtered_output.mz, filtered_output.mz_diffs - f_rt_mz(filtered_output.updated_lib_rt))
        _fit_line(filtered_output.mz, mz_spl(filtered_output.mz))
        # plt.legend()
        plt.title("Precursor m/z error over m/z, after RT correction", pad=14)
        plt.xlabel("m/z")
        plt.ylabel("m/z difference (relative)")
        # plt.show()
        if results_folder is not None:
            save_figure(os.path.join(results_folder, "MZfit.png"))
        
        
        
        ## plot mz diff
        panel()
        plt.hist(np.array(filtered_output.mz_diffs),100,label="Theoretical m/z")
        # plt.hist(((np.array(id_mzs)+np.array(filtered_output.mz_diffs)*id_mzs)-mz_func(id_mzs, output_rts))/id_mzs,100,alpha=.5)
        # plt.hist(((np.array(id_mzs)+np.array(filtered_output.mz_diffs)*id_mzs)-mz_spl(id_mzs))/id_mzs,100,alpha=.5)
        vals,bins,_ = plt.hist((filtered_output.mz_diffs-mz_spl(filtered_output.mz)-f_rt_mz(filtered_output.updated_lib_rt)),100,alpha=.5,label="Updated m/z")
        plt.vlines([-ms1_tol,ms1_tol],0,max(vals)*.8,color="r")
        # plt.vlines([-4*mz_stddev,4*mz_stddev],0,50,color="g")
        plt.text(ms1_tol,max(vals)*.8,f"{np.round(1e6*ms1_tol,2)} ppm")
        plt.title("m/z Calibration")
        plt.xlabel("m/z difference (relative)")
        plt.ylabel("Frequency")
        plt.legend()
        # plt.show()
        if results_folder is not None:
            save_figure(os.path.join(results_folder, "MZdiff.png"))
    
    
        plt.close("all")
        
        
        
def cdf_plots(emp_data,emp_p,percentile,boundary,pred_data=None,pred_p=None,results_folder=None):  
        ### Plot the CDFs with elbow points
        
        plt.figure(figsize=(8, 5))
        plt.plot(emp_data, emp_p, label="Original CDF", linestyle='-')
        
        # plt.scatter(elbow_emp_x, elbow_emp_y, color='blue', label=f'Original Elbow at {elbow_emp_x:.2f}', zorder=3)
        # plt.scatter(elbow_pred_x, elbow_pred_y, color='red', label=f'Finetuned Elbow at {elbow_pred_x:.2f}', zorder=3)
        
        
        # emp_abs_errors_med = np.median(np.abs(all_emp_diffs[all_emp_diffs<limit]-np.median(all_emp_diffs[all_emp_diffs<limit])))
        emp_abs_errors_med = np.median(emp_data)
        plt.plot(emp_data,stats.expon.cdf(emp_data,loc=0,scale=emp_abs_errors_med/np.log(2)),linestyle="--",color=colours[0],label="Emp Expon CDF")
        emp_exp_999 = stats.expon.ppf(percentile,scale=emp_abs_errors_med/np.log(2))
        plt.scatter([emp_exp_999], [percentile],c=colours[0],label=f"Emp Expon {percentile}: {emp_exp_999:.2f}",marker="*")
        plt.plot(emp_data,stats.halfnorm.cdf(emp_data,loc=0,scale=np.power(emp_abs_errors_med*1.4826,1)),linestyle=":",color=colours[0],label="Emp Norm CDF")
        emp_gauss_999 = stats.halfnorm.ppf(percentile,scale=emp_abs_errors_med*1.4826)
        plt.scatter([emp_gauss_999], [percentile],c=colours[0],label=f"Emp Norm {percentile}: {emp_gauss_999:.2f}")
        if pred_data is not None:
            plt.plot(pred_data, pred_p, label="Finetuned CDF", linestyle='-')
            # pred_abs_errors_med = np.median(np.abs(all_pred_diffs[all_pred_diffs<limit]-np.median(all_pred_diffs[all_pred_diffs<limit])))
            pred_abs_errors_med = np.median(pred_data)
            plt.plot(pred_data,stats.expon.cdf(pred_data,loc=0,scale=pred_abs_errors_med/np.log(2)),linestyle="--",color=colours[1],label="Pred Exp CDF")
            pred_exp_999 = stats.expon.ppf(percentile,scale=pred_abs_errors_med/np.log(2))
            plt.scatter([pred_exp_999], [percentile],c=colours[1],label=f"Pred Expon {percentile}: {pred_exp_999:.2f}",marker="*")
            plt.plot(pred_data,stats.halfnorm.cdf(pred_data,loc=0,scale=np.power(pred_abs_errors_med*1.4826,1)),linestyle=":",color=colours[1],label="Pred Norm CDF")
            pred_gauss_999 = stats.halfnorm.ppf(percentile,scale=pred_abs_errors_med*1.4826)
            plt.scatter([pred_gauss_999], [percentile],c=colours[1],label=f"Pred Norm {percentile}: {pred_gauss_999:.2f}")
        
        
        plt.vlines(boundary,0,1,colors="r",linestyle="--",label="Boundary")
        
        plt.xlabel("RT Differences")
        plt.ylabel("Cumulative Probability")
        plt.legend()
        plt.title("Finding an optimal RT library")
        if results_folder is not None:
            save_figure(debug_folder(results_folder) + "/RTelbows.png")
        else:
            plt.close()
        
        plt.close("all")

def ms2_tolerance(file_name, ms1_tol, mz_tol):
    """The run's MS2 m/z tolerance (RunState.opt_ms2_tol), for everything after
    the first search: the fragment index, the fits and the scoring-time fragment
    correlations.  *mz_tol* (--ppm), or on a .d (*file_name*) the fitted MS1
    tolerance *ms1_tol*, rounded in ppm."""
    # TODO: calculate the MS2 tolerance from the first-search fragment errors
    # instead of borrowing the MS1 one, for every input type, and drop this gate.
    # TODO: on .d input a user-set MS2 tolerance (--ppm 15) is silently ignored;
    # only --ms1_ppm reaches MS2, and it sets MS1 too.  Let an explicit --ppm win
    # here (config.parse_args gives the typed options), or at least warn that it is
    # ignored.
    if file_name.rstrip("/\\").lower().endswith(".d"):
        ms2_ppm = round(float(ms1_tol) * 1e6, 5)
        logger.info(f"MS2 tolerance set to the MS1 tolerance: {ms2_ppm} ppm")
        return ms2_ppm * 1e-6
    return mz_tol


def MZRTfit(dia_spectra,librarySpectra,dino_features,mz_tol,runState,experiment,output_level,ms1=False,results_folder=None,ms2=False, mass_tag=None, SILAC=None, return_rt_models=False):
    """
    Perform a preliminary search of the specrta to align the library mz and RT values

    Parameters
    ----------
    dia_spectra : src.utisl.io.load_files.SpectrumFile
        Spectra to align the library to.
    librarySpectra : dict
        Spectrum library.
    dino_features : pd.DataFrame
        Dataframe of features identified using Biosaur2.
    mz_tol : float
        MS2 m/z tolerance (--ppm, as a fraction): the run's MS2 tolerance
        except on a .d (ms2_tolerance).  The first search itself uses fixed
        tolerances.
    ms1 : bool, optional
        DESCRIPTION. The default is False.
    results_folder : String, optional
        If provided, where to save the logs/figures. The default is None.
    ms2 : bool, optional
        (Not active) Whether to align at MS2 level. The default is False.

    Returns
    -------
    (rt_spl, mz_func), updatedLibrary
    
        rt_spl: Spline fitting library retention time to observed values
        
        mz_func: Function that aligns library precuror m/z to observed values
        
        updatedLibrary: The library with its own iRT column (fine-tuned predictions
                        when fine-tuning wins); ``.iRT`` is row-aligned with it

        im_cal: The run's IMCalibration, or None when the data has no ion mobility

    The fitted tolerances are set on *runState* (opt_rt_tol, opt_ms1_tol,
    opt_ms2_tol, opt_im_precision, opt_im_accuracy).
        

    """
    
    ## for testing
    # mz_tol,ms1,results_folder,ms2 = (constants.ms1_tol,False,None,False) 

    
    # Calculate scans_per_cycle safely
    if len(dia_spectra.ms1scans) > 0:
        scans_per_cycle = max(1, round(len(dia_spectra.ms2scans)/len(dia_spectra.ms1scans)))
    else:
        scans_per_cycle = 1

    logger.info("")
    logger.info("Starting Initial Search")
    # print(f"Fitting the {constants.n_most_intense} most intense spectra")
    
    ms1spectra = dia_spectra.ms1scans
    # ms2spectra = dia_spectra.ms2scans
    # # """ 
    # ms1_rt = np.array([i.RT for i in ms1spectra])
    
    # all_keys = list(librarySpectra)
    # rt_mz = np.array([[i["iRT"], i["prec_mz"]] for i in librarySpectra.values()])
    

    # Run a preliminary search returning results at the PSM level
    import src.preliminary_search as preliminary_search
    # TODO: raise the first search's fragment tolerance (ms2_ppm_error) to 20 ppm,
    # matching the MS1 lookup (ms1_ppm_error=20): there is no reason for the MS1
    # window to be wider than the MS2 one.  Change the default in
    # preliminary_search.fit_with_features to match.
    output_df = preliminary_search.fit_with_features(dia_spectra, librarySpectra, mass_tag, SILAC, experiment.mods, experiment, ms1_ppm_error=20, ms2_ppm_error=10)

    # Calculate the elution width and add cluster_size column
    import src.elution_analysis as elution_analysis
    fwhm, elution_sd, output_df = elution_analysis.calculate_elution_width(output_df)
    logger.info("Mean elution width: FWHM {fwhm:.4f}, SD {elution_sd:.4f}".format(fwhm=fwhm, elution_sd=elution_sd))

    # Vote sigma for MS1 quant Gaussian apex voting: elution SD expressed in MS1
    # cycles. Floored at 0.5 so the Gaussian doesn't collapse to a delta when MS1
    # cycles are coarse relative to the peak.
    ms1_rts = np.array([s.RT for s in dia_spectra.ms1scans])
    if len(ms1_rts) >= 2:
        ms1_cycle_time = float(np.median(np.diff(np.sort(ms1_rts))))
        vote_sigma = max(0.5, elution_sd / ms1_cycle_time) if ms1_cycle_time > 0 else 1.0
        logger.info(f"MS1 cycle time: {ms1_cycle_time:.4f} min, vote sigma: {vote_sigma:.2f} cycles")
    else:
        vote_sigma = 1.0
        logger.info("vote sigma: 1.0 cycles (fallback — fewer than 2 MS1 scans)")

    import polars as pl
    import src.quality_pca as quality_pca

    # Collapse to one scan per peptide ion, ranked by how apex-like each scan is
    # within its own precursor. Runs after calculate_elution_width, so FWHM /
    # elution_sd / vote_sigma are already fixed and unaffected by the choice.
    output_df = output_df.with_columns(
        pl.Series("apex_pc1", quality_pca.first_search_apex_pc1(output_df)))
    # maintain_order on both calls: polars' default sort is unstable and
    # multithreaded, so apex_pc1 ties would pick a different scan per run.
    output_df = (output_df.sort("apex_pc1", descending=True, maintain_order=True)
                 .unique(subset=["seq", "z"], keep="first", maintain_order=True))
    output_df = output_df.filter(pl.col("cluster_size") >= 1)

    # Convert to pandas for downstream processing
    output_df = output_df.to_pandas()

    id_keys = list(zip(output_df["seq"], output_df["z"]))

    #
    """
    if dino_features is None:
        fit_outputs = fit_without_features(dia_spectra, librarySpectra)

    else:
        fit_outputs, top_n_spectra, large_feature_indices, lf_mz = fit_with_features(dia_spectra, librarySpectra, dino_features, runState.file_name)
        #fit_outputs, top_n_spectra, large_feature_indices, lf_mz = fit_with_features(dia_spectra, librarySpectra)
    """
    
    #################################################################################
    
    ########################################################################

    """
    output_df, all_output_df, id_keys, feature_mzs =  process_prelim_search(fit_outputs,
                                                                              librarySpectra,
                                                                              top_n_spectra,
                                                                              dino_features,
                                                                              large_feature_indices,
                                                                              lf_mz
                                                                              )
    

    """


    if results_folder is not None and output_level >= 3:
        # Parquet: smaller and faster than the TSV it was, and the fragment list columns stay lists
        from src.utils.io.write_results import write_full_parquet
        write_full_parquet(output_df, os.path.join(debug_files_folder(results_folder), "firstSearch.parquet"))
    # output_df = pd.DataFrame([j for i in output for j in i  if j[0]>min_int],columns=names[:len(output[0][0])])


    cor_filter, emp_rt_spl = empirical_fit(output_df, output_level, results_folder=results_folder)
        
    
    
    
    
    percentile = constants.rt_percentile
    #percentile = 0.99
    
    ###############################################################
    ####### fine tuning
    ###############################################################
    
    if not experiment.use_emp_rt:
        ## filter for only a single channel for each
        logger.info("")
        logger.info("Trying RT Prediction")
        # Group by modified sequence: the RT model sees the modifications, so
        # labeled channels of one peptide are separate entries rather than
        # being averaged together.  The library key is already the modified
        # sequence, so s[0] is it.
        seq_rt = {}
        for s,rt in zip(np.array(id_keys)[cor_filter],np.array(output_df.rt)[cor_filter]):
            key=s[0]
            seq_rt.setdefault(key,[])
            seq_rt[key].append(rt)
        # exclude those with ambiguity: charge states of one peptide that do
        # not co-elute within an elution width
        filtered_seq_rt = {s:np.median(seq_rt[s]) for s in seq_rt if np.ptp(seq_rt[s])<fwhm}

        ## use observed rt for calibration
        grouped_df =  pd.DataFrame({'mod_seq':[s for s in filtered_seq_rt],"RT":[filtered_seq_rt[s] for s in filtered_seq_rt]})
        rt_model, holdout = JmodRTPredictor.calibrate(grouped_df, tag=mass_tag)
        if output_level >= 3:
            rt_model.qc_plot(holdout, results_folder)


        all_emp_diffs = (emp_rt_spl(output_df.lib_rt)-np.array(output_df.rt))[cor_filter]


        predicted_rts = rt_model.predict_seqs([key[0] for key in id_keys])

        # Scored on rows held out of calibration, so the comparison against the
        # empirical alignment below is not reading back the training data.
        validation_rts = rt_model.predict_seqs(holdout['mod_seq'].tolist())
        validation_rt_diffs = holdout['RT'].to_numpy() - validation_rts
        # NaN: peptides the RT model cannot represent (predict_seqs logged them)
        validation_rt_diffs = validation_rt_diffs[np.isfinite(validation_rt_diffs)]

        pred_fit = np.logical_and(cor_filter, np.isfinite(predicted_rts))
        pred_rt_spl = fast_modal_lowess(predicted_rts[pred_fit],
                               np.array(output_df.rt)[pred_fit],
                               local_frac=.01,
                               anchors=1000,
                               grid_size=1000,
                               post_smooth_frac=0.01)

        all_pred_diffs = validation_rt_diffs

        # The empirical alignment, scored on the same held-out peptides: refit
        # without them, then predicted per peptide as the median over its rows,
        # as its observed RT in holdout is.
        row_seqs = np.array([key[0] for key in id_keys])
        emp_train = np.logical_and(cor_filter, ~np.isin(row_seqs, holdout['mod_seq'].to_numpy()))
        emp_train_spl = fast_modal_lowess(np.array(output_df.lib_rt)[emp_train],
                                          np.array(output_df.rt)[emp_train],
                                          .01,
                                          anchors=1000,
                                          grid_size=1000,
                                          post_smooth_frac=0.01)
        emp_seq_rt = (pd.Series(emp_train_spl(np.array(output_df.lib_rt))[cor_filter],
                                index=row_seqs[cor_filter])
                      .groupby(level=0).median())
        # TODO: untested end to end (no test runs MZRTfit); needs a real run on a .d
        # and an mzML file.  Expect the model choice to change on .d data.
        holdout_emp_diffs = holdout['RT'].to_numpy() - holdout['mod_seq'].map(emp_seq_rt).to_numpy()
        holdout_pred_diffs = holdout['RT'].to_numpy() - validation_rts
        scored = np.logical_and(np.isfinite(holdout_emp_diffs), np.isfinite(holdout_pred_diffs))
        holdout_emp_diffs = holdout_emp_diffs[scored]
        holdout_pred_diffs = holdout_pred_diffs[scored]

        # No cutoff: both CDFs close just past the largest error of either
        # model, so the areas track their mean absolute errors.
        cdf_end = np.nextafter(np.abs(np.concatenate([holdout_emp_diffs, holdout_pred_diffs])).max(), np.inf)
        emp_data, emp_p, emp_cdf_auc = cdf_data(holdout_emp_diffs,limit=cdf_end)
        pred_data, pred_p, pred_cdf_auc = cdf_data(holdout_pred_diffs,limit=cdf_end)

        updatedLibrary = _OwnIRT(librarySpectra)
        all_lib_keys = list(librarySpectra)


        ###### Check if fine-tuning improves alignment
        use_predictions = pred_cdf_auc > emp_cdf_auc or return_rt_models

        if use_predictions:
            rt_choice = "fine-tuned"   # named in the RT fit's title (alignment_plots)
            if pred_cdf_auc > emp_cdf_auc:
                logger.info("Fine-tuned retention times chosen")
            else:
                logger.info(f"Fine-tuned retention times chosen (forced for decoy prediction; empirical AUC={emp_cdf_auc:.4f} vs pred AUC={pred_cdf_auc:.4f})")
            # Fit 2-component zero-mean GMM to residuals
            weights, sigmas = fit_zero_mean_gmm_1d(all_pred_diffs, n_components=2)
            order = np.argsort(sigmas)
            sigmas = sigmas[order]
            weights = weights[order]

            if output_level >= 3:
                plot_rt_residuals_mixture(
                    residuals=all_pred_diffs,
                    feat="_fine_tuned_final",
                    weights=weights,
                    sigmas=sigmas,
                    results_folder=results_folder
                )

            # Combine elution width and GMM sigma, take 4th standard deviation
            boundary = 4 * sigmas[0] + 8 * elution_sd
            rt_spl = pred_rt_spl
            lib_mod_seqs = [updatedLibrary[key]["mod_seq"] for key in all_lib_keys]
            seq_to_rt = dict(zip(lib_mod_seqs, rt_model.predict_seqs(lib_mod_seqs)))

            for key in all_lib_keys:
                updatedLibrary[key]["iRT"] = seq_to_rt[updatedLibrary[key]["mod_seq"]]

        else:
            logger.info("Empirical retention times chosen")
            rt_choice = "empirical"
            # Fit 2-component zero-mean GMM to residuals
            # TODO: when empirical wins, the RT tolerance (boundary) comes from a GMM on
            # in-sample residuals (all_emp_diffs, the rows the spline was fitted on);
            # when fine-tuned wins it comes from held-out residuals.  Should the
            # empirical boundary use the held-out peptides too?  That would change the
            # RT tolerance, not just the model choice.
            weights, sigmas = fit_zero_mean_gmm_1d(all_emp_diffs, n_components=2)
            order = np.argsort(sigmas)
            sigmas = sigmas[order]
            weights = weights[order]

            if output_level >= 3:
                plot_rt_residuals_mixture(
                    residuals=all_emp_diffs,
                    feat="_empirical_final",
                    weights=weights,
                    sigmas=sigmas,
                    results_folder=results_folder
                )

            # Combine elution width and GMM sigma, take 4th standard deviation
            boundary = 4 * sigmas[0] + 8 * elution_sd
            rt_spl = emp_rt_spl
        
        
        
    ###############################################################
    ####### NO fine tuning
    ###############################################################

    else:

        logger.info("Using Empirical w/o Fine Tuning")
        rt_choice = "empirical"
        updatedLibrary = _OwnIRT(librarySpectra)
        all_lib_keys = list(librarySpectra)
        rt_spl = emp_rt_spl

        all_emp_diffs = (emp_rt_spl(output_df.lib_rt)-np.array(output_df.rt))[cor_filter]

        pred_data = pred_p = None
        emp_data, emp_p, emp_cdf_auc = cdf_data(
            all_emp_diffs, limit=np.nextafter(np.abs(all_emp_diffs).max(), np.inf))
        # Fit 2-component zero-mean GMM to residuals
        weights, sigmas = fit_zero_mean_gmm_1d(all_emp_diffs, n_components=2)
        if output_level >= 3:
            plot_rt_residuals_mixture(
                residuals=all_emp_diffs,
                feat="_empirical_final",
                weights=weights,
                sigmas=sigmas,
                results_folder=results_folder
            )
        order = np.argsort(sigmas)
        sigmas = sigmas[order]
        # Combine elution width and GMM sigma, take 4th standard deviation
        boundary = 4 * sigmas[0] + 8 * elution_sd
        #boundary = fit_errors(all_emp_diffs, limit, percentile)
    
    new_lib_rt = np.array([updatedLibrary[k]["iRT"] for k in id_keys])
    converted_rt = rt_spl([updatedLibrary[k]["iRT"] for k in id_keys])
    
    rt_amplitude, rt_mean, rt_stddev = fit_gaussian((output_df.rt-converted_rt)[cor_filter])
   
    
   
    ################################################
    ########### correct mz errors wrt RT    ########
    ################################################
    
    
    """
    if dino_features is None:
        resp_ms1scans = [closest_ms1spec(output_df.rt[i], ms1_rt) for i in range(len(output_df.rt))]
        diffs = [closest_peak_diff(mz, ms1spectra[i].mz) for i,mz in zip(resp_ms1scans,output_df.mz)]
    else:
        diffs = np.array([(i-mz)/mz for i,mz in zip(feature_mzs,output_df.mz)])
    """
    diffs = output_df["relative_error_ms1"].to_numpy()


    
    f_rt_mz = fast_modal_lowess(new_lib_rt[cor_filter],np.array(diffs)[cor_filter],
                                local_frac=.01,
                                anchors=1000,
                                grid_size=1000,
                                post_smooth_frac=0.01)
    
    # mz_spl = twostepfit(np.array(id_mzs)[rt_filter_bool],(diffs-f_rt_mz(dia_rt))[r t_filter_bool],1)
    mz_spl = fast_modal_lowess(np.array(output_df.mz)[cor_filter],(diffs-f_rt_mz(new_lib_rt))[cor_filter],)


    def mz_func(mz,rt):
        return mz+((mz_spl(mz)+f_rt_mz(rt))*mz)
    
    # orig_mzs = id_mzs+(diffs*np.array(id_mzs))
    # plt.hist(((mz_func(id_mzs,rts)-orig_mzs)/id_mzs)[rt_filter_bool],100)
    
    corrected_mz_diffs = (diffs-(f_rt_mz(new_lib_rt)+mz_spl(output_df.mz)))[cor_filter]
    # TODO: the MS1 tolerance collapses when the first search keeps few IDs
    # (15-min 200pg runs: ~1,100 at percentile 98 gave 7.7 and 3.2 ppm, against
    # 12-14 ppm on the long-gradient runs).  local_frac=.01 leaves ~11 points
    # per window, so the modal LOWESS fits each point's own error and piles the
    # corrected errors up at 0; the narrower GMM component is that spike, and
    # 4 sigma of it is the tolerance.  Give the smoother a minimum number of
    # points per window, and set the tolerance from residuals not fitted to
    # themselves (cross-fitted), not from the narrow component alone.
    mz_weights, mz_sigmas = fit_zero_mean_gmm_1d(corrected_mz_diffs, n_components=2)
    mz_order = np.argsort(mz_sigmas)
    mz_sigmas = mz_sigmas[mz_order]
    mz_boundary = 4 * mz_sigmas[0]
    
    # ### MS2 alignment
    # if ms2:
    #     all_frag_errors = np.concatenate(lc_frags_errors)
    #     all_frags = np.concatenate(lc_frags)
    #     ms2_spl = twostepfit(all_frags,all_frag_errors,1)
    #     def ms2_func(mz):
    #         return mz+(ms2_spl(mz)*mz)
        
    #     ms2_amplitude, ms2_mean, ms2_stddev = fit_gaussian(all_frag_errors-ms2_spl(all_frags))
    
    
    # ## 2D plane fitting
    # function = lin_func
    # parameters = curve_param(output_rts, id_mzs, diffs,func=function)
    
    # def mz_func(mz,rt):
    #     return mz+(function([rt,mz],*parameters)*mz)
    
    
    ################################################
    ########### Set Optimal Limits   ########
    ################################################
    
    
    new_rt_tol = boundary#4*np.abs(rt_stddev) 
    if experiment.user_rt_tol:
        logger.info("Using user specified RT tolerance")
        new_rt_tol = experiment.rt_tol
    # Tolerances are rounded at storage (MS1 in ppm space), so the values
    # the search gates on are exactly the values the log reports. Detail
    # lines are emitted where each fit happens; the "Optimized ..." values
    # are collected and emitted as one clean block at the end.
    new_rt_tol = round(float(np.abs(new_rt_tol)), 5)
    runState.opt_rt_tol = new_rt_tol
    _opt_block = [f"Optimized RT tolerance: {new_rt_tol:.5f}"]


    new_ms1_tol = round(float(np.abs(mz_boundary)) * 1e6, 5) * 1e-6
    _opt_block.append(f"Optimized MS1 tolerance: {new_ms1_tol * 1e6:.5f} ppm")


    if experiment.ms1_ppm!=0:
        logger.info(f"Using MS1 Tolerance provided: {experiment.ms1_ppm}ppm")
        new_ms1_tol=np.abs(experiment.ms1_ppm*1e-6)
    elif constants.min_ms1_tol!=0 and constants.min_ms1_tol>new_ms1_tol:
        logger.info(f"Exceeded minimum MS1 tolerance: {np.abs(constants.min_ms1_tol)}")
        logger.info(f"Setting new MS1 tolerance: {np.abs(constants.min_ms1_tol)}")
        new_ms1_tol=np.abs(constants.min_ms1_tol)

    runState.opt_ms1_tol  = new_ms1_tol
    runState.opt_ms2_tol = ms2_tolerance(runState.file_name, new_ms1_tol, mz_tol)


    ################################################
    ########### Optimize IM tolerance       ########
    ################################################

    # Defaults, only ever used on data without ion mobility: with IM, both are
    # fitted below or the run stops.
    runState.opt_im_precision = constants.im_precision
    runState.opt_im_accuracy = constants.im_accuracy
    im_cal = None

    def _median_skipnull(vals):
        if vals is None:
            return np.nan
        arr = np.array([v for v in vals if v is not None and np.isfinite(v)],
                       dtype=float)
        return np.median(arr) if arr.size else np.nan

    def _frag_deviations(frag_lists):
        """Pool every matched fragment's deviation from its own PSM's median 1/K0.

        This is the quantity the search actually gates on: ``_match_mz_im`` accepts
        a fragment when ``|frag 1/K0 - prec_im| <= tol``, where ``prec_im`` is the
        median of that candidate's matched fragment mobilities.  Fitting the
        tolerance on the same quantity avoids the two problems with the older
        ``frag_median - precursor`` input -- it never touches the MS1 precursor
        pick (chosen by m/z with no mobility constraint, so it regularly lands on
        a co-isolated ion), and it keeps one value per *fragment* instead of
        collapsing each PSM to a single median.

        Two contributions are excluded because they are zero by construction rather
        than by measurement:

        * PSMs with fewer than two matched fragments -- a lone fragment is its own
          median.
        * For an odd fragment count the median *is* one of the observed values, so
          that fragment's deviation is exactly zero no matter how the ion behaved.
          Left in, these produced a point mass at the origin (17.5% of all
          deviations on a real run) which drives the Laplace scale toward zero,
          NaNs the mixture fit, and silently falls the tolerance back to its
          default.  Only the element that *is* the median is dropped, so genuine
          ties -- two fragments recorded on the same mobility scan -- still count.
        """
        out = []
        for vals in frag_lists:
            if vals is None:
                continue
            arr = np.array([v for v in vals if v is not None and np.isfinite(v)],
                           dtype=float)
            if arr.size < 2:
                continue
            dev = arr - np.median(arr)
            if arr.size % 2 == 1:
                dev = np.delete(dev, np.argsort(arr, kind="stable")[arr.size // 2])
            out.append(dev)
        return np.concatenate(out) if out else np.empty(0, dtype=float)

    if not dia_spectra.has_ion_mobility:
        logger.info("No ion mobility in this data; IM is not calibrated")
    else:
        from src.utils.errors import JModError

        if not {"frag_mobilities", "precursor_mobility"}.issubset(output_df.columns):
            raise JModError("Ion mobility data, but the first search reported no "
                            "fragment/precursor mobilities")
        frag_median = np.array([_median_skipnull(v)
                                for v in output_df["frag_mobilities"]])
        precursor = pd.to_numeric(output_df["precursor_mobility"],
                                  errors="coerce").to_numpy(dtype=float)
        has_frag = np.isfinite(frag_median).any()
        has_prec = np.isfinite(precursor).any()

        if not has_frag and not has_prec:
            raise JModError("Ion mobility data, but no first-search PSM carries a "
                            "fragment or precursor mobility")
        elif has_frag != has_prec:
            raise ValueError(
                "Inconsistent ion mobility data: one of frag_mobilities / "
                "precursor_mobility is populated while the other is missing.")
        else:
            frag_lists = output_df["frag_mobilities"].to_numpy()[cor_filter]

            # Precision: spread of each PSM's fragments about their own median --
            # the quantity _match_mz_im gates on.
            frag_dev = _frag_deviations(frag_lists)
            new_im_tol = fit_im_tolerance(frag_dev)
            if new_im_tol is None:
                raise JModError(f"Could not fit the IM fragment spread from "
                                f"{frag_dev.size} fragment deviations of "
                                f"{len(frag_lists)} PSMs")
            runState.opt_im_precision = round(float(np.abs(new_im_tol)), 5)
            _opt_block.append(
                f"Optimized IM fragment spread: {runState.opt_im_precision:.5f}")

            if results_folder is not None:
                plot_im_error_mixture(frag_dev, results_folder=results_folder,
                                      filename="im_precision.png",
                                      xlabel="fragment 1/K0 - PSM fragment median",
                                      title="IM Precision (fragment spread)")
                if "frag_intensities" in output_df.columns and output_level >= 3:
                    plot_im_error_vs_intensity(
                        frag_lists,
                        output_df["frag_intensities"].to_numpy()[cor_filter],
                        results_folder=results_folder,
                        tol=runState.opt_im_precision)

            ############################################
            ###### Calibrate predicted IM          #####
            ############################################
            # Mirrors the RT alignment: a JRIF model calibrated on this run's
            # IDs, compared with the library's own IM (when it has any) on the
            # same held-out anchors.  The chosen model sets column 2 of rt_mz and its
            # held-out error sets the IM candidate gate (opt_im_accuracy).
            #
            # Observed IM = median of the matched fragments' 1/K0, not
            # `precursor`.  The MS1 value comes from lookup_ms1_data,
            # which took the nearest-m/z MS1 peak with no mobility
            # constraint, so on IM-unbanded MS1 frames it frequently picked
            # a co-isolated ion at an unrelated mobility (observed values
            # outside the acquisition's own window range); it is now the
            # most intense peak within the MS2 spectrum's band.  The fragment
            # median is IM-gated by construction -- the fragments come from
            # an IM-banded MS2 spectrum -- and tracks library IM better at
            # every PSM-confidence level.
            obs_anchor = frag_median[cor_filter]
            if "lib_im" in output_df.columns:
                lib_anchor = pd.to_numeric(output_df["lib_im"], errors="coerce"
                                           ).to_numpy(dtype=float)[cor_filter]
            else:
                lib_anchor = np.full(obs_anchor.shape, np.nan)

            im_cal, im_holdout, _rmodel = calibrate_im(
                output_df["seq"].to_numpy()[cor_filter],
                output_df["z"].to_numpy()[cor_filter],
                obs_anchor, lib_anchor, tag=mass_tag)

            # Reported as the Laplace core rather than an SD -- the anchors keep
            # a heavy tail of false matches whose IM is unrelated to either
            # model, and an SD would describe that background.
            runState.opt_im_accuracy = round(float(np.abs(_rmodel["tolerance"])), 5)
            _opt_block.append(
                f"Optimized IM tolerance: {runState.opt_im_accuracy:.5f}")

            if results_folder is not None:
                if im_cal.winner == "library":
                    plot_im_alignment(lib_anchor, obs_anchor, im_cal.spline, output_level,
                                      results_folder=results_folder,
                                      resid_model=_rmodel)
                else:
                    plot_im_prediction(im_holdout["im"], im_holdout["JRIF"],
                                       results_folder=results_folder)
                    plot_im_error_mixture(
                        (im_holdout["im"] - im_holdout["JRIF"]).to_numpy(),
                        results_folder=results_folder, filename="IMdiff.png",
                        xlabel="observed - predicted 1/K0 (held out)",
                        title="IM accuracy (JRIF)")
                if output_level >= 3:
                    im_cal.jrif.save(os.path.join(debug_files_folder(results_folder), "im_model.pt"))
                    if im_cal.spline is not None:
                        with open(os.path.join(debug_files_folder(results_folder), "im_spl"), "wb") as dill_file:
                            dill.dump(im_cal.spline, dill_file)


    for _line in _opt_block:
        logger.info(_line)

    ################################################################
    ########### Save the functions and Plot the alignment   ########
    ################################################################
    
    if results_folder is not None:
        
        ### Save functions: with --output_level 3, into the run's debug files
        if output_level >= 3:
            with open(os.path.join(debug_files_folder(results_folder), "rt_spl"), "wb") as dill_file:
                dill.dump(rt_spl, dill_file)
            with open(os.path.join(debug_files_folder(results_folder), "mz_func"), "wb") as dill_file:
                dill.dump(mz_func, dill_file)
        
        # if ms2:
        #     with open(results_folder+"/ms2_func","wb") as dill_file:
        #         dill.dump(ms2_func,dill_file)

        # TODO double check input for tokens that aren't in the original library
        output_df["updated_lib_rt"] = [updatedLibrary[k]["iRT"] for k in id_keys]
        output_df["mz_diffs"] = diffs
        ms1_rts = np.array([s.RT for s in dia_spectra.ms1scans])
        ms1_tics = np.array([s.TIC for s in dia_spectra.ms1scans])
        output_df["ms1_tic"] = ms1_tics[np.searchsorted(ms1_rts, output_df.rt).clip(0, len(ms1_rts)-1)]
        filtered_output = output_df[cor_filter]
        alignment_plots(filtered_output, 
                            emp_rt_spl, 
                            rt_spl,
                            f_rt_mz,
                            mz_spl,
                            rt_dist_params=(rt_amplitude,rt_mean,rt_stddev),
                            rt_tol=runState.opt_rt_tol,
                            ms1_tol=runState.opt_ms1_tol,
                            results_folder=results_folder,
                            rt_choice=rt_choice)
        
        if output_level >= 3:
            cdf_plots(emp_data,emp_p,percentile,boundary,pred_data,pred_p,results_folder=results_folder)
        
        
        """
        ##plot RT alignment
        plt.subplots()
        plt.scatter(output_df.lib_rt[cor_filter],np.array(output_df.rt)[cor_filter],label="Original_RT",s=.1)
        plt.scatter(output_df.lib_rt,emp_rt_spl(output_df.lib_rt),label="Predicted_RT",s=1)
        # plt.legend()
        plt.xlabel("Library RT")
        plt.ylabel("Observed RT")
        # plt.show()
        save_figure(results_folder+"/OriginalRTfit.png")
        
        
        ##plot RT alignment
        plt.subplots()
        plt.scatter(np.array([updatedLibrary[k]["iRT"] for k in id_keys])[cor_filter],np.array(output_df.rt)[cor_filter],label="Original_RT",s=.1)
        plt.scatter([updatedLibrary[k]["iRT"] for k in id_keys],rt_spl([updatedLibrary[k]["iRT"] for k in id_keys]),label="Predicted_RT",s=1)
        # plt.legend()
        plt.xlabel("Updated Library RT")
        plt.ylabel("Observed RT")
        # plt.show()
        save_figure(results_folder+"/RTfit.png")
        
        
        plt.subplots()
        plt.scatter(np.array([updatedLibrary[k]["iRT"] for k in id_keys])[cor_filter],
                    (output_df.rt-rt_spl([updatedLibrary[k]["iRT"] for k in id_keys]))[cor_filter],label="Original_RT",s=.1)
        min_rt = np.min([updatedLibrary[k]["iRT"] for k in id_keys])
        max_rt = np.max([updatedLibrary[k]["iRT"] for k in id_keys])
        plt.plot([min_rt,max_rt],[0,0],color="r",linestyle="--",alpha=.5)
        plt.plot([min_rt,max_rt],[runState.opt_rt_tol,runState.opt_rt_tol],color="g",linestyle="--",alpha=.5)
        plt.plot([min_rt,max_rt],[-runState.opt_rt_tol,-runState.opt_rt_tol],color="g",linestyle="--",alpha=.5)
        # plt.scatter(output_rts,rt_spl(output_rts),label="Predicted_RT",s=1)
        # plt.legend()
        lims = plt.ylim()
        y_lim = min(10,np.max(np.abs(lims)))
        # plt.ylim(-y_lim,y_lim)
        plt.xlabel("Updated Library RT")
        plt.ylabel("RT Residuals")
        # plt.show()
        save_figure(results_folder+"/RtResidual.png")
        
        
        plt.subplots()
        vals,bins,_ = plt.hist((output_df.rt-emp_rt_spl(output_df.lib_rt))[cor_filter],100,density=True,alpha=.5,label="Original RT")
        vals,bins,_ = plt.hist((output_df.rt-rt_spl([updatedLibrary[k]["iRT"] for k in id_keys]))[cor_filter],100,density=True,alpha=.5,label="Updated RT")
        plt.plot(np.linspace(-runState.opt_rt_tol,runState.opt_rt_tol,100),gaussian(np.linspace(-runState.opt_rt_tol,runState.opt_rt_tol,100), rt_amplitude, rt_mean, rt_stddev),label="Updated RT fit")
        plt.vlines([-runState.opt_rt_tol,runState.opt_rt_tol],0,max(vals),color="r")
        # plt.vlines([-4*rt_stddev,4*rt_stddev],0,max(vals),color="g")
        plt.text(runState.opt_rt_tol,max(vals),np.round(runState.opt_rt_tol,2))
        plt.xlabel("RT difference")
        plt.ylabel("Frequency")
        plt.legend()
        # plt.show()
        save_figure(results_folder+"/RTdiff.png")
        
        
        

        
        ### Plot the CDFs with elbow points
        
        plt.figure(figsize=(8, 5))
        plt.plot(emp_data, emp_p, label="Original CDF", linestyle='-')
        
        # plt.scatter(elbow_emp_x, elbow_emp_y, color='blue', label=f'Original Elbow at {elbow_emp_x:.2f}', zorder=3)
        # plt.scatter(elbow_pred_x, elbow_pred_y, color='red', label=f'Finetuned Elbow at {elbow_pred_x:.2f}', zorder=3)
        
        
        emp_abs_errors_med = np.median(np.abs(all_emp_diffs-np.median(all_emp_diffs)))

        plt.plot(emp_data,stats.expon.cdf(emp_data,loc=0,scale=emp_abs_errors_med/np.log(2)),linestyle="--",color=colours[0],label="Emp Expon CDF")
        emp_exp_999 = stats.expon.ppf(percentile,scale=emp_abs_errors_med/np.log(2))
        plt.scatter([emp_exp_999], [percentile],c=colours[0],label=f"Emp Expon {percentile}: {emp_exp_999:.2f}",marker="*")
        plt.plot(emp_data,stats.halfnorm.cdf(emp_data,loc=0,scale=np.power(emp_abs_errors_med*1.4826,1)),linestyle=":",color=colours[0],label="Emp Norm CDF")
        emp_gauss_999 = stats.halfnorm.ppf(percentile,scale=emp_abs_errors_med*1.4826)
        plt.scatter([emp_gauss_999], [percentile],c=colours[0],label=f"Emp Norm {percentile}: {emp_gauss_999:.2f}")
        if not experiment.use_emp_rt:
            plt.plot(pred_data, pred_p, label="Finetuned CDF", linestyle='-')
            pred_abs_errors_med = np.median(np.abs(all_pred_diffs-np.median(all_pred_diffs)))
            plt.plot(pred_data,stats.expon.cdf(pred_data,loc=0,scale=pred_abs_errors_med/np.log(2)),linestyle="--",color=colours[1],label="Pred Exp CDF")
            pred_exp_999 = stats.expon.ppf(percentile,scale=pred_abs_errors_med/np.log(2))
            plt.scatter([pred_exp_999], [percentile],c=colours[1],label=f"Pred Expon {percentile}: {pred_exp_999:.2f}",marker="*")
            plt.plot(pred_data,stats.halfnorm.cdf(pred_data,loc=0,scale=np.power(pred_abs_errors_med*1.4826,1)),linestyle=":",color=colours[1],label="Pred Norm CDF")
            pred_gauss_999 = stats.halfnorm.ppf(percentile,scale=pred_abs_errors_med*1.4826)
            plt.scatter([pred_gauss_999], [percentile],c=colours[1],label=f"Pred Norm {percentile}: {pred_gauss_999:.2f}")
        
        
        plt.vlines(boundary,0,1,colors="r",linestyle="--",label="Boundary")
        
        plt.xlabel("RT Differences")
        plt.ylabel("Cumulative Probability")
        plt.legend()
        plt.title("Finding an optimal RT library")
        save_figure(results_folder+"/RTelbows.png")
        
        
        ##plot mz rt alignment
        plt.subplots()
        plt.scatter(new_lib_rt[cor_filter],np.array(diffs)[cor_filter],label="Original_MZ",s=1,alpha=min(1,5/((len(np.array(output_df.rt)[cor_filter])//1000)+1)))
        plt.scatter(new_lib_rt,f_rt_mz(new_lib_rt),label="Predicted_MZ",s=1)
        # plt.legend()
        plt.xlabel("Updated RT")
        plt.ylabel("m/z difference (relative)")
        # plt.show()
        save_figure(results_folder+"/MZrtfit.png")
        
        

        ##plot mz alignment
        plt.subplots()
        plt.scatter(np.array(output_df.mz)[cor_filter],(diffs-f_rt_mz(new_lib_rt))[cor_filter],label="Original_MZ",s=1,alpha=min(1,5/((len(np.array(new_lib_rt)[cor_filter])//1000)+1)))
        plt.scatter(output_df.mz,mz_spl(output_df.mz),label="Predicted_MZ",s=1)
        # plt.legend()
        plt.xlabel("m/z")
        plt.ylabel("m/z difference (relative)")
        # plt.show()
        save_figure(results_folder+"/MZfit.png")
        
        
        
        ## plot mz diff
        plt.subplots()
        plt.hist(np.array(diffs)[cor_filter],100)
        # plt.hist(((np.array(id_mzs)+np.array(diffs)*id_mzs)-mz_func(id_mzs, output_rts))/id_mzs,100,alpha=.5)
        # plt.hist(((np.array(id_mzs)+np.array(diffs)*id_mzs)-mz_spl(id_mzs))/id_mzs,100,alpha=.5)
        vals,bins,_ = plt.hist((diffs-mz_spl(output_df.mz)-f_rt_mz(new_lib_rt))[cor_filter],100,alpha=.5)
        plt.vlines([-runState.opt_ms1_tol,runState.opt_ms1_tol],0,max(vals)*.8,color="r")
        # plt.vlines([-4*mz_stddev,4*mz_stddev],0,50,color="g")
        plt.text(runState.opt_ms1_tol,max(vals)*.8,f"{np.round(1e6*runState.opt_ms1_tol,2)} ppm")
        plt.xlabel("m/z difference (relative)")
        plt.ylabel("Frequency")
        # plt.show()
        save_figure(results_folder+"/MZdiff.png")
    
    plt.close("all")
    # """
    
    # if ms2:
    #     return (rt_spl, mz_func, ms2_func), updatedLibrary
    # else:
    if return_rt_models and not experiment.use_emp_rt:
        return (rt_spl, mz_func), updatedLibrary, rt_model, fwhm, vote_sigma, im_cal
    return (rt_spl, mz_func), updatedLibrary, None, fwhm, vote_sigma, im_cal

###################################################################################################
###################################################################################################
###################################################################################################

def filter_rts_by_dense(rts,n_bins=20):
    """
    Given a list of retention times, trim the ends if these areas are not dense (e.g. wash)    

    Parameters
    ----------
    rts : array
        Input list of RTs.
    n_bins : int, optional
        Number of bins to consider. The default is 20.

    Returns
    -------
    Boolean array
        Which entries to consider; part of the dense region.

    """

    rts = np.asarray(rts)
    # NaN (no predicted RT) is never in the dense region: comparisons below are False
    hist,bins = np.histogram(rts[np.isfinite(rts)],n_bins)
    med = np.mean(hist[hist!=0])
    where_larger = np.where(hist>med/2)[0]
    smallest,largest = (bins[where_larger[0]],bins[min(where_larger[-1]+1,len(bins)-1)])
    return np.logical_and(np.greater(rts,smallest),np.less(rts,largest))


def get_multiples(id_keys, output_df):
    key_dict = {}
    for i, key in enumerate(id_keys):
        key_dict.setdefault(key,[])
        key_dict[key].append(i)
        
    ## find keys that appear more than once
    multiples = []
    multiples_idxs = []
    num_multiples = []
    channels = []
    multiples_hyper = []
    multiples_coeff = []
    multiples_seqs = []
    multiples_zs = []
    
    searched = set()
    # sorted: set iteration order varies with PYTHONHASHSEED, and the list order
    # built here sets the point order fed to the timeplex RT fits.
    for key in sorted(set(id_keys)):
        # break
        # clean_key = (re.sub("\(tag6-\d\)","",key[0]),key[1])
        # orig_key= key
        # key = clean_key
        if key in searched:
            continue
        else:
            key_pos = key_dict[key]##np.where([i==key for i in id_keys])[0]
            if len(key_pos)>1:
                multiple_rts = np.array([output_df.rt[i] for i in key_pos])
                multiples_hyper.append(np.array([output_df.hyperscore[i] for i in key_pos]))
                multiples_coeff.append(np.array([output_df.coeff[i] for i in key_pos]))
                order = np.argsort(multiple_rts)
                order = np.arange(len(multiple_rts))
                multiples.append(multiple_rts[order])
                multiples_idxs.append(np.array(key_pos)[order])
                num_multiples.append(len(key_pos))
                # channels.append([re.findall("\(tag6-(\d+)\)",id_keys[i][0])[0] for i in key_pos])
                multiples_seqs.append([id_keys[i][0] for i in key_pos])
                multiples_zs.append([id_keys[i][1] for i in key_pos])
            searched.update(key)
    
    return multiples, num_multiples, multiples_idxs

# feature_percentile = 50
# if config.args.user_percentile:
#     print("Using user specified feature percentile for first search")
#     feature_percentile = config.args.initial_percentile
def get_df_filter(df,p=50):
    return np.logical_and.reduce([df[feat]>np.percentile(df[feat],p) for feat in ["hyperscore",
                                                                                             "frag_cosines_p",
                                                                                             "frag_cosines_p",
                                                                                              "manhattan_distances",
                                                                                             ]]+
                                   [df[feat]<np.percentile(df[feat],100-p) for feat in [
                                                                                                    "scribe_scores",
                                                                                                    "gof_stats",
                                                                                                    # "manhattan_distances",
                                                                                                    "max_matched_residuals",
                                                                                                    "med_frag_error"
                                                                                                    ]])

def split_timePlex(output_df,n_timeplex,rt_mz, id_keys, multiples_idxs):
    
    rt_spls = []
    t_vals = []
    t_seqs = []
    t_dfs = []
    filters = []
    converted_rts = []
    gaussian_fits = []
    for idx in range(n_timeplex):
        lib_rt_range = [np.percentile(rt_mz[:,0],5),np.percentile(rt_mz[:,0],95)]
        ### array of (obs_rt, lib_rt, hyperscore)
        t1 = np.array([[output_df.rt[i[idx]],output_df.lib_rt[i[idx]],output_df.hyperscore[i[idx]],output_df.mz[i[idx]],output_df.coeff[i[idx]],output_df.frac_lib_int[i[idx]]] for i in multiples_idxs if len(i)==n_timeplex and output_df.lib_rt[i[idx]]>lib_rt_range[0] and output_df.lib_rt[i[idx]]<lib_rt_range[1]])
        t1_s = [id_keys[i[idx]] for i in multiples_idxs if len(i)==n_timeplex and output_df.lib_rt[i[idx]]>lib_rt_range[0] and output_df.lib_rt[i[idx]]<lib_rt_range[1]]
        # t1 = np.array([[output_df.rt[i[idx]],output_df.lib_rt[i[idx]],output_hyper[i[idx]]] for i in multiples_idxs if len(i)==n_timeplex])
        t_df = output_df.iloc[[i[idx] for i in multiples_idxs if len(i)==n_timeplex and output_df.lib_rt[i[idx]]>lib_rt_range[0] and output_df.lib_rt[i[idx]]<lib_rt_range[1]]]
        new_filter = get_df_filter(t_df,50)
        filters.append(new_filter)
        rt_spl = fast_modal_lowess(t1[:,1][new_filter],t1[:,0][new_filter], 
                               local_frac=.01,
                               anchors=1000,
                               grid_size=1000,
                               post_smooth_frac=0.01)
        rt_spls.append(rt_spl)
        t_vals.append(t1)
        t_seqs.append(t1_s)
        
        converted_rt = rt_spl(t1[:,1])
        converted_rts.append(converted_rt)
        gaussian_fits.append(fit_gaussian(t1[:,0]-converted_rt))
        
    return rt_spls, t_vals, t_seqs, filters

"""
def timeplex_algnment_plots(n_timeplex, t_vals, results_folder = None):
    ##plot RT alignment
    filter_bool = np.logical_and.reduce([*all_diff_bools,rt_filter_bool])
    
    plt.subplots()
    for idx in range(n_timeplex):
        plt.scatter(np.array(t_vals[idx][:,1])[filter_bool],
                    np.array(t_vals[idx][:,0])[filter_bool],
                    s=1,c=colours[idx], alpha=.2,label=f"T{str(idx)}")
        # plt.scatter(t_vals[idx][:,1],rt_spls[idx](t_vals[idx][:,1]),s=1,label=f"T{str(idx)}",c=colours[idx])
        # plt.scatter(t_vals[idx][:,1],rt_spls[idx](t_vals[idx][:,1])+config.opt_rt_tol,s=.1,c=colours[idx],alpha=.1)
        # plt.scatter(t_vals[idx][:,1],rt_spls[idx](t_vals[idx][:,1])-config.opt_rt_tol,s=.1,c=colours[idx],alpha=.1)
        # plt.scatter(t_vals[idx][:,1],rt_spls[idx](t_vals[idx][:,1])+config.rt_tol_spl(t_vals[idx][:,1]),s=.1,c=colours[idx],alpha=.1)
        # plt.scatter(t_vals[idx][:,1],rt_spls[idx](t_vals[idx][:,1])-config.rt_tol_spl(t_vals[idx][:,1]),s=.1,c=colours[idx],alpha=.1)
    plt.legend(markerscale=10)
    plt.xlabel("Library RT")
    plt.ylabel("Observed RT")
    # plt.show()
    if results_folder is not None:
        save_figure(results_folder+"/OriginalRTfit.png")
        
    ### want this later
    plt.subplots()
    for idx in range(n_timeplex):
        plt.scatter(np.array([updatedLibrary[key]["iRT"] for key in keys])[filter_bool],np.array([i[0] for i in t_vals[idx]])[filter_bool],s=1,label=f"T{str(idx)}",alpha=.2)
        # plt.scatter([updatedLibrary[key]["iRT"] for key in keys],rt_spls[idx]([updatedLibrary[key]["iRT"] for key in keys]),s=1,label=f"T{str(idx)}",c=colours[idx])
        plt.scatter([updatedLibrary[key]["iRT"] for key in keys],rt_spls[idx]([updatedLibrary[key]["iRT"] for key in keys])+config.opt_rt_tol,s=.1,c=colours[idx],alpha=.1)
        plt.scatter([updatedLibrary[key]["iRT"] for key in keys],rt_spls[idx]([updatedLibrary[key]["iRT"] for key in keys])-config.opt_rt_tol,s=.1,c=colours[idx],alpha=.1)
        # plt.scatter(t_vals[idx][:,1],rt_spls[idx](t_vals[idx][:,1])+config.rt_tol_spl(t_vals[idx][:,1]),s=.1,c=colours[idx],alpha=.1)
        # plt.scatter(t_vals[idx][:,1],rt_spls[idx](t_vals[idx][:,1])-config.rt_tol_spl(t_vals[idx][:,1]),s=.1,c=colours[idx],alpha=.1)
    plt.legend(markerscale=10)
    plt.xlabel("Updated Library RT")
    plt.ylabel("Observed RT")
    if results_folder is not None:
        save_figure(results_folder+"/RTfit.png")
    
    plt.subplots()
    for idx in range(n_timeplex):
        vals,bins,_ =plt.hist(np.array(t_vals[idx][:,0]-rt_spls[idx]([updatedLibrary[key]["iRT"] for key in keys]))[filter_bool],100,alpha=.5,label=f"T{str(idx)}")
        # rt_stddev = gaussian_fits[idx][-1]
    x_scale = np.diff(plt.xlim())[0]
    plt.vlines([-config.opt_rt_tol,config.opt_rt_tol],0,max(vals),color="r")
    plt.text(config.opt_rt_tol+x_scale/100,max(vals)*.8,np.round(config.opt_rt_tol,2))
    plt.legend()  
    plt.xlabel("RT difference")
    plt.ylabel("Frequency") 
    # plt.show()
    if results_folder is not None:
        save_figure(results_folder+"/RTdiff.png")
    
    
    plt.subplots()
    for idx in range(n_timeplex):
        if idx!=0:
            offset = all_prediction_diffs[idx-1]
        else:
            offset = 0
        vals,bins,_ =plt.hist(np.array(t_vals[idx][:,0]-rt_spls[idx]([updatedLibrary[key]["iRT"] for key in keys])+offset)[filter_bool],100,alpha=.5,label=f"T{str(idx)}")
        # rt_stddev = gaussian_fits[idx][-1]
        plt.vlines([-config.opt_rt_tol+np.median(offset),config.opt_rt_tol+np.median(offset)],0,max(vals),color="r")
    x_scale = np.diff(plt.xlim())[0]
    # plt.vlines([-config.opt_rt_tol,config.opt_rt_tol],0,max(vals),color="r")
    plt.text(config.opt_rt_tol+x_scale/100,max(vals)*.8,np.round(config.opt_rt_tol,2))
    plt.legend()  
    plt.xlabel("RT difference")
    plt.ylabel("Frequency") 
    if results_folder is not None:
        save_figure(results_folder+"/Rterrors.png")
    
    
    plt.subplots()
    vals,bins,_ = plt.hist((f([i[1] for i in t_vals[0]])-[i[0] for i in t_vals[0]])[filter_bool],np.linspace(-10,10,150),density=True,label="Original RT")
    plt.hist((rt_spls[0]([updatedLibrary[key]["iRT"] for key in keys])-[i[0] for i in t_vals[0]])[filter_bool],bins,alpha=.5,density=True,label="Updated RT")
    plt.plot(np.linspace(-5,5,100),gaussian(np.linspace(-5,5,100), rt_amplitude, rt_mean, rt_stddev),label="Updated RT fit")
    plt.legend()
    plt.xlabel("RT alignment errors")
    save_figure(results_folder+"/RtAlignmentErrors.png")
    # plt.show()
    
    fig, ax = plt.subplots(nrows = n_timeplex, figsize=(7.2, 3.6*n_timeplex))        
    for idx,row in enumerate(ax):
        row.scatter(np.array(t_vals[idx][:,1])[filter_bool],np.array(t_vals[idx][:,0]-rt_spls[idx]([updatedLibrary[key]["iRT"] for key in keys]))[filter_bool],label="Original_RT",s=.1)
        row.plot([min(t_vals[idx][:,1]),max(t_vals[idx][:,1])],[0,0],color="r",linestyle="--",alpha=.5)
        row.plot([min(t_vals[idx][:,1]),max(t_vals[idx][:,1])],[config.opt_rt_tol,config.opt_rt_tol],color="g",linestyle="--",alpha=.5)
        row.plot([min(t_vals[idx][:,1]),max(t_vals[idx][:,1])],[-config.opt_rt_tol,-config.opt_rt_tol],color="g",linestyle="--",alpha=.5)
        row.set_ylabel(f"RT Residuals (T{idx})")
        row.set_ylim(-5,5)
    # plt.scatter(output_df.lib_rt,rt_spl(output_df.lib_rt),label="Predicted_RT",s=1)
    # plt.legend()
    plt.xlabel("Updated Library RT")
    # plt.ylabel("RT Residuals")
    # plt.show()
    if results_folder is not None:
        save_figure(results_folder+"/RtResidual.png")
    
    
    # Plot the CDFs with elbow points
    plt.figure(figsize=(8, 5))
    plt.plot(emp_data, emp_p, label="Original CDF", linestyle='-')
    plt.plot(pred_data, pred_p, label="Finetuned CDF", linestyle='-')
    # plt.scatter(elbow_emp_x, elbow_emp_y, color='blue', label=f'Original Elbow at {elbow_emp_x:.2f}', zorder=3)
    # plt.scatter(elbow_pred_x, elbow_pred_y, color='red', label=f'Finetuned Elbow at {elbow_pred_x:.2f}', zorder=3)
    
    emp_abs_errors_med = np.median(np.abs(all_emp_diffs[all_emp_diffs<limit]-np.median(all_emp_diffs[all_emp_diffs<limit])))

    plt.plot(emp_data,stats.expon.cdf(emp_data,loc=0,scale=emp_abs_errors_med/np.log(2)),linestyle="--",color=colours[0],label="Emp Expon CDF")
    emp_exp_999 = stats.expon.ppf(percentile,scale=emp_abs_errors_med/np.log(2))
    plt.scatter([emp_exp_999], [percentile],c=colours[0],label=f"Emp Expon {percentile}: {emp_exp_999:.2f}",marker="*")
    plt.plot(emp_data,stats.halfnorm.cdf(emp_data,loc=0,scale=np.power(emp_abs_errors_med*1.4826,1)),linestyle=":",color=colours[0],label="Emp Norm CDF")
    emp_gauss_999 = stats.halfnorm.ppf(percentile,scale=emp_abs_errors_med*1.4826)
    plt.scatter([emp_gauss_999], [percentile],c=colours[0],label=f"Emp Norm {percentile}: {emp_gauss_999:.2f}")
    
    pred_abs_errors_med = np.median(np.abs(all_pred_diffs[all_pred_diffs<limit]-np.median(all_pred_diffs[all_pred_diffs<limit])))
    plt.plot(pred_data,stats.expon.cdf(pred_data,loc=0,scale=pred_abs_errors_med/np.log(2)),linestyle="--",color=colours[1],label="Pred Exp CDF")
    pred_exp_999 = stats.expon.ppf(percentile,scale=pred_abs_errors_med/np.log(2))
    plt.scatter([pred_exp_999], [percentile],c=colours[1],label=f"Pred Expon {percentile}: {pred_exp_999:.2f}",marker="*")
    plt.plot(pred_data,stats.halfnorm.cdf(pred_data,loc=0,scale=np.power(pred_abs_errors_med*1.4826,1)),linestyle=":",color=colours[1],label="Pred Norm CDF")
    pred_gauss_999 = stats.halfnorm.ppf(percentile,scale=pred_abs_errors_med*1.4826)
    plt.scatter([pred_gauss_999], [percentile],c=colours[1],label=f"Pred Norm {percentile}: {pred_gauss_999:.2f}")

    plt.vlines(boundary,0,1,colors="r",linestyle="--",label="Boundary")
    
    plt.xlabel("RT Differences")
    plt.ylabel("Cumulative Probability")
    plt.legend()
    plt.title("Finding an optimal RT library")
    if results_folder is not None:
        save_figure(results_folder+"/RTelbows.png")
    
    
    
    ##plot mz alignment
    plt.subplots()
    plt.scatter(rts,diffs,label="Original_MZ",s=1,alpha=min(1,5/((len(output_df.rt)//1000)+1)))
    plt.scatter(rts,f_rt_mz(rts),label="Predicted_MZ",s=1)
    # plt.legend()
    plt.xlabel("Updated RT")
    plt.ylabel("m/z difference (relative)")
    # plt.show()
    save_figure(results_folder+"/MZrtfit.png")
    
    ##plot mz alignment
    plt.subplots()
    plt.scatter(id_mzs,diffs-f_rt_mz(rts),label="Original_MZ",s=1,alpha=min(1,5/((len(output_df.rt)//1000)+1)))
    plt.scatter(id_mzs,mz_spl(id_mzs),label="Predicted_MZ",s=1)
    # plt.legend()
    plt.xlabel("m/z")
    plt.ylabel("m/z difference (relative)")
    # plt.show()
    if results_folder is not None:
        save_figure(results_folder+"/MZfit.png")
    
    
    ## plot mz alignment
    plt.subplots()
    plt.hist(np.array(diffs)[rt_mz_filter_bool],100)
    # plt.hist(((np.array(id_mzs)+np.array(diffs)*id_mzs)-mz_func(id_mzs, output_df.lib_rt))/id_mzs,100,alpha=.5)
    # plt.hist(((np.array(id_mzs)+np.array(diffs)*id_mzs)-mz_spl(id_mzs))/id_mzs,100,alpha=.5)
    vals,bins,_ = plt.hist((diffs-mz_spl(id_mzs)-f_rt_mz(rts))[rt_mz_filter_bool],100,alpha=.5)
    plt.vlines([-config.opt_ms1_tol,config.opt_ms1_tol],0,max(vals)*.8,color="r")
    # plt.vlines([-4*mz_stddev,4*mz_stddev],0,50,color="g")
    plt.text(config.opt_ms1_tol,max(vals)*.8,f"{np.round(1e6*config.opt_ms1_tol,2)} ppm")
    plt.xlabel("m/z difference (relative)")
    plt.ylabel("Frequency")
    # plt.show()
    if results_folder is not None:
        save_figure(results_folder+"/MZdiff.png")
"""

def MZRTfit_timeplex(dia_spectra,librarySpectra,dino_features,mz_tol,runState,experiment,output_level,ms1=False,results_folder=None,ms2=False):
    """
    Perform a preliminary search of the timeplex spectra to align the library mz and RT values

    Parameters
    ----------
    dia_spectra : src.utisl.io.load_files.SpectrumFile
        Spectra to align the library to.
    librarySpectra : dict
        Spectrum library.
    dino_features : pd.DataFrame
        Dataframe of features identified using Biosaur2.
    mz_tol : float
        MS2 m/z tolerance (--ppm, as a fraction): the run's MS2 tolerance
        except on a .d (ms2_tolerance).  The first search itself uses fixed
        tolerances.
    ms1 : bool, optional
        DESCRIPTION. The default is False.
    results_folder : String, optional
        If provided, where to save the logs/figures. The default is None.
    ms2 : bool, optional
        (Not active) Whether to align at MS2 level. The default is False.

    Returns
    -------
    (rt_spl, mz_func), updatedLibrary
    
        rt_spl: Spline fitting library retention time to observed values
        
        mz_func: Function that aligns library precuror m/z to observed values
        
        updatedLibrary: The library with its own iRT column (fine-tuned predictions
                        when fine-tuning runs); ``.iRT`` is row-aligned with it
                        
        

    """
    ## for testing
    # mz_tol,ms1,results_folder,ms2 = (constants.ms1_tol,False,None,False)
    # here spectra are both ms1 and ms2 
    
    scans_per_cycle = round(len(dia_spectra.ms2scans)/len(dia_spectra.ms1scans))
    logger.info("Initial search")
    # print(f"Fitting the {constants.n_most_intense} most intense spectra")
    
    ms1spectra = dia_spectra.ms1scans
    ms2spectra = dia_spectra.ms2scans
    
    ### array of all MS1 RTs
    ms1_rt = np.array([i.RT for i in ms1spectra])
    
    totalIC = np.array([np.sum(i.intens) for i in ms2spectra])
    
    top_n = np.argsort(-totalIC)[:constants.n_most_intense]
    top_n_ms1 = top_n//scans_per_cycle
    all_keys = list(librarySpectra)
    rt_mz = np.array([[i["iRT"], i["prec_mz"]] for i in librarySpectra.values()])

    
    
    #################################################################################
    
    # larger than possible: essentially all of the features
    fit_outputs, top_n_spectra, large_feature_indices, lf_mz = fit_with_features(dia_spectra, librarySpectra, dino_features, runState.file_name,
                                                                                 experiment, int(1e8))
    
    output_df, all_output_df, id_keys, feature_mzs =  process_prelim_search(fit_outputs,
                                                                              librarySpectra,
                                                                              top_n_spectra,
                                                                              dino_features,
                                                                              large_feature_indices,
                                                                              lf_mz
                                                                              )
    
   
    
    #### create dictionary for each key and it's positions
    
    multiples, num_multiples, multiples_idxs = get_multiples(id_keys, output_df)
    
    if experiment.num_timeplex==0:
        n_timeplex = stats.mode(num_multiples).mode
    else:
        n_timeplex = experiment.num_timeplex
        
    # while it may be nice to know, we are assuming that this is not constant and therfore not necessary to know
    time_diffs = np.concatenate([np.diff(i) for i in multiples if len(i)==n_timeplex])
    # plt.hist(time_diffs,np.linspace(-1,5,40))
    # plt.xlabel("TimePLEX offset")
    
    # plt.scatter(np.concatenate([i[0:2] for i in multiples if len(i)==timeplex]),time_diffs,s=1,edgecolors="none")
    # plt.ylabel("TimePLEX offset")
    # plt.xlabel("RT")
    
    
    rt_spls, t_vals, t_seqs, filters = split_timePlex(output_df,n_timeplex,rt_mz, id_keys, multiples_idxs)
    
    # for idx in range(n_timeplex):
    #     plt.scatter(t_vals[idx][:,1][filters[idx]],t_vals[idx][:,0][filters[idx]],s=1,c=colours[idx],edgecolor="none",label=f"T{str(idx)}")
    #     plt.plot(sorted(t_vals[idx][:,1][filters[idx]]),rt_spls[idx](sorted(t_vals[idx][:,1][filters[idx]])),color=colours[idx],label=f"T{str(idx)}")
    # plt.xlabel("Library RT")
    # plt.ylabel("Observed RT")
    # plt.ylim(0,60)
    
    
    ### this may be useful to implement (requires more testing)
    # for percentile in [20, 40, 60, 80]:
    #     rt_spls = []
    #     t_vals = []
    #     t_seqs = []
    #     t_dfs = []
    #     filters = []
    #     converted_rts = []
    #     gaussian_fits = []
    #     for idx in range(timeplex):
    #         lib_rt_range = [np.percentile(rt_mz[:,0],5),np.percentile(rt_mz[:,0],95)]
    #         ### array of (obs_rt, lib_rt, hyperscore)
    #         t1 = np.array([[output_df.rt[i[idx]],output_df.lib_rt[i[idx]],output_df.hyperscore[i[idx]],output_df.mz[i[idx]],output_df.coeff[i[idx]],output_df.frac_lib_int[i[idx]]] for i in multiples_idxs if len(i)==timeplex and output_df.lib_rt[i[idx]]>lib_rt_range[0] and output_df.lib_rt[i[idx]]<lib_rt_range[1]])
    #         t1_s = [id_keys[i[idx]] for i in multiples_idxs if len(i)==timeplex and output_df.lib_rt[i[idx]]>lib_rt_range[0] and output_df.lib_rt[i[idx]]<lib_rt_range[1]]
    #         # t1 = np.array([[output_df.rt[i[idx]],output_df.lib_rt[i[idx]],output_hyper[i[idx]]] for i in multiples_idxs if len(i)==timeplex])
    #         t_df = output_df.iloc[[i[idx] for i in multiples_idxs if len(i)==timeplex and output_df.lib_rt[i[idx]]>lib_rt_range[0] and output_df.lib_rt[i[idx]]<lib_rt_range[1]]]
    #         new_filter = get_df_filter(t_df,percentile)
    #         rt_spl = lowess_fit(t1[:,1][new_filter],t1[:,0][new_filter])
    #         filters.append(new_filter)
    #         rt_spls.append(rt_spl)
    #         t_vals.append(t1)
    #         t_seqs.append(t1_s)
    #         converted_rt = rt_spl(t1[:,1])
    #         converted_rts.append(converted_rt)
    #         gaussian_fits.append(fit_gaussian(t1[:,0]-converted_rt))
            
    #     plt.subplots()
    #     for idx in range(timeplex):
    #         # print(np.sum(filters[idx]))
    #         plt.scatter(t_vals[idx][:,1][filters[idx]],t_vals[idx][:,0][filters[idx]],s=1,c=colours[idx],edgecolor="none",label=f"T{str(idx)}")
    #         plt.plot(sorted(t_vals[idx][:,1][filters[idx]]),rt_spls[idx](sorted(t_vals[idx][:,1][filters[idx]])),color=colours[idx],label=f"T{str(idx)}")
    #     plt.xlabel("Library RT")
    #     plt.ylabel("Observed RT")
    #     plt.title(f"Percentile: {percentile}")
    #     plt.show()
    
    ########################################################################################################
    #########################################################################################################
    #########################################################################################################
    
    
    ## only uses peptides within certain tolerance (Assume most of these are true nad exclude incorrect outliers)
    # _bool = np.abs(rt_diffs)<(4*rt_stddev)
    # ### Could also change to those with the expectd offset when observed
    # rt_offsets = np.array([i[0] for i in t_vals[1]])-[i[0] for i in t_vals[0]]
    # rt_offsets2 = np.array([i[0] for i in t_vals[2]])-[i[0] for i in t_vals[1]] ## for column 2 vs 3
    all_rt_offsets = [np.array([i[0] for i in t_vals[idx+1]])-[i[0] for i in t_vals[idx]] 
                      for idx in range(n_timeplex-1)]
    # TODO: timeplex still assumes RT in minutes (on .d data RT is in seconds):
    # offset_tolerance here and limit below.  Timeplex doesn't call empirical_fit,
    # so it needs its own scale derived from the data.
    offset_tolerance = 1 ## 1 minute
    # expected_offset = stats.mode(np.round(all_rt_offsets[0][all_rt_offsets[0]>.5],1)).mode
    exp_offsets = [stats.mode(np.round(rt_off[rt_off>.5],1)).mode for rt_off in all_rt_offsets] ## ensure it's around zero
    diff_bool = np.abs(all_rt_offsets[0]-exp_offsets[0])<offset_tolerance
    all_diff_bools = [np.abs(all_rt_offsets[idx]-exp_offsets[idx])<offset_tolerance for idx in range(n_timeplex-1)]
    # plt.scatter(np.array([i[1] for i in t_vals[0]])[diff_bool],np.array([i[0] for i in t_vals[0]])[diff_bool],s=1)
    # plt.scatter(np.array([i[1] for i in t_vals[1]])[diff_bool],np.array([i[0] for i in t_vals[1]])[diff_bool],s=1)
    
    # for idx in range(timeplex):
    #     # plt.subplots()
    #     plt.scatter(np.array([i[1] for i in t_vals[idx]])[np.logical_and.reduce([*all_diff_bools])],np.array([i[0] for i in t_vals[idx]])[np.logical_and.reduce([*all_diff_bools])],s=1,c=colours[idx],edgecolor="none",label=f"T{str(idx)}")
    # plt.xlabel("Library RT")
    # plt.ylabel("Observed RT")
    # plt.ylim(0,60)
    
    ## fit to the "zeroth" column
    f = fast_modal_lowess(np.array([i[1] for i in t_vals[1]])[diff_bool],np.array([i[0] for i in t_vals[0]])[diff_bool], local_frac=.01,
                               anchors=1000,
                               grid_size=1000,
                               post_smooth_frac=0.01)
    
    # plt.scatter([i[1] for i in t_vals[0]],[i[0] for i in t_vals[0]],s=1)
    # plt.scatter([i[1] for i in t_vals[0]],f([i[1] for i in t_vals[0]]),s=1)
    
    # rt_diffs = f([i[1] for i in t_vals[1]])-[i[0] for i in t_vals[0]]
    # rt_amplitude, rt_mean, rt_stddev = fit_gaussian(rt_diffs)
    
    # vals,bins,_ = plt.hist(rt_diffs,np.linspace(-10,10,150),density=True)
    # plt.vlines([-4*rt_stddev,4*rt_stddev],0,max(vals),color="g")
    # plt.hist(rt_diffs[np.abs(rt_diffs)<(4*rt_stddev)],50,density=True,alpha=.5)
    
    
    t0_rts = np.array(t_vals[0][:,1])
    ## exclude regions where there are no IDs
    rt_filter_bool = filter_rts_by_dense(t0_rts,30)
    
    emp_rt_spls = []
    for idx in range(n_timeplex):
        # rt_spl = threestepfit([updatedLibrary[key]["iRT"] for key in keys],[i[0] for i in t_vals[0]],1)
        rt_spl = fast_modal_lowess(np.array(t_vals[idx][:,1])[np.logical_and.reduce([*all_diff_bools,rt_filter_bool])],
                            np.array(t_vals[idx][:,0])[np.logical_and.reduce([*all_diff_bools,rt_filter_bool])], local_frac=.01,
                               anchors=1000,
                               grid_size=1000,
                               post_smooth_frac=0.01)
        emp_rt_spls.append(rt_spl)
    
    all_emp_diffs = np.concatenate([emp_rt_spls[i](np.array(t_vals[idx][:,1]))[np.logical_and.reduce([*all_diff_bools,rt_filter_bool])]-np.array(t_vals[i][:,0])[np.logical_and.reduce([*all_diff_bools,rt_filter_bool])] for i in range(n_timeplex)])
    
    # for idx in range(n_timeplex):
    #     # plt.subplots()
    #     test_bool = np.logical_and(diff_bool,rt_filter_bool)
    #     plt.scatter(t0_rts[test_bool],np.array([i[0] for i in t_vals[idx]])[test_bool],c=colours[idx],s=1,edgecolor="none") 
    #     plt.scatter(t0_rts[test_bool],rt_spls[idx](t0_rts)[test_bool],c=colours[idx],s=1,alpha=.2) 
    
    
    percentile = constants.rt_percentile
    # TODO: assumes RT in minutes (3 s on .d data), and drives both the fine-tuned vs
    # empirical comparison and fit_errors, which sets the RT tolerance.  MZRTfit no
    # longer has a limit.  See the offset_tolerance TODO above.
    limit = 3 ## exlcude RT diffs larger than this (outliers)
    
    
    ###############################################################
    ####### fine tuning
    ###############################################################
    # """
    if not experiment.use_emp_rt:
            
            
        ## use observed rt for calibration.  The library key is already the
        ## modified sequence, so i[0] is it.
        grouped_df = pd.DataFrame({'mod_seq':[i[0] for i in t_seqs[0]],"RT":[i[0] for i in t_vals[0]]})[diff_bool]
        rt_model, holdout = JmodRTPredictor.calibrate(grouped_df, tag=experiment.mass_tag)
        if output_level >= 3:
            rt_model.qc_plot(holdout, results_folder)


        ### recalculate RT_spls...
        keys = [(i,float(j)) for i,j in t_seqs[0]]

        new_lib_rts = rt_model.predict_seqs([key[0] for key in keys])

        t0_rts = new_lib_rts
        ## exclude regions where there are no IDs
        # excludes NaN: peptides the RT model cannot represent (predict_seqs logged them)
        rt_filter_bool = filter_rts_by_dense(t0_rts,30)
        rt_spls = []
        for idx in range(n_timeplex):
            # rt_spl = threestepfit([updatedLibrary[key]["iRT"] for key in keys],[i[0] for i in t_vals[0]],1)
            rt_spl = fast_modal_lowess(t0_rts[np.logical_and.reduce([*all_diff_bools,rt_filter_bool])],
                                np.array([i[0] for i in t_vals[idx]])[np.logical_and.reduce([*all_diff_bools,rt_filter_bool])],local_frac=.02,
                               anchors=1000,
                               grid_size=1000,
                               post_smooth_frac=0.01)
            rt_spls.append(rt_spl)
        
        # for idx in range(n_timeplex):
        #     # plt.subplots()
        #     test_bool = np.logical_and(diff_bool,rt_filter_bool)
        #     plt.scatter(t0_rts[test_bool],np.array([i[0] for i in t_vals[idx]])[test_bool],c=colours[idx],s=1,edgecolor="none") 
        #     plt.scatter(t0_rts[test_bool],rt_spls[idx](t0_rts)[test_bool],c=colours[idx],s=1,alpha=.2) 
        
        all_pred_diffs = np.concatenate([rt_spls[i](t0_rts)[np.logical_and.reduce([*all_diff_bools,rt_filter_bool])]-np.array([i[0] for i in t_vals[i]])[np.logical_and.reduce([*all_diff_bools,rt_filter_bool])] for i in range(n_timeplex)])
        
        
        
        emp_data, emp_p, emp_cdf_auc = cdf_data(all_emp_diffs,limit=limit)
        pred_data, pred_p, pred_cdf_auc = cdf_data(all_pred_diffs,limit=limit)
        

        updatedLibrary = _OwnIRT(librarySpectra)
        all_lib_keys = list(librarySpectra)


        
        ### compare original empirical RTs to fintuned RTs
        
        if pred_cdf_auc>emp_cdf_auc: ## Predictions are better
            rt_choice = "fine-tuned"
            logger.info("Fine-tuned retention times chosen")
    
            boundary = fit_errors(all_pred_diffs,limit,percentile)
    
            all_lib_mod_seqs = [updatedLibrary[key]["mod_seq"] for key in all_lib_keys]
            all_new_lib_rts = rt_model.predict_seqs(all_lib_mod_seqs)


            for key,rt in zip(all_lib_keys,all_new_lib_rts):
                updatedLibrary[key]["iRT"] = rt
                
        else: ### empirical are better
            ## keep the library RTs the same
    
            logger.info("Empirical retention times chosen")
            rt_choice = "empirical"
            
            boundary = fit_errors(all_emp_diffs,limit,percentile)
    
            ## update the splines
            rt_spls = emp_rt_spls
            
    
        
    ###############################################################
    ####### NO fine tuning
    ###############################################################
     
    else:
    # """
        logger.info("Using Empirical w/o Fine Tuning")
        rt_choice = "empirical"
        updatedLibrary = _OwnIRT(librarySpectra)
        all_lib_keys = list(librarySpectra)

        keys = [(i,float(j)) for i,j in t_seqs[0]]
        boundary = fit_errors(all_emp_diffs,limit,percentile)
        rt_spls = emp_rt_spls
    
        
        
    # ## get keys from t_vals and recreate scatter plot
    # keys = [(i,float(j)) for i,j in t_seqs[0]]
    # plt.scatter(f1(convertor([updatedLibrary[key]["iRT"] for key in keys])),[i[0] for i in t_vals[0]],s=1)
    # plt.plot([10,50],[10,50])
    # plt.scatter(f1(convertor([updatedLibrary[key]["iRT"] for key in keys])),[i[0] for i in t_vals[1]],s=1)
    # plt.plot([10,50],[13,53])
    
    
    # ## just use T0
    # export_df = pd.DataFrame({"obs_rt":np.concatenate([t_vals[0][:,0],t_vals[1][:,0]]),
    #                           "lib_rt":np.concatenate([t_vals[0][:,1],t_vals[1][:,1]]),
    #                           "seq":[i[0] for i in t_seqs[0]]+[i[0] for i in t_seqs[1]],
    #                           "charge":[i[1] for i in t_seqs[0]]+[i[1] for i in t_seqs[1]]})
    
    # export_df = pd.DataFrame({"obs_rt_0":t_vals[0][:,0],
    #                           "obs_rt_1":t_vals[1][:,0],
    #                           "lib_rt":t_vals[0][:,1],
    #                           "seq":[i[0] for i in t_seqs[0]],
    #                           "charge":[i[1] for i in t_seqs[0]]})
    # export_df.to_csv("/Volumes/Lab/KMD/For_JD/T6doublets.csv")
    
    
    ## combined gausian fit
    # rt_amplitude, rt_mean, rt_stddev = fit_gaussian(np.concatenate([t[:,0]-c_rt for t,c_rt in zip(t_vals,converted_rts)]))
    # f = lowess_fit([i[1] for i in t_vals[0]],[i[0] for i in t_vals[0]])
    # f1 = lowess_fit(convertor(predictions).flatten(),[i[0] for i in t_vals[0]],frac=.4)
    rt_amplitude, rt_mean, rt_stddev = fit_gaussian(rt_spls[0]([updatedLibrary[key]["iRT"] for key in keys])[diff_bool]-np.array([i[0] for i in t_vals[0]])[diff_bool],bin_n=100)
    
    emp_rt_amplitude, emp_rt_mean, emp_rt_stddev = fit_gaussian(emp_rt_spls[0](np.array(t_vals[0][:,1]))[np.logical_and.reduce([*all_diff_bools,rt_filter_bool])]-np.array(t_vals[0][:,0])[np.logical_and.reduce([*all_diff_bools,rt_filter_bool])],bin_n=100)
    
    
    
    # vals,bins,_ = plt.hist((f([i[1] for i in t_vals[0]])-[i[0] for i in t_vals[0]])[np.logical_and(diff_bool,rt_filter_bool)],np.linspace(-10,10,150),density=True,label="Old RT")
    # vals,bins,_ = plt.hist((rt_spls[0]([updatedLibrary[key]["iRT"] for key in keys])-[i[0] for i in t_vals[0]])[np.logical_and(diff_bool,rt_filter_bool)],bins,alpha=.5,density=True,label="New RT")
    # plt.plot(np.linspace(-5,5,100),gaussian(np.linspace(-5,5,100), rt_amplitude, rt_mean, rt_stddev),label="New RT fit")
    # # plt.vlines([-config.opt_rt_tol,config.opt_rt_tol],0,max(vals))
    # # plt.legend()
    # ### vals,bins,_ = plt.hist(np.abs(rt_spls[0]([updatedLibrary[key]["iRT"] for key in keys])-[i[0] for i in t_vals[0]])[np.logical_and(diff_bool,rt_filter_bool)],bins,alpha=.5,density=True,label="New RT")
    
    # vals,bins,_ = plt.hist((f([i[1] for i in t_vals[0]])-[i[0] for i in t_vals[0]])[np.logical_and(diff_bool,rt_filter_bool)],np.linspace(-10,10,150),density=True,label="Old RT")
    # vals,bins,_ = plt.hist(emp_rt_spls[0](np.array(t_vals[0][:,1]))[np.logical_and.reduce([*all_diff_bools,rt_filter_bool])]-np.array(t_vals[0][:,0])[np.logical_and.reduce([*all_diff_bools,rt_filter_bool])],bins,alpha=.5,density=True,label="New RT")
    # plt.plot(np.linspace(-5,5,100),gaussian(np.linspace(-5,5,100),  emp_rt_amplitude, emp_rt_mean, emp_rt_stddev),label="New RT fit")
    # plt.vlines([-config.opt_rt_tol,config.opt_rt_tol],0,max(vals))
    
   
    ## NB: Only for n_timeplex=2
    ## computes differences between the fit lines of first 2 plexes
    prediction_diffs = np.abs(rt_spls[1]([updatedLibrary[key]["iRT"] for key in keys])-rt_spls[0]([updatedLibrary[key]["iRT"] for key in keys]))
    all_prediction_diffs = []
    for idx in range(n_timeplex-1):
        all_prediction_diffs.append(np.abs(rt_spls[idx+1]([updatedLibrary[key]["iRT"] for key in keys])-rt_spls[idx]([updatedLibrary[key]["iRT"] for key in keys])))
    #####  Assume that the mz error is independent of n_timeplex
    resp_ms1scans = [closest_ms1spec(output_df.rt[i], ms1_rt) for i in range(len(output_df.rt))]
    diffs = [closest_peak_diff(mz, ms1spectra[i].mz) for i,mz in zip(resp_ms1scans,output_df.mz)]
    
    mz_spl = twostepfit(output_df.mz,diffs,1)
    
    
    
    
    
    ################################################
    ########### correct mz errors wrt RT    ########
    ################################################
    
    rts = np.array([updatedLibrary[(i[0],float(i[1]))]["iRT"] for i in id_keys])#np.array([i[0] for i in t_vals[0]])
    # rt_filter_bool = filter_rts_by_dense(rts,30)
    # rt_filter_bool = np.logical_and(rts>15,rts<30)
    rt_mz_filter_bool = np.array(output_df.frac_lib_int)>.9 # use as proxy for correct IDs
    f_rt_mz = fast_modal_lowess(rts[rt_mz_filter_bool],np.array(diffs)[rt_mz_filter_bool],local_frac=.02,
                               anchors=1000,
                               grid_size=1000,
                               post_smooth_frac=0.01)
    # plt.scatter(rts[rt_mz_filter_bool],np.array(diffs)[rt_mz_filter_bool],label="Original_MZ",s=1,alpha=.1)
    # plt.scatter(output_df.rt,f_rt_mz(output_df.rt),s=1,alpha=.2)
    
    # plt.scatter(id_mzs,diffs,label="Original_MZ",s=1,alpha=.1)
    # plt.scatter(id_mzs,diffs-f_rt_mz(output_df.rt),label="Original_MZ",s=1,alpha=.1)
    
    # mz_spl = twostepfit(np.array(id_mzs)[rt_mz_filter_bool],(diffs-f_rt_mz(output_df.rt))[rt_mz_filter_bool],1)
    mz_spl = fast_modal_lowess(np.array(output_df.mz)[rt_mz_filter_bool],(diffs-f_rt_mz(output_df.rt))[rt_mz_filter_bool])
    # plt.scatter(id_mzs,diffs-f_rt_mz(output_df.rt),label="Original_MZ",s=1,alpha=.1)
    # plt.scatter(id_mzs,mz_spl(id_mzs),label="Original_MZ",s=1,alpha=.1)
    # plt.hlines(0,400,900)

    def mz_func(mz,rt):
        return mz+((mz_spl(mz)+f_rt_mz(rt))*mz)
    
    # orig_mzs = id_mzs+(diffs*np.array(id_mzs))
    # plt.hist(((mz_func(id_mzs,rts)-orig_mzs)/id_mzs)[rt_filter_bool],100)
    
    corrected_mz_diffs = (diffs-(f_rt_mz(rts)+mz_spl(output_df.mz)))[rt_mz_filter_bool]
    mz_amplitude, mz_mean, mz_stddev = fit_gaussian(corrected_mz_diffs)
    
    # plt.hist(np.array(diffs)[rt_mz_filter_bool],100,density=True)
    # vals,bins,_ = plt.hist(corrected_mz_diffs,100,alpha=.5,density=True)
    # plt.plot(bins,gaussian(bins, mz_amplitude, mz_mean, mz_stddev))
    # plt.vlines(0,0,max(vals))
    
    ### MS2 alignment
    # if ms2:
    #     all_frag_errors = np.concatenate(lc_frags_errors)
    #     all_frags = np.concatenate(lc_frags)
    #     ms2_spl = twostepfit(all_frags,all_frag_errors,1)
    #     def ms2_func(mz):
    #         return mz+(ms2_spl(mz)*mz)
        
    #     ms2_amplitude, ms2_mean, ms2_stddev = fit_gaussian(all_frag_errors-ms2_spl(all_frags))
    
   
    
    new_rt_tol =np.abs(boundary)# 4*np.abs(rt_stddev)
    if experiment.user_rt_tol:
        logger.info("Using user specified RT tolerance")
        new_rt_tol = np.abs(experiment.rt_tol)
    logger.info(f"Optimized RT tolerance: {new_rt_tol:.5f}")

    
    # ## ensure there is no overlap
    # obs_rt_range = [min(output_df.rt),max(output_df.rt)]
    # ## range that captures middle 90% of library
    # lib_rt_range = [np.percentile(rt_mz[:,0],5),np.percentile(rt_mz[:,0],95)]
    # sample_rts = np.linspace(lib_rt_range[0],lib_rt_range[1],100)
    # # plt.scatter(sample_rts,rt_spls[0](sample_rts),s=1)
    # # plt.scatter(sample_rts,rt_spls[1](sample_rts),s=1)
    # ## differnce in 
    # model_diffs = np.abs(rt_spls[0](sample_rts)-rt_spls[1](sample_rts))
    # rt_tol_spl = InterpolatedUnivariateSpline(sample_rts,model_diffs)
    # # plt.plot(rt_spls[0](sample_rts),model_diffs)
    # # plt.scatter(rt_spls[1](t_vals[1][:,1]),np.ones_like(rt_spls[1](t_vals[1][:,1]))*new_rt_tol*2,s=1)
    
    # def rt_tol_fn(obs_rt):
    #     return np.maximum(np.minimum(new_rt_tol,(rt_tol_spl(lib_rt)/2)*.99),0)
    
    # config.rt_tol_spl = rt_tol_fn
    
    # ensure there is no overlap
    # if new_rt_tol>np.median(time_diffs)/2:
    min_prediction_diff = np.min(prediction_diffs)
    min_prediction_diff = np.min([np.min(i) for i in prediction_diffs])
    
    if new_rt_tol>np.abs(min_prediction_diff/2):
        logger.warning("Warning; Library RTs overlapping")
        new_rt_tol = np.abs(min_prediction_diff/2)*.99 # ensure no overlap
        logger.warning(f"Reseting tolerance to {new_rt_tol:.5f}")
    

    
    runState.opt_rt_tol = round(float(np.abs(new_rt_tol)), 5)
    
    
    
    # set optimised ms2 tol
    # is_real = ~np.isnan(diffs)
    # buffer = 1.2
    # config.opt_ms1_tol = np.round(
    #                         np.sort(
    #                             np.abs(((np.array(id_mzs)+np.array(diffs)*id_mzs)-mz_func(id_mzs, output_df.lib_rt))/id_mzs
    #                                    )[is_real])[int(sum(is_real)*.95)]*buffer,6+5)#6 for 1e-6 the 5 decimal places


    new_ms1_tol = round(float(np.abs(4*mz_stddev)) * 1e6, 5) * 1e-6
    logger.info(f"Optimized MS1 tolerance: {new_ms1_tol * 1e6:.5f} ppm")

    runState.opt_ms1_tol  = new_ms1_tol
    runState.opt_ms2_tol = ms2_tolerance(runState.file_name, new_ms1_tol, mz_tol)

    # Timeplex does not fit ion mobility; keep the defaults
    runState.opt_im_precision = constants.im_precision
    runState.opt_im_accuracy = constants.im_accuracy
    
    # if ms2:
    #     new_ms2_tol = 4*ms2_stddev
    #     config.opt_ms2_tol  = new_ms2_tol
    
    if results_folder is not None:
        
        ### Save functions
        for idx in range(n_timeplex):
            with open(results_folder+f"/rt_spl{idx}","wb") as dill_file:
                dill.dump(rt_spls[idx],dill_file)
            
        with open(results_folder+"/mz_func","wb") as dill_file:
            dill.dump(mz_func,dill_file)
        
        # if ms2:
        #     with open(results_folder+"/ms2_func","wb") as dill_file:
        #         dill.dump(ms2_func,dill_file)
            
        # TODO: no RT unit in these titles and axes: once RT units are standardized
        # across vendors (minutes on .raw/.mzML, seconds on .d), put the unit here.
        ##plot RT alignment
        filter_bool = np.logical_and.reduce([*all_diff_bools,rt_filter_bool])
        
        panel()
        for idx in range(n_timeplex):
            plt.scatter(np.array(t_vals[idx][:,1])[filter_bool],
                        np.array(t_vals[idx][:,0])[filter_bool],
                        s=1,c=colours[idx], alpha=.2,label=f"T{str(idx)}")
            # plt.scatter(t_vals[idx][:,1],rt_spls[idx](t_vals[idx][:,1]),s=1,label=f"T{str(idx)}",c=colours[idx])
            # plt.scatter(t_vals[idx][:,1],rt_spls[idx](t_vals[idx][:,1])+config.opt_rt_tol,s=.1,c=colours[idx],alpha=.1)
            # plt.scatter(t_vals[idx][:,1],rt_spls[idx](t_vals[idx][:,1])-config.opt_rt_tol,s=.1,c=colours[idx],alpha=.1)
            # plt.scatter(t_vals[idx][:,1],rt_spls[idx](t_vals[idx][:,1])+config.rt_tol_spl(t_vals[idx][:,1]),s=.1,c=colours[idx],alpha=.1)
            # plt.scatter(t_vals[idx][:,1],rt_spls[idx](t_vals[idx][:,1])-config.rt_tol_spl(t_vals[idx][:,1]),s=.1,c=colours[idx],alpha=.1)
        plt.legend(markerscale=10)
        plt.xlabel("Library RT")
        plt.ylabel("Observed RT")
        # plt.show()
        plt.title("Observed vs Library RT")
        save_figure(os.path.join(results_folder, "OriginalRTfit.png"))
            
        ### want this later
        panel()
        for idx in range(n_timeplex):
            plt.scatter(np.array([updatedLibrary[key]["iRT"] for key in keys])[filter_bool],np.array([i[0] for i in t_vals[idx]])[filter_bool],s=1,label=f"T{str(idx)}",alpha=.2)
            # plt.scatter([updatedLibrary[key]["iRT"] for key in keys],rt_spls[idx]([updatedLibrary[key]["iRT"] for key in keys]),s=1,label=f"T{str(idx)}",c=colours[idx])
            plt.scatter([updatedLibrary[key]["iRT"] for key in keys],rt_spls[idx]([updatedLibrary[key]["iRT"] for key in keys])+runState.opt_rt_tol,s=.1,c=colours[idx],alpha=.1)
            plt.scatter([updatedLibrary[key]["iRT"] for key in keys],rt_spls[idx]([updatedLibrary[key]["iRT"] for key in keys])-runState.opt_rt_tol,s=.1,c=colours[idx],alpha=.1)
            # plt.scatter(t_vals[idx][:,1],rt_spls[idx](t_vals[idx][:,1])+config.rt_tol_spl(t_vals[idx][:,1]),s=.1,c=colours[idx],alpha=.1)
            # plt.scatter(t_vals[idx][:,1],rt_spls[idx](t_vals[idx][:,1])-config.rt_tol_spl(t_vals[idx][:,1]),s=.1,c=colours[idx],alpha=.1)
        plt.legend(markerscale=10)
        plt.xlabel("Updated Library RT")
        plt.ylabel("Observed RT")
        plt.title("Observed vs Updated RT" + (f": {rt_choice} chosen" if rt_choice else ""))
        save_figure(os.path.join(results_folder, "RTfit.png"))
        
        panel()
        for idx in range(n_timeplex):
            vals,bins,_ =plt.hist(np.array(t_vals[idx][:,0]-rt_spls[idx]([updatedLibrary[key]["iRT"] for key in keys]))[filter_bool],100,alpha=.5,label=f"T{str(idx)}")
            # rt_stddev = gaussian_fits[idx][-1]
        x_scale = np.diff(plt.xlim())[0]
        plt.vlines([-runState.opt_rt_tol,runState.opt_rt_tol],0,max(vals),color="r")
        plt.text(runState.opt_rt_tol+x_scale/100,max(vals)*.8,np.round(runState.opt_rt_tol,2))
        plt.legend()  
        plt.xlabel("RT difference")
        plt.ylabel("Frequency") 
        # plt.show()
        plt.title("RT Calibration")
        save_figure(os.path.join(results_folder, "RTdiff.png"))
        
        
        # The RT differences with each time channel's offset, and time channel 0's
        # alignment errors: much as RTdiff shows (--output_level 3)
        if output_level >= 3:
            plt.subplots()
            for idx in range(n_timeplex):
                if idx!=0:
                    offset = all_prediction_diffs[idx-1]
                else:
                    offset = 0
                vals,bins,_ =plt.hist(np.array(t_vals[idx][:,0]-rt_spls[idx]([updatedLibrary[key]["iRT"] for key in keys])+offset)[filter_bool],100,alpha=.5,label=f"T{str(idx)}")
                # rt_stddev = gaussian_fits[idx][-1]
                plt.vlines([-runState.opt_rt_tol+np.median(offset),runState.opt_rt_tol+np.median(offset)],0,max(vals),color="r")
            x_scale = np.diff(plt.xlim())[0]
            # plt.vlines([-config.opt_rt_tol,config.opt_rt_tol],0,max(vals),color="r")
            plt.text(runState.opt_rt_tol+x_scale/100,max(vals)*.8,np.round(runState.opt_rt_tol,2))
            plt.legend()  
            plt.xlabel("RT difference")
            plt.ylabel("Frequency") 
            save_figure(debug_folder(results_folder) + "/Rterrors.png")
        
        
            plt.subplots()
            vals,bins,_ = plt.hist((f([i[1] for i in t_vals[0]])-[i[0] for i in t_vals[0]])[filter_bool],np.linspace(-10,10,150),density=True,label="Original RT")
            plt.hist((rt_spls[0]([updatedLibrary[key]["iRT"] for key in keys])-[i[0] for i in t_vals[0]])[filter_bool],bins,alpha=.5,density=True,label="Updated RT")
            plt.plot(np.linspace(-5,5,100),gaussian(np.linspace(-5,5,100), rt_amplitude, rt_mean, rt_stddev),label="Updated RT fit")
            plt.legend()
            plt.xlabel("RT alignment errors")
            save_figure(debug_folder(results_folder) + "/RtAlignmentErrors.png")
        # plt.show()
        
        # One panel, the time channels overlaid in their colours, as RTfit does
        panel()
        lib_rts = [np.array(t_vals[idx][:,1]) for idx in range(n_timeplex)]
        for idx in range(n_timeplex):
            plt.scatter(lib_rts[idx][filter_bool],np.array(t_vals[idx][:,0]-rt_spls[idx]([updatedLibrary[key]["iRT"] for key in keys]))[filter_bool],
                        s=.1,c=colours[idx],alpha=.2,label=f"T{idx}")
        lo, hi = min(r.min() for r in lib_rts), max(r.max() for r in lib_rts)
        plt.plot([lo,hi],[0,0],color="r",linestyle="--",alpha=.5)
        plt.plot([lo,hi],[runState.opt_rt_tol,runState.opt_rt_tol],color="g",linestyle="--",alpha=.5)
        plt.plot([lo,hi],[-runState.opt_rt_tol,-runState.opt_rt_tol],color="g",linestyle="--",alpha=.5)
        plt.ylim(-5,5)
        plt.legend(markerscale=10)
        plt.xlabel("Updated Library RT")
        plt.ylabel("RT Residuals")
        plt.title("RT Residuals")
        save_figure(os.path.join(results_folder, "RtResidual.png"))
        
        
        # The CDFs with elbow points (--output_level 3)
        if output_level >= 3:
            plt.figure(figsize=(8, 5))
            plt.plot(emp_data, emp_p, label="Original CDF", linestyle='-')
            plt.plot(pred_data, pred_p, label="Finetuned CDF", linestyle='-')
            # plt.scatter(elbow_emp_x, elbow_emp_y, color='blue', label=f'Original Elbow at {elbow_emp_x:.2f}', zorder=3)
            # plt.scatter(elbow_pred_x, elbow_pred_y, color='red', label=f'Finetuned Elbow at {elbow_pred_x:.2f}', zorder=3)
        
            emp_abs_errors_med = np.median(np.abs(all_emp_diffs[all_emp_diffs<limit]-np.median(all_emp_diffs[all_emp_diffs<limit])))

            plt.plot(emp_data,stats.expon.cdf(emp_data,loc=0,scale=emp_abs_errors_med/np.log(2)),linestyle="--",color=colours[0],label="Emp Expon CDF")
            emp_exp_999 = stats.expon.ppf(percentile,scale=emp_abs_errors_med/np.log(2))
            plt.scatter([emp_exp_999], [percentile],c=colours[0],label=f"Emp Expon {percentile}: {emp_exp_999:.2f}",marker="*")
            plt.plot(emp_data,stats.halfnorm.cdf(emp_data,loc=0,scale=np.power(emp_abs_errors_med*1.4826,1)),linestyle=":",color=colours[0],label="Emp Norm CDF")
            emp_gauss_999 = stats.halfnorm.ppf(percentile,scale=emp_abs_errors_med*1.4826)
            plt.scatter([emp_gauss_999], [percentile],c=colours[0],label=f"Emp Norm {percentile}: {emp_gauss_999:.2f}")
        
            pred_abs_errors_med = np.median(np.abs(all_pred_diffs[all_pred_diffs<limit]-np.median(all_pred_diffs[all_pred_diffs<limit])))
            plt.plot(pred_data,stats.expon.cdf(pred_data,loc=0,scale=pred_abs_errors_med/np.log(2)),linestyle="--",color=colours[1],label="Pred Exp CDF")
            pred_exp_999 = stats.expon.ppf(percentile,scale=pred_abs_errors_med/np.log(2))
            plt.scatter([pred_exp_999], [percentile],c=colours[1],label=f"Pred Expon {percentile}: {pred_exp_999:.2f}",marker="*")
            plt.plot(pred_data,stats.halfnorm.cdf(pred_data,loc=0,scale=np.power(pred_abs_errors_med*1.4826,1)),linestyle=":",color=colours[1],label="Pred Norm CDF")
            pred_gauss_999 = stats.halfnorm.ppf(percentile,scale=pred_abs_errors_med*1.4826)
            plt.scatter([pred_gauss_999], [percentile],c=colours[1],label=f"Pred Norm {percentile}: {pred_gauss_999:.2f}")

            plt.vlines(boundary,0,1,colors="r",linestyle="--",label="Boundary")
        
            plt.xlabel("RT Differences")
            plt.ylabel("Cumulative Probability")
            plt.legend()
            plt.title("Finding an optimal RT library")
            save_figure(debug_folder(results_folder) + "/RTelbows.png")
        
        
        
        ##plot mz alignment
        panel()
        _data_points(rts, diffs)
        _fit_line(rts, f_rt_mz(rts))
        # plt.legend()
        plt.xlabel("Updated RT")
        plt.ylabel("m/z difference (relative)")
        # plt.show()
        plt.title("Precursor m/z error over RT", pad=14)   # above the 1e-5
        save_figure(os.path.join(results_folder, "MZrtfit.png"))
        
        ##plot mz alignment
        panel()
        _data_points(output_df.mz, np.asarray(diffs) - f_rt_mz(rts))
        _fit_line(output_df.mz, mz_spl(output_df.mz))
        # plt.legend()
        plt.xlabel("m/z")
        plt.ylabel("m/z difference (relative)")
        # plt.show()
        plt.title("Precursor m/z error over m/z, after RT correction", pad=14)
        save_figure(os.path.join(results_folder, "MZfit.png"))
        
        
        ## plot mz alignment
        panel()
        plt.hist(np.array(diffs)[rt_mz_filter_bool],100)
        # plt.hist(((np.array(id_mzs)+np.array(diffs)*id_mzs)-mz_func(id_mzs, output_df.lib_rt))/id_mzs,100,alpha=.5)
        # plt.hist(((np.array(id_mzs)+np.array(diffs)*id_mzs)-mz_spl(id_mzs))/id_mzs,100,alpha=.5)
        vals,bins,_ = plt.hist((diffs-mz_spl(output_df.mz)-f_rt_mz(rts))[rt_mz_filter_bool],100,alpha=.5)
        plt.vlines([-runState.opt_ms1_tol,runState.opt_ms1_tol],0,max(vals)*.8,color="r")
        # plt.vlines([-4*mz_stddev,4*mz_stddev],0,50,color="g")
        plt.text(runState.opt_ms1_tol,max(vals)*.8,f"{np.round(1e6*runState.opt_ms1_tol,2)} ppm")
        plt.xlabel("m/z difference (relative)")
        plt.ylabel("Frequency")
        # plt.show()
        plt.title("m/z Calibration")
        save_figure(os.path.join(results_folder, "MZdiff.png"))

        plt.close("all")
    
    
    # if ms2:
    #     return (rt_spls, mz_func, ms2_func), updatedLibrary
    # else:
    return (rt_spls, mz_func), updatedLibrary, None



