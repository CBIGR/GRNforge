# coding=utf-8

"""
    Module for computing The Hartigans' dip statistic.
    The dip statistic measures unimodality of a sample from a random process.

    See:
    Hartigan, J. A.; Hartigan, P. M. The Dip Test of Unimodality. The Annals
    of Statistics 13 (1985), no. 1, 70--84. doi:10.1214/aos/1176346577.
    http://projecteuclid.org/euclid.aos/1176346577.

    Credit for Dip implementation:
    1. Johannes Bauer, Python implementation of Hartigan's dip test, Jun 17, 2015,
    commit a0e3d448a4b266f54ec63a5b3d5be351fbd1db1c,
    https://github.com/tatome/dip_test
    2. https://github.com/BenjaminDoran/unidip
"""

import numpy as np

try:
    from numba import njit
except ImportError:  # numba comes with scanpy; without it the pure-numpy version below is used
    njit = None


def _gcm_numpy(cdf, idxs):
    work_cdf = cdf
    work_idxs = idxs
    gcm = [work_cdf[0]]
    touchpoints = [0]
    while len(work_cdf) > 1:
        distances = work_idxs[1:] - work_idxs[0]
        slopes = (work_cdf[1:] - work_cdf[0]) / distances
        minslope = slopes.min()
        minslope_idx = np.where(slopes == minslope)[0][0] + 1
        gcm.extend(work_cdf[0] + distances[:minslope_idx] * minslope)
        touchpoints.append(touchpoints[-1] + minslope_idx)
        work_cdf = work_cdf[minslope_idx:]
        work_idxs = work_idxs[minslope_idx:]
    return np.array(np.array(gcm)), np.array(touchpoints)


if njit is not None:
    @njit(cache=True)
    def _gcm_numba(cdf, idxs):
        # Same algorithm and the same floating-point operations as _gcm_numpy, compiled: from each touchpoint,
        # take the nearest point with the minimum slope (np.where(...)[0][0]) and fill the hull up to it.
        n = cdf.shape[0]
        gcm = np.empty(n, dtype=np.float64)
        touch = np.empty(n, dtype=np.int64)
        gcm[0] = cdf[0]
        touch[0] = 0
        n_touch = 1
        start = 0
        while n - start > 1:
            x0 = idxs[start]
            y0 = cdf[start]
            best = start + 1
            minslope = (cdf[best] - y0) / (idxs[best] - x0)
            for k in range(start + 2, n):
                s = (cdf[k] - y0) / (idxs[k] - x0)
                if s < minslope:
                    minslope = s
                    best = k
            for k in range(start + 1, best + 1):
                d = idxs[k] - x0
                p = d * minslope
                gcm[k] = y0 + p
            touch[n_touch] = best
            n_touch += 1
            start = best
        return gcm, touch[:n_touch].copy()

    def _gcm_(cdf, idxs):
        return _gcm_numba(np.ascontiguousarray(cdf, dtype=np.float64), np.ascontiguousarray(idxs, dtype=np.float64))
else:
    _gcm_ = _gcm_numpy


def _lcm_(cdf, idxs):
    g, t = _gcm_(1 - cdf[::-1], idxs.max() - idxs[::-1])
    return 1 - g[::-1], len(cdf) - 1 - t[::-1]


def _touch_diffs_(part1, part2, touchpoints):
    diff = np.abs((part2[touchpoints] - part1[touchpoints]))
    return diff.max(), diff


if njit is not None:
    @njit(cache=True)
    def _lcm_numba(cdf, idxs):
        # _lcm_ with the same operations
        n = cdf.shape[0]
        top = idxs[0]
        for i in range(1, n):
            if idxs[i] > top:
                top = idxs[i]
        a = np.empty(n, dtype=np.float64)
        b = np.empty(n, dtype=np.float64)
        for i in range(n):
            a[i] = 1.0 - cdf[n - 1 - i]
            b[i] = top - idxs[n - 1 - i]
        g, t = _gcm_numba(a, b)
        nt = t.shape[0]
        part = np.empty(n, dtype=np.float64)
        touch = np.empty(nt, dtype=np.int64)
        for i in range(n):
            part[i] = 1.0 - g[n - 1 - i]
        for i in range(nt):
            touch[i] = n - 1 - t[nt - 1 - i]
        return part, touch

    @njit(cache=True)
    def _dip_numba(dat):
        # dip_fn(dat, is_hist=False, just_dip=True) for a 1-D float64 sample without NaN, step by step with the
        # same floating-point operations (elementwise arithmetic, maxima and a sequential cumulative sum), so the
        # result is bit-identical. Returns -1.0 where dip_fn would raise, so the caller can rerun dip_fn there.
        s = np.sort(dat)
        n_all = s.shape[0]
        # np.unique(dat, return_counts=True)
        idxs = np.empty(n_all, dtype=np.float64)
        counts = np.empty(n_all, dtype=np.int64)
        n = 0
        for i in range(n_all):
            if i > 0 and s[i] == s[i - 1]:
                counts[n - 1] += 1
            else:
                idxs[n] = s[i]
                counts[n] = 1
                n += 1
        if n <= 4 or idxs[0] == idxs[n - 1]:
            return 0.0
        idxs = idxs[:n]
        total = 0
        for i in range(n):
            total += counts[i]
        # cdf = np.cumsum(histogram, dtype=float); cdf /= cdf[-1]
        cdf = np.empty(n, dtype=np.float64)
        c = 0.0
        for i in range(n):
            c += np.float64(counts[i])
            cdf[i] = c
        last = cdf[n - 1]
        for i in range(n):
            cdf[i] = cdf[i] / last
        hist = np.empty(n, dtype=np.float64)
        ftotal = np.float64(total)
        for i in range(n):
            hist[i] = np.float64(counts[i]) / ftotal

        lo = 0
        hi = n - 1
        D = 0.0
        left = np.empty(n + 1, dtype=np.float64)    # the list `left`, left[0:nl]
        left[0] = 0.0
        nl = 1
        right = np.empty(n + 1, dtype=np.float64)   # the list `right`, right[n + 1 - nr:n + 1]
        right[n] = 1.0
        nr = 1
        while True:
            m = hi - lo + 1
            wc = cdf[lo:hi + 1]
            wi = idxs[lo:hi + 1]
            wh = hist[lo:hi + 1]
            a = np.empty(m, dtype=np.float64)
            for i in range(m):
                a[i] = wc[i] - wh[i]
            lp, lt = _gcm_numba(a, wi)
            rp, rt = _lcm_numba(wc, wi)
            nlt = lt.shape[0]
            nrt = rt.shape[0]
            ld = np.empty(nlt, dtype=np.float64)
            for j in range(nlt):
                ld[j] = abs(rp[lt[j]] - lp[lt[j]])
            rd = np.empty(nrt, dtype=np.float64)
            for j in range(nrt):
                rd[j] = abs(rp[rt[j]] - lp[rt[j]])
            d_left = ld[0]
            for j in range(1, nlt):
                if ld[j] > d_left:
                    d_left = ld[j]
            d_right = rd[0]
            for j in range(1, nrt):
                if rd[j] > d_right:
                    d_right = rd[j]
            if d_right > d_left:
                k = -1
                for j in range(nrt):
                    if rd[j] == d_right:
                        k = j
                xr = rt[k]
                k = -1
                for j in range(nlt):
                    if lt[j] <= xr:
                        k = j
                if k < 0:
                    return -1.0
                xl = lt[k]
                d = d_right
            else:
                k = -1
                for j in range(nlt):
                    if ld[j] == d_left:
                        k = j
                        break
                xl = lt[k]
                k = -1
                for j in range(nrt):
                    if rt[j] >= xl:
                        k = j
                        break
                if k < 0:
                    return -1.0
                xr = rt[k]
                d = d_left
            left_diff = abs(lp[0] - wc[0])
            for i in range(1, xl + 1):
                v = abs(lp[i] - wc[i])
                if v > left_diff:
                    left_diff = v
            right_diff = abs((rp[xr] - wc[xr]) + wh[xr])
            for i in range(xr + 1, m):
                v = abs((rp[i] - wc[i]) + wh[i])
                if v > right_diff:
                    right_diff = v
            if d <= D or xr == 0 or xl == m:
                if nl > n or nr + 1 > n:
                    return -1.0
                dip_l = abs(cdf[0] - left[0])
                for i in range(1, nl):
                    v = abs(cdf[i] - left[i])
                    if v > dip_l:
                        dip_l = v
                dip_r = abs(cdf[n - 1 - nr] - right[n + 1 - nr])
                for j in range(1, nr):
                    v = abs(cdf[n - 1 - nr + j] - right[n + 1 - nr + j])
                    if v > dip_r:
                        dip_r = v
                the_dip = dip_r if dip_r > dip_l else dip_l
                return the_dip / 2
            if left_diff > D:
                D = left_diff
            if right_diff > D:
                D = right_diff
            # left[len(left):] = left_part[1:xl + 1];  right[:0] = right_part[xr:-1]
            cnt = m - 1 - xr
            if nl + xl > n + 1 or nr + cnt > n + 1:
                return -1.0
            for i in range(1, xl + 1):
                left[nl] = lp[i]
                nl += 1
            if cnt > 0:
                start = n + 1 - nr - cnt
                for i in range(cnt):
                    right[start + i] = rp[xr + i]
                nr += cnt
            hi = lo + xr
            lo = lo + xl

    @njit(cache=True)
    def _dips_numba(rows):
        out = np.empty(rows.shape[0], dtype=np.float64)
        for r in range(rows.shape[0]):
            out[r] = _dip_numba(rows[r])
        return out


def _null_dips(unifs, is_hist):
    """np.apply_along_axis(dip_fn, 1, unifs, is_hist, True), compiled when numba is available."""
    if is_hist or njit is None:
        return np.apply_along_axis(dip_fn, 1, unifs, is_hist, True)
    dips = _dips_numba(np.ascontiguousarray(unifs, dtype=np.float64))
    for r in np.flatnonzero(dips < 0):  # cases the compiled version leaves to dip_fn (where it would raise)
        dips[r] = dip_fn(unifs[r], is_hist, True)
    return dips


def diptst(dat, is_hist=False, numt=1000):
    """diptest with pval"""
    # sample dip
    d, (_, idxs, left, _, right, _) = dip_fn(dat, is_hist)

    # simulate from null uniform
    unifs = np.random.uniform(size=numt * idxs.shape[0]).reshape([numt, idxs.shape[0]])
    unif_dips = _null_dips(unifs, is_hist)

    # count dips greater or equal to d, add 1/1 to prevent a pvalue of 0
    pval = (
        None
        if unif_dips.sum() == 0
        else (np.less(d, unif_dips).sum() + 1) / (float(numt) + 1.0)
    )

    return (d, pval, (len(left) - 1, len(idxs) - len(right)))  # dip, pvalue  # indices


def dip_fn(dat, is_hist=False, just_dip=False):
    """
    Compute the Hartigans' dip statistic either for a histogram of
    samples (with equidistant bins) or for a set of samples.
    """
    if is_hist:
        histogram = dat
        idxs = np.arange(len(histogram))
    else:
        # sorted distinct values and their counts (same as collections.Counter + sort, much faster)
        idxs, histogram = np.unique(dat, return_counts=True)

    # check for case 1<N<4 or all identical values
    if len(idxs) <= 4 or idxs[0] == idxs[-1]:
        left = []
        right = [1]
        d = 0.0
        return d if just_dip else (d, (None, idxs, left, None, right, None))

    cdf = np.cumsum(histogram, dtype=float)
    cdf /= cdf[-1]

    work_idxs = idxs
    work_histogram = np.asarray(histogram, dtype=float) / np.sum(histogram)
    work_cdf = cdf

    D = 0
    left = [0]
    right = [1]

    while True:
        left_part, left_touchpoints = _gcm_(work_cdf - work_histogram, work_idxs)
        right_part, right_touchpoints = _lcm_(work_cdf, work_idxs)

        d_left, left_diffs = _touch_diffs_(left_part, right_part, left_touchpoints)
        d_right, right_diffs = _touch_diffs_(left_part, right_part, right_touchpoints)

        if d_right > d_left:
            xr = right_touchpoints[d_right == right_diffs][-1]
            xl = left_touchpoints[left_touchpoints <= xr][-1]
            d = d_right
        else:
            xl = left_touchpoints[d_left == left_diffs][0]
            xr = right_touchpoints[right_touchpoints >= xl][0]
            d = d_left

        left_diff = np.abs(left_part[: xl + 1] - work_cdf[: xl + 1]).max()
        right_diff = np.abs(right_part[xr:] - work_cdf[xr:] + work_histogram[xr:]).max()

        if d <= D or xr == 0 or xl == len(work_cdf):
            the_dip = max(
                np.abs(cdf[: len(left)] - left).max(),
                np.abs(cdf[-len(right) - 1 : -1] - right).max(),
            )
            if just_dip:
                return the_dip / 2
            else:
                return the_dip / 2, (cdf, idxs, left, left_part, right, right_part)
        else:
            D = max(D, left_diff, right_diff)

        work_cdf = work_cdf[xl : xr + 1]
        work_idxs = work_idxs[xl : xr + 1]
        work_histogram = work_histogram[xl : xr + 1]

        left[len(left) :] = left_part[1 : xl + 1]
        right[:0] = right_part[xr:-1]
        
        
# coding=utf-8

from multiprocessing import Pool
from typing import Mapping, Optional
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn import mixture
from tqdm import tqdm


def derive_threshold(
    auc_mtx, regulon_pos: int, seed=None, method: str = "hdt"
) -> float:
    """
    Derive threshold on the AUC values of the given regulon to binarize the cells in two clusters: "on" versus "off"
    state of the regulator.

    :param auc_mtx: The dataframe with the AUC values for all cells and regulons (n_cells x n_regulons).
    :param regulon_pos: the index of the regulon for which to predict the threshold.
    :param method: The method to use to decide if the distribution of AUC values for the given regulon is not unimodel.
        Can be either Hartigan's Dip Test (HDT) or Bayesian Information Content (BIC). The former method performs better
        but takes considerable more time to execute (40min for 350 regulons). The BIC compares the BIC for two Gaussian
        Mixture Models: single versus two components.
    :return: The threshold on the AUC values.
    """
#     assert auc_mtx is not None and not auc_mtx.empty
#     assert regulon_name in auc_mtx.columns
#     assert method in {"hdt", "bic"}

    data = auc_mtx[regulon_pos]

    if seed:
        np.random.seed(seed=seed)

    def isbimodal(data, method):
        if method == "hdt":
            # Use Hartigan's dip statistic to decide if distribution deviates from unimodality.
            _, pval, _ = diptst(np.sort(data, axis=0))  # np.msort, which NumPy 2 removed
            return (pval is not None) and (pval <= 0.05)
        else:
            # Compare Bayesian Information Content of two Gaussian Mixture Models.
            X = data.reshape(-1, 1)
            gmm2 = mixture.GaussianMixture(
                n_components=2, covariance_type="full", random_state=seed
            ).fit(X)
            gmm1 = mixture.GaussianMixture(
                n_components=1, covariance_type="full", random_state=seed
            ).fit(X)
            return gmm2.bic(X) <= gmm1.bic(X)

    if not isbimodal(data, method):
        # For a unimodal distribution the threshold is set as mean plus two standard deviations.
        return data.mean() + 2.0 * data.std()
    else:
        # Fit a two component Gaussian Mixture model on the AUC distribution using an Expectation-Maximization algorithm
        # to identify the peaks in the distribution.
        gmm2 = mixture.GaussianMixture(
            n_components=2, covariance_type="full", random_state=seed
        ).fit(data.reshape(-1, 1))
        # For a bimodal distribution the threshold is defined as the "trough" in between the two peaks.
        # This is solved as a minimization problem on the kernel smoothed density.
        return minimize_scalar(
            fun=stats.gaussian_kde(data), bounds=sorted(gmm2.means_), method="bounded"
        ).x[0]


_WORKER_AUC_MTX = None


def _set_worker_auc_mtx(auc_mtx):
    global _WORKER_AUC_MTX
    _WORKER_AUC_MTX = auc_mtx


def _derive_threshold_task(args):
    regulon_pos, seed, method = args
    return derive_threshold(_WORKER_AUC_MTX, regulon_pos, seed, method)


def binarize(
    auc_mtx,
    threshold_overides: Optional[Mapping[str, float]] = None,
    seed=None,
    num_workers=1,
    method="hdt"
) -> (pd.DataFrame, pd.Series):
    """
    "Binarize" the supplied AUC matrix, i.e. decide if for each cells in the matrix a regulon is active or not based
    on the bimodal distribution of the AUC values for that regulon.

    :param auc_mtx: The dataframe with the AUC values for all cells and regulons (n_cells x n_regulons).
    :param threshold_overides: A dictionary that maps name of regulons to manually set thresholds.
    :return: A "binarized" dataframe and a series containing the AUC threshold used for each regulon.
    """

    def derive_thresholds(auc_mtx, seed=seed):
        if method == "hdt" and njit is not None:
            # compile once here, before the workers fork (fixed inputs: the global RNG state is not touched)
            _gcm_(np.array([0.0, 0.5, 1.0]), np.array([0.0, 1.0, 2.0]))
            _null_dips(np.linspace(0.0, 1.0, 16).reshape(2, 8) ** 2, False)
        n_regulons = auc_mtx.shape[0]
        # The matrix is handed to each worker once (initializer), not pickled into every per-regulon task.
        # Every task seeds the RNG itself, so the result does not depend on which worker runs it.
        with Pool(processes=num_workers, initializer=_set_worker_auc_mtx, initargs=(auc_mtx,)) as p:
            thrs = list(tqdm(p.imap(_derive_threshold_task, [(c, seed, method) for c in range(n_regulons)]),
                             total=n_regulons, desc="binarize (" + method + ")", file=sys.stdout, mininterval=30))
        return pd.Series(data=thrs)

    thresholds = derive_thresholds(auc_mtx)
#     if threshold_overides is not None:
#         thresholds[list(threshold_overides.keys())] = list(threshold_overides.values())
#     return (auc_mtx > thresholds).astype(int), thresholds
    return thresholds